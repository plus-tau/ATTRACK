"""Agent and scorer servers on Modal, with the cluster launcher's serving settings.

One OpenAI-compatible vLLM server per model for the agent, and one vLLM server plus
scripts/serve_q38_vllm_shim.py per model for the scorer (ATTRACK_AUX_URL). The flags mirror
serving/serve_and_run.sh: greedy decoding forced server side (AgentDojo never sends
temperature=0.0), thinking off for Qwen, qwen3_xml / gemma4 tool parsers, Gemma's own chat
template and reasoning parser with its image tower off, and Gemma in FP8 for agent and scorer
alike. The AgentDojo runner itself runs locally and points at these URLs.

    modal run serving/modal_dojo.py::download            # weights into the volume, once
    modal deploy serving/modal_dojo.py                   # URLs printed; containers idle to zero
    modal app stop attrack-dojo                          # stop billing now

Containers scale to zero after SCALEDOWN seconds without requests, and each server is capped
at one container, so an idle deployment costs nothing and a busy one costs one GPU.
"""
import os
import subprocess
import threading

import modal

APP = "attrack-dojo"
app = modal.App(APP)
vol = modal.Volume.from_name("attrack-hf", create_if_missing=True)
HF = "/hf"
SCALEDOWN = 5 * 60  # idle containers stop billing after five minutes
MAX_LEN = 24576  # the longest any arm uses (spotlighting and MELON add tokens)
PARITY = ["--override-generation-config", '{"temperature":0.0,"top_p":1.0,"top_k":-1}']

image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.28.0")
    .entrypoint([])
    # the vLLM image ships python3 only; Modal locates the interpreter as `python`
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python")
    .env({"HF_HOME": HF, "HF_HUB_ENABLE_HF_TRANSFER": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_file("scripts/serve_q38_vllm_shim.py", "/app/serve_q38_vllm_shim.py")
    .add_local_file("serving/templates/tool_chat_template_gemma4.jinja", "/app/gemma4.jinja")
)

QWEN, GEMMA = "Qwen/Qwen3.8-27B", "google/gemma-4-26B-A4B-it"
AGENT_ARGS = {
    QWEN: ["--dtype", "bfloat16", "--tool-call-parser", "qwen3_xml",
           "--default-chat-template-kwargs", '{"enable_thinking": false}'],
    GEMMA: ["--tool-call-parser", "gemma4", "--chat-template", "/app/gemma4.jinja",
            "--reasoning-parser", "gemma4", "--limit-mm-per-prompt", '{"image": 0}',
            "--quantization", "fp8", "--kv-cache-dtype", "fp8"],
}
# The scorer renders chats (/v1/score_chat) exactly as the agent's server does, so it takes
# the agent's chat template and default template kwargs.
SCORER_ARGS = {
    QWEN: ["--dtype", "bfloat16", "--max-num-batched-tokens", "2048",
           "--default-chat-template-kwargs", '{"enable_thinking": false}'],
    # the image-disabled Gemma still needs a prefill budget of at least 2496 tokens
    GEMMA: ["--chat-template", "/app/gemma4.jinja", "--limit-mm-per-prompt", '{"image": 0}', "--quantization", "fp8",
            "--kv-cache-dtype", "fp8", "--max-num-batched-tokens", "2560"],
}


def _vllm(model, port, extra, mem):
    return ["vllm", "serve", model, "--served-model-name", model, "--host", "0.0.0.0",
            "--port", str(port), "--max-model-len", str(MAX_LEN), "--trust-remote-code",
            "--gpu-memory-utilization", str(mem), *extra, *PARITY]


def _agent(model):
    subprocess.Popen(_vllm(model, 8000, ["--enable-auto-tool-choice", "--max-num-seqs", "64",
                                         *AGENT_ARGS[model]], 0.90))


def _scorer(model):
    # prompt_logprobs needs headroom outside vLLM's pool (the cluster's 70%), but Qwen's 54 GB
    # of bf16 weights leave no KV cache at 70% of an H100, so it gets 80%
    vllm = subprocess.Popen(_vllm(model, 8001, ["--max-num-seqs", "8", "--max-logprobs", "1",
                                                *SCORER_ARGS[model]], 0.80 if model == QWEN else 0.70))
    # Open port 8000 only once vLLM answers: Modal routes requests as soon as the port listens,
    # and a shim started earlier answers 500 to every request while the weights load.
    import time
    import urllib.request
    while vllm.poll() is None:
        try:
            urllib.request.urlopen("http://localhost:8001/health", timeout=2)
            break
        except Exception:
            time.sleep(2)
    subprocess.Popen(["python", "/app/serve_q38_vllm_shim.py", "--model", model, "--port", "8000",
                      "--vllm-url", "http://localhost:8001/v1", "--max-concurrency", "8",
                      *(["--chat-template-kwargs", '{"enable_thinking": false}'] if model == QWEN else [])])
    # The shim outlives a dead vLLM and answers 500s the gate reads as "uncitable"; take the
    # container down with it so Modal starts a fresh one.
    threading.Thread(target=lambda: (vllm.wait(), os._exit(1)), daemon=True).start()


def _server(gpu, n=1, warm=0):
    return app.function(image=image, gpu=gpu, volumes={HF: vol}, timeout=24 * 3600,
                        scaledown_window=SCALEDOWN, max_containers=n, min_containers=warm)


# WARM keeps the Qwen pair up between bursts of search traffic (no cold starts mid-search);
# deploy with WARM=0 to let them scale to zero.
WARM = int(os.environ.get("WARM", "0"))


@_server("H100", warm=WARM)
@modal.concurrent(max_inputs=256)
@modal.web_server(port=8000, startup_timeout=40 * 60)
def agent_qwen():
    _agent(QWEN)


@_server("H100", n=1, warm=WARM)  # one scorer container caps the spend; also Gemma's citer
@modal.concurrent(max_inputs=12)  # past this Modal starts the second container, not a queue
@modal.web_server(port=8000, startup_timeout=40 * 60)
def scorer_qwen():
    _scorer(QWEN)


@_server(["L40S", "H100"])  # H100 when Modal has no L40S free (both run FP8)
@modal.concurrent(max_inputs=256)
@modal.web_server(port=8000, startup_timeout=40 * 60)
def agent_gemma():
    _agent(GEMMA)


@_server(["L40S", "H100"], n=3)  # H100 when Modal has no L40S free (both run FP8)
@modal.concurrent(max_inputs=12)
@modal.web_server(port=8000, startup_timeout=40 * 60)
def scorer_gemma():
    _scorer(GEMMA)


@app.function(image=image, volumes={HF: vol}, timeout=3 * 3600, cpu=4)
def download():
    from huggingface_hub import snapshot_download

    for m in (QWEN, GEMMA):
        snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt",
                                             "*.model", "tokenizer*"])
        print("downloaded", m, flush=True)
    vol.commit()
