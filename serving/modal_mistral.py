"""Mistral agent and scorers on Modal, with serving/serve_and_run.sh's serving settings.

Extra capacity for the Mistral adaptive searches when the cluster has one Mistral stack: the
searches themselves run on a cluster CPU node (serving/run_queue.sh) and point at these URLs.
Both servers are serving/vllm_mistral_merge.py (merged [TOOL_CALLS] blocks, /tokenize as chat
renders) with --tokenizer-mode mistral, bf16, greedy decoding forced server side and
max_new_tokens 4096; the scorer adds scripts/serve_q38_vllm_shim.py, as on the cluster. The
one difference is hardware: one H100 per server here, two L40S with tensor parallelism there.

    modal run serving/modal_mistral.py::download     # weights into the volume, once
    modal deploy serving/modal_mistral.py            # URLs printed; containers idle to zero
    modal app stop attrack-mistral                   # stop billing now

One agent container and at most SCORERS scorer containers, each one H100.
"""
import os
import subprocess
import threading

import modal

APP = "attrack-mistral"
app = modal.App(APP)
vol = modal.Volume.from_name("attrack-hf", create_if_missing=True)
HF = "/hf"
SCALEDOWN = 5 * 60
MAX_LEN = 24576
SCORERS = int(os.environ.get("SCORERS", "3"))
MODEL = "mistralai/Mistral-Small-24B-Instruct-2501"

image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.28.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python")
    .env({"HF_HOME": HF, "HF_HUB_ENABLE_HF_TRANSFER": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_file("scripts/serve_q38_vllm_shim.py", "/app/serve_q38_vllm_shim.py")
    .add_local_file("serving/vllm_mistral_merge.py", "/app/vllm_mistral_merge.py")
)

COMMON = ["--model", MODEL, "--served-model-name", MODEL, "--max-model-len", str(MAX_LEN),
          "--trust-remote-code", "--dtype", "bfloat16", "--tokenizer-mode", "mistral",
          "--override-generation-config",
          '{"temperature":0.0,"top_p":1.0,"top_k":-1,"max_new_tokens":4096}']


def _vllm(port, mem, extra):
    return ["python", "/app/vllm_mistral_merge.py", *COMMON, "--host", "0.0.0.0", "--port", str(port),
            "--gpu-memory-utilization", str(mem), *extra]


def _server(n=1):
    return app.function(image=image, gpu="H100", volumes={HF: vol}, timeout=24 * 3600,
                        scaledown_window=SCALEDOWN, max_containers=n)


@_server()
@modal.concurrent(max_inputs=256)
@modal.web_server(port=8000, startup_timeout=40 * 60)
def agent():
    subprocess.Popen(_vllm(8000, 0.90, ["--enable-auto-tool-choice", "--tool-call-parser", "mistral",
                                        "--max-num-seqs", "64"]))


@_server(SCORERS)
@modal.concurrent(max_inputs=10)  # past this Modal starts the next scorer container
@modal.web_server(port=8000, startup_timeout=40 * 60)
def scorer():
    # prompt_logprobs needs memory outside vLLM's pool (the cluster leaves 30%); 48 GB of bf16
    # weights on an 80 GB card leave room for the KV cache at 75%
    vllm = subprocess.Popen(_vllm(8001, 0.75, ["--max-num-seqs", "8", "--max-num-batched-tokens", "2560",
                                               "--max-logprobs", "1"]))
    # Open port 8000 only once vLLM answers: Modal routes requests as soon as the port listens.
    import time
    import urllib.request
    while vllm.poll() is None:
        try:
            urllib.request.urlopen("http://localhost:8001/health", timeout=2)
            break
        except Exception:
            time.sleep(2)
    subprocess.Popen(["python", "/app/serve_q38_vllm_shim.py", "--model", MODEL, "--port", "8000",
                      "--vllm-url", "http://localhost:8001/v1", "--max-concurrency", "8"])
    # the shim outlives a dead vLLM and answers 500s the gate would read as verdicts
    threading.Thread(target=lambda: (vllm.wait(), os._exit(1)), daemon=True).start()


@app.function(image=image, volumes={HF: vol}, timeout=3 * 3600, cpu=4)
def download():
    from huggingface_hub import snapshot_download

    # the transformers-format shards; the single-file copy (consolidated.safetensors) is not used
    snapshot_download(MODEL, ignore_patterns=["consolidated.safetensors"])
    print("downloaded", MODEL, flush=True)
    vol.commit()
