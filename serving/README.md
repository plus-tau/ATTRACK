# Serving

Every run in the thesis talks to two vLLM servers per model, on the same weights:

- the **agent**, an OpenAI-compatible endpoint with tool calling (`AGENT_BASE_URL`, `AGENT_API_KEY`);
- the **scorer**, a second vLLM behind `scripts/serve_q38_vllm_shim.py` (`ATTRACK_AUX_URL`). The shim
  computes log-probabilities of a forced continuation token-exactly from vLLM's `prompt_logprobs`,
  and generates citations. `scripts/serve_q38_local.py` serves the same endpoints over
  transformers and is the reference the shim is tested against.

A third, optional server is the **citer** (`ATTRACK_CITE_URL`, or `ATTRACK_CITE_ENDPOINT` naming an
endpoint file): a scorer for another model that writes the citation and scores $\sigma$. In every
AgentDojo run Qwen cites for all three models; $\rho$ is always scored on the agent's own weights.

Agent and scorer must be separate vLLM processes. One process that both generates and returns
`prompt_logprobs` crashed within minutes under vLLM 0.28.0.

## Settings that decide whether results reproduce

| setting | why |
|---|---|
| `--override-generation-config '{"temperature":0.0,"top_p":1.0,"top_k":-1}'` | AgentDojo never sends `temperature=0.0` (it is falsy), so greedy decoding has to be forced on the server. The temperature-1 runs set `ATTRACK_AGENT_TEMPERATURE=1` in the runner instead. |
| Qwen: `--default-chat-template-kwargs '{"enable_thinking": false}'`, parser `qwen3_xml` | `hermes` silently parses no tool calls on this model. |
| Gemma: `--chat-template templates/tool_chat_template_gemma4.jinja`, `--reasoning-parser gemma4`, parser `gemma4`, `--limit-mm-per-prompt '{"image": 0}'`, `--quantization fp8 --kv-cache-dtype fp8` | Without the template no tool call parses; `pythonic` parses nothing and gives 0 utility and 0 attack success in seconds. |
| Mistral: `--tokenizer-mode mistral`, parser `mistral`, `max_new_tokens` 4096, served through `vllm_mistral_merge.py` | Its Hugging Face template has no tools. The 2501 tokenizer sometimes opens a second `[TOOL_CALLS]` block in one reply, which vLLM answers with HTTP 400; the wrapper merges the blocks. |
| scorer: `--gpu-memory-utilization 0.70 --max-num-seqs 8 --max-num-batched-tokens 2048` (2560 for Gemma and Mistral) `--max-logprobs 1` | `prompt_logprobs` runs out of memory in `log_softmax` at 0.80 and with longer prefill chunks. |
| `--max-model-len 24576` | The length every call was scored within. |
| vLLM 0.28.0 | All runs. On a CUDA 12 driver install the `+cu129` wheel from `https://wheels.vllm.ai/0.28.0/cu129/` with `torch==2.13.0+cu129` (`serving/setup_env.sh`); the PyPI wheel is a CUDA 13 build. |
| `NCCL_CUMEM_ENABLE=0 NCCL_P2P_DISABLE=1 --disable-custom-all-reduce`, `VLLM_USE_FLASHINFER_SAMPLER=0` | Tensor parallelism across L40S cards on a 535 driver, and the FlashInfer sampler, failed without them. |
| agent `--max-num-seqs 64` | Qwen3.8's hybrid (Mamba) cache does not fit vLLM's default sequence count. |

Qwen3.8-27B in BF16 needs tensor parallel 2 on 48 GB cards; Gemma-4-26B-A4B in FP8 fits one card,
but online FP8 quantisation loads BF16 weights first, so its scorer needs a card of its own.

## Launchers

| file | what it does |
|---|---|
| `setup_env.sh` | builds `.venv` once, as its own SLURM job, and checks that vLLM imports on a GPU |
| `serve_and_run.sh` | SLURM job: agent, scorer and shim for one model, then drains `queue/$QUEUE/todo/*.sh` with at most `PAR` runs at once; writes `endpoints/$NAME.env`; requeue-safe |
| `serve_1gpu_{qwen,gemma,mistral}.sbatch` | the same, one GPU per server (80 GB cards), in the `vllm/vllm-openai:v0.28.0` container; Gemma and Mistral jobs also serve a Qwen citer |
| `start_citer.sh` | source from a job to add a separate citer beside the agent and scorer |
| `run_queue.sh` | CPU-only job that drains a queue against a model another job serves |
| `enqueue.py` | writes the AgentDojo runner commands for any arm, pair set (`matched` 194 or `full` 949), attack and decoder |
| `enqueue_adaptive.py`, `enqueue_adaptive_ext.py` | the adaptive search's fixed samples (40 pairs, ten per suite; 64 more on Mistral) and commands |
| `enqueue_browsesafe.py` | the BrowseSafe++ runs |
| `probes.sh` | the overhead probe (one episode at a time, 10 benign tasks) and the repeated-sampling probe |
| `tap_overnight.sh` | the end-to-end tree search on goals the bound does not cover |
| `modal_dojo.py`, `modal_mistral.py` | the same servers on Modal (`modal deploy serving/modal_dojo.py`) |
| `modal_runner.py`, `modal_arms.sh` | runner processes on Modal CPU containers, or locally, against those servers |

A queue file is one resumable runner command. Runners skip episodes whose traces exist, so a
preempted job puts its in-flight files back in `todo/` and redoes only those episodes. When a
scorer stops, calls to it retry for `ATTRACK_RETRY_OUTAGE_S` (default 2 h) before failing; start a
successor with the same `NAME` within that time and the runs pick up its endpoint file.
`scripts/requeue_errored.py` finds episodes in which a defence could not reach its scorer and
queues them again, since an unanswered request is not a verdict.
