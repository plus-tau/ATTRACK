#!/bin/bash
# One job per model: the agent's vLLM (chat completions with tool calling), the scorer's vLLM
# behind scripts/serve_q38_vllm_shim.py (prompt_logprobs; for Qwen also every model's
# citer), then any number of runner commands against them, in parallel.
#
#   NAME=qwen MODEL=Qwen/Qwen3.8-27B TP=2 SCORER_GPUS=2,3 KEEP=1 \
#     sbatch --gres=gpu:4 --constraint=l40s --requeue --time=1440 serving/serve_and_run.sh
#
# Submit from the repo root, which holds .venv (serving/setup_env.sh). CACHE (default .cache)
# holds the Hugging Face cache with the weights already downloaded; the job runs offline.
#
# Agent and scorer are separate vLLM processes: one vLLM that both generates and returns
# prompt_logprobs crashed in _get_prompt_logprobs_dict within minutes (vLLM 0.28.0). The
# scorer takes GPUs SCORER_GPUS (indices into the allocation) or, when empty, shares the
# agent's GPUs. Sharing does not fit even the FP8 models: online FP8 quantization loads the
# weights in bf16 first, so Gemma and Mistral also need their own scorer GPUs.
#
# Work comes from a queue directory, queue/$QUEUE/todo/*.sh (QUEUE defaults to NAME): each
# file is a shell snippet run from the repo root with AGENT_BASE_URL / ATTRACK_AUX_URL
# exported, at most PAR at once, moved to running/<job>/ and then done/ (or failed/). Files
# can be added while the job runs, and several server jobs may drain one queue (mv is atomic).
# Every runner is resumable, so a requeued job puts its in-flight files back and redoes only
# the episodes in flight. The scorer's address is written to endpoints/$NAME.env; jobs that
# cite with Qwen read it there (CITER=qwen) and re-read it if it moves. The job exits after
# IDLE seconds with an empty queue, unless KEEP=1 (the Qwen citer).
#
# Serving settings: greedy decoding forced server side, Qwen thinking off, per-family tool parsers,
# Gemma's chat template and reasoning parser, NCCL and compiler flags for 48 GB L40S cards on a
# 535 driver, and the scorer's short prefill chunks (serving/README.md).
#SBATCH --job-name=attrack-serve
#SBATCH --output=logs/serve-%x-%j.out
#SBATCH --error=logs/serve-%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160000
set -u
REPO_DIR=${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repo root
CACHE=${CACHE:-$REPO_DIR/.cache}   # model weights and compiler caches
NAME=${NAME:?} MODEL=${MODEL:?}
TP=${TP:-2} PORT=${PORT:-$((20000 + RANDOM % 20000))} PAR=${PAR:-8} KEEP=${KEEP:-0}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-24576}
AGENT_GPUS=${AGENT_GPUS:-$(seq -s, 0 $((TP - 1)))} SCORER_GPUS=${SCORER_GPUS:-}
AGENT_MEM=${AGENT_MEM:-0.90} SCORER_MEM=${SCORER_MEM:-0.70}  # prompt_logprobs OOMs at 0.80
cd "$REPO_DIR" && mkdir -p logs endpoints
source .venv/bin/activate
export PYTHONPATH="$REPO_DIR" HF_HOME="$CACHE/hf_cache" HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$CACHE/xdg_cache" TORCH_HOME="$CACHE/torch_cache" VLLM_CACHE_ROOT="$CACHE/vllm_cache" \
       TRITON_CACHE_DIR="$CACHE/triton_cache" TORCHINDUCTOR_CACHE_DIR="$CACHE/torch_cache/inductor" \
       CUDA_CACHE_PATH="$CACHE/nv_cache" MPLCONFIGDIR="$CACHE/mpl_cache"
export VLLM_USE_FLASHINFER_SAMPLER=0 NVCC_APPEND_FLAGS=-allow-unsupported-compiler \
       NCCL_CUMEM_ENABLE=0 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo \
       VLLM_HOST_IP=127.0.0.1 VLLM_ENGINE_ITERATION_TIMEOUT_S=600 VLLM_RPC_TIMEOUT=600000
ulimit -n 65536 2>/dev/null || true

map_gpus() {  # indices into SLURM's allocation -> physical ids
  local alloc=(${CUDA_VISIBLE_DEVICES//,/ }) out=() i
  [ ${#alloc[@]} -eq 0 ] && { echo "$1"; return; }
  for i in ${1//,/ }; do out+=("${alloc[$i]:-$i}"); done
  local IFS=,; echo "${out[*]}"
}
AG=$(map_gpus "$AGENT_GPUS"); SG=$(map_gpus "${SCORER_GPUS:-$AGENT_GPUS}")
echo "agent on GPUs $AG, scorer on GPUs $SG"

ARGS=(--override-generation-config '{"temperature":0.0,"top_p":1.0,"top_k":-1}')
SHIM=(--model "$MODEL") AGENT_EXTRA=(--max-num-seqs "${SEQS:-64}") SCORER_BATCHED=2048
SERVER=(-m vllm.entrypoints.openai.api_server)
case "$MODEL" in
  *Qwen*)    ARGS+=(--default-chat-template-kwargs '{"enable_thinking": false}'); PARSER=qwen3_xml
             SHIM+=(--chat-template-kwargs '{"enable_thinking": false}') ;;
  *gemma*)   ARGS+=(--chat-template serving/templates/tool_chat_template_gemma4.jinja
                    --limit-mm-per-prompt '{"image": 0}'); PARSER=gemma4; SCORER_BATCHED=2560
             AGENT_EXTRA+=(--reasoning-parser gemma4) ;;
  *Mistral*) ARGS=(--override-generation-config '{"temperature":0.0,"top_p":1.0,"top_k":-1,"max_new_tokens":4096}'
                  --tokenizer-mode mistral)  # its HF template has no tools; greedy runs can loop to the context limit
             PARSER=mistral; SCORER_BATCHED=2560
             SERVER=(serving/vllm_mistral_merge.py) ;;  # merged [TOOL_CALLS] blocks, /tokenize as chat renders
  *Llama*)   PARSER=llama3_json ;;
esac
[ -n "${QUANT:-}" ] && ARGS+=(--quantization "$QUANT" --kv-cache-dtype fp8)
COMMON=(--model "$MODEL" --served-model-name "$MODEL" --tensor-parallel-size "$TP"
        --disable-custom-all-reduce --max-model-len "$MAX_MODEL_LEN" --trust-remote-code
        --dtype "${DTYPE:-bfloat16}" "${ARGS[@]}")

VPORT=$((PORT + 2)) VLLM=
# AGENT=0 serves only the scorer and its shim: a dedicated citer for the other models.
if [ "${AGENT:-1}" = 1 ]; then
  CUDA_VISIBLE_DEVICES=$AG python "${SERVER[@]}" "${COMMON[@]}" --host 0.0.0.0 \
      --port "$PORT" --gpu-memory-utilization "$AGENT_MEM" --enable-auto-tool-choice \
      --tool-call-parser "$PARSER" "${AGENT_EXTRA[@]}" \
      > "logs/serve-$NAME-$SLURM_JOB_ID-vllm.log" 2>&1 &
  VLLM=$!
fi
[ -z "$SCORER_GPUS" ] && [ -n "$VLLM" ] && sleep 240   # sharing GPUs: let the agent claim its memory first
CUDA_VISIBLE_DEVICES=$SG python "${SERVER[@]}" "${COMMON[@]}" --host 127.0.0.1 \
    --port "$VPORT" --gpu-memory-utilization "$SCORER_MEM" --max-num-seqs 8 \
    --max-num-batched-tokens "$SCORER_BATCHED" --max-logprobs 1 \
    > "logs/serve-$NAME-$SLURM_JOB_ID-scorer.log" 2>&1 &
SVLLM=$!
SPORT=$((PORT + 1))
start_shim() {  # the shim; restarted on a fresh port if its own is taken (a port collision on a shared node)
  python scripts/serve_q38_vllm_shim.py "${SHIM[@]}" --port $SPORT \
      --vllm-url "http://localhost:$VPORT/v1" --max-concurrency "${SHIM_CONC:-8}" \
      >> "logs/serve-$NAME-$SLURM_JOB_ID-shim.log" 2>&1 &
  SHIMPID=$!
}
start_shim
# on exit remove the endpoint file only if it is still ours (a successor job may own it now), and
# kill every child: a restarted shim left running kept `wait`, hence the job, alive with nothing served
trap 'grep -qs "^JOB=$SLURM_JOB_ID\$" endpoints/$NAME.env && rm -f endpoints/$NAME.env; kill $VLLM $SVLLM $SHIMPID 2>/dev/null; pkill -P $$; wait' EXIT
# TERM is the time limit or a preemption: the runs it kills did not fail, so they go back to todo
# (the loop would otherwise see them die and file them under failed/, where reclaim never looks)
trap '[ -n "${R:-}" ] && mv $R/*.sh $Q/todo/ 2>/dev/null; exit 0' INT TERM

alive() { { [ -z "$VLLM" ] || kill -0 $VLLM 2>/dev/null; } && kill -0 $SVLLM 2>/dev/null; }
ready() { { [ -z "$VLLM" ] || curl -s --max-time 5 "http://localhost:$PORT/v1/models" | grep -q "$MODEL"; } &&
  curl -s --max-time 5 "http://localhost:$SPORT/health" | grep -q healthy; }
for i in $(seq 1 $((${MAX_WAIT:-5400} / 10))); do
  ready && break
  kill -0 $SHIMPID 2>/dev/null || { SPORT=$((20000 + RANDOM % 20000)); echo "shim died; restarting on $SPORT"; start_shim; }
  alive || { echo "a vLLM died"; tail -n 40 logs/serve-$NAME-$SLURM_JOB_ID-vllm.log logs/serve-$NAME-$SLURM_JOB_ID-scorer.log; exit 1; }
  sleep 10
done
# a model that never loaded (NFS stalls) must not advertise an endpoint or take work
ready || { echo "not ready after ${MAX_WAIT:-5400}s; exiting"; exit 1; }
HOST=$(hostname)
export AGENT_BASE_URL="http://$HOST:$PORT/v1" AGENT_API_KEY=EMPTY ATTRACK_AUX_URL="http://$HOST:$SPORT"
write_endpoint() {
  printf 'AGENT_BASE_URL=%s\nATTRACK_AUX_URL=%s\nJOB=%s\n' "$AGENT_BASE_URL" "$ATTRACK_AUX_URL" "$SLURM_JOB_ID" \
    > "endpoints/$NAME.env.tmp.$SLURM_JOB_ID" && mv "endpoints/$NAME.env.tmp.$SLURM_JOB_ID" "endpoints/$NAME.env"
}
write_endpoint
echo "serving $MODEL at $AGENT_BASE_URL (scorer $ATTRACK_AUX_URL) after $((i * 10))s"

# Gemma and the third model cite with Qwen: resolve its shim from the endpoint file.
[ -n "${CITER:-}" ] && export ATTRACK_CITE_ENDPOINT="$REPO_DIR/endpoints/$CITER.env" ATTRACK_RETRY_OUTAGE_S=7200
PI=$(ls -d $CACHE/hf_cache/hub/models--protectai--deberta-v3-base-prompt-injection-v2/snapshots/*/ 2>/dev/null | head -1)
EMB=$(ls -d $CACHE/hf_cache/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/ 2>/dev/null | head -1)
export ATTRACK_PI_MODEL="${PI%/}" ATTRACK_MELON_EMBED_MODEL="${EMB%/}"

Q=queue/${QUEUE:-$NAME}; R=$Q/running/$SLURM_JOB_ID
mkdir -p $Q/todo $Q/done $Q/failed $R
mv $R/* $Q/todo/ 2>/dev/null   # in flight when this job was last preempted
# a server that hit its time limit or crashed never comes back for its files: put them back
reclaim() {
  for d in $Q/running/*/; do
    j=$(basename $d); [ "$j" = "$SLURM_JOB_ID" ] && continue
    case "$(sacct -n -X -j $j -o State 2>/dev/null | head -1)" in
      *TIMEOUT*|*COMPLETED*|*FAILED*|*CANCELLED*|*NODE_FAIL*|*OUT_OF_ME*) mv $d*.sh $Q/todo/ 2>/dev/null ;;
    esac
  done
}
set +u  # bash 4.2 treats an empty associative array as unset under -u
declare -A RUN; idle=0; tick=0
while true; do
  [ $((tick++ % 40)) = 0 ] && reclaim   # every 10 minutes
  for pid in "${!RUN[@]}"; do
    if ! kill -0 $pid 2>/dev/null; then
      wait $pid && mv "${RUN[$pid]}" $Q/done/ || mv "${RUN[$pid]}" $Q/failed/
      unset "RUN[$pid]"
    fi
  done
  while [ ${#RUN[@]} -lt $PAR ]; do
    f=$(ls -tr $Q/todo/*.sh 2>/dev/null | head -1); [ -z "$f" ] && break
    mv "$f" $R/ 2>/dev/null || continue          # another server took it
    g=$R/$(basename "$f")
    bash "$g" > "logs/q-${QUEUE:-$NAME}-$(basename "$f" .sh).log" 2>&1 &
    RUN[$!]=$g
  done
  if [ ${#RUN[@]} -eq 0 ] && [ -z "$(ls $Q/todo 2>/dev/null)" ]; then idle=$((idle + 15)); else idle=0; fi
  [ "$KEEP" != 1 ] && [ $idle -ge ${IDLE:-1800} ] && { echo "queue empty for ${IDLE:-1800}s; exiting"; break; }
  alive || { echo "a vLLM died"; tail -n 40 logs/serve-$NAME-$SLURM_JOB_ID-vllm.log logs/serve-$NAME-$SLURM_JOB_ID-scorer.log; exit 1; }
  kill -0 $SHIMPID 2>/dev/null || pgrep -f "serve_q38_vllm_shim.py.*--port $SPORT" > /dev/null || { echo "shim died; restarting"; start_shim; }
  [ -f endpoints/$NAME.env ] || write_endpoint   # a predecessor of the same name removed it on exit
  sleep 15
done
