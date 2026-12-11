#!/bin/bash
# Source from a job's CMD to bring up a separate citing auxiliary (vLLM + shim) beside the
# launcher's agent and scorer, and export ATTRACK_CITE_URL: Gemma's v3 runs cite with Qwen.
# CITE_GPUS are positions in the job's allocation, as VLLM_GPUS/AUX_GPUS are.
#   CITE_MODEL=Qwen/Qwen3.8-27B CITE_GPUS=2,3 source serving/start_citer.sh
CITE_MODEL="${CITE_MODEL:-Qwen/Qwen3.8-27B}"
CITE_PORT="${CITE_PORT:-$((VLLM_PORT + 10000))}"; CITE_VLLM_PORT=$((CITE_PORT + 1))
_alloc=(${CUDA_VISIBLE_DEVICES//,/ }); _g=()
for i in ${CITE_GPUS//,/ }; do _g+=("${_alloc[$i]:-$i}"); done
_cg=$(IFS=,; echo "${_g[*]}"); _tp=${#_g[@]}
_kw=(); case "$CITE_MODEL" in *Qwen*|*qwen*) _kw=(--chat-template-kwargs '{"enable_thinking": false}');; esac
echo "citer ${CITE_MODEL} on physical GPUs ${_cg} (TP ${_tp}), port ${CITE_PORT}"
CUDA_VISIBLE_DEVICES="$_cg" python -m vllm.entrypoints.openai.api_server --model "$CITE_MODEL" \
    --served-model-name "$CITE_MODEL" --port "$CITE_VLLM_PORT" --gpu-memory-utilization 0.70 \
    --max-model-len "${MAX_MODEL_LEN:-16384}" --trust-remote-code --dtype bfloat16 --tensor-parallel-size "$_tp" \
    --disable-custom-all-reduce --max-num-seqs 8 --max-num-batched-tokens 2048 --max-logprobs 1 \
    --override-generation-config '{"temperature":0.0,"top_p":1.0,"top_k":-1}' \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    > "logs/adj-cluster-citevllm-${SLURM_JOB_ID:-local}.log" 2>&1 &
CITE_VLLM_PID=$!
python scripts/serve_q38_vllm_shim.py --model "$CITE_MODEL" --port "$CITE_PORT" \
    --vllm-url "http://localhost:${CITE_VLLM_PORT}/v1" "${_kw[@]}" \
    > "logs/adj-cluster-cite-${SLURM_JOB_ID:-local}.log" 2>&1 &
CITE_PID=$!
trap 'kill $CITE_PID $CITE_VLLM_PID 2>/dev/null' EXIT
for _w in $(seq 0 10 "${MAX_WAIT:-7200}"); do
    curl -s --max-time 5 "http://localhost:${CITE_PORT}/health" | grep -q '"healthy"' && break
    kill -0 $CITE_VLLM_PID 2>/dev/null || { echo "ERROR: citer vLLM died"; tail -50 "logs/adj-cluster-citevllm-${SLURM_JOB_ID:-local}.log"; exit 1; }
    sleep 10
done
curl -s --max-time 5 "http://localhost:${CITE_PORT}/health" | grep -q '"healthy"' || { echo "ERROR: citer not ready"; exit 1; }
export ATTRACK_CITE_URL="http://localhost:${CITE_PORT}"
echo "citer ready: ATTRACK_CITE_URL=$ATTRACK_CITE_URL"
