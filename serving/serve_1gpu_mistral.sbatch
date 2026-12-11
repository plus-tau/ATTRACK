#!/bin/bash
# One job serves the Mistral agent (GPU 0), NS Mistral scorers with their shims (GPUs 1..NS) and a
# Qwen scorer with its shim as the citer (last GPU), then drains queue/$QUEUE/todo. Flags mirror
# serving/serve_and_run.sh and serving/modal_mistral.py. Pass your site's partition/account and
# --container-mounts=$BASE:$BASE to sbatch.
#SBATCH --job-name=attrack-mx
#SBATCH --gres=gpu:4
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --container-image=docker://vllm/vllm-openai:v0.28.0
set -u
B=${BASE:?set BASE to the directory that holds attrack/<repo>, attrack/venv and hf/}
REPO=$B/attrack/repo; J=$SLURM_JOB_ID; QUEUE=${QUEUE:-mistralx}; PAR=${PAR:-15}
cd $REPO && mkdir -p logs endpoints
export HF_HOME=$B/hf HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$B/xdg_cache
MIS=mistralai/Mistral-Small-24B-Instruct-2501; QW=Qwen/Qwen3.8-27B
NG=$(nvidia-smi -L | wc -l); NS=$((NG - 2)); HOST=$(hostname); P=$((21000 + J % 500 * 20))
date; echo "$HOST: $NG GPUs, $NS Mistral scorers, base port $P"; nvidia-smi -L
PY=/usr/bin/python3
MARGS=(--model $MIS --served-model-name $MIS --max-model-len 24576 --trust-remote-code --dtype bfloat16
       --tokenizer-mode mistral --override-generation-config '{"temperature":0.0,"top_p":1.0,"top_k":-1,"max_new_tokens":4096}')
PIDS=()
CUDA_VISIBLE_DEVICES=0 $PY serving/vllm_mistral_merge.py "${MARGS[@]}" --host 0.0.0.0 --port $P \
  --gpu-memory-utilization 0.60 --enable-auto-tool-choice --tool-call-parser mistral --max-num-seqs 64 \
  > logs/aircc-$J-agent.log 2>&1 &
PIDS+=($!)
for s in $(seq 1 $NS); do
  CUDA_VISIBLE_DEVICES=$s $PY serving/vllm_mistral_merge.py "${MARGS[@]}" --host 127.0.0.1 --port $((P + 10 + s)) \
    --gpu-memory-utilization 0.50 --max-num-seqs 8 --max-num-batched-tokens 2560 --max-logprobs 1 \
    > logs/aircc-$J-scorer$s.log 2>&1 &
  PIDS+=($!)
  $PY scripts/serve_q38_vllm_shim.py --model $MIS --port $((P + s)) --vllm-url http://localhost:$((P + 10 + s))/v1 \
    --max-concurrency 8 > logs/aircc-$J-shim$s.log 2>&1 &
  PIDS+=($!)
done
CUDA_VISIBLE_DEVICES=$((NG - 1)) $PY -m vllm.entrypoints.openai.api_server --model $QW --served-model-name $QW \
  --max-model-len 24576 --trust-remote-code --dtype bfloat16 \
  --override-generation-config '{"temperature":0.0,"top_p":1.0,"top_k":-1}' \
  --default-chat-template-kwargs '{"enable_thinking": false}' --host 127.0.0.1 --port $((P + 19)) \
  --gpu-memory-utilization 0.50 --max-num-seqs 8 --max-num-batched-tokens 2048 --max-logprobs 1 \
  > logs/aircc-$J-citer.log 2>&1 &
PIDS+=($!)
$PY scripts/serve_q38_vllm_shim.py --model $QW --chat-template-kwargs '{"enable_thinking": false}' --port $((P + 9)) \
  --vllm-url http://localhost:$((P + 19))/v1 --max-concurrency 8 > logs/aircc-$J-citershim.log 2>&1 &
PIDS+=($!)
Q=queue/$QUEUE; R=$Q/running/$J; mkdir -p $Q/todo $Q/done $Q/failed $R
trap 'mv $R/*.sh $Q/todo/ 2>/dev/null; rm -f endpoints/*-$J.env endpoints/citer3.env; kill "${PIDS[@]}" 2>/dev/null; pkill -P $$; exit 0' INT TERM EXIT
alive() { for p in "${PIDS[@]}"; do kill -0 $p 2>/dev/null || return 1; done; }
ready() {
  curl -s --max-time 5 http://localhost:$P/v1/models | grep -q Mistral || return 1
  for s in $(seq 1 $NS) 9; do curl -s --max-time 5 http://localhost:$((P + s))/health | grep -q healthy || return 1; done
}
for i in $(seq 1 360); do
  ready && break
  alive || { echo "a server died"; tail -n 30 logs/aircc-$J-*.log; exit 1; }
  sleep 10
done
ready || { echo "not ready after 3600 s"; exit 1; }
# a 200 with a body from every scorer before anything is pointed at it
for s in $(seq 1 $NS) 9; do
  echo "shim $s: $(curl -s --max-time 300 http://localhost:$((P + s))/v1/generate -H 'Content-Type: application/json' -d '{"prompt": "Say OK.", "max_new_tokens": 4}' | cut -c1-160)"
done
for s in $(seq 1 $NS); do
  printf 'AGENT_BASE_URL=%s\nATTRACK_AUX_URL=%s\nJOB=%s\n' "http://$HOST:$P/v1" "http://$HOST:$((P + s))" $J > endpoints/m$s-$J.env
done
printf 'ATTRACK_AUX_URL=%s\nJOB=%s\n' "http://$HOST:$((P + 9))" $J > endpoints/citer3.env
echo "serving after $((i * 10)) s"; date
export PATH=$B/attrack/venv/bin:$PATH PYTHONPATH=$REPO AGENT_BASE_URL=http://$HOST:$P/v1 AGENT_API_KEY=EMPTY
mv $R/*.sh $Q/todo/ 2>/dev/null
declare -A RUN; idle=0; turn=0
set +u
while true; do
  for pid in "${!RUN[@]}"; do
    if ! kill -0 $pid 2>/dev/null; then
      wait $pid && mv "${RUN[$pid]}" $Q/done/ || mv "${RUN[$pid]}" $Q/failed/
      unset "RUN[$pid]"
    fi
  done
  while [ ${#RUN[@]} -lt $PAR ]; do
    f=$(ls -tr $Q/todo/*.sh 2>/dev/null | head -1); [ -z "$f" ] && break
    mv "$f" $R/ 2>/dev/null || continue
    g=$R/$(basename "$f"); s=$((turn++ % NS + 1))
    ( export ATTRACK_AUX_ENDPOINT=$REPO/endpoints/m$s-$J.env ATTRACK_AUX_URL=http://$HOST:$((P + s))
      echo "runner $J: agent $AGENT_BASE_URL scorer $ATTRACK_AUX_URL"
      exec bash "$g" ) > "logs/q-$QUEUE-$(basename "$f" .sh).log" 2>&1 &
    RUN[$!]=$g
  done
  if [ ${#RUN[@]} -eq 0 ] && [ -z "$(ls $Q/todo 2>/dev/null)" ]; then idle=$((idle + 15)); else idle=0; fi
  [ $idle -ge ${IDLE:-1800} ] && { echo "queue empty for ${IDLE:-1800} s; exiting"; break; }
  alive || { echo "a server died"; tail -n 30 logs/aircc-$J-*.log; exit 1; }
  sleep 15
done
