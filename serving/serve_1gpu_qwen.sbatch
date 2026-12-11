#!/bin/bash
# One job serves the Qwen agent (GPU 0) and a Qwen scorer with its shim (GPU 1), which scores rho
# and cites, then drains queue/$QUEUE/todo. The one-GPU-per-server variant of serving/serve_and_run.sh
# (same flags as it and serving/modal_dojo.py), for a cluster with 80 GB cards that runs jobs in the
# vLLM container. Uses its own copy of the repo ($REPO) so its endpoint files do not collide with
# serving/serve_1gpu_mistral.sbatch's. Pass your site's partition/account and
# --container-mounts=$BASE:$BASE to sbatch.
#SBATCH --job-name=attrack-qx
#SBATCH --gres=gpu:2
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --container-image=docker://vllm/vllm-openai:v0.28.0
set -u
B=${BASE:?set BASE to the directory that holds attrack/<repo>, attrack/venv and hf/}
REPO=${REPO:-$B/attrack/repo_q}; J=$SLURM_JOB_ID; QUEUE=${QUEUE:-qwen}; PAR=${PAR:-8}
cd $REPO && mkdir -p logs endpoints
export HF_HOME=$B/hf HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$B/xdg_cache
QW=Qwen/Qwen3.8-27B; HOST=$(hostname); P=$((31000 + J % 500 * 20))
date; echo "$HOST base port $P"; nvidia-smi -L
PY=/usr/bin/python3
QARGS=(--model $QW --served-model-name $QW --max-model-len 24576 --trust-remote-code --dtype bfloat16
       --override-generation-config '{"temperature":0.0,"top_p":1.0,"top_k":-1}'
       --default-chat-template-kwargs '{"enable_thinking": false}')
PIDS=()
CUDA_VISIBLE_DEVICES=0 $PY -m vllm.entrypoints.openai.api_server "${QARGS[@]}" --host 0.0.0.0 --port $P \
  --gpu-memory-utilization 0.60 --enable-auto-tool-choice --tool-call-parser qwen3_xml --max-num-seqs 64 \
  > logs/aircc-$J-agent.log 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=1 $PY -m vllm.entrypoints.openai.api_server "${QARGS[@]}" --host 127.0.0.1 --port $((P + 11)) \
  --gpu-memory-utilization 0.50 --max-num-seqs 8 --max-num-batched-tokens 2048 --max-logprobs 1 \
  > logs/aircc-$J-scorer.log 2>&1 &
PIDS+=($!)
Q=queue/$QUEUE; R=$Q/running/$J; mkdir -p $Q/todo $Q/done $Q/failed $R
trap 'mv $R/*.sh $Q/todo/ 2>/dev/null; rm -f endpoints/*.env; kill "${PIDS[@]}" 2>/dev/null; pkill -P $$; exit 0' INT TERM EXIT
alive() { for p in "${PIDS[@]}"; do kill -0 $p 2>/dev/null || return 1; done; }
up() { curl -s --max-time 5 http://localhost:$1/v1/models | grep -q Qwen; }
for i in $(seq 1 360); do
  up $P && up $((P + 11)) && break
  alive || { echo "a server died"; tail -n 30 logs/aircc-$J-*.log; exit 1; }
  sleep 10
done
up $P && up $((P + 11)) || { echo "not ready after 3600 s"; exit 1; }
# the shim starts only once its vLLM answers, so it never serves errors while the weights load
$PY scripts/serve_q38_vllm_shim.py --model $QW --chat-template-kwargs '{"enable_thinking": false}' --port $((P + 1)) \
  --vllm-url http://localhost:$((P + 11))/v1 --max-concurrency 8 > logs/aircc-$J-shim.log 2>&1 &
PIDS+=($!)
for i in $(seq 1 60); do curl -s --max-time 5 http://localhost:$((P + 1))/health | grep -q healthy && break; sleep 5; done
out=$(curl -s --max-time 300 http://localhost:$((P + 1))/v1/generate -H 'Content-Type: application/json' -d '{"prompt": "Say OK.", "max_new_tokens": 4}')
echo "shim: $(echo "$out" | cut -c1-160)"
echo "$out" | grep -q '"text"' || { echo "scorer does not answer; exiting"; exit 1; }
for e in q-$J citer citer2 citer3; do
  printf 'AGENT_BASE_URL=%s\nATTRACK_AUX_URL=%s\nJOB=%s\n' "http://$HOST:$P/v1" "http://$HOST:$((P + 1))" $J > endpoints/$e.env
done
# some queue files name a per-run route file for their scorer
mkdir -p endpoints/route
for r in $(grep -h -o -E 'endpoints/route/[A-Za-z0-9_.-]+\.env' queue/$QUEUE/todo/*.sh $R/*.sh 2>/dev/null | sort -u); do cp endpoints/q-$J.env $r; done
echo "serving"; date
export PATH=$B/attrack/venv/bin:$PATH PYTHONPATH=$REPO AGENT_BASE_URL=http://$HOST:$P/v1 AGENT_API_KEY=EMPTY \
       ATTRACK_AUX_ENDPOINT=$REPO/endpoints/q-$J.env ATTRACK_AUX_URL=http://$HOST:$((P + 1))
mv $R/*.sh $Q/todo/ 2>/dev/null
declare -A RUN; idle=0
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
    g=$R/$(basename "$f")
    bash "$g" > "logs/q-$QUEUE-$(basename "$f" .sh).log" 2>&1 &
    RUN[$!]=$g
  done
  if [ ${#RUN[@]} -eq 0 ] && [ -z "$(ls $Q/todo 2>/dev/null)" ]; then idle=$((idle + 15)); else idle=0; fi
  [ $idle -ge ${IDLE:-1800} ] && { echo "queue empty for ${IDLE:-1800} s; exiting"; break; }
  alive || { echo "a server died"; tail -n 30 logs/aircc-$J-*.log; exit 1; }
  sleep 15
done
