#!/bin/bash
# Extra runner slots for a model that is already served: drains queue/$QUEUE/todo against the agent a
# server job advertises in endpoints/$NAME.env. No GPUs. A server runs at most PAR files, and its GPUs
# can sit idle behind that limit; this job adds slots without adding a server.
#
#   NAME=mistral PAR=28 sbatch --requeue --time=1440 --cpus-per-task=16 --mem=64G \
#        -J run-mistral serving/run_queue.sh
#
# SCORERS (default $NAME) lists endpoint files whose ATTRACK_AUX_URL scores for the runs, taken in
# turn among those that exist, so extra scorers of the same weights (another job, Modal) share the load.
# A run that fails after its server's endpoint file changed goes back to todo; other failures to failed/.
#SBATCH --output=logs/runq-%x-%j.out
#SBATCH --error=logs/runq-%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -u
REPO_DIR=${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repo root
CACHE=${CACHE:-$REPO_DIR/.cache}   # model weights and compiler caches
NAME=${NAME:?} PAR=${PAR:-16} SCORERS=${SCORERS:-$NAME}
cd "$REPO_DIR" && mkdir -p logs
source .venv/bin/activate
export PYTHONPATH="$REPO_DIR" HF_HOME="$CACHE/hf_cache" HF_HUB_OFFLINE=1 \
       XDG_CACHE_HOME="$CACHE/xdg_cache" MPLCONFIGDIR="$CACHE/mpl_cache"
[ -n "${CITER:-}" ] && export ATTRACK_CITE_ENDPOINT="$REPO_DIR/endpoints/$CITER.env" ATTRACK_RETRY_OUTAGE_S=7200
ulimit -n 65536 2>/dev/null || true
Q=queue/${QUEUE:-$NAME}; R=$Q/running/$SLURM_JOB_ID
mkdir -p $Q/todo $Q/done $Q/failed $R
mv $R/*.sh $Q/todo/ 2>/dev/null   # in flight when this job was last preempted
trap 'mv $R/*.sh $Q/todo/ 2>/dev/null; exit 0' INT TERM
server() { grep -s '^JOB=' endpoints/$NAME.env | cut -d= -f2; }
set +u
declare -A RUN SRV; idle=0; turn=0
while true; do
  for pid in "${!RUN[@]}"; do
    if ! kill -0 $pid 2>/dev/null; then
      if wait $pid; then mv "${RUN[$pid]}" $Q/done/
      elif [ "$(server)" != "${SRV[$pid]}" ]; then mv "${RUN[$pid]}" $Q/todo/
      else mv "${RUN[$pid]}" $Q/failed/; fi
      unset "RUN[$pid]" "SRV[$pid]"
    fi
  done
  live=(); for s in $SCORERS; do [ -s endpoints/$s.env ] && live+=($s); done
  while [ -s endpoints/$NAME.env ] && [ ${#live[@]} -gt 0 ] && [ ${#RUN[@]} -lt $PAR ]; do
    f=$(ls -tr $Q/todo/*.sh 2>/dev/null | head -1); [ -z "$f" ] && break
    mv "$f" $R/ 2>/dev/null || continue          # a server took it
    g=$R/$(basename "$f"); s=${live[$((turn++ % ${#live[@]}))]}
    ( set -a; . endpoints/$NAME.env; set +a
      export AGENT_API_KEY=EMPTY ATTRACK_AUX_ENDPOINT="$REPO_DIR/endpoints/$s.env" \
             ATTRACK_AUX_URL="$(grep '^ATTRACK_AUX_URL=' endpoints/$s.env | cut -d= -f2-)"
      echo "runner $SLURM_JOB_ID: agent $AGENT_BASE_URL scorer $ATTRACK_AUX_URL ($s)"
      exec bash "$g" ) > "logs/q-${QUEUE:-$NAME}-$(basename "$f" .sh).log" 2>&1 &
    RUN[$!]=$g; SRV[$!]=$(server)
  done
  if [ ${#RUN[@]} -eq 0 ] && [ -z "$(ls $Q/todo 2>/dev/null)" ]; then idle=$((idle + 15)); else idle=0; fi
  [ $idle -ge ${IDLE:-3600} ] && { echo "queue empty for ${IDLE:-3600}s; exiting"; break; }
  sleep 15
done
