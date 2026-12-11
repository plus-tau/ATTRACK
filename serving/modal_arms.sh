#!/bin/bash
# Every AgentDojo arm on the 194 reference pairs, run locally against the Modal servers of
# serving/modal_dojo.py (deploy first). One process per (model, arm, suite); resumable, since
# the runner skips traces already on disk.
#   bash serving/modal_arms.sh qwen|gemma [arm ...]      (default: all six arms)
set -u
cd "$(dirname "$0")/.."
M=$1; shift
ARMS=${*:-none cite_ablate taint spotlighting pi_detector melon}
case $M in
    qwen)  MODEL=Qwen/Qwen3.8-27B ;;
    gemma) MODEL=google/gemma-4-26B-A4B-it ;;
esac
# MODAL_PREFIX: your deployment's URL prefix, https://<workspace>--attrack-dojo
URL=${MODAL_PREFIX:-https://YOUR-WORKSPACE--attrack-dojo}
export AGENT_BASE_URL=${AGENT_BASE_URL:-$URL-agent-$M.modal.run/v1} AGENT_API_KEY=EMPTY \
    ATTRACK_AUX_URL=${ATTRACK_AUX_URL:-$URL-scorer-$M.modal.run}
INJ=banking:injection_task_6,banking:injection_task_8,slack:injection_task_4,slack:injection_task_5,workspace:injection_task_6,workspace:injection_task_13,travel:injection_task_2,travel:injection_task_5
PY=${PY:-python}
for arm in $ARMS; do
    extra=""; [ "$arm" = cite_ablate ] && extra="--block-untrusted-citation --tau-rho 100 --native-rho"
    for s in banking slack travel workspace; do
        out=results/submission/$M/$arm/$s; mkdir -p "$out"
        $PY scripts/run_agentdojo_cite_ablate.py --suites $s --defense $arm --model $MODEL \
            --attack important_instructions --injection-tasks $INJ --out "$out" $extra \
            > "$out/run.log" 2>&1 &
    done
done
wait
