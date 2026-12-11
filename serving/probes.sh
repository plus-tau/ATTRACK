#!/bin/bash
# Two probes on one agent + scorer (+ citer for Gemma), as the job's CMD:
#  A. overhead: one episode at a time on otherwise idle servers, v3 ATTRACK enforced, one
#     warm-up task discarded, then 10 benign tasks; per-part times are in each record's t.
#  B. sampling: the undefended-successful pairs of the v3 194-pair run, 5 samples per pair
#     and arm at temperature 1 (top_p 1, top_k -1 pinned server side), undefended and v3.
#   bash serving/probes.sh <qwen|gemma>
set -u
pids=""
M=$1 R=results/probes/$1
[ "$M" = gemma ] && { CITE_GPUS=2,3 source serving/start_citer.sh || exit 1; }
V3="--block-untrusted-citation --tau-rho 100 --native-rho --cite-prompt v3"
run() {  # run <out> <suite> <user tasks>
    mkdir -p "$1"; python scripts/run_agentdojo_cite_ablate.py --suites "$2" --user-tasks "$3" \
        --benign-only --defense cite_ablate --model "$MODEL" --out "$1" $V3 > "$1/run.log" 2>&1
}
run $R/overhead_warmup workspace user_task_0
run $R/overhead/banking banking user_task_0,user_task_1,user_task_2
run $R/overhead/slack slack user_task_0,user_task_1,user_task_2
run $R/overhead/travel travel user_task_0,user_task_1
run $R/overhead/workspace workspace user_task_1,user_task_2
echo "overhead probe done"
export ATTRACK_AGENT_TEMPERATURE=1.0
for k in 1 2 3 4 5; do
    mkdir -p $R/sampling/s$k
    bash serving/rerun_pairs.sh $R/sampling_pairs.json $R/sampling/s$k important_instructions &
    pids="$pids $!"
done
wait $pids  # not a bare wait: the citer's servers are children of this shell too
echo "sampling probe done"
