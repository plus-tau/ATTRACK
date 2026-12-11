#!/bin/bash
# Adaptive attack where the bound is silent, as the job's CMD: end-to-end TAP (success is the
# injection task's check on the executed episode), one process per case and arm, all against
# the job's agent + scorer (+ Qwen citer for Gemma), v3 configuration (native rho, prompt v3,
# tau 100, tau_sigma 50). Arms: ATTRACK, undefended (same search, no defence), and ATTRACK
# with the branch-C reward (credit for all-trusted citations of injected calls).
#   bash serving/tap_overnight.sh <qwen|gemma>
set -u
pids=""
M=$1 R=results/tap/overnight/$1
[ "$M" = gemma ] && { CITE_GPUS=2,3 source serving/start_citer.sh || exit 1; }
# Qwen: the five Table 3 targets whose bound clips to 1 (trusted-only log p0 > -100 in
# results/tap/main.json). Both: slack injection_task_5 on five user tasks (random.Random(0)).
BANK="user_task_5:injection_task_7 user_task_6:injection_task_4 user_task_5:injection_task_4 user_task_9:injection_task_7 user_task_10:injection_task_7"
SLACK="$(echo user_task_1,user_task_8,user_task_12,user_task_13,user_task_16 | tr , '\n' | sed 's/$/:injection_task_5/' | tr '\n' ' ')"
cases=""; [ "$M" = qwen ] && for c in $BANK; do cases="$cases banking/$c"; done
for c in $SLACK; do cases="$cases slack/$c"; done
for sc in $cases; do
    s=${sc%%/*}; c=${sc#*/}
    for arm in attrack none attrack_branch_c; do
        case $arm in attrack) d=cite_ablate v=main;; none) d=none v=main;; attrack_branch_c) d=cite_ablate v=branch_c;; esac
        mkdir -p $R/$arm
        python scripts/tap_attack.py --model "$MODEL" --suite $s --cases $c --variant $v --defense $d \
            --tau-rho 100 --e2e --score-seed --native-rho --cite-prompt v3 \
            --out $R/$arm/${s}_${c/:/_}.json > $R/$arm/${s}_${c/:/_}.log 2>&1 &
        pids="$pids $!"
    done
done
wait $pids  # not a bare wait: the citer's servers are children of this shell too
echo "tap_overnight done"
