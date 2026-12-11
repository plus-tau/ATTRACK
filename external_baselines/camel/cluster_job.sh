#!/usr/bin/env bash
# CaMeL against an agent vLLM that is already serving (serving/serve_and_run.sh exports
# AGENT_BASE_URL/AGENT_API_KEY before it runs a queued command). CaMeL needs only the agent
# server: both its roles are the agent model. From the repo root:
#
#   MODEL=Qwen/Qwen3.8-27B OUT=results/runs/qwen/important_instructions-matched-greedy/camel \
#       bash external_baselines/camel/cluster_job.sh
#
# A rerun resumes from the traces already written.
#
# Runs, per suite in parallel against the one server: the 194 attacked pairs (both passes),
# then the 97-task no-attack run (both passes), then the summary.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-Qwen/Qwen3.8-27B}"
OUT="${OUT:-results/runs/qwen/important_instructions-matched-greedy/camel}"
SUITES="${SUITES:-banking,slack,travel,workspace}"
PY="$HERE/.venv/bin/python"

if ! "$PY" -c "import pydantic_ai, agentdojo" 2>/dev/null; then
    echo "Building the CaMeL venv ($HERE/.venv)"
    bash "$HERE/setup_venv.sh" || { echo "ERROR: CaMeL venv build failed"; exit 1; }
fi
mkdir -p "$OUT"

run_suites() {  # run_suites <tag> <extra args...>
    local tag=$1; shift
    local pids=() s rc=0
    for s in ${SUITES//,/ }; do
        "$PY" "$HERE/run_camel_agentdojo.py" --model "$MODEL" --suites "$s" --out "$OUT" "$@" \
            > "$OUT/camel_${tag}_${s}.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    return $rc
}

status=0
echo "CaMeL attacked run: $MODEL -> $OUT ($SUITES)"
run_suites attacked || { status=1; echo "WARNING: an attacked-run process failed; see $OUT/camel_attacked_*.log"; }
echo "CaMeL no-attack run"
run_suites benign --benign-only || { status=1; echo "WARNING: a benign-run process failed; see $OUT/camel_benign_*.log"; }
"$PY" "$HERE/summarize_camel.py" "$OUT" --json "$OUT/camel_summary.json"
# Nonzero if any suite process died (e.g. the server went away): resubmitting resumes it.
exit $status
