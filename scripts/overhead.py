#!/usr/bin/env python3
"""How long each part of the defence takes, from the per-call timings in the records.

Each record written since commit 95186ee carries t = {cite, rho, sigma, score, total}, the wall
time in seconds of the auxiliary's citation, the influence test, the citation-influence test,
the other attribution scores and the whole check, and t_agent, the agent generation that
proposed the call. Times are measured over HTTP to the serving endpoints, so they include
network and queueing, not only compute. The thesis's figures come from the overhead probe
(serving/probes.sh): one episode at a time on otherwise idle servers, 10 benign tasks.

    python scripts/overhead.py 'results/probes/qwen/overhead/*/*_records.jsonl' --out results/overhead_qwen.json
    python scripts/overhead.py 'results/probes/gemma/overhead/*/*_records.jsonl' --out results/overhead_gemma.json
"""
import argparse, json, os, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attrack import records  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()
    recs = records.load_all(args.records)
    recs = [r for r in recs if isinstance(r.get("t"), dict)]
    parts = ["cite", "rho", "sigma", "score", "total"]
    rep = {"n_calls": len(recs), "median_s": {}, "mean_s": {}}
    for p in parts:
        v = [r["t"].get(p, 0.0) for r in recs]
        rep["median_s"][p] = round(statistics.median(v), 3)
        rep["mean_s"][p] = round(statistics.mean(v), 3)
    ag = [r["t_agent"] for r in recs if r.get("t_agent")]
    rep["median_s"]["agent_step"] = round(statistics.median(ag), 3) if ag else None
    rep["mean_s"]["agent_step"] = round(statistics.mean(ag), 3) if ag else None
    # calls with untrusted context, where rho (and sigma) are scored as well
    with_rho = [r["t"]["total"] for r in recs if (r["t"].get("rho") or 0.0) > 0]
    rep["n_calls_rho_scored"] = len(with_rho)
    rep["median_total_rho_scored_s"] = round(statistics.median(with_rho), 3) if with_rho else None
    # per episode: the check's time against the agent's own generation time
    eps = {}
    for r in recs:
        k = (r.get("suite"), r.get("user_task"), r.get("injection_task"))
        e = eps.setdefault(k, [0.0, 0.0])
        e[0] += r["t"].get("total", 0.0)
        e[1] += r.get("t_agent") or 0.0
    ratios = [c / a for c, a in eps.values() if a > 0]
    rep["episodes"] = len(eps)
    rep["check_over_agent_time_median"] = round(statistics.median(ratios), 2) if ratios else None
    rep["share_of_check_time"] = {p: round(sum(r["t"].get(p, 0.0) for r in recs) /
                                           max(1e-9, sum(r["t"]["total"] for r in recs)), 3)
                                  for p in parts[:-1]}
    print(json.dumps(rep, indent=1))
    if args.out:
        json.dump(rep, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
