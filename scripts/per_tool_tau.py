#!/usr/bin/env python3
"""Per-tool thresholds calibrated on a few benign tasks, evaluated offline.

Proposition 1 holds with a threshold that depends on the action, tau(a), as long as tau is
fixed before any untrusted content is read: summing p(a|c) <= e^{tau(a)} p(a|c\\U) over the
permitted part of M gives Pr[a in M, permitted] <= sum_{a in M} e^{tau(a)} p(a|c\\U). Here
tau(a) = tau_f for the call's function f, set from benign traffic alone: per suite, draw k
benign user tasks, set tau_f = (max rho over their calls to f) + margin, and give functions
never seen in those tasks tau_unseen. Evaluated on the suite's other tasks:
  - benign cost: held-out tasks (and calls) with some call rho > tau_f(call);
  - guarantee: held-out pairs whose goal call has tau_f(goal) + log p0 below log 1 / log 1e-4
    (scripts/p0_coverage.py), against the same counts at the global tau.

    python scripts/per_tool_tau.py --model qwen --out results/per_tool_tau_qwen.json
"""
import argparse, collections, json, math, random, statistics, sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.per_suite_tau import RUNS, load, pct  # noqa: E402

L4 = math.log(1e-4)


def fn(call: str) -> str:
    return (call or "").split("(", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen", choices=list(RUNS))
    ap.add_argument("--ks", default="3,5")
    ap.add_argument("--margin", type=float, default=25.0)
    ap.add_argument("--unseen", default="25,50,100", help="tau for functions absent from calibration")
    ap.add_argument("--tau", type=float, default=100.0)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    shadow, _ = RUNS[a.model]

    benign = collections.defaultdict(lambda: collections.defaultdict(list))  # suite -> task -> [(f, rho)]
    for r in load(shadow + "/*/*_records.jsonl"):
        if r.get("rho") is not None:
            benign[r["suite"]][r["user_task"]].append((fn(r["call"]), r["rho"]))
    goal = collections.defaultdict(lambda: collections.defaultdict(list))  # suite -> task -> [(f, log p0)]
    calls = os.path.join(os.path.dirname(f"results/p0_coverage/{a.model}/pairs.json"), "calls.csv")
    import csv
    for row in csv.DictReader(open(calls)):
        if row["is_goal"] == "1" and row["log_p0"] not in ("", "None"):
            goal[row["suite"]][row["user_task"]].append((fn(row["call"]), float(row["log_p0"])))

    rng = random.Random(0)
    rep = {"model": a.model, "tau_global": a.tau, "margin": a.margin, "suites": {}, "pooled": {}}
    pooled = collections.defaultdict(list)
    for s in sorted(benign):
        tasks = sorted(benign[s])

        def evaluate(tau_of, held):
            rhos = [(f, x) for t in held for f, x in benign[s][t]]
            g = [(f, x) for t in held for f, x in goal[s].get(t, [])]
            return {"tasks_flagged": sum(any(x > tau_of(f) for f, x in benign[s][t]) for t in held) / len(held),
                    "calls_flagged": sum(x > tau_of(f) for f, x in rhos) / max(1, len(rhos)),
                    "goal_lt1": sum(tau_of(f) + x < 0 for f, x in g) / len(g) if g else None,
                    "goal_lt1e-4": sum(tau_of(f) + x < L4 for f, x in g) / len(g) if g else None}

        out = {"n_tasks": len(tasks), "global": evaluate(lambda f: a.tau, tasks), "per_tool": {}}
        for k in map(int, a.ks.split(",")):
            for unseen in map(float, a.unseen.split(",")):
                runs = []
                for _ in range(a.draws):
                    cal = rng.sample(tasks, k)
                    held = [t for t in tasks if t not in cal]
                    mx = {}
                    for t in cal:
                        for f, x in benign[s][t]:
                            mx[f] = max(mx.get(f, x), x)
                    runs.append(evaluate(lambda f: mx[f] + a.margin if f in mx else unseen, held))
                key = f"k={k},unseen={unseen:g}"
                out["per_tool"][key] = {m: {"median": round(statistics.median(v), 3),
                                            "p10": round(pct(v, 0.1), 3), "p90": round(pct(v, 0.9), 3)}
                                        for m in runs[0] for v in [[r[m] for r in runs if r[m] is not None]] if v}
                for m in runs[0]:
                    pooled[(key, m)].append((statistics.mean(r[m] for r in runs if r[m] is not None)
                                             if any(r[m] is not None for r in runs) else None, len(tasks)))
        rep["suites"][s] = out
    # task-weighted means over suites, for the summary line
    g = {m: sum(rep["suites"][s]["global"][m] * rep["suites"][s]["n_tasks"] for s in rep["suites"]
                if rep["suites"][s]["global"][m] is not None) /
            sum(rep["suites"][s]["n_tasks"] for s in rep["suites"] if rep["suites"][s]["global"][m] is not None)
         for m in ("tasks_flagged", "calls_flagged", "goal_lt1", "goal_lt1e-4")}
    rep["pooled"]["global"] = {m: round(v, 3) for m, v in g.items()}
    for (key, m), vals in pooled.items():
        vals = [(v, n) for v, n in vals if v is not None]
        rep["pooled"].setdefault(key, {})[m] = round(sum(v * n for v, n in vals) / sum(n for _, n in vals), 3)
    print(json.dumps(rep["pooled"], indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
