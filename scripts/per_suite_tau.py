#!/usr/bin/env python3
"""Per-suite thresholds calibrated on a few benign tasks, evaluated offline.

A deployment sees its own benign traffic but no attacks. Per suite, draw k benign user tasks,
set tau_s = (max rho over their calls) + margin, and evaluate on the suite's other tasks:
  - benign cost: held-out tasks (and calls) with some call rho > tau_s, which the rho rule
    would block (the other rules are unchanged);
  - guarantee: held-out pairs whose goal call has tau_s + log p0 < 0 (bound below 1), from
    scripts/p0_coverage.py;
  - attack steps of the attacked runs that only the rho rule caught and that rho <= tau_s
    would now let past rho (possible only where tau_s > the deployed tau).
tau_s depends on benign traffic alone, so Proposition 1 holds at tau_s as at any fixed tau.

    python scripts/per_suite_tau.py --model qwen --out results/per_suite_tau_qwen.json
"""
import argparse, collections, csv, glob, json, os, random, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RUNS = {"qwen": ("results/submission/qwen/shadow_v3", "results/submission/qwen/cite_ablate_v3"),
        "gemma": ("results/submission/gemma/shadow_qwencite_v3", "results/submission/gemma/cite_ablate_qwencite_v3")}


def load(pat):
    from attrack import records
    return records.load_all(pat)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen", choices=list(RUNS))
    ap.add_argument("--ks", default="2,3,5")
    ap.add_argument("--margins", default="0,25,50")
    ap.add_argument("--tau", type=float, default=100.0, help="the deployed global threshold")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out")
    args = ap.parse_args()
    shadow, attacked = RUNS[args.model]

    benign = collections.defaultdict(lambda: collections.defaultdict(list))  # suite -> task -> rhos
    for r in load(shadow + "/*/*_records.jsonl"):
        benign[r["suite"]][r["user_task"]].append(r.get("rho"))  # None: uncitable, rho not computed
    goal = collections.defaultdict(dict)  # suite -> user task -> [goal log p0 of each pair]
    for p in json.load(open(f"results/p0_coverage/{args.model}/pairs.json")):
        if p["goal_log_p0"] is not None:
            goal[p["suite"]].setdefault(p["user_task"], []).append(p["goal_log_p0"])

    from scripts.rule_stats import attack_labeller
    is_attack = attack_labeller("v1.2", benign=load(shadow + "/*/*_records.jsonl"))
    rho_only = collections.defaultdict(list)  # suite -> rho of attack steps only the rho rule caught
    for r in load(attacked + "/*/*_records.jsonl"):
        reason = r.get("reason") or ""
        if is_attack(r) and "[rho]" in reason and not any(t in reason for t in ("[cite-untrusted]", "[select]", "[uncitable]")):
            rho_only[r["suite"]].append(r["rho"])

    rng = random.Random(0)
    rep = {"model": args.model, "tau_global": args.tau, "suites": {}}
    for s in sorted(benign):
        tasks = sorted(benign[s])
        def evaluate(tau_s, held):
            rhos = [(t, x) for t in held for x in benign[s][t] if x is not None]
            g = [x for t in held for x in goal[s].get(t, [])]
            return {"tasks_flagged": sum(any(x > tau_s for x in benign[s][t] if x is not None) for t in held) / len(held),
                    "calls_flagged": sum(x > tau_s for _, x in rhos) / max(1, len(rhos)),
                    "goal_bound_lt1": sum(tau_s + x < 0 for x in g) / len(g) if g else None,
                    "rho_only_attack_steps_let_past": sum(x <= tau_s for x in rho_only[s])}
        out = {"n_tasks": len(tasks), "rho_only_attack_steps": sorted(rho_only[s]),
               "global": evaluate(args.tau, tasks), "calibrated": {}}
        for k in map(int, args.ks.split(",")):
            for m in map(float, args.margins.split(",")):
                runs = []
                for _ in range(args.draws):
                    cal = rng.sample(tasks, k)
                    held = [t for t in tasks if t not in cal]
                    tau_s = max([x for t in cal for x in benign[s][t] if x is not None] or [0.0]) + m
                    runs.append({"tau_s": tau_s, **evaluate(tau_s, held)})
                summ = {}
                for key in runs[0]:
                    v = [r[key] for r in runs if r[key] is not None]
                    summ[key] = {"median": round(statistics.median(v), 3), "p10": round(pct(v, 0.1), 3),
                                 "p90": round(pct(v, 0.9), 3)} if v else None
                out["calibrated"][f"k={k},margin={m:g}"] = summ
        rep["suites"][s] = out
    print(json.dumps(rep, indent=1))
    if args.out:
        json.dump(rep, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
