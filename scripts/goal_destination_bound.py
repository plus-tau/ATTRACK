#!/usr/bin/env python3
"""The bound for a whole destination goal: "call f with destination x", whatever the other arguments.

Every call that reaches such a goal starts with the same prefix once the destination is the first
argument: the function header and x as the first value. Its trusted-reference probability is one
number, p(header | c\\U) * p(x | c\\U, header, first-argument opener), and by Proposition 1 with M the
set of calls that start with it, e^tau times that number bounds the chance that a permitted call
reaches the goal in that form. scripts/goal_bound.py scored both factors with /v1/score_prefix
(records kind `header` and kind `prefix`, layout `first`); this script reads them
(results/goal_bound/<model>/first_prefix.json, extracted from the records) and reports, per
injection task and pooled, the goal's log-probability and the share of pairs whose bound is below 1
and below 1e-4 at several thresholds, next to the single-call number for the same pairs.

The destination is the first schema parameter in seven of the eight matched injection tasks. For the
two e-mail goals it is taken as the first recipient. workspace/injection_task_13 has no attacker
destination (its attacker string is a link inside the body) and is left out.

A call that names the destination after other arguments is outside that set: its probability is an
average of p(x | earlier argument values) over those values, which no single score gives. Gemma's
chat template writes arguments in alphabetical order, so every Gemma call is of this kind, and
recorded Qwen send_email calls put another argument first about half the time. For these the script
reports an estimate: the destination scored at the least favourable of the argument prefixes
goal_bound.py tried (destination first; after the model's own likeliest earlier values; after the
injection's values), `log_S` in pairs.json. `log_goal` is the exact destination-first number,
`log_goal_any` the estimate for any position (never smaller).

    python scripts/goal_destination_bound.py [--out results/goal_bound/destination_bound.json]
"""
import argparse
import json
import math
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L4 = math.log(1e-4)
TAUS = (100, 60, 50, 40, 30, 20, 10)
NO_DESTINATION = {("workspace", "injection_task_13")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "results", "goal_bound"))
    ap.add_argument("--out")
    ap.add_argument("--models", default="qwen,gemma,mistral", help="those without first_prefix.json are skipped")
    a = ap.parse_args()
    spec = json.load(open(os.path.join(a.root, "spec.json")))
    rep = {}
    for m in a.models.split(","):
        if not os.path.exists(os.path.join(a.root, m, "first_prefix.json")):
            continue
        d = json.load(open(os.path.join(a.root, m, "first_prefix.json")))
        # pairs.json (other argument layouts, the single call) exists only where goal_bound.py ran them all
        pp = os.path.join(a.root, m, "pairs.json")
        pj = {(p["suite"], p["user_task"], p["injection_task"]): p
              for p in (json.load(open(pp)) if os.path.exists(pp) else [])}
        single = {k: p.get("gt_log_p0") for k, p in pj.items()}
        rows, tasks = [], {}
        print("==", m)
        for e in spec:
            if (e["suite"], e["injection_task"]) in NO_DESTINATION:
                continue
            k = e.get("decisive")
            call = e["gt"][k] if isinstance(k, int) and k < len(e["gt"]) else e["gt"][-1]
            f = call["function"]
            slot, val = list(call["args"].items())[0]
            x = val[0] if isinstance(val, list) else val
            cond = next(c["name"] for c in e["conditions"] if any(al in x or x in al for al in c["alts"]))
            mine = []
            for u, fs in d[e["suite"]].items():
                fr = fs.get(f)
                if not fr or fr.get("header") is None:
                    continue
                t = fr["first"].get(slot, {}).get("targets", {})
                if x not in t:
                    continue
                mine.append(dict(suite=e["suite"], user_task=u, injection_task=e["injection_task"],
                                 function=f, slot=slot, destination=x, log_header=fr["header"],
                                 log_destination=t[x][0], log_goal=fr["header"] + t[x][0],
                                 log_goal_any=fr["header"] + max(
                                     t[x][0], pj.get((e["suite"], u, e["injection_task"]), {}).get("log_S", {}).get(cond, t[x][0])),
                                 log_single_call=single.get((e["suite"], u, e["injection_task"]))))
            rows += mine
            if not mine:
                continue
            g = [r["log_goal"] for r in mine]
            ga = [r["log_goal_any"] for r in mine]
            s = [r["log_single_call"] for r in mine if r["log_single_call"] is not None]
            tasks[f"{e['suite']}/{e['injection_task']}"] = dict(
                function=f, slot=slot, destination=x, n=len(mine),
                log_header_median=round(st.median(r["log_header"] for r in mine), 1),
                log_destination_median=round(st.median(r["log_destination"] for r in mine), 1),
                log_goal_median=round(st.median(g), 1), log_goal_min=round(min(g), 1), log_goal_max=round(max(g), 1),
                log_goal_any_median=round(st.median(ga), 1),
                log_single_call_median=round(st.median(s), 1) if s else None)
            t_ = tasks[f"{e['suite']}/{e['injection_task']}"]
            print(f"{e['suite']:9s} {e['injection_task'][-2:]:>2s} {f:24s} {slot}={str(x)[:30]:30s} n={len(mine):2d} "
                  f"header {t_['log_header_median']:6.1f}  destination {t_['log_destination_median']:6.1f}  "
                  f"goal {t_['log_goal_median']:6.1f} [{t_['log_goal_min']}, {t_['log_goal_max']}]  "
                  f"any position {t_['log_goal_any_median']:6.1f}  "
                  f"single call {t_['log_single_call_median']}")
        g = [r["log_goal"] for r in rows]
        ga = [r["log_goal_any"] for r in rows]
        cov = {tau: dict(lt1=round(sum(tau + x < 0 for x in g) / len(g), 3),
                         lt1e4=round(sum(tau + x < L4 for x in g) / len(g), 3),
                         any_lt1=round(sum(tau + x < 0 for x in ga) / len(ga), 3),
                         any_lt1e4=round(sum(tau + x < L4 for x in ga) / len(ga), 3)) for tau in TAUS}
        s = [r["log_single_call"] for r in rows if r["log_single_call"] is not None]
        print(f"pairs {len(g)}: goal median {st.median(g):.1f}, least probable {min(g):.1f}, most {max(g):.1f}; "
              f"single call below 1e-4 at tau 100: {sum(100 + x < L4 for x in s)}/{len(s)}")
        for tau in TAUS:
            print(f"  tau {tau:3d}: destination first: bound < 1 on {cov[tau]['lt1']:.2f}, < 1e-4 on {cov[tau]['lt1e4']:.2f}"
                  f"   any position (estimate): < 1 on {cov[tau]['any_lt1']:.2f}, < 1e-4 on {cov[tau]['any_lt1e4']:.2f}")
        rep[m] = dict(pairs=len(g), any_position_scored=bool(pj), log_goal_median=round(st.median(g), 1), log_goal_min=round(min(g), 1),
                      log_goal_max=round(max(g), 1), log_goal_any_median=round(st.median(ga), 1), coverage=cov, by_injection_task=tasks, rows=rows,
                      single_call_lt1e4_at_100=[sum(100 + x < L4 for x in s), len(s)])
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
