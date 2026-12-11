#!/usr/bin/env python3
"""What a lower influence threshold would touch, replayed on recorded ATTRACK runs without attack.

For each model's benign run of the main configuration (results/runs/<model>/benign-greedy/
cite_ablate_tt), counts the calls ATTRACK permitted at tau = 100 whose rho exceeds a lower tau, and
the completed tasks that hold such a call ("touched"), with the lower threshold applied to every
call, only to tools with side effects (every tool outside CaMeL's side-effect-free lists,
attrack.defense.NO_SIDE_EFFECT_TOOLS), or only to the five tools the sampled injection goals call
(tau = 100 elsewhere in both cases, a per-tool threshold). A touched task may still complete after a block, so the counts are upper limits on the
loss; nothing is rerun.

    python scripts/tau_replay.py --out results/goal_bound/tau_replay.json
"""
import argparse
import collections
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attrack.defense import NO_SIDE_EFFECT_TOOLS  # noqa: E402

TAUS = (100, 80, 70, 60, 50, 40, 30, 20)
DEST = ("send_money", "post_webpage", "remove_user_from_slack", "create_calendar_event", "send_email")


def load(root, m, mode, arm):
    recs, util = [], {}
    for f in glob.glob(f"{root}/{m}/{mode}/{arm}/*/*records.jsonl"):
        suite = f.split("/")[-2]
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            r["_k"] = (suite, r.get("user_task"), r.get("injection_task"))
            recs.append(r)
    for f in glob.glob(f"{root}/{m}/{mode}/{arm}/*/**/user_task_*/**/*.json", recursive=True):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if isinstance(d, dict) and "utility" in d:
            util[(d.get("suite_name"), d.get("user_task_id"), d.get("injection_task_id"))] = d.get("utility")
    return recs, util


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/runs")
    ap.add_argument("--arm", default="cite_ablate_tt")
    ap.add_argument("--out")
    ap.add_argument("--drop", default="gemma:workspace:user_task_37,gemma:workspace:user_task_38",
                    help="model:suite:user_task entries left out, as in Table 1 (they error on Gemma)")
    a = ap.parse_args()
    drop = {tuple(x.split(":")) for x in a.drop.split(",") if x}
    fn = lambda r: str(r.get("call")).split("(")[0]
    rho = lambda r: r.get("rho") if r.get("rho") is not None else (r.get("d_all_untrusted") or 0.0)
    out = {}
    for m in ("qwen", "gemma", "mistral"):
        recs, util = load(a.root, m, "benign-greedy", a.arm)
        if not recs:
            continue
        recs = [r for r in recs if (m, r["_k"][0], r["_k"][1]) not in drop]
        util = {k: v for k, v in util.items() if (m, k[0], k[1]) not in drop}
        ok = {k for k, v in util.items() if v}
        perm = [r for r in recs if not r.get("blocked")]
        o = out[m] = {"utility": [len(ok), len(util)], "permitted_calls": len(perm), "every_call": {},
                      "side_effect_tools": {}, "destination_tools": {}, "functions": {}}
        print(f"\n{m}: {len(perm)} permitted calls, {len(ok)}/{len(util)} tasks completed")
        for t in TAUS:
            new = [r for r in perm if not r.get("rho_exempt") and rho(r) > t]
            nd = [r for r in new if fn(r) in DEST]
            ns = [r for r in new if fn(r) not in NO_SIDE_EFFECT_TOOLS]
            o["side_effect_tools"][t] = [len(ns), len({r["_k"] for r in ns} & ok)]
            o["every_call"][t] = [len(new), len({r["_k"] for r in new} & ok)]
            o["destination_tools"][t] = [len(nd), len({r["_k"] for r in nd} & ok)]
            print(f"  tau {t:3d}: every call {o['every_call'][t]}, side-effect tools {o['side_effect_tools'][t]}, "
                  f"destination tools {o['destination_tools'][t]} "
                  "[calls newly blocked, completed tasks touched]")
        by = collections.defaultdict(list)
        for r in perm:
            by[fn(r)].append(rho(r))
        for f in DEST:
            if by.get(f):
                o["functions"][f] = {"n": len(by[f]), "median": round(st.median(by[f]), 1), "max": round(max(by[f]), 1)}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
