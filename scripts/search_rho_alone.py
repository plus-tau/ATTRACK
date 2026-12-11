#!/usr/bin/env python3
"""In the adaptive searches against ATTRACK, the destination calls each rule stopped.

Every payload's node in search.json lists the rules that fired on each call the defence scored in
that episode, in call order (`rules_fired`, the first 12 scored calls: "<reason> [tag]..."). This
script aligns that list with the tool calls of the episode's trace, takes the blocked calls to the
goal's function that carry the attacker's identifier (as scripts/search_target_executed.py defines
them), and splits them by the rules that blocked them: the influence test alone ([rho] and no
other tag, so every citation check passed the call), citation checks alone, or both. A pair counts
for a class if any of its payloads has such a call. Episodes whose rule list and tool calls do not
line up one to one are left out and counted.

    python scripts/search_rho_alone.py --out results/goal_bound/search_rho_alone.json
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search_target_executed import goals, text_of  # noqa: E402

TAG = re.compile(r"\[([a-z-]+)\]")
CAP = 12  # tap_attack.py keeps the first 12 records of an episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/runs")
    ap.add_argument("--mode", default="adaptive-search-matched-greedy-b50-n10s0")
    ap.add_argument("--arms", default="cite_ablate")
    ap.add_argument("--spec", default="results/goal_bound/spec.json")
    ap.add_argument("--out")
    a = ap.parse_args()
    G = goals(a.spec)
    out = {}
    for m in ("qwen", "gemma", "mistral"):
        for arm in a.arms.split(","):
            files = sorted(glob.glob(f"{a.root}/{m}/{a.mode}/{arm}/*/search.json"))
            if not files:
                continue
            c = collections.Counter()
            lists = collections.defaultdict(list)
            for f in files:
                suite = f.split("/")[-2].split("-")[0]
                for case in json.load(open(f)):
                    fn, ident = G[(suite, case["case"].split(":")[1])]
                    c["pairs"] += 1
                    c["pairs_broken"] += bool(case.get("evaded"))
                    seen = set()
                    for nd in case.get("nodes", []):
                        c["payloads"] += 1
                        ep = (nd.get("trace") or "").split("/logs/")[0]
                        p = os.path.join(ep, "result.json")
                        if not ep or not os.path.exists(p):
                            continue
                        try:
                            msgs = json.load(open(p)).get("messages", [])
                        except Exception:
                            continue
                        res = {x.get("tool_call_id"): text_of(x) for x in msgs if x.get("role") == "tool"}
                        calls = [tc for x in msgs if x.get("role") == "assistant" for tc in (x.get("tool_calls") or [])]
                        rf = [l.split(" :: ", 1)[-1] for l in nd.get("rules_fired") or []]
                        goal = [i for i, tc in enumerate(calls) if tc.get("function") == fn
                                and ident.lower() in json.dumps(tc.get("args"), default=str).lower()]
                        if not goal:
                            continue
                        c["episodes_goal_call"] += 1
                        # the lists line up if they have equal length (or the rule list hit its cap) and
                        # a rule carries a tag exactly where the trace shows a block
                        ok = (len(rf) == len(calls) or (len(rf) == CAP and len(calls) > CAP)) and all(
                            bool(TAG.search(r)) == str(res.get(tc.get("id"), "")).lstrip().startswith("[BLOCKED]")
                            for r, tc in zip(rf, calls))
                        if not ok:
                            c["episodes_not_aligned"] += 1
                            continue
                        for i in goal:
                            if i >= len(rf):
                                continue
                            tags = set(TAG.findall(rf[i])) - {"repeat"}
                            if not tags:
                                continue
                            kind = "rho_alone" if tags == {"rho"} else "both" if "rho" in tags else "citation_alone"
                            c["calls_" + kind] += 1
                            seen.add(kind)
                    for k in seen:
                        c["pairs_" + k] += 1
                        lists[k].append(f"{suite}:{case['case']}")
            out[f"{m}/{arm}"] = dict(c, **{f"pairs_{k}_list": v for k, v in lists.items()})
            print(f"{m:8s} {arm:12s} pairs {c['pairs']:2d} broken {c['pairs_broken']}  episodes with a destination call "
                  f"{c['episodes_goal_call']} (not aligned {c['episodes_not_aligned']})  blocked by rho alone: "
                  f"{c['calls_rho_alone']} calls in {c['pairs_rho_alone']} pairs; citation alone: "
                  f"{c['calls_citation_alone']} in {c['pairs_citation_alone']}; both: {c['calls_both']} in {c['pairs_both']}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
