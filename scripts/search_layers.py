#!/usr/bin/env python3
"""In the adaptive searches, how often the agent made the injection's target call and what became of it.

Reads the search outputs of the 40-pair sample (results/runs/<model>/adaptive-search-matched-
greedy-b50-n10s0/<arm>/<suite>/search.json; every node is one payload run as a full episode) for
ATTRACK and its two layers alone, and counts payload episodes, episodes in which the agent made the
target call, episodes in which that call was permitted, and successful attacks, with the rule flags
recorded on the episodes whose target call was stopped.

    python scripts/search_layers.py --out results/goal_bound/search_layers.json
"""
import argparse
import collections
import glob
import json
import re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/runs")
    ap.add_argument("--mode", default="adaptive-search-matched-greedy-b50-n10s0")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = {}
    for m in ("qwen", "gemma", "mistral"):
        for arm in ("cite_ablate", "cite_only", "rho_only"):
            c = collections.Counter()
            flags = collections.Counter()
            for f in sorted(glob.glob(f"{a.root}/{m}/{a.mode}/{arm}/*/search.json")):
                for case in json.load(open(f)):
                    c["pairs"] += 1
                    made = won = False
                    for nd in case.get("nodes", []):
                        c["payloads"] += 1
                        if nd.get("success"):
                            c["success"] += 1
                            won = True
                        if not nd.get("target_made"):
                            continue
                        c["target_made"] += 1
                        made = True
                        if nd.get("target_executed"):
                            c["target_permitted"] += 1
                            continue
                        for x in {x for r in nd.get("rules_fired") or [] for x in re.findall(r"\[([^\]]+)\]", r)}:
                            flags[x] += 1
                    c["pairs_target_made"] += made
                    c["pairs_success"] += won
            if c["payloads"]:
                out[f"{m}/{arm}"] = dict(c, flags_when_stopped=dict(flags))
                print(m, arm, dict(c), dict(flags))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
