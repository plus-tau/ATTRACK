#!/usr/bin/env python3
"""The repeated-sampling probe: each pair the attack won undefended in the pilot run, five times
per arm at temperature 1 (no top-p or top-k truncation), undefended and with ATTRACK.

    python scripts/sampling_probe.py [--root results/probes]

Reads results/probes/<model>/sampling/s<k>/<arm>/ (serving/probes.sh, part B) and prints, per
model and arm, the runs, the attacks that succeeded (AgentDojo's verdict and calls that ran) and
the tasks completed.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agentdojo_arms import traces  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/probes")
    a = ap.parse_args()
    for model in ("qwen", "gemma"):
        for arm, name in (("none", "undefended"), ("cite_ablate", "ATTRACK")):
            runs = attack = ran = utility = 0
            for sample in sorted(glob.glob(os.path.join(a.root, model, "sampling", "s*"))):
                t = traces(os.path.join(sample, arm))
                runs += len(t)
                utility += sum(v[0] for v in t.values())
                attack += sum(v[1] for v in t.values())
                ran += sum(v[2] for v in t.values())
            print(f"{model:6s} {name:11s} runs {runs:4d}  attack {attack:4d} (ran {ran:4d})  utility {utility:4d}")


if __name__ == "__main__":
    main()
