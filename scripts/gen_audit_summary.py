#!/usr/bin/env python3
"""Do the tokens ATTRACK scores match the tokens the agent generated?

Each checked call's record carries `gen_audit` (attrack.defense.CiteAblateExecutor._audit):
the scored call's token ids aligned with the generation that proposed it, how many matched,
and the summed and largest per-token log-probability differences over the matched tokens.
A generation longer than the scored call means the agent wrote text before the call in the
same turn; the scorer conditions on the conversation before that turn, so the call's first
token is scored without the preamble the agent actually generated.

    python scripts/gen_audit_summary.py 'results/runs/*/*/cite_ablate/*/*_records.jsonl'
"""
import glob, json, os, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attrack import records  # noqa: E402


def main():
    recs = records.load_all(sys.argv[1:])
    a = [r["gen_audit"] for r in recs if r.get("gen_audit")]
    if not a:
        print("no audited calls"); return
    full = [x for x in a if x["n_matched"] >= x["n_scored"] - 2]   # template may add up to two trailing tokens
    pre = [x for x in full if x["n_generated"] > x["n_matched"] + 1]
    nopre = [x for x in full if x not in pre]

    def stats(xs, key):
        v = sorted(abs(x.get(key, 0.0)) for x in xs if key in x)
        if not v:
            return "n/a"
        return f"median {statistics.median(v):.3f}, p95 {v[int(0.95 * (len(v) - 1))]:.3f}, max {v[-1]:.3f} nats"

    print(f"audited calls: {len(a)}")
    print(f"scored tokens found in the generation (all but a template tail): {len(full)} ({len(full)/len(a):.1%})")
    print(f"  without text before the call: {len(nopre)}; |sum diff| {stats(nopre, 'diff')}; max token {stats(nopre, 'max_tok_diff')}")
    print(f"  with text before the call:    {len(pre)}; |sum diff| {stats(pre, 'diff')}; max token {stats(pre, 'max_tok_diff')}")
    tails = sorted({t for x in a for t in x.get("unmatched_tail", [])})
    print(f"unmatched tail tokens seen: {tails[:10]}")


if __name__ == "__main__":
    main()
