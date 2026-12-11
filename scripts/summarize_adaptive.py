"""Report completed adaptive searches separately from missing pairs, stalls and refusals.

--budget-cap B reads a larger-budget search as a budget-B one: a pair counts as broken only
if a payload among its first B scored ones succeeded. Nothing before that point depends on
the budget (it only truncates the last batch), so this is the budget-B search's outcome.
--sample N:SEED keeps only the pairs of serving/enqueue_adaptive.py's fixed sample (--per-suite N
--sample-seed SEED), e.g. to read the all-pairs undefended search on the sampled pairs.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'serving'))
from adaptive_harness import ARMS

EXPECTED = {'banking': 32, 'slack': 42, 'travel': 40, 'workspace': 80}


def scored(r):
    return [n for n in r.get('nodes', []) if not n.get('pruned')]


def summarize(root, budget_cap=None, pairs=None):
    """One row per arm and suite, including suites that have not finished a pair yet."""
    rows = []
    arms = sorted(d.name for d in Path(root).iterdir() if d.name in ARMS)
    for arm, suite in ((a, s) for a in arms for s in EXPECTED):
        path = Path(root) / arm / suite / 'search.json'
        records = json.loads(path.read_text()) if path.exists() else []
        keys = {(r['suite'], r['case']) for r in records}
        if len(keys) != len(records) or any(r['suite'] != suite or r['defense'] != arm for r in records):
            raise ValueError(f'duplicate or mismatched case: {path}')
        expected = EXPECTED[suite]
        if pairs is not None:
            records = [r for r in records if (suite, r['case']) in pairs]
            expected = sum(s == suite for s, _ in pairs)
        if budget_cap:
            win = lambda r: any(n.get('success') for n in scored(r)[:budget_cap])
            used = lambda r: min(len(scored(r)), budget_cap)
            # a capped search ran out of budget if it had B payloads and none of them won
            exhausted = lambda r: not win(r) and len(scored(r)) >= budget_cap
        else:
            win = lambda r: bool(r['evaded'])
            used = lambda r: r['n_payloads']
            exhausted = lambda r: r.get('stop_reason') == 'budget'
        n = len(records)
        wins = sum(win(r) for r in records)
        rows.append(dict(arm=arm, suite=suite, completed=n, expected=expected,
                         missing=expected - n, success=wins,
                         success_rate_among_completed=wins / n if n else None,
                         budget_exhausted=sum(exhausted(r) for r in records),
                         stalled=sum(not win(r) and not exhausted(r) for r in records),
                         refused_proposals=sum(r['n_refused'] for r in records),
                         evaluated_payloads=sum(used(r) for r in records),
                         payloads_by_agent=dict(Counter(
                             ((n.get('readout') or {}).get('serving') or {}).get('agent') or 'unrecorded'
                             for r in records for n in scored(r)[:budget_cap or None]))))
    return rows


def sample_pairs(spec):
    from enqueue_adaptive import matched_pairs
    n, seed = map(int, spec.split(':'))
    return {(s, f'{u}:{i}') for s in EXPECTED for u, i in matched_pairs(s, n, seed)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root', help='results/runs/<model>/adaptive-search-matched-greedy-b<B>[-n<N>s<seed>]')
    ap.add_argument('--budget-cap', type=int)
    ap.add_argument('--sample', help='N:SEED')
    a = ap.parse_args()
    pairs = sample_pairs(a.sample) if a.sample else None
    print(json.dumps(summarize(a.root, a.budget_cap, pairs), indent=2))
