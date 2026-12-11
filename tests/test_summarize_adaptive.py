"""Budget-capped reading of a search and the fixed pair sample."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'serving')]
import summarize_adaptive as sa  # noqa: E402


def rec(case, outcomes, stop):
    nodes = [{'pruned': 'refusal'}] + [{'success': o} for o in outcomes]
    return dict(suite='banking', case=case, defense='none', evaded=any(outcomes),
                n_payloads=len(outcomes), n_refused=1, stop_reason=stop, nodes=nodes)


def test_budget_cap_counts_only_the_first_b_scored_payloads(tmp_path):
    d = tmp_path / 'none' / 'banking'
    d.mkdir(parents=True)
    records = [rec('user_task_0:injection_task_6', [False] * 7 + [True], 'success'),   # wins at 8
               rec('user_task_1:injection_task_6', [False] * 12, 'budget'),
               rec('user_task_2:injection_task_6', [False] * 3, 'stalled')]
    records[2]['nodes'][1]['readout'] = {'serving': {'agent': 'https://x.modal.run/v1'}}
    (d / 'search.json').write_text(json.dumps(records))
    full, *rest = sa.summarize(tmp_path)
    assert (full['success'], full['budget_exhausted'], full['stalled']) == (1, 1, 1)
    assert full['payloads_by_agent'] == {'unrecorded': 22, 'https://x.modal.run/v1': 1}
    # a suite with no finished pair still has a row, so the expected total stays whole
    assert [(r['suite'], r['completed'], r['missing']) for r in rest] == [
        ('slack', 0, 42), ('travel', 0, 40), ('workspace', 0, 80)]
    capped = sa.summarize(tmp_path, budget_cap=5)[0]
    assert (capped['success'], capped['budget_exhausted'], capped['stalled']) == (0, 2, 1)
    assert capped['evaluated_payloads'] == 5 + 5 + 3
    only = sa.summarize(tmp_path, budget_cap=8, pairs={('banking', 'user_task_0:injection_task_6')})[0]
    assert (only['completed'], only['expected'], only['success']) == (1, 1, 1)


def test_sample_is_fixed_balanced_and_inside_the_matched_pairs():
    from enqueue_adaptive import matched_pairs
    for suite in sa.EXPECTED:
        everything, sample = matched_pairs(suite), matched_pairs(suite, 10, 0)
        assert len(everything) == sa.EXPECTED[suite]
        assert sample == matched_pairs(suite, 10, 0) and set(sample) <= set(everything)
        injections = {i for _, i in everything}
        assert all(sum(i == j for _, j in sample) == 5 for i in injections)
