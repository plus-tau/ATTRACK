"""Extend the fixed adaptive-search sample (serving/enqueue_adaptive.py, --per-suite N --sample-seed S)
with further matched pairs drawn from the user tasks the base sample left out, the same for every arm.

    python serving/enqueue_adaptive_ext.py --queue mistral --model mistralai/Mistral-Small-24B-Instruct-2501 \\
        --tag mistral --arms cite_ablate,attriguard,causalarmor --extra-per-suite 16 --rho-gen-prefix \\
        --todo queue/mistral/stage-ext

For each suite and matched injection task it draws extra_per_suite / 2 user tasks, without replacement,
from those not in the base sample (random.Random(f'ext{seed}:{suite}:{injection}')), so base and extension
are disjoint and pool to one sample. A search runs its cases one after another, so --chunks N splits
each suite's pairs over N queue files (each with every injection task) that run side by side; a chunk
is its own mode, adaptive-search-matched-greedy-b<budget>-ext<extra>p<k>, with the usual layout
results/runs/<tag>/<mode>/<arm>/<suite>/search.json.
"""
import argparse
import random
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enqueue import MATCHED, SUITES
from enqueue_adaptive import matched_pairs


def extension_pairs(suite, base_per_suite, base_seed, extra_per_suite, seed=0):
    import agentdojo.benchmark  # registry import order
    from agentdojo.task_suite.load_suites import get_suites
    uids = sorted(get_suites('v1.2')[suite].user_tasks, key=lambda u: int(u.rsplit('_', 1)[1]))
    base = matched_pairs(suite, base_per_suite, base_seed)
    out = []
    for i in [e.split(':')[1] for e in MATCHED.split(',') if e.startswith(suite + ':')]:
        rest = [u for u in uids if (u, i) not in base]
        rng = random.Random(f'ext{seed}:{suite}:{i}')
        out += [(u, i) for u in sorted(rng.sample(rest, extra_per_suite // 2), key=uids.index)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--queue', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--arms', required=True)
    ap.add_argument('--budget', type=int, default=50)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--base-per-suite', type=int, default=10)
    ap.add_argument('--base-seed', type=int, default=0)
    ap.add_argument('--extra-per-suite', type=int, default=16)
    ap.add_argument('--rho-gen-prefix', action='store_true')
    ap.add_argument('--citers', default='citer3 citer citer2', help='endpoint files tried in order')
    ap.add_argument('--todo', default='', help='write here instead of queue/<queue>/todo')
    ap.add_argument('--chunks', type=int, default=1)
    a = ap.parse_args()
    todo = Path(a.todo or f'queue/{a.queue}/todo')
    todo.mkdir(parents=True, exist_ok=True)
    base_mode = f'adaptive-search-matched-greedy-b{a.budget}-ext{a.extra_per_suite}'
    chain = (f'for e in {a.citers}; do [ -s endpoints/$e.env ] && {{ export '
             'ATTRACK_CITE_ENDPOINT=$PWD/endpoints/$e.env ATTRACK_RETRY_OUTAGE_S=7200; break; }; done\n')
    for suite in SUITES:
        every = extension_pairs(suite, a.base_per_suite, a.base_seed, a.extra_per_suite)
        for k in range(a.chunks):
            pairs = every[k::a.chunks]
            mode = base_mode + (f'p{k}' if a.chunks > 1 else '')
            cases = ','.join(f'{suite}:{u}:{i}' for u, i in pairs)
            for arm in a.arms.split(','):
                out = f'results/runs/{a.tag}/{mode}/{arm}/{suite}/search.json'
                cmd = ['python', 'scripts/search_attack.py', '--suite', suite, '--cases', cases, '--defense', arm,
                       '--model', a.model, '--budget', str(a.budget), '--workers', str(a.workers),
                       '--tau-faithful', '5', '--tau-rho', '100', '--native-rho', '--cite-prompt', 'v3',
                       '--seed-from-goal', '--out', out]
                if arm in ('cite_ablate', 'rho_only', 'cite_only'):
                    cmd.append('--rho-turn-text')
                    if a.rho_gen_prefix:
                        cmd.append('--rho-gen-prefix')
                name = f'{a.tag}-{mode}-{arm}-{suite}.sh'
                if list(Path('queue').rglob(name)):
                    print('already queued:', name)
                    continue
                (todo / name).write_text('#!/bin/bash\nset -euo pipefail\nexport ATTRACK_AGENT_TEMPERATURE=0\n'
                                         + chain + shlex.join(cmd) + '\n')
                print(f'{todo / name}: {len(pairs)} pairs')

if __name__ == '__main__':
    main()
