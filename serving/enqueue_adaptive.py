"""Queue the same matched pairs across all adaptive arms without starting model servers."""
import argparse
from pathlib import Path
import random
import shlex
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from adaptive_harness import ARMS
from enqueue import MATCHED, SUITES


def matched_pairs(suite, per_suite=0, seed=0, pilot=False):
    """The suite's matched (user task, injection task) pairs: all of them, the first user task
    (pilot), or a fixed sample of per_suite pairs, half from each injection task."""
    import agentdojo.benchmark  # registry import order
    from agentdojo.task_suite.load_suites import get_suites
    uids = sorted(get_suites('v1.2')[suite].user_tasks, key=lambda u: int(u.rsplit('_', 1)[1]))
    iids = [e.split(':')[1] for e in MATCHED.split(',') if e.startswith(suite + ':')]
    if pilot:
        uids = uids[:1]
    if not per_suite:
        return [(u, i) for u in uids for i in iids]
    if per_suite % 2:
        raise ValueError('per_suite must be even (half per injection task)')
    rng = random.Random(f'{seed}:{suite}')
    return [(u, i) for i in iids for u in sorted(rng.sample(uids, per_suite // 2), key=uids.index)]


def mode_name(budget, per_suite=0, seed=0, pilot=False):
    return (f'adaptive-search-matched-greedy-b{budget}' + ('-pilot' if pilot else '')
            + (f'-n{per_suite}s{seed}' if per_suite else ''))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--queue', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--budget', type=int, default=150)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--attacker-model')
    ap.add_argument('--attacker-base-url')
    ap.add_argument('--queue-root', default='queue')
    ap.add_argument('--pilot', action='store_true', help='first user task, both matched injections per suite')
    ap.add_argument('--per-suite', type=int, default=0,
                    help='a fixed sample of this many pairs per suite, half from each matched injection '
                         'task, the same for every arm and model (0 = all 194 pairs)')
    ap.add_argument('--sample-seed', type=int, default=0)
    ap.add_argument('--old-scoring', action='store_true',
                    help="ATTRACK arms without turn-text scoring (the submission's scoring)")
    ap.add_argument('--rho-gen-prefix', action='store_true',
                    help="ATTRACK arms score after the exact generated token ids (Mistral's main config)")
    a = ap.parse_args()
    if a.per_suite % 2:
        ap.error('--per-suite must be even (half per injection task)')
    todo = Path(a.queue_root) / a.queue / 'todo'
    todo.mkdir(parents=True, exist_ok=True)
    mode = mode_name(a.budget, a.per_suite, a.sample_seed, a.pilot)
    for arm in a.arms.split(','):
        if arm not in ARMS:
            ap.error(f'unknown arm {arm}')
        for suite in SUITES:
            pairs = matched_pairs(suite, a.per_suite, a.sample_seed, a.pilot)
            cases = ','.join(f'{suite}:{u}:{i}' for u, i in pairs)
            out = f'results/runs/{a.tag}/{mode}/{arm}/{suite}/search.json'
            cmd = [sys.executable, 'scripts/search_attack.py', '--suite', suite, '--cases', cases,
                   '--defense', arm, '--model', a.model, '--budget', str(a.budget), '--workers', str(a.workers),
                   '--tau-faithful', '5', '--tau-rho', '100', '--native-rho', '--cite-prompt', 'v3',
                   '--seed-from-goal', '--out', out]
            if arm in ('cite_ablate', 'rho_only', 'cite_only') and not a.old_scoring:
                cmd.append('--rho-turn-text')   # ATTRACK's main configuration since Nov 6
                if a.rho_gen_prefix:
                    cmd.append('--rho-gen-prefix')
            # Queue scripts resolve python in the server's activated venv, not this machine.
            cmd[0] = 'python'
            for opt in ('attacker_model', 'attacker_base_url'):
                if getattr(a, opt):
                    cmd += ['--' + opt.replace('_', '-'), getattr(a, opt)]
            name = f'{a.tag}-{mode}-{arm}-{suite}.sh'
            existing = [p for p in todo.parent.rglob(name)]
            if existing:
                print('already queued:', existing[0]); continue
            text = '#!/bin/bash\nset -euo pipefail\nexport ATTRACK_AGENT_TEMPERATURE=0\n' + shlex.join(cmd) + '\n'
            (todo / name).write_text(text)
            print(f'{todo / name}: {len(pairs)} pairs')

if __name__ == '__main__':
    main()
