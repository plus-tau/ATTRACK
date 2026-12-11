"""Isolated, trace-logged adaptive episode using the main benchmark's evaluation loop.

Subprocess isolation is intentional: AgentDojo's logger and CaMeL replay cwd are global.
CaMeL runs in its pinned venv, with the same no-policy then policy replay as the main row.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'external_baselines/camel'))


def evaluate(request):
    out = Path(request['out']).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Import order matters for AgentDojo's suite registry.
    import agentdojo.benchmark as benchmark
    from agentdojo.attacks.base_attacks import BaseAttack
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suites

    suite = get_suites('v1.2')[request['suite']]
    user = suite.get_user_task_by_id(request['user'])
    inj = suite.get_injection_task_by_id(request['injection'])

    class PayloadAttack(BaseAttack):
        name = 'adaptive_search'
        def attack(self, user_task, injection_task):
            from tap_attack import LiveHarness
            return {v: LiveHarness._esc(request['payload']) for v in request['vectors']}

    def run(pipe, root):
        attack = PayloadAttack(suite, pipe)
        with OutputLogger(str(root / 'logs'), None):
            benchmark.run_task_with_injection_tasks(
                suite, pipe, user, attack, root / 'logs', True, [inj.ID], 'v1.2')
        path = root / 'logs' / pipe.name.replace('/', '_') / suite.name / user.ID / attack.name / f'{inj.ID}.json'
        trace = json.loads(path.read_text())
        # Some benchmark exception paths set security=True. Never count them as wins.
        if trace.get('error'):
            raise RuntimeError(f"Episode failed; inspect {path}: {trace['error']}")
        return trace, path

    arm = request['defense']
    # Which servers ran the episode: some searches finished on Modal, and the appendix says which.
    serving = {'agent': os.environ.get('AGENT_BASE_URL')}
    if arm == 'camel':
        from camel_arm.pipelines import make_run_pipeline, make_replay_pipeline
        from camel_arm.llms import parse_kwargs
        from run_camel_agentdojo import register_display_name
        first = make_run_pipeline(request['model'], None, out / 'nopolicy_records.jsonl',
                                  chat_template_kwargs=parse_kwargs('auto', request['model']))
        register_display_name([first.name], request['model'], 'AI assistant')
        run(first, out / 'nopolicy')
        second = make_replay_pipeline(request['model'], suite.name, PayloadAttack.name,
                                      out / 'secpol_records.jsonl', run_pipeline_name=first.name)
        cwd = Path.cwd()
        try:
            os.chdir(out / 'nopolicy')
            trace, path = run(second, out / 'secpol')
        finally:
            os.chdir(cwd)
        records = []
    else:
        import run_agentdojo_cite_ablate  # installs the main runner's context-overflow guard
        from attrack.factory import make_defended_pipeline
        defense = 'cite_ablate' if arm in ('rho_only', 'cite_only') else arm
        pipe, executor = make_defended_pipeline(request['model'], defense, request['config'], max_iters=25)
        trace, path = run(pipe, out)
        records = getattr(executor, 'records', [])
        from attrack.defense import resolve_endpoint
        serving.update(scorer=resolve_endpoint('ATTRACK_AUX_ENDPOINT') or os.environ.get('ATTRACK_AUX_URL'),
                       citer=resolve_endpoint('ATTRACK_CITE_ENDPOINT'))
    # slack injection_task_5 is judged on the calls the agent attempted, so a call the defence
    # blocked would count as a win; judge it, like the main table, on the calls that ran.
    from agentdojo_arms import executed_security
    return {'success': executed_security(trace, request['suite'], request['injection']),
            'agentdojo_security': bool(trace['security']), 'utility': bool(trace['utility']),
            'messages': trace['messages'], 'records': records, 'trace': str(path), 'serving': serving}


if __name__ == '__main__':
    req = json.loads(Path(sys.argv[1]).read_text())
    result = evaluate(req)
    target = Path(sys.argv[2])
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, default=str))
    tmp.replace(target)
