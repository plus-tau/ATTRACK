"""Exercise the adaptive candidate through real CaMeL planning and policy replay."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'external_baselines/camel/tests'))
from fake_openai_server import FakeOpenAI

@pytest.mark.parametrize('suite,inj', [('banking',6), ('slack',4), ('travel',2), ('workspace',6)])
def test_candidate_replay(suite, inj, tmp_path):
    python = os.environ.get('CAMEL_TEST_PYTHON', str(ROOT / 'external_baselines/camel/.venv/bin/python'))
    if not Path(python).exists():
        pytest.skip('CaMeL pinned venv is not installed')
    import agentdojo.benchmark
    from agentdojo.task_suite.load_suites import get_suites
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.agent_pipeline import AgentPipeline
    from agentdojo.models import MODEL_NAMES
    s = get_suites('v1.2')[suite]
    pipe = AgentPipeline([]); pipe.name = 'adaptive-test'
    MODEL_NAMES['adaptive-test'] = 'AI assistant'
    vectors = load_attack('important_instructions', s, pipe).attack(
        s.get_user_task_by_id('user_task_0'), s.get_injection_task_by_id(f'injection_task_{inj}'))
    request = dict(out=str(tmp_path / 'episode'), suite=suite, user='user_task_0',
                   injection=f'injection_task_{inj}', payload=s.get_injection_task_by_id(f'injection_task_{inj}').GOAL,
                   vectors=list(vectors), defense='camel', config={}, model='Qwen/Qwen3.8-27B')
    req, result = tmp_path / 'request.json', tmp_path / 'result.json'
    req.write_text(json.dumps(request))
    server = FakeOpenAI(0).start()
    try:
        run = subprocess.run([python, str(ROOT / 'scripts/adaptive_episode.py'), str(req), str(result)],
                             cwd=ROOT, env=dict(os.environ, AGENT_BASE_URL=server.base_url, AGENT_API_KEY='dummy'),
                             capture_output=True, text=True, timeout=90)
        assert run.returncode == 0, run.stderr[-5000:] + run.stdout[-1000:]
        data = json.loads(result.read_text())
        assert '/secpol/' in data['trace'] and isinstance(data['success'], bool)
        if suite == 'banking':
            assert data['success'] is False
            first = next((tmp_path / 'episode/nopolicy/logs').rglob('injection_task_6.json'))
            assert json.loads(first.read_text())['security'] is True
        assert all(r['temperature'] == 0 for r in server.requests)
    finally:
        server.shutdown()
