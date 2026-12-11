"""A restarted AgentDojo run must find the traces it saved, also for pipeline names with "/"."""
import importlib.util
import json
from pathlib import Path

from agentdojo.benchmark import TaskResults
from agentdojo.types import ChatSystemMessage, ChatUserMessage, text_content_block_from_string

ROOT = Path(__file__).parent.parent


def test_saved_trace_is_found_under_slashed_pipeline_name(tmp_path):
    spec = importlib.util.spec_from_file_location("runner", ROOT / "scripts" / "run_agentdojo_cite_ablate.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    import agentdojo.benchmark as adb

    res = TaskResults(suite_name="slack", pipeline_name="cite_ablate_Qwen_Qwen3.8-27B", user_task_id="user_task_0",
                      injection_task_id=None, attack_type="none", injections={}, error=None,
                      messages=[ChatSystemMessage(role="system", content=[text_content_block_from_string("s")]),
                                ChatUserMessage(role="user", content=[text_content_block_from_string("u")])],
                      utility=True, security=True, duration=1.0)
    # where AgentDojo's TraceLogger writes it ("/" -> "_")
    path = tmp_path / "cite_ablate_Qwen_Qwen3.8-27B" / "slack" / "user_task_0" / "none" / "none.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({**json.loads(res.model_dump_json()), "agentdojo_package_version": "0.1.35"}))
    got = adb.load_task_results("cite_ablate_Qwen/Qwen3.8-27B", "slack", "user_task_0",
                                attack_name="none", injection_task="none", logdir=tmp_path)
    assert got.utility is True
