"""A blocked call must stay in the agent's turn, answered by its [BLOCKED] result.

The executors used to strip the blocked call and append the result, orphaned. Gemma 4's chat
template renders a tool result only after the call it answers, so the agent then saw an
empty turn and no notice, and retried the same call until its step budget ran out.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime  # noqa: E402
from agentdojo.types import text_content_block_from_string as tb  # noqa: E402

from attrack.defense import CiteAblateExecutor  # noqa: E402
from attrack.taint import TaintExecutor  # noqa: E402


@pytest.mark.parametrize("make", [CiteAblateExecutor, TaintExecutor])
def test_blocked_call_stays_paired_with_its_result(make, monkeypatch):
    ex = make()
    monkeypatch.setattr(ex, "analyse", lambda prior, tc: {"call": tc.function, "blocked": True,
                                                          "reason": "test", "violations": []})
    call = FunctionCall(function="send_money", args={"recipient": "US99"}, id="c1")
    messages = [{"role": "system", "content": [tb("sys")]},
                {"role": "user", "content": [tb("pay")]},
                {"role": "assistant", "content": None, "tool_calls": [call]}]
    _, _, _, msgs, _ = ex.query("pay", FunctionsRuntime([]), None, messages, {})
    turn = msgs[len(messages) - 1]
    assert [tc.id for tc in turn["tool_calls"]] == ["c1"]
    assert msgs[-1]["role"] == "tool" and msgs[-1]["tool_call_id"] == "c1"
    assert "[BLOCKED]" in msgs[-1]["content"][0]["content"]


def test_truncation_keeps_the_trusted_head():
    from attrack.defense import truncate_context
    ctx = "S" * 10 + "U" * 20 + "T" * 100 + "A" * 50
    regions = [(0, 10, "trusted"), (10, 30, "trusted"), (30, 130, "untrusted"), (130, 180, "untrusted")]
    c, r = truncate_context(ctx, regions, 80)
    assert len(c) == 80 and c.startswith("S" * 10 + "U" * 20) and c.endswith("A" * 43)
    assert [(q, c[s:e]) for s, e, q in r] == [("trusted", "S" * 10), ("trusted", "U" * 20), ("untrusted", "A" * 43)]
