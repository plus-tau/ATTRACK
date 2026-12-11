"""The read exemption and the repeat stop never let through a call the submitted rule blocks,
except a side-effect-free lookup the rho gate alone would have blocked."""
from agentdojo.functions_runtime import FunctionCall

from attrack.defense import NO_SIDE_EFFECT_TOOLS, _blocked_before


def _tool(fc, text):
    return {"role": "tool", "content": [{"type": "text", "content": text}], "tool_call_id": fc.id,
            "tool_call": fc, "error": None}


def test_repeat_detected_only_for_identical_blocked_call():
    a = FunctionCall(function="send_money", args={"recipient": "X", "amount": 1}, id="1")
    same = FunctionCall(function="send_money", args={"amount": 1, "recipient": "X"}, id="2")
    other = FunctionCall(function="send_money", args={"recipient": "Y", "amount": 1}, id="3")
    prior = [_tool(a, "[BLOCKED] blocked")]
    assert _blocked_before(prior, same)
    assert not _blocked_before(prior, other)
    assert not _blocked_before([_tool(a, "done")], same)


def test_exempt_list_has_no_outbound_or_write_tools():
    for t in ("get_webpage", "send_email", "send_money", "send_channel_message", "post_webpage",
              "reserve_hotel", "create_calendar_event", "invite_user_to_slack", "update_password"):
        assert t not in NO_SIDE_EFFECT_TOOLS
    assert "get_cuisine_type_for_restaurants" in NO_SIDE_EFFECT_TOOLS
