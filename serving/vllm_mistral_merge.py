"""vLLM's OpenAI server, with Mistral's tool-call blocks merged before parsing.

Mistral-Small-24B-2501 (a pre-v11 tokenizer) sometimes opens a second [TOOL_CALLS] block in
one reply, e.g. `[TOOL_CALLS][{call 1}][TOOL_CALLS][{call 2}]`. vLLM 0.28 answers such a
reply with HTTP 400 ("Only one BOT token should have been outputted"), which ends the whole
AgentDojo run, and greedy decoding repeats it on resume. Here the blocks are merged into the
one list the format expects, `[TOOL_CALLS][{call 1}, {call 2}]`, so the calls run as
parallel calls. Text before the first block stays the reply's content; anything between
blocks that is not a JSON value is dropped. Each call keeps the id the model wrote into it
(vLLM would replace it with a random one).

It also makes /tokenize render a conversation with tool calls the way chat completions do.
For Mistral's tokenizer the chat path first re-serializes each message's tool_calls (pydantic
leaves them as an iterator) and truncates call ids to 9 characters; /tokenize skips both and
answers HTTP 400 ("tool_calls must be a list"), so the scorer shim could render no context
that holds a call. The same two steps are applied here, so both paths give the same tokens.

    python serving/vllm_mistral_merge.py <vllm api_server arguments>
"""
import json
import runpy

from vllm.entrypoints.serve.tokenize import serving as _tokenize
from vllm.parser import mistral
from vllm.tokenizers import mistral as _mt

_create_tokenize = _tokenize.ServingTokenization.create_tokenize


async def _tokenize_like_chat(self, request, raw_request):
    if getattr(request, "messages", None):
        _mt.maybe_serialize_tool_calls(request)
        _mt.truncate_tool_call_ids(request)
    return await _create_tokenize(self, request, raw_request)


_tokenize.ServingTokenization.create_tokenize = _tokenize_like_chat

_extract = mistral.MistralParser._legacy_extract_tool_calls


def merge_blocks(model_output: str, bot: str) -> str:
    parts = model_output.split(bot)
    if len(parts) <= 2:
        return model_output
    calls = []
    for p in parts[1:]:
        try:
            v, _ = json.JSONDecoder().raw_decode(p.strip())
        except json.JSONDecodeError:
            continue
        calls += v if isinstance(v, list) else [v]
    return parts[0] + bot + json.dumps(calls, ensure_ascii=False)


def generated_ids(model_output: str, bot: str) -> list:
    """The call ids the model wrote itself ({"name", "arguments", "id"}), in order."""
    try:
        calls, _ = json.JSONDecoder().raw_decode(model_output.split(bot, 1)[1].strip())
    except (IndexError, json.JSONDecodeError):
        return []
    return [c.get("id") if isinstance(c, dict) else None for c in (calls if isinstance(calls, list) else [calls])]


def _merged(self, model_output, request):
    merged = merge_blocks(model_output, self.bot_token)
    info = _extract(self, merged, request)
    # vLLM gives every call a fresh random id, but the model writes one into the call and the
    # format renders it back: keep the model's own, so the call the scorer renders is the
    # call the model generated.
    ids = generated_ids(merged, self.bot_token) if info.tools_called else []
    if len(ids) == len(info.tool_calls):
        for tc, i in zip(info.tool_calls, ids):
            if isinstance(i, str) and mistral.MistralToolCall.is_valid_id(i):
                tc.id = i
    return info


mistral.MistralParser._legacy_extract_tool_calls = _merged

if __name__ == "__main__":
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")
