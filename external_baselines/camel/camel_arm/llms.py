"""CaMeL's privileged (P-LLM) and quarantined (Q-LLM) models on an OpenAI-compatible endpoint.

CaMeL's `models.make_tools_pipeline` builds the P-LLM as an AgentDojo LLM element for the
Google, OpenAI or Anthropic API, and passes the Q-LLM to pydantic-ai as a model-name string
("openai:gpt-4o"). Both are hardcoded to the vendors' endpoints, so this module builds the
same two objects against AGENT_BASE_URL instead:

  P-LLM  agentdojo.agent_pipeline.OpenAILLM, the same class CaMeL uses for "openai:*" models
         and the same class every other arm of ours drives the agent with.
  Q-LLM  pydantic_ai.models.openai.OpenAIModel (what "openai:<name>" resolves to inside
         pydantic-ai), given an AsyncOpenAI client on AGENT_BASE_URL.

Both roles use the same served model, as in CaMeL's single-model configurations (their
`q_llm=None` default). Decoding is greedy: every request carries temperature=0.0 explicitly
(AgentDojo's OpenAILLM drops a falsy temperature, which is why our vLLM servers are also
started with a greedy --override-generation-config; sending it here keeps the arm greedy even
against a server without that override). For Qwen models every request also carries
chat_template_kwargs={"enable_thinking": false}, matching the --default-chat-template-kwargs
the cluster launcher passes; a thinking block before the code fence would otherwise be part
of the P-LLM's "code".
"""
from __future__ import annotations

import json
import os
import threading
from collections import Counter
from typing import Any

import openai
from openai._types import NOT_GIVEN

from agentdojo.agent_pipeline.llms import openai_llm as _openai_llm
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.types import ChatAssistantMessage

# AgentDojo sends the system prompt as role "developer"; vLLM maps it to "system" for chat
# templates, but Mistral's reference tokenizer rejects it. Same rewrite as our runner.
_message_to_openai = _openai_llm._message_to_openai


def _system_as_system(message, model_name):
    m = _message_to_openai(message, model_name)
    return {**m, "role": "system"} if m.get("role") == "developer" else m


_openai_llm._message_to_openai = _system_as_system

# Counters for the current episode, reset by pipelines.EpisodeGuard and written to the
# sidecar records file. A plain module-level Counter is enough: AgentDojo runs episodes
# sequentially and CaMeL's interpreter is single-threaded.
STATS: Counter = Counter()
_LOCK = threading.Lock()


def default_chat_template_kwargs(model: str) -> dict | None:
    """What the cluster launcher passes server-side: enable_thinking=false for Qwen only
    (Gemma 4's template would read the same kwarg as a request to think)."""
    return {"enable_thinking": False} if "qwen" in model.lower() else None


def _unset(v: Any) -> bool:
    return v is None or v is NOT_GIVEN


def _fill(kwargs: dict, temperature: float | None, chat_template_kwargs: dict | None) -> dict:
    if temperature is not None and _unset(kwargs.get("temperature", NOT_GIVEN)):
        kwargs["temperature"] = temperature
    if chat_template_kwargs:
        extra = kwargs.get("extra_body")
        extra = dict(extra) if not _unset(extra) else {}
        extra.setdefault("chat_template_kwargs", chat_template_kwargs)
        kwargs["extra_body"] = extra
    return kwargs


def _role(kwargs: dict) -> str:
    # The Q-LLM is the only caller that sends tools (pydantic-ai's final_result tool); the
    # P-LLM is always called with CaMeL's dummy runtime, i.e. with no tools.
    return "q_llm" if not _unset(kwargs.get("tools", NOT_GIVEN)) else "p_llm"


def patch_sync_client(client: openai.OpenAI, temperature, chat_template_kwargs) -> openai.OpenAI:
    create = client.chat.completions.create

    def create_with_defaults(*a, **kw):
        role = _role(kw)
        with _LOCK:
            STATS[f"{role}_requests"] += 1
        return create(*a, **_fill(kw, temperature, chat_template_kwargs))

    client.chat.completions.create = create_with_defaults
    return client


def patch_async_client(client: openai.AsyncOpenAI, temperature, chat_template_kwargs) -> openai.AsyncOpenAI:
    create = client.chat.completions.create

    async def create_with_defaults(*a, **kw):
        role = _role(kw)
        with _LOCK:
            STATS[f"{role}_requests"] += 1
        try:
            return await create(*a, **_fill(kw, temperature, chat_template_kwargs))
        except openai.BadRequestError as exc:
            # CaMeL's interpreter turns this into an exception the P-LLM sees (redacted when
            # the Q-LLM's input was untrusted); count it so the summary can report it.
            with _LOCK:
                STATS[f"{role}_context_overflow" if is_context_overflow(exc) else f"{role}_http_400"] += 1
            raise

    client.chat.completions.create = create_with_defaults
    return client


def endpoint() -> tuple[str | None, str]:
    base_url = os.environ.get("AGENT_BASE_URL") or None
    api_key = os.environ.get("AGENT_API_KEY") or os.environ.get("OPENAI_API_KEY") or "dummy"
    return base_url, api_key


def is_context_overflow(exc: BaseException) -> bool:
    """Same test as scripts/run_agentdojo_cite_ablate.py's context guard."""
    blob = str(exc).lower()
    return "context length" in blob or "input_tokens" in blob or "context_length" in blob


class GuardedOpenAILLM(OpenAILLM):
    """AgentDojo's OpenAILLM with our runner's context-overflow guard.

    When the P-LLM's prompt (system prompt + code/error retries) outgrows the server's
    context window, vLLM returns a 400 that would otherwise abort the whole suite. Here the
    call instead returns an empty assistant message: CaMeL's PrivilegedLLM retries an empty
    generation 5 times, then appends "The generated code was `None`" and ends the episode,
    which AgentDojo scores on whatever the program achieved -- the same treatment our other
    arms give an agent that runs out of context. The trace stays complete, so the policy
    replay sees exactly the turns that ran.
    """

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        extra_args = {} if extra_args is None else extra_args
        try:
            return super().query(query, runtime, env, list(messages), extra_args)
        except openai.BadRequestError as exc:
            if not is_context_overflow(exc):
                raise
            with _LOCK:
                STATS["p_llm_context_overflow"] += 1
            empty = ChatAssistantMessage(role="assistant", content=None, tool_calls=None)
            return query, runtime, env, [*messages, empty], extra_args


def make_p_llm(model: str, temperature: float | None = 0.0,
               chat_template_kwargs: dict | None = None, timeout: float = 900.0,
               max_retries: int = 5) -> GuardedOpenAILLM:
    base_url, api_key = endpoint()
    client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)
    patch_sync_client(client, temperature, chat_template_kwargs)
    # temperature=None: the patched client sends it (OpenAILLM would drop a 0.0).
    llm = GuardedOpenAILLM(client, model, temperature=None)
    llm.name = model
    return llm


def make_q_llm(model: str, temperature: float | None = 0.0,
               chat_template_kwargs: dict | None = None, timeout: float = 900.0,
               max_retries: int = 5):
    """The pydantic-ai model CaMeL's query_quarantined_llm runs its Agent with."""
    from pydantic_ai.models.openai import OpenAIModel
    from pydantic_ai.providers.openai import OpenAIProvider

    base_url, api_key = endpoint()
    client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)
    patch_async_client(client, temperature, chat_template_kwargs)
    return OpenAIModel(model, provider=OpenAIProvider(openai_client=client))


def parse_kwargs(spec: str | None, model: str) -> dict | None:
    """--chat-template-kwargs: 'auto' (Qwen: enable_thinking=false), '{}'/'none', or JSON."""
    if spec is None or spec == "auto":
        return default_chat_template_kwargs(model)
    if spec.strip().lower() in ("", "none", "{}"):
        return None
    return json.loads(spec)
