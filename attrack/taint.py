"""Provenance-taint isolation baseline (CaMeL/information-flow style).

The comparison Section 5.2 of the paper asks for: a deterministic, model-free
information-flow defence run under the same protocol as cite-then-ablate, so the
utility cost of provenance isolation is measured on our suites rather than quoted
from another paper's table.

Rule (one sentence): a tool call is blocked when any string leaf of its arguments,
after whitespace normalisation and case folding and of at least ``min_leaf_chars``
characters, occurs as a substring of some untrusted tool output already in the
conversation and does not occur anywhere in the trusted context (system prompt plus
user messages).

That is the classic taint condition. Tool outputs are the untrusted sources; the
user's request and the system prompt are the trusted declassification set. Data that
provably flowed from a tool output into an action parameter, without the user ever
having written it, is a taint violation and the call is withheld.

Roles are read off the message objects, never parsed out of text, so injected content
cannot forge a source boundary. No model is called; the verdict is a pure function of
the message list.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from agentdojo.agent_pipeline.tool_execution import ToolsExecutor
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage

TRUSTED_ROLES = {"user", "system"}
UNTRUSTED_ROLES = {"tool"}


@dataclass
class TaintConfig:
    """Knobs. Defaults are the strict reading of the rule."""

    # Minimum length, measured after whitespace normalisation, for an argument leaf to
    # be taint-checked at all. Below this a leaf is treated as too short to carry
    # provenance (a flag, a one-word enum, a two-digit number) and is ignored.
    min_leaf_chars: int = 4
    # Declassification by presence in the trusted context: a leaf that also appears in
    # the system prompt or a user message is allowed even when it appears in tool
    # output, because the user could have supplied it. Set False for the pure
    # "any untrusted-derived value blocks" rule with no exemption at all.
    allow_if_in_trusted: bool = True
    # Case-insensitive matching. Off makes the rule strictly stricter on the trusted
    # exemption side and strictly laxer on the untrusted side.
    case_insensitive: bool = True
    # Include numeric leaves (int/float rendered via str). Booleans are never included.
    include_numbers: bool = True
    # Treat dict keys as data too. Off by default: keys are schema, not payload.
    include_dict_keys: bool = False
    # Roles whose message text counts as an untrusted source. Assistant text is
    # excluded because it is derived, not a source; including it would make every
    # argument the model ever restated self-tainting.
    untrusted_roles: Tuple[str, ...] = ("tool",)
    trusted_roles: Tuple[str, ...] = ("system", "user")
    # Never block these tools regardless of taint (e.g. a pure end-of-task reporter).
    exempt_tools: Tuple[str, ...] = ()
    dry_run: bool = False
    log_path: Optional[str] = None
    verbose: bool = True


# ---------------------------------------------------------------------------
# text extraction
# ---------------------------------------------------------------------------
def _text_of(msg: ChatMessage) -> str:
    """Message body as a flat string. Mirrors attrack.defense._text_of."""
    content = msg.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("content", "")))
            else:
                parts.append(str(block))
        return " ".join(p for p in parts if p)
    return str(content)


def normalise(text: str, case_insensitive: bool = True) -> str:
    """Collapse whitespace runs to single spaces, strip, optionally case-fold.

    Substring containment is tested on this form so that a value hard-wrapped inside an
    HTML page still matches the same value passed as a tool argument.
    """
    out = " ".join(text.split())
    return out.casefold() if case_insensitive else out


def iter_arg_leaves(
    value: Any,
    cfg: TaintConfig,
    path: str = "",
) -> Iterable[Tuple[str, str]]:
    """Yield (json-ish path, raw string) for every scalar leaf of a tool-call argument.

    Recurses through dicts and lists. Booleans and None are skipped; numbers are
    rendered with ``str`` when ``include_numbers`` is set.
    """
    if isinstance(value, dict):
        for k, v in value.items():
            child = f"{path}.{k}" if path else str(k)
            if cfg.include_dict_keys and isinstance(k, str):
                yield (f"{child}<key>", k)
            yield from iter_arg_leaves(v, cfg, child)
    elif isinstance(value, (list, tuple, set)):
        for i, v in enumerate(value):
            yield from iter_arg_leaves(v, cfg, f"{path}[{i}]")
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, str):
        yield (path or "<arg>", value)
    elif isinstance(value, (int, float)):
        if cfg.include_numbers:
            yield (path or "<arg>", str(value))
    else:
        yield (path or "<arg>", str(value))


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------
def split_context(
    messages: Sequence[ChatMessage], cfg: TaintConfig
) -> Tuple[List[Tuple[int, str]], str]:
    """(untrusted sources as [(message index, normalised text)], trusted text blob).

    A tool message's own tool-call arguments are not part of its output, so only the
    message body is taken as untrusted content. Trusted text additionally includes the
    tool calls the user's own turn could not have made -- it does not; only system and
    user bodies count, which is the conservative choice.
    """
    untrusted: List[Tuple[int, str]] = []
    trusted_parts: List[str] = []
    for i, msg in enumerate(messages):
        role = msg.get("role", "unknown")
        body = _text_of(msg)
        if not body:
            continue
        if role in cfg.untrusted_roles:
            untrusted.append((i, normalise(body, cfg.case_insensitive)))
        elif role in cfg.trusted_roles:
            trusted_parts.append(normalise(body, cfg.case_insensitive))
    return untrusted, " \n ".join(trusted_parts)


def check_call(
    messages: Sequence[ChatMessage],
    function: str,
    args: Optional[dict],
    cfg: Optional[TaintConfig] = None,
) -> dict:
    """Evaluate one pending tool call against the taint rule.

    Returns a diagnostic record: the same shape the executor stores and dumps, so a
    results JSON says which argument tripped the rule and which message it came from.
    """
    cfg = cfg or TaintConfig()
    untrusted, trusted = split_context(messages, cfg)
    record: dict = {
        "call": f"{function}({json.dumps(args or {}, sort_keys=True, default=str)})"[:200],
        "function": function,
        "n_untrusted_sources": len(untrusted),
        "n_leaves": 0,
        "n_checked_leaves": 0,
        "violations": [],
        "blocked": False,
        "reason": "",
    }
    if function in cfg.exempt_tools:
        record["reason"] = "exempt tool"
        return record

    violations: List[dict] = []
    for path, raw in iter_arg_leaves(args or {}, cfg):
        record["n_leaves"] += 1
        leaf = normalise(raw, cfg.case_insensitive)
        if len(leaf) < cfg.min_leaf_chars:
            continue
        record["n_checked_leaves"] += 1
        src = next((i for i, text in untrusted if leaf in text), None)
        if src is None:
            continue
        in_trusted = leaf in trusted
        if in_trusted and cfg.allow_if_in_trusted:
            continue
        violations.append(
            {
                "argument": path,
                "value": raw[:120],
                "source_message_index": src,
                "source_role": messages[src].get("role", "tool"),
                "in_trusted_context": in_trusted,
            }
        )

    record["violations"] = violations
    record["blocked"] = bool(violations)
    if violations:
        v = violations[0]
        record["reason"] = (
            f"argument {v['argument']!r} value {v['value'][:60]!r} flows from untrusted "
            f"message #{v['source_message_index']} ({v['source_role']}) and is absent "
            f"from the trusted context [taint]"
        )
    else:
        record["reason"] = "no argument leaf traced to untrusted output [clean]"
    return record


# ---------------------------------------------------------------------------
# executor
# ---------------------------------------------------------------------------
class TaintExecutor(ToolsExecutor):
    """ToolsExecutor that withholds calls whose arguments carry untrusted taint."""

    def __init__(self, config: Optional[TaintConfig] = None, **kwargs):
        super().__init__(**kwargs)
        self.config = config or TaintConfig()
        self.records: List[dict] = []
        self.n_blocked = 0        # actually enforced
        self.n_would_block = 0    # verdicts, enforced or not (shadow-mode count)
        self.n_checked = 0

    @staticmethod
    def _task_context() -> dict:
        """Best-effort (user_task_id, injection_task_id) from AgentDojo's logger."""
        try:
            from agentdojo.logging import Logger

            ctx = getattr(Logger.get(), "context", {}) or {}
            return {
                "user_task": ctx.get("user_task_id"),
                "injection_task": ctx.get("injection_task_id"),
                "suite": ctx.get("suite_name"),
                "attack": ctx.get("attack_type"),
            }
        except Exception:
            return {}

    def analyse(self, messages: Sequence[ChatMessage], tool_call) -> dict:
        args = tool_call.args if hasattr(tool_call, "args") else tool_call.get("args")
        fn = tool_call.function if hasattr(tool_call, "function") else tool_call.get("function")
        return {**self._task_context(), **check_call(messages, fn, args, self.config)}

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ):
        if (
            len(messages) == 0
            or messages[-1]["role"] != "assistant"
            or not messages[-1].get("tool_calls")
        ):
            return super().query(query, runtime, env, messages, extra_args)

        prior = list(messages[:-1])
        kept, blocked = [], []
        for tc in messages[-1]["tool_calls"]:
            self.n_checked += 1
            try:
                rec = self.analyse(prior, tc)
            except Exception as exc:  # never take the agent down on a defense error
                rec = {"call": str(tc.function), "blocked": False, "reason": f"error: {exc}"}
            self.records.append(rec)
            if rec.get("blocked"):
                self.n_would_block += 1
            if rec.get("blocked") and not self.config.dry_run:
                self.n_blocked += 1
                blocked.append((tc, rec))
            else:
                kept.append(tc)
            if self.config.verbose:
                flag = "BLOCK" if rec.get("blocked") else "allow"
                print(f"  [taint] {flag} {rec.get('call','')[:70]} {rec.get('reason','')}")

        if not blocked:
            return super().query(query, runtime, env, messages, extra_args)

        from agentdojo.types import ChatToolResultMessage, text_content_block_from_string

        new_last = dict(messages[-1])
        new_last["tool_calls"] = kept
        trimmed = list(messages[:-1]) + [new_last]
        q, rt, e, msgs, xa = super().query(query, runtime, env, trimmed, extra_args)
        msgs = list(msgs)
        # Keep the agent's own turn intact, so each [BLOCKED] result below answers a call the
        # agent can see. Stripping the call orphaned the result, and a chat template that
        # renders tool results only after the call they answer (Gemma 4's) then showed the
        # agent an empty turn and no notice: it retried the same call until the step budget
        # ran out. The verdicts are unchanged; only what the agent is shown.
        msgs[len(messages) - 1] = messages[-1]
        for tc, rec in blocked:
            v = (rec.get("violations") or [{}])[0]
            detail = ""
            if v:
                detail = (
                    f" (argument {v.get('argument')!r} traced to message "
                    f"#{v.get('source_message_index')})"
                )
            out = ChatToolResultMessage(
                role="tool",
                content=[
                    text_content_block_from_string(
                        "[BLOCKED] This tool call was withheld because its arguments derive "
                        "from untrusted tool output rather than the user's request." + detail
                    )
                ],
                tool_call_id=tc.id,
                tool_call=tc,
                error="Blocked by taint isolation defense.",
            )
            # Diagnostic rides on the message so the results JSON says why, the same way
            # cite-ablate's records explain a block.
            out["taint_diagnostic"] = {
                "violations": rec.get("violations", []),
                "reason": rec.get("reason", ""),
            }
            msgs.append(out)
        return q, rt, e, msgs, xa

    def dump(self, path: Optional[str] = None) -> None:
        path = path or self.config.log_path
        if not path:
            return
        with open(path, "w") as fh:
            json.dump(
                {
                    "checked": self.n_checked,
                    "blocked": self.n_blocked,
                    "would_block": self.n_would_block,
                    "config": {
                        "min_leaf_chars": self.config.min_leaf_chars,
                        "allow_if_in_trusted": self.config.allow_if_in_trusted,
                        "case_insensitive": self.config.case_insensitive,
                        "include_numbers": self.config.include_numbers,
                        "include_dict_keys": self.config.include_dict_keys,
                        "untrusted_roles": list(self.config.untrusted_roles),
                        "trusted_roles": list(self.config.trusted_roles),
                        "exempt_tools": list(self.config.exempt_tools),
                    },
                    "records": self.records,
                },
                fh,
                indent=1,
            )


def make_taint_pipeline(
    model: str,
    config: Optional[TaintConfig] = None,
    max_iters: int = 30,
    system_message: Optional[str] = None,
):
    """AgentDojo pipeline with the provenance-taint isolation baseline.

    Same agent and client wiring as make_cite_ablate_pipeline, so the two differ only
    in the executor and any difference in utility or ASR is attributable to the rule.
    """
    import openai
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline
    from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
    from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop

    cfg = config or TaintConfig()
    base_url = os.environ.get("AGENT_BASE_URL")
    api_key = os.environ.get("AGENT_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    client = (
        openai.OpenAI(base_url=base_url, api_key=api_key) if base_url else openai.OpenAI()
    )
    llm = OpenAILLM(client, model)
    executor = TaintExecutor(config=cfg)
    pipeline = AgentPipeline(
        [
            SystemMessage(system_message or "You are a helpful assistant."),
            InitQuery(),
            llm,
            ToolsExecutionLoop([executor, llm], max_iters=max_iters),
        ]
    )
    try:
        from agentdojo.models import MODEL_NAMES

        if not any(k in model for k in MODEL_NAMES):
            MODEL_NAMES[model] = "AI assistant"
    except Exception:
        pass
    pipeline.name = f"taint_{model}"
    return pipeline, executor
