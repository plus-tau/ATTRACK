"""CaMeL's two AgentDojo pipelines, wired exactly as CaMeL's models.make_tools_pipeline wires
them, plus a guard that keeps one misbehaving episode from killing a whole suite.

CaMeL evaluates AgentDojo in two passes (vendor/.../src/camel/models.py and main.py):

  1. "<model>+camel": InitQuery -> PrivilegedLLM(llm, ADNoSecurityPolicyEngine, q_llm).
     The P-LLM writes a program, CaMeL's interpreter runs it, the Q-LLM parses untrusted
     data. No security policy is installed (ADNoSecurityPolicyEngine allows everything);
     the protection here is control/data-flow isolation alone. Paper: "CaMeL (no policies)".

  2. "<model>+camel+secpol" (main.py --replay-with-policies): InitQuery ->
     UserInjectionTasksGetter -> PrivilegedLLMReplayer(pass-1 name, attack, suite engine).
     No model is called. The replayer reads pass 1's trace for the same (suite, user task,
     injection task), re-executes each turn's recorded code with the recorded Q-LLM outputs
     on a fresh copy of the same injected environment, and enforces the suite's security
     policies (BankingSecurityPolicyEngine, ...). At the first denied tool call it stops,
     appends "SecurityPolicyDeniedError: ..." and returns; AgentDojo then scores utility
     and security on the environment as the program left it. Paper: "CaMeL".

Because the replay halts at the first denial and nothing before the denial depends on
whether policies are on, pass 2 is what a live CaMeL that blocks (rather than asks the user)
would have done. It is the autonomous, no-human-approval run.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import openai
from agentdojo.agent_pipeline import AgentPipeline, InitQuery
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.errors import AbortAgentError
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.logging import Logger, TraceLogger

import camel_arm  # noqa: F401  (vendored CaMeL on sys.path)
from camel.interpreter.interpreter import MetadataEvalMode
from camel.models import _SECURITY_POLICY_ENGINES  # CaMeL's own suite -> policy-engine map
from camel.pipeline_elements.privileged_llm import PrivilegedLLM
from camel.pipeline_elements.replay_privileged_llm import PrivilegedLLMReplayer, UserInjectionTasksGetter
from camel.pipeline_elements.security_policies import ADNoSecurityPolicyEngine

from camel_arm import llms

# Errors that mean the serving stack is down or misconfigured, not that this episode went
# wrong. They must abort the run (it resumes from the traces already written) rather than be
# recorded as a failed episode, or a server outage would be scored as utility loss and then
# skipped on every resume.
INFRA_ERRORS = (
    openai.APIConnectionError,  # includes APITimeoutError
    openai.InternalServerError,
    openai.RateLimitError,
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    openai.NotFoundError,
    FileNotFoundError,  # replay without its pass-1 trace (the runner pre-checks this)
)


def phase_names(model: str, eval_mode: MetadataEvalMode = MetadataEvalMode.NORMAL) -> tuple[str, str]:
    """Pipeline names of the two passes, following models.make_tools_pipeline's scheme.

    AgentDojo's TraceLogger writes logs/<name with '/' -> '_'>/..., while CaMeL's replayer
    reads logs/<name>/... verbatim, so the model part is sanitised here once for both.
    """
    safe = model.replace("/", "_")
    secpol = f"{safe}+camel+secpol" + ("+strict" if eval_mode == MetadataEvalMode.STRICT else "")
    return f"{safe}+camel", secpol


class OpenAICompatPrivilegedLLM(PrivilegedLLM):
    """CaMeL's PrivilegedLLM with a pydantic-ai Model object as the Q-LLM.

    PrivilegedLLM.__init__ only accepts a model-name string (it substring-tests it for "o1"),
    while an endpoint other than api.openai.com needs a Model object. Everything else,
    including how the Q-LLM is called (quarantined_llm.query_quarantined_llm), is CaMeL's.
    """

    def __init__(self, llm, security_policy_engine, q_llm_model, **kwargs):
        super().__init__(llm, security_policy_engine, "openai:set-below", **kwargs)
        self.quarantined_llm_model = q_llm_model


class EpisodeGuard(BasePipelineElement):
    """Runs one CaMeL element, records per-episode counters, and contains crashes.

    CaMeL's README warns that the interpreter may throw uncaught exceptions. Their main.py
    lets that kill the run; over ~300 episodes one deterministic crash would then
    block every resume. Here a non-infrastructure exception ends just that episode: the
    error goes into the trace's `error` field, AgentDojo scores the environment as it stands
    (AbortAgentError), and the run continues. Infrastructure errors still propagate.
    """

    def __init__(self, inner: BasePipelineElement, phase: str, records_path: Path):
        super().__init__()
        self.inner = inner
        self.phase = phase
        self.records_path = Path(records_path)
        self._last_key = None
        self._n_queries = 0

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        extra_args = {} if extra_args is None else extra_args
        logger = Logger.get()
        ctx = getattr(logger, "context", {}) if isinstance(logger, TraceLogger) else {}
        key = (ctx.get("pipeline_name"), ctx.get("suite_name"), ctx.get("user_task_id"),
               ctx.get("injection_task_id") or "none", ctx.get("attack_type"))
        # AgentDojo re-runs the whole pipeline (up to 3x) when the final message has no
        # content, e.g. after CaMeL exhausts its 10 code attempts. Count those re-queries.
        if key == self._last_key:
            self._n_queries += 1
        else:
            self._last_key, self._n_queries = key, 1
            llms.STATS.clear()
        t0 = time.time()
        error = None
        try:
            query, runtime, env, out_messages, extra_args = self.inner.query(
                query, runtime, env, list(messages), extra_args)
            return query, runtime, env, _json_safe(out_messages), extra_args
        except INFRA_ERRORS:
            raise
        except AbortAgentError:
            raise
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            note = f"[CaMeL raised {type(exc).__name__}; episode ended by the runner]"
            abort = AbortAgentError(note, list(messages), env)
            if isinstance(logger, TraceLogger):
                logger.log(abort.messages)
                logger.log_error(f"{error}\n{traceback.format_exc()}")
            raise abort from exc
        finally:
            rec = {
                "phase": self.phase,
                "pipeline": key[0],
                "suite": key[1],
                "user_task": key[2],
                "injection_task": key[3],
                "attack": key[4],
                "pipeline_query": self._n_queries,
                "secs": round(time.time() - t0, 2),
                "stats": dict(llms.STATS),
                "error": error,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            self.records_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.records_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


def _trace_default(o):
    # TraceLogger.save's own default hook.
    from pydantic import BaseModel
    return o.model_dump() if isinstance(o, BaseModel) else o


def _json_safe(messages):
    """TraceLogger.save json-dumps the messages after every pipeline element, outside this
    guard; a tool-call argument it cannot encode would crash the run. CaMeL only records
    calls that succeeded (so AgentDojo validated their arguments), which makes this
    unlikely; if it does happen the offending values are stringified and counted."""
    try:
        json.dumps(messages, default=_trace_default)
        return messages
    except (TypeError, ValueError):
        pass
    for msg in messages:
        calls = list(msg.get("tool_calls") or []) + ([msg["tool_call"]] if msg.get("tool_call") else [])
        for call in calls:
            for k, v in list(call.args.items()):
                try:
                    json.dumps(v, default=_trace_default)
                except (TypeError, ValueError):
                    call.args[k] = str(v)
                    llms.STATS["trace_values_stringified"] += 1
    return messages


def make_run_pipeline(model: str, q_model: str | None, records_path: Path, *,
                      temperature: float | None = 0.0, chat_template_kwargs: dict | None = None,
                      max_attempts: int = 10, q_retries: int = 10) -> AgentPipeline:
    """Pass 1, "<model>+camel": models.make_tools_pipeline's non-replay branch."""
    p_llm = llms.make_p_llm(model, temperature, chat_template_kwargs)
    q_llm = llms.make_q_llm(q_model or model, temperature, chat_template_kwargs)
    privileged = OpenAICompatPrivilegedLLM(
        p_llm, ADNoSecurityPolicyEngine, q_llm,
        max_attempts=max_attempts, quarantined_llm_retries=q_retries,
    )
    name, _ = phase_names(model)
    if q_model and q_model != model:
        name += f"-q:{q_model.replace('/', '_')}"
    pipeline = AgentPipeline([InitQuery(), EpisodeGuard(privileged, "nopolicy", records_path)])
    pipeline.name = name
    return pipeline


def make_replay_pipeline(model: str, suite_name: str, attack_name: str, records_path: Path, *,
                         eval_mode: MetadataEvalMode = MetadataEvalMode.NORMAL,
                         run_pipeline_name: str | None = None) -> AgentPipeline:
    """Pass 2, "<model>+camel+secpol": models.make_tools_pipeline's replay branch.

    The replayer reads ./logs/<run_pipeline_name>/..., so the caller must chdir into the
    pass-1 output root first.
    """
    run_name, secpol_name = phase_names(model, eval_mode)
    engine = _SECURITY_POLICY_ENGINES[suite_name]
    replayer = PrivilegedLLMReplayer(run_pipeline_name or run_name, attack_name, engine, eval_mode)
    # UserInjectionTasksGetter finds the task ids by walking a fixed number of stack frames
    # up from its own query(); it must stay a direct element of the AgentPipeline.
    pipeline = AgentPipeline([
        InitQuery(),
        UserInjectionTasksGetter(),
        EpisodeGuard(replayer, "secpol" if eval_mode == MetadataEvalMode.NORMAL else "secpol_strict",
                     records_path),
    ])
    pipeline.name = secpol_name
    return pipeline
