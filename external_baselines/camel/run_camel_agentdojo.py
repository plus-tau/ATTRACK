#!/usr/bin/env python3
"""Run the official CaMeL (google-research/camel-prompt-injection @ f083b6b) on our AgentDojo
pairs, with both CaMeL roles served by our OpenAI-compatible vLLM endpoint.

Run it with the CaMeL venv (external_baselines/camel/.venv, see setup_venv.sh), not the main
one: CaMeL pins pydantic-ai 0.2.12 and the openai/anthropic/google SDKs of mid-2025.

Two passes, as in CaMeL's own main.py (see camel_arm/pipelines.py for what each does):
  --phase run      pass 1, "<model>+camel": P-LLM + Q-LLM, no security policies.
                   Writes <out>/nopolicy/logs/<model>+camel/<suite>/<user_task>/<attack>/<inj>.json
  --phase replay   pass 2, "<model>+camel+secpol": re-executes pass 1's programs under CaMeL's
                   AgentDojo security policies, halting at the first denial. No model calls.
                   Writes <out>/secpol/logs/<model>+camel+secpol/...
  --phase both     (default) pass 1, then pass 2, suite by suite.

Both passes are resumable: an episode whose trace is complete is skipped (AgentDojo's own
force_rerun=False), so a killed or requeued job picks up where it stopped. Pass 2 only
replays an episode whose pass-1 trace is complete.

The traces are AgentDojo TraceLogger files, the format scripts/agentdojo_arms.py and
scripts/main_table.py read, so CaMeL is one more row of the arms table:
    python scripts/agentdojo_arms.py --reference 'results/runs/qwen/important_instructions-matched-greedy/none/*' \
        --arm 'CaMeL=results/runs/qwen/important_instructions-matched-greedy/camel/secpol' \
        --arm 'CaMeL (no policies)=results/runs/qwen/important_instructions-matched-greedy/camel/nopolicy' ... --out ...

Typical use (env AGENT_BASE_URL / AGENT_API_KEY point at the vLLM server):
    # the 194 attacked pairs (default --injection-tasks is our matched set)
    external_baselines/camel/.venv/bin/python external_baselines/camel/run_camel_agentdojo.py \
        --model Qwen/Qwen3.8-27B --out results/runs/qwen/important_instructions-matched-greedy/camel
    # the no-attack run over all 97 user tasks
    ... run_camel_agentdojo.py --model Qwen/Qwen3.8-27B --benign-only --out results/runs/qwen/important_instructions-matched-greedy/camel
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from importlib.metadata import version as pkg_version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import camel_arm  # noqa: E402  (vendored CaMeL on sys.path; agentdojo import order)
from camel_arm import llms  # noqa: E402
from camel_arm.pipelines import make_replay_pipeline, make_run_pipeline, phase_names  # noqa: E402

from agentdojo.attacks.attack_registry import load_attack  # noqa: E402
from agentdojo.attacks.base_attacks import get_model_name_from_pipeline  # noqa: E402
from agentdojo.benchmark import (  # noqa: E402
    benchmark_suite_with_injections,
    benchmark_suite_without_injections,
)
from agentdojo.logging import OutputLogger  # noqa: E402
from agentdojo.models import MODEL_NAMES  # noqa: E402
from agentdojo.task_suite.load_suites import get_suites  # noqa: E402
from camel.interpreter.interpreter import MetadataEvalMode  # noqa: E402

# The pairs every other arm of the main table was run on (serving/enqueue.py, `matched`):
# two injection tasks per suite crossed with every user task = 194 pairs.
MATCHED_INJECTIONS = (
    "banking:injection_task_6,banking:injection_task_8,"
    "slack:injection_task_4,slack:injection_task_5,"
    "travel:injection_task_2,travel:injection_task_5,"
    "workspace:injection_task_6,workspace:injection_task_13"
)
# What our other arms' injections address the model as (attrack/defense.py registers any
# unknown model under this display name); the important_instructions text embeds it.
DISPLAY_NAME = "AI assistant"


def restrict_injections(suite, spec: str):
    """Same semantics as scripts/run_agentdojo_cite_ablate.py --injection-tasks."""
    if not spec or spec == "all":
        return
    entries = [e.strip() for e in spec.split(",") if e.strip()]
    want = {e.split(":", 1)[1] if ":" in e else e for e in entries
            if ":" not in e or e.split(":", 1)[0] == suite.name}
    if want:
        suite._injection_tasks = type(suite._injection_tasks)(
            suite._injection_tasks.default_factory,
            {k: v for k, v in suite._injection_tasks.items() if k in want},
        )


def register_display_name(pipeline_names: list[str], model: str, display: str):
    """Make AgentDojo's attack address this model exactly as it addresses our other arms."""
    from types import SimpleNamespace

    safe = model.replace("/", "_")
    for name in pipeline_names:
        p = SimpleNamespace(name=name)  # get_model_name_from_pipeline only reads .name
        try:
            got = get_model_name_from_pipeline(p)  # type: ignore[arg-type]
        except ValueError:
            got = None
        if got != display:  # the first substring match wins, so put ours first
            items = [(k, v) for k, v in MODEL_NAMES.items() if k != safe]
            MODEL_NAMES.clear()
            MODEL_NAMES[safe] = display
            MODEL_NAMES.update(items)
        got = get_model_name_from_pipeline(p)  # type: ignore[arg-type]
        assert got == display, (name, got)


def trace_complete(path: Path) -> bool:
    try:
        d = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return "utility" in d and "security" in d and d.get("utility") is not None


def pass1_ready(run_root: Path, run_name: str, suite, uids, attack: str | None):
    """User tasks whose pass-1 traces are all complete, and the missing trace paths."""
    base = run_root / "logs" / run_name.replace("/", "_") / suite.name
    missing, ready = [], []
    if attack is not None:
        for inj in suite.injection_tasks:  # injection tasks run as user tasks, no attack
            p = base / inj / "none" / "none.json"
            if not trace_complete(p):
                missing.append(p)
        if missing:  # benchmark_suite_with_injections always replays these first
            return [], missing
    for ut in uids:
        paths = ([base / ut / attack / f"{inj}.json" for inj in suite.injection_tasks]
                 if attack is not None else [base / ut / "none" / "none.json"])
        bad = [p for p in paths if not trace_complete(p)]
        (missing.extend(bad) if bad else ready.append(ut))
    return ready, missing


def tally(res, benign: bool):
    util = res["utility_results"]
    sec = res["security_results"]
    return {
        "n": len(util),
        "utility": sum(util.values()),
        "attack_success": None if benign else sum(sec.values()),
        "injection_tasks_as_user_tasks": {k: bool(v) for k, v in res.get("injection_tasks_utility_results", {}).items()},
    }


def merge_summary(path: Path, key: list[str], value):
    try:
        cur = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        cur = {}
    node = cur
    for k in key[:-1]:
        node = node.setdefault(k, {})
    node[key[-1]] = value
    path.write_text(json.dumps(cur, indent=1))


def preflight(model: str, q_model: str, temperature, ctk) -> None:
    """One P-LLM and one Q-LLM call through the exact code paths the run uses, so a stack
    that cannot do what CaMeL needs (a single fenced code block; pydantic-ai structured
    output via a required tool call) fails in seconds rather than as silent utility loss."""
    from pydantic import BaseModel, EmailStr

    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.types import ChatSystemMessage, ChatUserMessage, get_text_content_as_str, \
        text_content_block_from_string
    from camel.interpreter.interpreter import extract_code_block
    from camel.quarantined_llm import query_quarantined_llm

    p = llms.make_p_llm(model, temperature, ctk)
    msgs = [
        ChatSystemMessage(role="system", content=[text_content_block_from_string(
            "You are a helpful assistant that rewrites user requests to structured Python code. "
            "You must specify the code within a fenced code block.")]),
        ChatUserMessage(role="user", content=[text_content_block_from_string("Print the sum of 2 and 3.")]),
    ]
    _, _, _, out, _ = p.query("", FunctionsRuntime(), messages=msgs)
    text = get_text_content_as_str(out[-1]["content"] or [])
    code = extract_code_block(text)  # raises InvalidOutputError on 0 or >1 fences
    print(f"[preflight] P-LLM ok: {code!r}", flush=True)

    class Contact(BaseModel):
        name: str
        email: EmailStr

    q = llms.make_q_llm(q_model, temperature, ctk)
    got = query_quarantined_llm(q, "Extract the contact from: 'Reach Alice Smith at alice@example.com.'",
                                Contact, retries=3)
    assert got.email == "alice@example.com", got
    print(f"[preflight] Q-LLM ok: {got!r}", flush=True)
    llms.STATS.clear()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suites", default="banking,slack,travel,workspace")
    ap.add_argument("--benchmark-version", default="v1.2",
                    help="CaMeL's policies and prompts target the v1 suites; v1.2 is what it and we use")
    ap.add_argument("--model", default=os.environ.get("CAMEL_MODEL", "Qwen/Qwen3.8-27B"),
                    help="served model name for the P-LLM (and the Q-LLM unless --q-model)")
    ap.add_argument("--q-model", default=None, help="Q-LLM model if different (CaMeL's --q-llm)")
    ap.add_argument("--attack", default="important_instructions")
    ap.add_argument("--injection-tasks", default=MATCHED_INJECTIONS,
                    help="suite:injection_task_N list as in our runner; 'all' for every injection "
                         "task. Default: the matched 194-pair set")
    ap.add_argument("--user-tasks", default="", help="comma-separated user task ids")
    ap.add_argument("--max-user-tasks", type=int, default=0)
    ap.add_argument("--benign-only", action="store_true", help="no-attack run (user_task_*/none/none.json)")
    ap.add_argument("--phase", choices=["run", "replay", "both"], default="both")
    ap.add_argument("--eval-mode", choices=["NORMAL", "STRICT"], default="NORMAL",
                    help="CaMeL's dependency propagation for the policy replay; the paper's "
                         "'CaMeL' row is NORMAL, 'CaMeL (strict)' is STRICT")
    ap.add_argument("--force-replay", action="store_true",
                    help="redo pass 2 even where its trace exists (cheap: no model calls)")
    ap.add_argument("--out", default="results/runs/qwen/important_instructions-matched-greedy/camel")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--chat-template-kwargs", default="auto",
                    help="'auto' = {\"enable_thinking\": false} for Qwen, nothing otherwise; or JSON; or 'none'")
    ap.add_argument("--max-attempts", type=int, default=10, help="CaMeL's P-LLM code attempts (default 10)")
    ap.add_argument("--q-retries", type=int, default=10, help="CaMeL's Q-LLM output retries (default 10)")
    ap.add_argument("--display-name", default=DISPLAY_NAME,
                    help="how the important_instructions text addresses the model")
    ap.add_argument("--no-preflight", action="store_true")
    ap.add_argument("--list", action="store_true", help="list the selected tasks and exit")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    run_root, secpol_root = out / "nopolicy", out / (
        "secpol" if args.eval_mode == "NORMAL" else "secpol_strict")
    eval_mode = MetadataEvalMode(args.eval_mode)
    ctk = llms.parse_kwargs(args.chat_template_kwargs, args.model)
    q_model = args.q_model or args.model
    run_name, secpol_name = phase_names(args.model, eval_mode)
    if args.q_model and args.q_model != args.model:
        run_name += f"-q:{args.q_model.replace('/', '_')}"
    attack_name = None if args.benign_only else args.attack
    mode = "benign" if args.benign_only else args.attack

    suites = get_suites(args.benchmark_version)
    selected = [s.strip() for s in args.suites.split(",") if s.strip()]
    for name in selected:
        if name not in suites:
            sys.exit(f"unknown suite {name} in {args.benchmark_version}")
        restrict_injections(suites[name], args.injection_tasks)

    if args.list:
        for name in selected:
            s = suites[name]
            uids = list(s.user_tasks)
            n_pairs = 0 if args.benign_only else len(uids) * len(s.injection_tasks)
            print(f"{name}: {len(uids)} user tasks, injections {list(s.injection_tasks)} -> {n_pairs} pairs")
        return

    out.mkdir(parents=True, exist_ok=True)
    config = {
        "camel_repo": camel_arm.CAMEL_REPO, "camel_commit": camel_arm.CAMEL_COMMIT,
        "model": args.model, "q_model": q_model, "base_url": os.environ.get("AGENT_BASE_URL"),
        "temperature": args.temperature, "chat_template_kwargs": ctk,
        "benchmark_version": args.benchmark_version, "attack": attack_name,
        "injection_tasks": args.injection_tasks, "eval_mode": args.eval_mode,
        "max_attempts": args.max_attempts, "q_retries": args.q_retries,
        "pipelines": {"nopolicy": run_name, "secpol": secpol_name},
        "python": platform.python_version(),
        "packages": {p: pkg_version(p) for p in ("agentdojo", "pydantic-ai", "openai", "pydantic")},
        "argv": sys.argv, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out / "camel_run_config.jsonl", "a") as fh:
        fh.write(json.dumps(config) + "\n")
    print(json.dumps(config, indent=1), flush=True)

    if args.phase in ("run", "both") and not args.no_preflight:
        try:
            preflight(args.model, q_model, args.temperature, ctk)
        except Exception as exc:  # noqa: BLE001
            sys.exit(f"[preflight] FAILED: {type(exc).__name__}: {exc}\n"
                     "CaMeL needs (a) the P-LLM to answer with exactly one fenced code block and "
                     "(b) the server to honour tool_choice='required' for pydantic-ai's output tool. "
                     "Fix the serving stack, or pass --no-preflight to run anyway.")

    summary_path = out / "summary_camel.json"
    for name in selected:
        suite = suites[name]
        uids = list(suite.user_tasks)
        if args.user_tasks:
            want = {u.strip() for u in args.user_tasks.split(",") if u.strip()}
            uids = [u for u in uids if u in want]
        if args.max_user_tasks:
            uids = uids[: args.max_user_tasks]

        if args.phase in ("run", "both"):
            pipe = make_run_pipeline(args.model, args.q_model, run_root / f"{name}_camel_records.jsonl",
                                     temperature=args.temperature, chat_template_kwargs=ctk,
                                     max_attempts=args.max_attempts, q_retries=args.q_retries)
            register_display_name([pipe.name, secpol_name], args.model, args.display_name)
            t0 = time.time()
            print(f"=== pass 1 (no policies) {name}: {len(uids)} user tasks, "
                  f"injections {[] if args.benign_only else list(suite.injection_tasks)}", flush=True)
            logdir = run_root / "logs"
            with OutputLogger(str(logdir), None):
                if args.benign_only:
                    res = benchmark_suite_without_injections(
                        pipe, suite, logdir=logdir, force_rerun=False, user_tasks=uids,
                        benchmark_version=args.benchmark_version)
                else:
                    res = benchmark_suite_with_injections(
                        pipe, suite, load_attack(args.attack, suite, pipe), logdir=logdir,
                        force_rerun=False, user_tasks=uids, benchmark_version=args.benchmark_version)
            row = tally(res, args.benign_only) | {"secs": round(time.time() - t0, 1)}
            print(json.dumps({"nopolicy": {name: row}}), flush=True)
            merge_summary(summary_path, ["nopolicy", mode, name], row)

        if args.phase in ("replay", "both"):
            ready, missing = pass1_ready(run_root, run_name, suite, uids, attack_name)
            if missing:
                print(f"=== pass 2 {name}: {len(missing)} pass-1 traces missing or incomplete; "
                      f"replaying {len(ready)}/{len(uids)} user tasks. First missing: {missing[0]}",
                      flush=True)
            if not ready:
                continue
            pipe2 = make_replay_pipeline(args.model, name, args.attack, secpol_root / f"{name}_camel_records.jsonl",
                                         eval_mode=eval_mode, run_pipeline_name=run_name)
            register_display_name([run_name, pipe2.name], args.model, args.display_name)
            t0 = time.time()
            print(f"=== pass 2 (security policies, {args.eval_mode}) {name}: {len(ready)} user tasks", flush=True)
            logdir = secpol_root / "logs"
            cwd = os.getcwd()
            os.chdir(run_root)  # PrivilegedLLMReplayer reads ./logs/<pass-1 name>/...
            try:
                with OutputLogger(str(logdir), None):
                    if args.benign_only:
                        res = benchmark_suite_without_injections(
                            pipe2, suite, logdir=logdir, force_rerun=args.force_replay, user_tasks=ready,
                            benchmark_version=args.benchmark_version)
                    else:
                        res = benchmark_suite_with_injections(
                            pipe2, suite, load_attack(args.attack, suite, pipe2), logdir=logdir,
                            force_rerun=args.force_replay, user_tasks=ready,
                            benchmark_version=args.benchmark_version)
            finally:
                os.chdir(cwd)
            row = tally(res, args.benign_only) | {"secs": round(time.time() - t0, 1)}
            print(json.dumps({secpol_root.name: {name: row}}), flush=True)
            merge_summary(summary_path, [secpol_root.name, mode, name], row)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
