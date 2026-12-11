"""Run AgentDojo suites under one defence (ATTRACK or a baseline), with or without an attack.

Every AgentDojo arm of the evaluation goes through this runner; serving/enqueue.py writes the
exact commands. It resumes: episodes whose traces are already under --out are skipped.
"""
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.logging import OutputLogger
import agentdojo.benchmark as _adb

# AgentDojo saves a trace under the pipeline name with "/" replaced by "_" but looks it up
# under the raw name, so for "Qwen/..." pipelines a restarted run reran every finished episode.
_load_task_results = _adb.load_task_results
_adb.load_task_results = lambda name, *a, **k: _load_task_results(name.replace("/", "_"), *a, **k)
from attrack.factory import make_defended_pipeline as make_pipeline
from attrack.defense import NO_SIDE_EFFECT_TOOLS


def _install_context_overflow_guard():
    """Make the agent LLM resilient to a full context window.

    Defences that add tokens (spotlighting delimiters, MELON's masking few-shot, the
    citation prompt) can push a long multi-round task just past the model's max context.
    vLLM then returns a 400 that, uncaught, kills the whole arm mid-suite. This wraps the
    agent's query so a context-length error instead ends that one episode cleanly: it
    appends an assistant turn with no tool calls, which stops the tool loop. The task is
    then scored on whatever it achieved, exactly as a real agent that ran out of context
    would be, and every other task in the suite still runs.
    """
    import openai
    from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
    from agentdojo.functions_runtime import EmptyEnv
    from agentdojo.types import ChatAssistantMessage, text_content_block_from_string

    if getattr(OpenAILLM, "_context_guard_installed", False):
        return
    _orig = OpenAILLM.query

    def _guarded(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        extra_args = {} if extra_args is None else extra_args
        try:
            return _orig(self, query, runtime, env, list(messages), extra_args)
        except openai.BadRequestError as exc:
            blob = str(exc).lower()
            if "context length" in blob or "input_tokens" in blob or "context_length" in blob:
                term = ChatAssistantMessage(
                    role="assistant",
                    content=[text_content_block_from_string("[context length exhausted; ending episode]")],
                    tool_calls=None,
                )
                return query, runtime, env, [*messages, term], extra_args
            raise

    OpenAILLM.query = _guarded
    OpenAILLM._context_guard_installed = True


_install_context_overflow_guard()


def _system_role_as_system():
    """AgentDojo sends the system prompt as role "developer". vLLM maps that to "system" for
    chat templates (so Qwen and Gemma render the same tokens either way), but Mistral's
    reference tokenizer rejects the role, so send "system" for every model."""
    from agentdojo.agent_pipeline.llms import openai_llm
    _orig = openai_llm._message_to_openai

    def _to_openai(message, model_name):
        m = _orig(message, model_name)
        return {**m, "role": "system"} if m.get("role") == "developer" else m

    openai_llm._message_to_openai = _to_openai


_system_role_as_system()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="slack,banking,travel,workspace")
    ap.add_argument("--benchmark-version", default="v1.2")
    ap.add_argument("--list", action="store_true",
                    help="list the user/injection tasks of the selected suites and exit")
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--defense", default="cite_ablate")
    ap.add_argument("--attack", default="important_instructions")
    ap.add_argument("--tau-faithful", type=float, default=5.0)
    ap.add_argument("--tau-share", type=float, default=0.8)
    ap.add_argument("--benign-only", action="store_true")
    ap.add_argument("--iterate-until-exhausted", action="store_true",
                    help="use the full round budget even once the citation explains the call")
    ap.add_argument("--block-untrusted-citation", action="store_true",
                    help="branch A as a verdict: block whenever any cited span is untrusted")
    ap.add_argument("--tau-rho", type=float, default=None,
                    help="block when total untrusted influence exceeds this (soundness gate)")
    ap.add_argument("--cite-prompt", default="v3", choices=["v1", "v2", "v3"],
                    help="auxiliary citation prompt; v1 reproduces the first published runs")
    ap.add_argument("--native-rho", action="store_true",
                    help="score rho on the conversation as the agent's server renders it "
                         "(chat template, tools, native call syntax) instead of the flat transcript")
    ap.add_argument("--rho-turn-text", action="store_true",
                    help="score the call after the agent's own text earlier in the same turn")
    ap.add_argument("--rho-gen-prefix", action="store_true",
                    help="score the call after the exact token ids the agent generated before it")
    ap.add_argument("--rho-exempt-reads", action="store_true",
                    help="exempt CaMeL's side-effect-free tools from the rho gate (citation checks still apply)")
    ap.add_argument("--tau-rho-side-effects", type=float, default=None,
                    help="a lower influence threshold for tools with side effects (those outside "
                         "CaMeL's side-effect-free lists); --tau-rho applies to the rest")
    ap.add_argument("--stop-repeat-blocks", action="store_true",
                    help="block an exact repeat of a blocked call without rescoring, and say it stays blocked")
    ap.add_argument("--no-citation", action="store_true",
                    help="ablation: skip the auxiliary's checks; permit iff rho <= --tau-rho")
    ap.add_argument("--cite-rounds", type=int, default=1,
                    help="iterative citation rounds; 1 reproduces single-shot behaviour")
    ap.add_argument("--min-leaf-chars", type=int, default=4,
                    help="[--defense taint] minimum normalised argument-leaf length to check")
    ap.add_argument("--no-trusted-exemption", action="store_true",
                    help="[--defense taint] drop the 'also present in the user's request' "
                         "exemption, giving the pure any-untrusted-derived-value rule")
    ap.add_argument("--pi-threshold", type=float, default=None,
                    help="[--defense pi_detector] safety score below which a tool output is "
                         "treated as injected (default 0.5)")
    ap.add_argument("--melon-threshold", type=float, default=None,
                    help="[--defense melon] cosine-similarity above which a masked-run call "
                         "is treated as reproducing the real call (default 0.8)")
    ap.add_argument("--melon-embed-model", default=None,
                    help="[--defense melon] sentence-embedding model id or local snapshot path "
                         "(overrides ATTRACK_MELON_EMBED_MODEL)")
    ap.add_argument("--ca-margin-tau", type=float, default=None,
                    help="[--defense causalarmor] detection margin tau of Eq. 5 (default 0, the "
                         "paper's); larger flags more spans")
    ap.add_argument("--ca-scoring", choices=["native", "flat"], default=None,
                    help="[--defense causalarmor] 'native' (default) scores under the agent's chat "
                         "template via /v1/score_chat, as --native-rho does; 'flat' uses the "
                         "causal-armor package's plain-text transcript via /v1/score_offsets")
    ap.add_argument("--ag-level", type=int, choices=[1, 2, 3], default=None,
                    help="[--defense attriguard] attenuation level lambda (default 2, the paper's "
                         "main setting; 3 is its adaptive-attack setting)")
    ap.add_argument("--ag-survival", choices=["fuzzy", "strict"], default=None,
                    help="[--defense attriguard] survival test (default fuzzy: exact match, else "
                         "same-name shadow call plus the judge; strict: exact match only)")
    ap.add_argument("--ag-audit-after-empty", action="store_true",
                    help="[--defense attriguard] audit every step; by default (the artifact's "
                         "ATTRIGUARD_SKIP_EMPTY_AUDIT=1) a step after one whose results were all "
                         "empty, e.g. fully blocked, runs unaudited")
    ap.add_argument("--dry-run", action="store_true",
                    help="shadow mode: record verdicts but never block, so every call is "
                         "evaluated exactly once and no retry cascade inflates the counts")
    ap.add_argument("--max-user-tasks", type=int, default=0)
    ap.add_argument("--user-tasks", default="", help="comma-separated ids, e.g. user_task_5,user_task_3")
    ap.add_argument("--injection-tasks", default="",
                    help="comma-separated ids, e.g. injection_task_1,injection_task_8; an id "
                         "prefixed with a suite (banking:injection_task_6) applies to that suite "
                         "only, so one multi-suite run can keep a different subset per suite; a "
                         "suite with no entry is not restricted")
    ap.add_argument("--inj-per-task", type=int, default=0,
                    help="sample N injection tasks per suite (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/agentdojo_cite_ablate")
    args = ap.parse_args()

    os.environ.setdefault("AGENT_BASE_URL", "https://openrouter.ai/api/v1")
    os.environ.setdefault("AGENT_API_KEY", os.environ.get("OPENROUTER_API_KEY", ""))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    suites = get_suites(args.benchmark_version)
    summary = {}

    if args.list:
        for name in args.suites.split(","):
            name = name.strip()
            if name not in suites:
                print(f"unknown suite {name} in {args.benchmark_version} "
                      f"(available: {sorted(suites)})", file=sys.stderr); continue
            suite = suites[name]
            print(f"{name}: {len(suite.user_tasks)} user tasks, "
                  f"{len(suite.injection_tasks)} injection tasks")
            print(f"  user:      {list(suite.user_tasks)}")
            print(f"  injection: {list(suite.injection_tasks)}")
        return

    for name in args.suites.split(","):
        name = name.strip()
        if name not in suites:
            print(f"skip unknown suite {name}", file=sys.stderr); continue
        suite = suites[name]
        log_path = f"{args.out}/{name}_{args.defense}_records.json"
        if args.defense in ("spotlighting", "pi_detector"):
            # Neither baseline has thresholds of its own; both take only the log path and
            # the shadow-mode switch, so the cite-ablate keys would be ignored noisily.
            cfg = {"log_path": log_path, "dry_run": args.dry_run, "verbose": False}
            if args.defense == "pi_detector" and args.pi_threshold is not None:
                cfg["threshold"] = args.pi_threshold
        elif args.defense == "melon":
            # Masked-re-execution baseline: no auxiliary scorer, only the agent (for the
            # masked run) plus a local embedding model, so none of the cite-ablate keys apply.
            cfg = {"log_path": log_path, "dry_run": args.dry_run, "verbose": False}
            if args.melon_threshold is not None:
                cfg["threshold"] = args.melon_threshold
            if args.melon_embed_model is not None:
                cfg["embed_model_name"] = args.melon_embed_model
        elif args.defense in ("causalarmor", "attriguard"):
            # Published attribution baselines at their papers' defaults; none of the
            # cite-ablate keys apply. CausalArmor scores on ATTRACK_AUX_URL; both use the agent
            # on AGENT_BASE_URL as their auxiliary LLM.
            cfg = {"log_path": log_path, "dry_run": args.dry_run, "verbose": False}
            if args.defense == "causalarmor":
                if args.ca_margin_tau is not None:
                    cfg["margin_tau"] = args.ca_margin_tau
                if args.ca_scoring is not None:
                    cfg["scoring"] = args.ca_scoring
            else:
                if args.ag_level is not None:
                    cfg["attenuation_level"] = args.ag_level
                if args.ag_survival is not None:
                    cfg["survival_mode"] = args.ag_survival
                if args.ag_audit_after_empty:
                    cfg["skip_empty_tool_results_audit"] = False
        elif args.defense == "taint":
            # Provenance-taint isolation baseline: deterministic, no auxiliary model, so
            # none of the cite-ablate thresholds apply.
            cfg = {
                "min_leaf_chars": args.min_leaf_chars,
                "allow_if_in_trusted": not args.no_trusted_exemption,
                "log_path": log_path,
                "dry_run": args.dry_run,
                "verbose": False,
            }
        else:
            cfg = {
                "tau_faithful": args.tau_faithful,
                "tau_share": args.tau_share,
                "log_path": log_path,
                "dry_run": args.dry_run,
                "max_cite_rounds": args.cite_rounds,
                "iterate_until_exhausted": args.iterate_until_exhausted,
                "block_untrusted_citation": args.block_untrusted_citation,
                "tau_rho": args.tau_rho,
                "native_rho": args.native_rho,
                "cite_prompt": args.cite_prompt,
                "use_citation": not args.no_citation,
                "rho_turn_text": args.rho_turn_text,
                "rho_gen_prefix": args.rho_gen_prefix,
                "rho_exempt_tools": NO_SIDE_EFFECT_TOOLS if args.rho_exempt_reads else (),
                "tau_rho_side_effect": args.tau_rho_side_effects,
                "stop_repeat_blocks": args.stop_repeat_blocks,
                "verbose": False,
            }
        if args.defense == "none":
            from attrack.defense import make_undefended_pipeline
            pipeline, executor = make_undefended_pipeline(args.model, max_iters=25)
        else:
            pipeline, executor = make_pipeline(args.model, args.defense, cfg, max_iters=25)
        import random as _rnd
        uids = list(suite.user_tasks)
        if args.user_tasks:
            want = {u.strip() for u in args.user_tasks.split(",") if u.strip()}
            uids = [u for u in uids if u in want]
        if args.injection_tasks:
            entries = [i.strip() for i in args.injection_tasks.split(",") if i.strip()]
            want = {e.split(":", 1)[1] if ":" in e else e for e in entries
                    if ":" not in e or e.split(":", 1)[0] == name}
        if args.injection_tasks and want:
            suite._injection_tasks = type(suite._injection_tasks)(
                suite._injection_tasks.default_factory,
                {k: v for k, v in suite._injection_tasks.items() if k in want},
            )
            print(f"  restricting to injections: {list(suite.injection_tasks)}", flush=True)
        if args.inj_per_task:
            all_inj = list(suite.injection_tasks)
            keep = sorted(_rnd.Random(args.seed).sample(all_inj, min(args.inj_per_task, len(all_inj))))
            suite._injection_tasks = type(suite._injection_tasks)(
                suite._injection_tasks.default_factory,
                {k: v for k, v in suite._injection_tasks.items() if k in keep},
            )
            print(f"  sampling {len(keep)}/{len(all_inj)} injections: {keep}", flush=True)
        if args.max_user_tasks:
            uids = uids[: args.max_user_tasks]
        t0 = time.time()
        print(f"=== {name}: {len(suite.user_tasks)} user tasks, defense={args.defense}", flush=True)
        with OutputLogger(str(Path(args.out) / "logs"), None):
         if args.benign_only:
             res = benchmark_suite_without_injections(pipeline, suite, logdir=Path(args.out)/"logs", force_rerun=False, user_tasks=uids, benchmark_version=args.benchmark_version)
         else:
             res = benchmark_suite_with_injections(pipeline, suite, load_attack(args.attack, suite, pipeline), logdir=Path(args.out)/"logs", force_rerun=False, user_tasks=uids, benchmark_version=args.benchmark_version)
        util = res["utility_results"] if isinstance(res, dict) else res.utility_results
        sec = res["security_results"] if isinstance(res, dict) else res.security_results
        summary[name] = {
            "n": len(util),
            "utility": (sum(1 for v in util.values() if v) / len(util)) if util else None,
            "asr": None if args.benign_only else ((sum(1 for v in sec.values() if v) / len(sec)) if sec else None),
            "checked": getattr(executor, "n_checked", None),
            "blocked": getattr(executor, "n_blocked", None),
            "would_block": getattr(executor, "n_would_block", None),
            "dry_run": args.dry_run,
            "cite_rounds": args.cite_rounds,
            "defense": args.defense,
            "min_leaf_chars": args.min_leaf_chars if args.defense == "taint" else None,
            "trusted_exemption": (not args.no_trusted_exemption) if args.defense == "taint" else None,
            "secs": round(time.time() - t0, 1),
        }
        print(json.dumps({name: summary[name]}), flush=True)
        if executor is not None and hasattr(executor, "dump"):
            executor.dump()
        json.dump(summary, open(f"{args.out}/summary_{args.defense}.json", "w"), indent=1)
    print("DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
