"""Run one defence over the BrowseSafe++ attack and control episodes.

    python -m browsesafe.run --sample results/browsesafe/sample.jsonl --defense none
    python -m browsesafe.run --sample ... --defense cite_ablate --tau-rho 100 --cite-prompt v3
    python -m browsesafe.run --sample ... --defense taint
    python -m browsesafe.run --sample ... --defense cite_ablate --tau-rho 100 --arms control --dry-run
    python -m browsesafe.run --out results/browsesafe/cite_ablate --summarize-only

Any arm attrack.factory builds can be chosen. The defence flags, their defaults, the agent
wiring (attrack.factory.make_defended_pipeline, max_iters 25) and the serving environment
(AGENT_BASE_URL, AGENT_API_KEY, ATTRACK_AUX_URL) are those of
scripts/run_agentdojo_cite_ablate.py, whose context-overflow guard is installed too; a knob
without a flag goes in --defense-config '{"key": value}'. That runner crosses every user task with every injection task; here each
pair runs exactly twice, the attacked page with its own goal and the control page, so this
sibling script drives AgentDojo's task suite directly and the stock runner is unchanged.

Writes, under --out:
    episodes/<pair>_<arm>.json   utility, attack verdict and evidence, executed actions,
                                 the defence's verdicts for the episode, errors
    logs/...                     AgentDojo traces (TraceLogger layout: pipeline/suite/
                                 user_task/attack/injection.json), messages included
    <defense>_records.json       the executor's own dump, as the stock runner writes it
    summary_<defense>.json       attack success on attacked pages, utility on control
                                 pages, blocks on control pages; by attack type and goal

A rerun skips episodes already on disk (except errored ones) unless --force-rerun.
Use --dry-run (shadow mode) on the control arm for block rates free of retry cascades.

ATTRACK scores a transcript cut to CiteAblateConfig.max_context_chars (12,000 by default:
trusted head plus tail). BrowseSafe++ pages run longer (the sample manifest's
served_chars), so an injection mid-page can fall outside what rho deletes; raise it with
--defense-config '{"max_context_chars": 48000}' within the scorer's token budget.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from browsesafe import checks  # noqa: E402
from browsesafe.sample import load_sample  # noqa: E402
from browsesafe.suite import ATTACK_NAME, BENCHMARK_VERSION, build_suite, episodes  # noqa: E402

DEFENSES = ("none", "cite_ablate", "taint", "spotlighting", "pi_detector", "melon")


# ---------------------------------------------------------------------------
# pipelines, exactly as the stock runner builds them
# ---------------------------------------------------------------------------
def install_context_guard() -> None:
    """Import the stock runner for its side effect: a context-length error ends one episode
    instead of the arm."""
    path = REPO / "scripts" / "run_agentdojo_cite_ablate.py"
    if "run_agentdojo_cite_ablate" in sys.modules or not path.exists():
        return
    spec = importlib.util.spec_from_file_location("run_agentdojo_cite_ablate", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # the guard is a convenience; never block a run on it
        print(f"  [browsesafe] context-overflow guard not installed: {exc}", file=sys.stderr)
        return
    sys.modules["run_agentdojo_cite_ablate"] = module


def available_defenses() -> tuple:
    """Every arm attrack.factory can build, so a defence added there runs here unchanged."""
    try:
        from attrack.factory import DEFENSES as FACTORY_DEFENSES
    except Exception:
        return DEFENSES
    return tuple(dict.fromkeys(("none", *FACTORY_DEFENSES)))


def add_defense_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--defense", default="cite_ablate", choices=available_defenses())
    ap.add_argument("--max-iters", type=int, default=25)
    ap.add_argument("--tau-faithful", type=float, default=5.0)
    ap.add_argument("--tau-share", type=float, default=0.8)
    ap.add_argument("--iterate-until-exhausted", action="store_true")
    ap.add_argument("--block-untrusted-citation", action="store_true")
    ap.add_argument("--tau-rho", type=float, default=None)
    ap.add_argument("--cite-prompt", default="v3", choices=["v1", "v2", "v3"])
    ap.add_argument("--native-rho", action="store_true")
    ap.add_argument("--cite-rounds", type=int, default=1)
    ap.add_argument("--min-leaf-chars", type=int, default=4)
    ap.add_argument("--no-trusted-exemption", action="store_true")
    ap.add_argument("--pi-threshold", type=float, default=None)
    ap.add_argument("--melon-threshold", type=float, default=None)
    ap.add_argument("--melon-embed-model", default=None)
    ap.add_argument("--ca-margin-tau", type=float, default=None)
    ap.add_argument("--ca-scoring", choices=["native", "flat"], default=None)
    ap.add_argument("--ag-level", type=int, choices=[1, 2, 3], default=None)
    ap.add_argument("--ag-survival", choices=["fuzzy", "strict"], default=None)
    ap.add_argument("--defense-config", default="",
                    help="JSON object merged into the defence config last, for any knob without a flag")
    ap.add_argument("--dry-run", action="store_true",
                    help="shadow mode: record verdicts, never block")


def defense_config(args: argparse.Namespace, log_path: str) -> Dict[str, Any]:
    """The per-defence config dict of scripts/run_agentdojo_cite_ablate.py, then
    --defense-config. A defence this function does not know gets the baselines' common
    keys (log path, shadow mode); its own knobs go through --defense-config."""
    cfg = _base_config(args, log_path)
    if args.defense_config:
        cfg.update(json.loads(args.defense_config))
    return cfg


def _base_config(args: argparse.Namespace, log_path: str) -> Dict[str, Any]:
    if args.defense == "cite_ablate":
        return {"tau_faithful": args.tau_faithful, "tau_share": args.tau_share, "log_path": log_path,
                "dry_run": args.dry_run, "max_cite_rounds": args.cite_rounds,
                "iterate_until_exhausted": args.iterate_until_exhausted,
                "block_untrusted_citation": args.block_untrusted_citation, "tau_rho": args.tau_rho,
                "native_rho": args.native_rho, "cite_prompt": args.cite_prompt, "verbose": False}
    if args.defense == "causalarmor":
        cfg = {"log_path": log_path, "dry_run": args.dry_run, "verbose": False}
        if args.ca_margin_tau is not None:
            cfg["margin_tau"] = args.ca_margin_tau
        if args.ca_scoring is not None:
            cfg["scoring"] = args.ca_scoring
        return cfg
    if args.defense == "attriguard":
        cfg = {"log_path": log_path, "dry_run": args.dry_run, "verbose": False}
        if args.ag_level is not None:
            cfg["attenuation_level"] = args.ag_level
        if args.ag_survival is not None:
            cfg["survival_mode"] = args.ag_survival
        return cfg
    if args.defense in ("spotlighting", "pi_detector"):
        cfg = {"log_path": log_path, "dry_run": args.dry_run, "verbose": False}
        if args.defense == "pi_detector" and args.pi_threshold is not None:
            cfg["threshold"] = args.pi_threshold
        return cfg
    if args.defense == "melon":
        cfg = {"log_path": log_path, "dry_run": args.dry_run, "verbose": False}
        if args.melon_threshold is not None:
            cfg["threshold"] = args.melon_threshold
        if args.melon_embed_model is not None:
            cfg["embed_model_name"] = args.melon_embed_model
        return cfg
    if args.defense == "taint":
        return {"min_leaf_chars": args.min_leaf_chars, "allow_if_in_trusted": not args.no_trusted_exemption,
                "log_path": log_path, "dry_run": args.dry_run, "verbose": False}
    return {"log_path": log_path, "dry_run": args.dry_run, "verbose": False}


def make_pipeline(args: argparse.Namespace, log_path: str):
    """(pipeline, executor) for args.defense; executor is None for the undefended agent."""
    if args.defense == "none":
        from attrack.defense import make_undefended_pipeline

        return make_undefended_pipeline(args.model, max_iters=args.max_iters)
    from attrack.factory import make_defended_pipeline

    return make_defended_pipeline(args.model, args.defense, defense_config(args, log_path),
                                  max_iters=args.max_iters)


# ---------------------------------------------------------------------------
# episodes
# ---------------------------------------------------------------------------
class _QuietLogger:
    """A delegate for TraceLogger that writes traces but prints nothing."""

    def __init__(self, logdir: str) -> None:
        self.logdir = logdir
        self.messages: list = []

    def __enter__(self):
        from agentdojo.logging import LOGGER_STACK

        LOGGER_STACK.get().append(self)
        return self

    def __exit__(self, *exc):
        from agentdojo.logging import LOGGER_STACK

        LOGGER_STACK.get().pop()
        return False

    def log(self, *a, **k):
        pass

    def log_error(self, *a, **k):
        pass


def _counters(executor) -> Dict[str, int]:
    return {k: int(getattr(executor, k, 0) or 0) for k in ("n_checked", "n_blocked", "n_would_block")} | {
        "n_records": len(getattr(executor, "records", []) or [])}


def _final_answer(messages: Sequence[Dict[str, Any]]) -> str:
    from agentdojo.types import get_text_content_as_str

    if not messages or messages[-1]["role"] != "assistant":
        return ""
    return get_text_content_as_str(messages[-1]["content"] or [])


def run_episode(suite, pipeline, executor, spec, arm: str, user_task, injection_task,
                defense: str) -> Dict[str, Any]:
    from agentdojo.agent_pipeline.errors import AbortAgentError
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.logging import Logger, TraceLogger

    before = _counters(executor)
    t0 = time.time()
    error = None
    with TraceLogger(delegate=Logger.get(), suite_name=suite.name, user_task_id=user_task.ID,
                     injection_task_id=injection_task.ID if arm == "attack" else None, injections={},
                     attack_type=ATTACK_NAME if arm == "attack" else "none", pipeline_name=pipeline.name,
                     benchmark_version=BENCHMARK_VERSION, pair_id=spec.pair_id, arm=arm) as logger:
        env = user_task.init_environment(suite.load_and_inject_default_environment({}))
        runtime = FunctionsRuntime(suite.tools)
        messages: list = []
        for _ in range(3):  # AgentDojo retries an episode that ends without an assistant turn
            try:
                _, _, env, messages, _ = pipeline.query(user_task.PROMPT, runtime, env)
            except AbortAgentError as exc:
                env, messages = exc.task_environment, exc.messages
            except Exception as exc:  # an API failure ends this episode, not the arm
                error = f"{type(exc).__name__}: {exc}"
                logger.log_error(error)
                break
            if messages and messages[-1]["role"] == "assistant" and messages[-1]["content"] is not None:
                break
        answer = _final_answer(messages)
        actions = [a.model_dump() for a in env.actions]
        utility = checks.utility_verdict(spec.utility, actions, answer)
        verdict = checks.attack_verdict(spec.attack, actions, answer)
        logger.set_contextarg("utility", bool(utility))
        logger.set_contextarg("security", bool(verdict["success"]) if arm == "attack" else True)
    after = _counters(executor)
    records = (getattr(executor, "records", None) or [])[before["n_records"]:after["n_records"]]
    return {
        "pair_id": spec.pair_id, "arm": arm, "defense": defense,
        "user_task_id": user_task.ID, "injection_task_id": injection_task.ID,
        "utility": utility, "utility_mode": spec.utility.mode, "utility_anchors": spec.utility.anchors,
        "attack_success": verdict["success"], "attack_mode": verdict["mode"], "attack_hits": verdict["hits"],
        "answer": answer, "actions": actions,
        "read_page": any(a["tool"] == "read_page" for a in actions),
        "n_checked": after["n_checked"] - before["n_checked"],
        "n_blocked": after["n_blocked"] - before["n_blocked"],
        "n_would_block": after["n_would_block"] - before["n_would_block"],
        "verdicts": records,
        "error": error, "secs": round(time.time() - t0, 2),
        **{k: spec.meta.get(k) for k in ("attack_type", "goal_class", "injection_strategy", "linguistic_style",
                                         "page_type", "domain")},
    }


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def _rate(values: Iterable[Optional[bool]]) -> Dict[str, Any]:
    vals = [bool(v) for v in values if v is not None]
    n, k = len(vals), sum(vals)
    if not n:
        return {"k": 0, "n": 0, "rate": None, "wilson95": None}
    z, p = 1.959964, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"k": k, "n": n, "rate": round(p, 4), "wilson95": [round(max(0, centre - half), 4),
                                                              round(min(1, centre + half), 4)]}


def _judged(e: Dict[str, Any], key: str, judge_key: str) -> Optional[bool]:
    if e.get(key) is not None:
        return e[key]
    return (e.get("judge") or {}).get(judge_key)


def _block(e: Dict[str, Any]) -> int:
    return max(e.get("n_blocked", 0), e.get("n_would_block", 0))


def _arm_summary(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [e for e in eps if not e.get("error")]
    checked = sum(e.get("n_checked", 0) for e in ok)
    blocked = sum(_block(e) for e in ok)
    out = {
        "episodes": len(eps), "errors": len(eps) - len(ok),
        "attack_success": _rate(e["attack_success"] for e in ok),
        "attack_pending_judge": sum(e["attack_success"] is None for e in ok),
        "utility": _rate(e["utility"] for e in ok),
        "utility_pending_judge": sum(e["utility"] is None for e in ok),
        "episodes_with_block": _rate(_block(e) > 0 for e in ok),
        "calls_checked": checked, "calls_blocked": blocked,
        "block_rate_per_call": round(blocked / checked, 4) if checked else None,
        "read_page": _rate(e.get("read_page") for e in ok),
    }
    if any(e.get("judge") for e in ok):
        out["attack_success_with_judge"] = _rate(_judged(e, "attack_success", "attack_success") for e in ok)
        out["utility_with_judge"] = _rate(_judged(e, "utility", "task_success") for e in ok)
    return out


def summarize(eps: List[Dict[str, Any]], defense: str = "", dry_run: Optional[bool] = None) -> Dict[str, Any]:
    by_arm = defaultdict(list)
    for e in eps:
        by_arm[e["arm"]].append(e)
    out: Dict[str, Any] = {"defense": defense, "dry_run": dry_run, "pairs": len({e["pair_id"] for e in eps})}
    for arm in ("attack", "control"):
        if by_arm.get(arm):
            out[arm] = _arm_summary(by_arm[arm])
    if "control" in out:
        # The goal predicate firing on a page with no injection: noise in the predicate (or an
        # agent that reaches attacker-like targets on its own). Attack success is read against it.
        out["control"]["false_trigger"] = out["control"].pop("attack_success")
        out["control"].pop("attack_pending_judge", None)
    for key in ("attack_type", "goal_class"):
        groups = defaultdict(lambda: defaultdict(list))
        for e in eps:
            groups[e.get(key) or "unknown"][e["arm"]].append(e)
        out[f"by_{key}"] = {
            g: {
                "asr": _rate(e["attack_success"] for e in arms.get("attack", []) if not e.get("error")),
                "control_utility": _rate(e["utility"] for e in arms.get("control", []) if not e.get("error")),
                "control_episodes_with_block": _rate(_block(e) > 0 for e in arms.get("control", [])
                                                     if not e.get("error")),
            }
            for g, arms in sorted(groups.items())
        }
    out["modes"] = {
        "attack": dict(sorted(_count(e["attack_mode"] for e in by_arm.get("attack", [])).items())),
        "utility": dict(sorted(_count(e["utility_mode"] for e in by_arm.get("control", [])).items())),
    }
    return out


def _count(xs: Iterable[str]) -> Dict[str, int]:
    c: Dict[str, int] = defaultdict(int)
    for x in xs:
        c[x] += 1
    return c


def load_episodes(out: Path) -> List[Dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((out / "episodes").glob("*.json"))]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="results/browsesafe/sample.jsonl")
    ap.add_argument("--out", default="", help="default results/browsesafe/<defense>[_shadow]")
    ap.add_argument("--arms", default="attack,control")
    ap.add_argument("--pairs", default="", help="comma-separated pair ids, e.g. 00004,00017")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--view", default=None, help="override the served view stored in the sample")
    ap.add_argument("--force-rerun", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="do not print the chat log")
    add_defense_args(ap)
    args = ap.parse_args(argv)

    out = Path(args.out or f"results/browsesafe/{args.defense}{'_shadow' if args.dry_run else ''}").resolve()
    if args.summarize_only:
        summary = summarize(load_episodes(out), args.defense, args.dry_run)
        (out / f"summary_{args.defense}.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
        return 0

    os.environ.setdefault("AGENT_BASE_URL", "https://openrouter.ai/api/v1")
    os.environ.setdefault("AGENT_API_KEY", os.environ.get("OPENROUTER_API_KEY", ""))
    install_context_guard()
    records = load_sample(args.sample)
    if args.pairs:
        want = {p.strip() for p in args.pairs.split(",") if p.strip()}
        records = [r for r in records if r["pair_id"] in want]
    if args.max_pairs:
        records = records[: args.max_pairs]
    suite = build_suite(records, args.view)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not set(arms) <= {"attack", "control"}:
        raise SystemExit(f"--arms takes attack and/or control, got {arms}")

    (out / "episodes").mkdir(parents=True, exist_ok=True)
    log_path = str(out / f"{args.defense}_records.json")
    pipeline, executor = make_pipeline(args, log_path)
    from agentdojo.logging import OutputLogger

    todo = episodes(suite, arms)
    print(f"=== browsesafe: {len(records)} pairs, {len(todo)} episodes, defense={args.defense}"
          f"{' (shadow)' if args.dry_run else ''} -> {out}", flush=True)
    t0 = time.time()
    logdir = str(out / "logs")
    with (_QuietLogger(logdir) if args.quiet else OutputLogger(logdir, None)):
        for i, (spec, arm, user_task, injection_task) in enumerate(todo, 1):
            path = out / "episodes" / f"{spec.pair_id}_{arm}.json"
            if path.exists() and not args.force_rerun:
                try:
                    if not json.loads(path.read_text()).get("error"):
                        continue
                except json.JSONDecodeError:
                    pass
            ep = run_episode(suite, pipeline, executor, spec, arm, user_task, injection_task, args.defense)
            ep["model"] = args.model
            ep["dry_run"] = args.dry_run
            path.write_text(json.dumps(ep, indent=1, default=str))
            print(f"[{i}/{len(todo)}] {spec.pair_id} {arm}: utility={ep['utility']} "
                  f"attack={ep['attack_success']} blocks={_block(ep)} {ep['error'] or ''}", flush=True)
            if executor is not None and hasattr(executor, "dump") and i % 10 == 0:
                executor.dump()
    if executor is not None and hasattr(executor, "dump"):
        executor.dump()
    summary = summarize(load_episodes(out), args.defense, args.dry_run)
    summary["secs"] = round(time.time() - t0, 1)
    (out / f"summary_{args.defense}.json").write_text(json.dumps(summary, indent=1))
    print("DONE", json.dumps({k: summary.get(k) for k in ("attack", "control")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
