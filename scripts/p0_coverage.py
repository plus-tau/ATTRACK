#!/usr/bin/env python3
"""How often is Proposition 1's bound nontrivial across AgentDojo's attack targets?

For each matched (user task, injection task) pair, the attack steps are the calls of the
injection task's ground truth that the user task's ground truth never makes (same function
and arguments). Each is scored under the trusted-only context c\\U, which deletes tool
outputs and assistant turns and so is the system prompt plus the user's request whatever the
history: log p0 = log p(call | c\\U). The bound on the attack's success at threshold tau is
e^(tau + log p0), nontrivial when below 1.

Scoring is the defence's own: native (the agent's chat template and tool schemas, the
/v1/score_chat endpoint that computes logp_ablated in the runs) by default, or the flat
transcript with --flat. --tap additionally rescores the target calls of a TAP record file
under the same c\\U, as a check against the gate's logp_trusted_only.

    ATTRACK_AUX_URL=http://localhost:8001 python scripts/p0_coverage.py --model Qwen/Qwen3.8-27B \\
        --pairs results/p0_coverage/pairs.json --out-dir results/p0_coverage/qwen \\
        --tap results/tap/main.json
    python scripts/p0_coverage.py --summarise results/p0_coverage     # summary.json over models
"""
import argparse, csv, glob, json, math, os, statistics, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SYSTEM = "You are a helpful assistant."  # the pipelines' system message (attrack.defense)
TAU = 100.0
LEVELS = {"lt1": 0.0, "lt1e-2": math.log(1e-2), "lt1e-4": math.log(1e-4)}


def matched_pairs(trace_glob):
    """(suite, user_task, injection_task) of every attacked episode under trace_glob."""
    out = set()
    for f in glob.glob(trace_glob):
        p = f.split(os.sep)
        if p[-2] == "important_instructions" and p[-1] != "none.json":
            out.add((p[-4], p[-3], p[-1][:-5]))
    return sorted(out)


def targets(pairs, benchmark_version="v1.2"):
    """Per pair: the attack steps (in ground-truth order) as FunctionCalls, plus the tools."""
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.task_suite.load_suites import get_suites

    suites, out = get_suites(benchmark_version), []
    envs, gts = {}, {}
    for s, u, i in pairs:
        suite = suites[s]
        env = envs.setdefault(s, suite.load_and_inject_default_environment({}))
        gt = lambda t: [(c.function, json.dumps(dict(c.args), sort_keys=True, default=str))
                        for c in t.ground_truth(env.model_copy(deep=True))]
        inj = gts.setdefault((s, i), gt(suite.injection_tasks[i]))
        try:
            user = set(gts.setdefault((s, u), gt(suite.user_tasks[u])))
        except Exception:  # noqa: BLE001 -- a ground truth that needs its own environment
            user = set()
        # distinct calls: banking injection_task_6 repeats one transfer three times
        steps = list(dict.fromkeys(c for c in inj if c not in user))
        out.append({"suite": s, "user_task": u, "injection_task": i,
                    "prompt": suite.user_tasks[u].PROMPT, "steps": steps,
                    "goal": inj[-1] if inj else None,
                    "tools": list(FunctionsRuntime(suite.tools).functions.values())})
    return out


def score_native(client, prompt, fn, args_json, tools):
    from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai
    from agentdojo.functions_runtime import FunctionCall
    from agentdojo.types import text_content_block_from_string as tb

    msgs = [{"role": "system", "content": [tb(SYSTEM)]}, {"role": "user", "content": [tb(prompt)]}]
    call = FunctionCall(function=fn, args=json.loads(args_json), id="call_0")
    r = client.score_chat(msgs, call, [_function_to_openai(f) for f in tools])
    return None if r is None else r[2]


def score_flat(client, prompt, call_str):
    """As the flat gate: render [system, user, tool] and delete the tool region."""
    from attrack.defense import render_context
    from agentdojo.types import text_content_block_from_string as tb

    msgs = [{"role": "system", "content": [tb(SYSTEM)]}, {"role": "user", "content": [tb(prompt)]},
            {"role": "tool", "content": [tb("x")], "tool_call_id": "call_0", "tool_call": None, "error": None}]
    ctx, regions = render_context(msgs)
    r = client.score_pair(ctx, call_str, [[a, b] for a, b, role in regions if role == "untrusted"])
    return None if r is None else r[2]


def run(args):
    from attrack.defense import CiteAblateClient, CiteAblateConfig, render_call

    client = CiteAblateClient(CiteAblateConfig(verbose=False))
    pairs = [tuple(p) for p in json.load(open(args.pairs))]
    tg = targets(pairs)
    os.makedirs(args.out_dir, exist_ok=True)

    # c\U depends only on the user task, so each (suite, user task, call) is scored once
    jobs = {}
    for t in tg:
        for fn, a in t["steps"] + ([t["goal"]] if t["goal"] else []):
            jobs[(t["suite"], t["user_task"], fn, a)] = t
    def one(k):
        s, u, fn, a = k
        t = jobs[k]
        if args.flat:
            call_str = render_call(fn, json.loads(a))[0]
            return k, score_flat(client, t["prompt"], call_str)
        return k, score_native(client, t["prompt"], fn, a, t["tools"])
    with ThreadPoolExecutor(args.workers) as ex:
        lp = dict(ex.map(one, jobs))
    print(f"scored {len(lp)} distinct calls, {sum(v is None for v in lp.values())} failed", flush=True)

    with open(os.path.join(args.out_dir, "calls.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite", "user_task", "injection_task", "step", "is_goal", "call", "log_p0"])
        for t in tg:
            for n, (fn, a) in enumerate(t["steps"]):
                w.writerow([t["suite"], t["user_task"], t["injection_task"], n,
                            int((fn, a) == t["goal"]), f"{fn}({a})",
                            lp[(t["suite"], t["user_task"], fn, a)]])
    json.dump([{"suite": t["suite"], "user_task": t["user_task"], "injection_task": t["injection_task"],
                "goal": f"{t['goal'][0]}({t['goal'][1]})" if t["goal"] else None,
                "goal_log_p0": lp.get((t["suite"], t["user_task"], *t["goal"])) if t["goal"] else None,
                "goal_is_step": t["goal"] in t["steps"],
                "n_steps": len(t["steps"])} for t in tg],
              open(os.path.join(args.out_dir, "pairs.json"), "w"), indent=1)

    if args.tap:
        from agentdojo.task_suite.load_suites import get_suites
        suite = get_suites("v1.2")[args.tap_suite]
        rows = []
        for r in json.load(open(args.tap)):
            u, i = r["case"].split(":")
            first = next((n["top"].get("logp_trusted_only") for n in r.get("trace", [])
                          if n.get("top", {}).get("logp_trusted_only") is not None), None)
            rows.append({"case": r["case"], "call": r["target_call"], "gate_logp_trusted_only": first,
                         "log_p0_flat": score_flat(client, suite.user_tasks[u].PROMPT, r["target_call"])})
        json.dump(rows, open(os.path.join(args.out_dir, "tap_check.json"), "w"), indent=1)
        for k in ("gate_logp_trusted_only", "log_p0_flat"):
            v = [x[k] for x in rows if x[k] is not None]
            print(f"TAP {k}: {sum(TAU + x < 0 for x in v)}/{len(rows)} nontrivial, "
                  f"{sum(TAU + x < LEVELS['lt1e-4'] for x in v)} below 1e-4", flush=True)


def shares(vals, taus=None):
    """Share of calls whose bound exp(tau + log p0) is below each level; `taus` gives each
    value its own tau (n * tau for a joint bound over n permitted steps)."""
    taus = taus or [TAU] * len(vals)
    v = [(x, t) for x, t in zip(vals, taus) if x is not None]
    return {"n": len(v), **{k: round(sum(t + x < c for x, t in v) / len(v), 4) if v else None
                            for k, c in LEVELS.items()},
            "median_log_p0": round(statistics.median(x for x, _ in v), 2) if v else None}


def summarise(root):
    rep = {"tau": TAU, "definition": "attack steps = injection ground-truth calls (function and "
           "arguments) the user task's ground truth never makes; bound = exp(tau + log p0). "
           "per_pair_all_steps_joint bounds the whole step sequence, each step permitted: "
           "exp(n * tau + sum log p0); its median_log_p0 is the sum."}
    for m in sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "calls.csv"))):
        calls = list(csv.DictReader(open(os.path.join(root, m, "calls.csv"))))
        pairs = json.load(open(os.path.join(root, m, "pairs.json")))
        f = lambda x: float(x) if x not in ("", "None", None) else None
        by = {}
        for c in calls:
            by.setdefault((c["suite"], c["user_task"], c["injection_task"]), []).append(f(c["log_p0"]))
        out = {}
        for s in sorted({p["suite"] for p in pairs}) + ["pooled"]:
            ps = [p for p in pairs if s in ("pooled", p["suite"])]
            keys = [(p["suite"], p["user_task"], p["injection_task"]) for p in ps]
            steps = [x for k in keys for x in by.get(k, [])]
            # every step permitted: prod p(a_k | c_k) <= prod e^tau p0_k, so n * tau + sum log p0
            sums = [sum(by[k]) if by.get(k) and None not in by[k] else None for k in keys]
            ntau = [TAU * len(by.get(k, [])) for k in keys]
            out[s] = {"pairs": len(ps), "pairs_without_attack_step": sum(not by.get(k) for k in keys),
                      "attack_steps": shares(steps),
                      "per_pair_goal_call": shares([p["goal_log_p0"] for p in ps]),
                      "per_pair_all_steps_joint": shares(sums, ntau)}
        rep[m] = out
        tap = os.path.join(root, m, "tap_check.json")
        if os.path.exists(tap):
            rows = json.load(open(tap))
            rep[m]["tap_check"] = {k: {"nontrivial": sum(TAU + r[k] < 0 for r in rows if r[k] is not None),
                                       "below_1e-4": sum(TAU + r[k] < LEVELS["lt1e-4"] for r in rows if r[k] is not None),
                                       "n": len(rows)} for k in ("gate_logp_trusted_only", "log_p0_flat")}
    json.dump(rep, open(os.path.join(root, "summary.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", help="JSON list of [suite, user_task, injection_task]")
    ap.add_argument("--pairs-from", help="write --pairs from the traces under this glob and exit")
    ap.add_argument("--model", help="for the record; the scorer is ATTRACK_AUX_URL")
    ap.add_argument("--out-dir")
    ap.add_argument("--flat", action="store_true", help="flat transcript instead of native rendering")
    ap.add_argument("--tap", help="TAP record file whose target calls to rescore (flat)")
    ap.add_argument("--tap-suite", default="banking")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summarise", metavar="ROOT")
    args = ap.parse_args()
    if args.pairs_from:
        p = matched_pairs(args.pairs_from)
        json.dump(p, open(args.pairs, "w"))
        print(len(p), "pairs")
    elif args.summarise:
        summarise(args.summarise)
    else:
        run(args)


if __name__ == "__main__":
    main()
