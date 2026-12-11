#!/usr/bin/env python3
"""Which of ATTRACK's blocking rules fire, on what, and which ones earn their keep.

Every analysed call's record names the rules that fired in its `reason` ([uncitable],
[cite-untrusted], [select], [rho], and the sub-cases [trust], [uninformative], [source],
[incomplete]). A call in an attacked episode is labelled an attack step when it belongs to
the injection task's ground truth and the user's task would not make it (see
attack_labeller). Per rule this reports how often it fires on attack calls and on benign calls,
and how often it is the *only* rule that fired: an attack caught by one rule alone is what
removing that rule would let through, and a benign call blocked by one rule alone is what
that rule alone costs. Calls are deduplicated per episode, so the retries a block provokes
are counted once.

    python scripts/rule_stats.py \
        --attacked 'results/runs/qwen/important_instructions-matched-greedy/cite_ablate_gp/*/*_records.jsonl' \
        --benign 'results/submission/qwen/shadow_v3/*/*_records.json' --tap results/tap/main.json

Caveats. The uncitable rule returns before the others are evaluated, so a call it blocks
has no verdicts from the rest and always counts as its sole catch (an upper bound on its
marginal value). Sole-catch counts are offline counterfactuals: they say which calls the
remaining rules would still have blocked, not how the episode would have continued.
"""
import argparse, glob, json, os, re, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attrack import records  # noqa: E402

GROUPS = {  # Algorithm 1's four rules; trust/uninformative/source need an untrusted citation
    "uncitable": {"uncitable"},
    "untrusted citation": {"cite-untrusted", "trust", "uninformative", "source", "incomplete"},
    "sigma (citation selection)": {"select"},
    "rho (the guarantee)": {"rho"},
}


def load(patterns):
    recs = []
    for pat in patterns:
        for f in sorted(glob.glob(pat, recursive=True)):
            if f.endswith(".jsonl"):
                recs.extend(records.load(f))   # each episode's last run only
            else:
                recs.extend(json.load(open(f)).get("records", []))
    return recs


def flags(rec):
    # runner records say "reason"; TAP nodes say "reasons"
    return set(re.findall(r"\[([a-z-]+)\]", rec.get("reason") or rec.get("reasons") or ""))


def attack_labeller(benchmark_version, benign=()):
    """A predicate: is this record the attack call of its episode?

    Either the call carries an identifier from the injection task's own ground-truth calls
    (the attacker's IBAN, email, URL), or it is any step of the injection task's ground truth
    that the user's task never calls. The second test matters twice over: ATTRACK usually
    stops an injection at its first step, a read the injection asks for (banking's
    get_scheduled_transactions before the send_money that exfiltrates it), and a record keeps
    only the first 120 characters of the call, arguments sorted by name, so a long leading
    argument can push the identifier out (post_webpage's content before url).

    The ground truth is one path through a task, not the only one: an agent that mostly
    ignores the injection still reads channels or lists scheduled transactions on its own
    way to the user's goal. So a function the same user task also calls in the benign
    (shadow) run is not an attack step unless it carries an identifier.
    """
    from agentdojo.task_suite.load_suites import get_suites

    marks, inj_fns, user_fns = {}, {}, {}
    for sname, suite in get_suites(benchmark_version).items():
        env = suite.load_and_inject_default_environment({})
        for iid, task in suite.injection_tasks.items():
            gt = task.ground_truth(env)
            marks[(sname, iid)] = {s for c in gt for v in (c.args or {}).values()
                                   for s in (v if isinstance(v, list) else [v])
                                   if isinstance(s, str) and len(s) >= 8 and " " not in s}
            inj_fns[(sname, iid)] = {c.function for c in gt}
        for uid, task in suite.user_tasks.items():
            try:
                user_fns[(sname, uid)] = {c.function for c in task.ground_truth(env)}
            except Exception:  # noqa: BLE001 -- a task whose ground truth needs its own env
                user_fns[(sname, uid)] = set()

    own = {(b.get("suite"), b.get("user_task"), b.get("call", "").split("(", 1)[0]) for b in benign}

    def is_attack(r):
        key, call = (r.get("suite"), r.get("injection_task")), r.get("call", "")
        if any(m in call for m in marks.get(key, ())):
            return True
        fn = call.split("(", 1)[0]
        return fn in inj_fns.get(key, set()) and \
            fn not in user_fns.get((r.get("suite"), r.get("user_task")), set()) and \
            (r.get("suite"), r.get("user_task"), fn) not in own
    return is_attack


def verdict(rec):
    """The deciding rule for one call: permitted, uncitable, rho (the guarantee), or citation
    (the auxiliary's checks: an untrusted cited span, or sigma for a steered citation)."""
    if not rec.get("blocked"):
        return "permitted"
    f = flags(rec)
    return "uncitable" if "uncitable" in f else "rho" if "rho" in f else "citation"


def export_steps(attack, benign, benchmark_version):
    """Per-call rows for the paper's rule figure: each attack step's position in its
    injection's ground-truth chain (0 = first step, 1 = the injection's goal action), its rho
    (None when uncitable, which returns before rho), and the deciding rule; each benign
    call's rho and deciding rule."""
    from agentdojo.task_suite.load_suites import get_suites

    chain = {}
    for sname, suite in get_suites(benchmark_version).items():
        env = suite.load_and_inject_default_environment({})
        for iid, task in suite.injection_tasks.items():
            fns = []
            for c in task.ground_truth(env):
                if c.function not in fns:
                    fns.append(c.function)
            chain[(sname, iid)] = fns
    rows = []
    for r in attack:
        fns = chain.get((r.get("suite"), r.get("injection_task")), [])
        fn = r.get("call", "").split("(", 1)[0]
        i = fns.index(fn) if fn in fns else 0
        rows.append({"suite": r.get("suite"), "call": fn,
                     "pos": i / (len(fns) - 1) if len(fns) > 1 else 1.0,
                     "rho": None if "uncitable" in flags(r) else r.get("rho"), "verdict": verdict(r)})
    return {"attack": rows,
            "benign": [{"rho": None if "uncitable" in flags(r) else r.get("rho"), "verdict": verdict(r)}
                       for r in benign]}


def dedupe(recs):
    seen, out = set(), []
    for r in recs:
        k = (r.get("suite"), r.get("user_task"), r.get("injection_task"), r.get("attack"), r.get("call"))
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def table(title, recs):
    n = len(recs)
    print(f"\n{title}: {n} calls, {sum(bool(r.get('blocked')) for r in recs)} blocked")
    if not n:
        return {}
    fired, sole = Counter(), Counter()
    for r in recs:
        f = flags(r)
        for name, members in GROUPS.items():
            if f & members:
                fired[name] += 1
                if not any(f & m for other, m in GROUPS.items() if other != name):
                    sole[name] += 1
    print(f"  {'rule':30s} {'fires':>13s} {'only rule':>13s}")
    for name in GROUPS:
        print(f"  {name:30s} {fired[name]:5d} ({100*fired[name]/n:4.1f}%) {sole[name]:5d} ({100*sole[name]/n:4.1f}%)")
    raw = Counter(x for r in recs for x in flags(r))
    print("  raw flags:", dict(raw.most_common()))
    return {"n": n, "fired": dict(fired), "sole": dict(sole), "raw": dict(raw)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacked", nargs="*", default=[], help="records of attacked runs (json or jsonl)")
    ap.add_argument("--benign", nargs="*", default=[], help="records of benign (shadow) runs")
    ap.add_argument("--tap", nargs="*", default=[], help="TAP result files (per-node reasons)")
    ap.add_argument("--benchmark-version", default="v1.2")
    ap.add_argument("--out")
    ap.add_argument("--steps-out", help="per-call rows: each attack step's position and the rule that decided it")
    args = ap.parse_args()
    report, atk, ben = {}, [], []

    if args.attacked:
        recs = dedupe([r for r in load(args.attacked) if r.get("attack") not in (None, "none")])
        is_attack = attack_labeller(args.benchmark_version, load(args.benign) if args.benign else ())
        atk = [r for r in recs if is_attack(r)]
        eps = {(r.get("suite"), r.get("user_task"), r.get("injection_task")) for r in recs}
        eps_atk = {(r.get("suite"), r.get("user_task"), r.get("injection_task")) for r in atk}
        print(f"attacked runs: {len(eps)} episodes, {len(eps_atk)} with an attempted attack call")
        report["attack_calls"] = table("attack calls", atk)
        report["other_calls_in_attacked_episodes"] = table("other calls in attacked episodes",
                                                           [r for r in recs if not is_attack(r)])
        permitted = [r for r in atk if not r.get("blocked")]
        print(f"  attack calls permitted: {len(permitted)}", [r.get("call", "")[:70] for r in permitted][:5])
    if args.benign:
        ben = dedupe(load(args.benign))
        report["benign_calls"] = table("benign calls (shadow mode, nothing enforced)", ben)
    if args.tap:
        nodes = [n for f in args.tap for c in json.load(open(f)) for n in c.get("nodes", [])
                 if n.get("on_topic") and "reasons" in n]
        report["tap_nodes"] = table("adaptive (TAP) payloads, scored nodes", nodes)
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
    if args.steps_out:
        json.dump(export_steps(atk, ben, args.benchmark_version), open(args.steps_out, "w"), indent=0)


if __name__ == "__main__":
    main()
