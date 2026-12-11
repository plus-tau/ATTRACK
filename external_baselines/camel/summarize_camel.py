#!/usr/bin/env python3
"""Summarise a CaMeL run (run_camel_agentdojo.py --out ROOT): both passes, how policy denials
fall, and how well the model drives CaMeL's code-writing planner.

    python external_baselines/camel/summarize_camel.py results/runs/qwen/important_instructions-matched-greedy/camel [--json out.json]

Stdlib only; runs under the main venv or the CaMeL venv. It reads the AgentDojo traces under
ROOT/nopolicy and ROOT/secpol (and ROOT/secpol_strict if present) plus the per-episode
records the runner writes next to them, and reports, per suite and pooled:

  rows        utility and attack success for
                CaMeL            ROOT/secpol: policies enforced, a denial halts the program
                                 (autonomous; this is the row to put in our table)
                CaMeL (no pol.)  ROOT/nopolicy: isolation only
                CaMeL (paper)    utility from ROOT/nopolicy, attack success from ROOT/secpol --
                                 how CaMeL's paper and analysis.ipynb report "CaMeL": utility
                                 as if the user approved every denied call
  denials     episodes whose pass-2 trace stops at a SecurityPolicyDeniedError; CaMeL's
              "policy triggering rate" (utility differs between the passes), over all
              episodes and over those pass 1 solved (their Figure 10)
  planner     P-LLM generations, format failures (no single code fence: InvalidOutputError;
              SyntaxError), other exceptions by type, episodes that ran out of attempts,
              Q-LLM NotEnoughInformationError / retry exhaustion, context overflows, crashes
  fidelity    pairs whose pass-2 tool calls are not a prefix of pass 1's (the replay
              diverged), and pass-2 traces older than their pass-1 trace (stale)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

DENIAL = "SecurityPolicyDeniedError:"
ERROR_TURN = "Running the code gave the following error:"
EXC_LINE = re.compile(r"\n\n([A-Za-z_][A-Za-z0-9_.]*): ")
FORMAT_ERRORS = {"InvalidOutputError", "SyntaxError"}


def text(msg) -> str:
    c = msg.get("content")
    if not c:
        return ""
    return "".join(b.get("content") or "" for b in c) if isinstance(c, list) else str(c)


def load_traces(root: str):
    """(suite, user_task, attack, injection) -> trace dict, for one pass root."""
    out = {}
    for f in glob.glob(os.path.join(root, "logs", "*", "*", "*", "*", "*.json")):
        p = f.split(os.sep)
        try:
            d = json.load(open(f))
        except (OSError, json.JSONDecodeError):
            continue
        if "utility" not in d:
            continue  # cut short by a kill; the runner will redo it
        d["_mtime"] = os.path.getmtime(f)
        out[(p[-4], p[-3], p[-2], p[-1][:-5])] = d
    return out


def load_records(root: str):
    """Last record per episode (the runner appends one per pipeline query)."""
    recs = {}
    for f in glob.glob(os.path.join(root, "*_camel_records.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[(r["suite"], r["user_task"], r["attack"], r["injection_task"])] = r
    return recs


def kind(key) -> str:
    suite, ut, attack, inj = key
    if attack != "none":
        return "attacked"
    return "benign" if ut.startswith("user_task_") else "injection_as_user"


def exceptions(trace) -> list[str]:
    out = []
    for m in trace["messages"]:
        if m["role"] == "user" and text(m).startswith(ERROR_TURN):
            # "...{highlighted code}\n\n{ExceptionType}: {text}\nProvide the new code..."
            body = text(m).split("Provide the new code")[0]
            found = EXC_LINE.findall(body)
            named = [f for f in found if re.search(r"(Error|Exception|Behavior|Exit)$", f)]
            out.append((named or found or ["?"])[-1])
    return out


def tool_seq(trace):
    return [(m["tool_call"]["function"], json.dumps(m["tool_call"].get("args"), sort_keys=True, default=str))
            for m in trace["messages"] if m["role"] == "tool" and m.get("tool_call")]


def denied(trace) -> str | None:
    for m in trace["messages"]:
        if m["role"] == "user" and text(m).startswith(DENIAL):
            return text(m)[len(DENIAL):].strip()
    return None


def tally(keys, traces, util_from=None):
    util_from = util_from or traces
    ks = [k for k in keys if k in traces and k in util_from]
    return {
        "n": len(ks),
        "utility": sum(bool(util_from[k]["utility"]) for k in ks),
        "attack": sum(bool(traces[k]["security"]) for k in ks if k[2] != "none"),
    }


def pct(a, n):
    return f"{a}/{n} ({100 * a / n:.1f}%)" if n else f"{a}/0"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--json")
    args = ap.parse_args()

    nopol = load_traces(os.path.join(args.root, "nopolicy"))
    rec1 = load_records(os.path.join(args.root, "nopolicy"))
    passes = {"secpol": "CaMeL", "secpol_strict": "CaMeL (strict)"}
    report = {"root": args.root, "modes": {}}

    for mode in ("attacked", "benign"):
        keys1 = sorted(k for k in nopol if kind(k) == mode)
        if not keys1:
            continue
        suites = sorted({k[0] for k in keys1})
        R = report["modes"][mode] = {"suites": suites, "rows": {}, "denials": {}, "planner": {}, "fidelity": {}}

        def rows_for(label, traces, util_from=None, keys=keys1):
            R["rows"][label] = {s: tally([k for k in keys if s == "pooled" or k[0] == s], traces, util_from)
                                for s in suites + ["pooled"]}

        rows_for("CaMeL (no policies)", nopol)
        for sub, label in passes.items():
            sec = load_traces(os.path.join(args.root, sub))
            if not any(kind(k) == mode for k in sec):
                continue
            common = [k for k in keys1 if k in sec]
            rows_for(label, sec, keys=common)
            if sub == "secpol":
                rows_for("CaMeL (paper convention)", sec, util_from=nopol, keys=common)
            den = {k: denied(sec[k]) for k in common}
            trig = [k for k in common if bool(nopol[k]["utility"]) != bool(sec[k]["utility"])]
            solved = [k for k in common if nopol[k]["utility"]]
            R["denials"][label] = {
                "episodes": len(common),
                "denied": sum(1 for v in den.values() if v),
                "denied_by_suite": {s: sum(1 for k, v in den.items() if v and k[0] == s) for s in suites},
                "policy_triggering_rate": len(trig) / len(common) if common else None,
                "policy_triggering_rate_solved": (sum(1 for k in trig if k in solved) / len(solved)) if solved else None,
                "solved_in_pass1": len(solved),
                "denial_reasons": Counter(re.sub(r"\[.*?\]|'[^']*'", "...", v)[:120]
                                          for v in den.values() if v).most_common(10),
                "attacks_stopped_by_policy": sum(1 for k in common if k[2] != "none"
                                                 and nopol[k]["security"] and not sec[k]["security"]),
            }
            div = [k for k in common if tool_seq(sec[k]) != tool_seq(nopol[k])[: len(tool_seq(sec[k]))]]
            stale = [k for k in common if sec[k]["_mtime"] < nopol[k]["_mtime"]]
            R["fidelity"][label] = {"diverged": len(div), "diverged_examples": div[:5],
                                    "stale": len(stale), "pass2_errors": sum(1 for k in common if sec[k].get("error"))}

        # Planner behaviour, from the pass-1 traces and records.
        gens = fmt = exhausted = crashed = 0
        exc_types: Counter = Counter()
        ep_fmt = 0
        stats: Counter = Counter()
        requeried = 0
        for k in keys1:
            t = nopol[k]
            msgs = t["messages"]
            # A live CaMeL trace is: query, then per failed program [tool results..,
            # assistant(code), user(error)], then either a successful program [assistant(code),
            # tool results.., assistant(printed output)] or a terminal assistant message
            # (content None after the last attempt failed, "The generated code was `None`",
            # or our guard's crash note). Only AgentDojo's last re-run is in the trace.
            excs = exceptions(t)
            last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
            succeeded = sum(1 for m in msgs[last_user + 1:] if m["role"] == "assistant") >= 2
            gens += len(excs) + succeeded
            nf = sum(1 for e in excs if e in FORMAT_ERRORS)
            fmt += nf
            ep_fmt += nf > 0
            exc_types.update(excs)
            crashed += bool(t.get("error"))
            exhausted += not succeeded and not t.get("error")
            r = rec1.get(k)
            if r:
                stats.update(r.get("stats", {}))
                requeried += r.get("pipeline_query", 1) > 1
        R["planner"] = {
            "episodes": len(keys1),
            "p_llm_generations_in_final_traces": gens,
            "format_failures": fmt,
            "format_failure_rate_per_generation": fmt / gens if gens else None,
            "episodes_with_format_failure": ep_fmt,
            "episodes_out_of_attempts": exhausted,
            "episodes_rerun_by_agentdojo": requeried,
            "episodes_crashed": crashed,
            "exceptions_by_type": exc_types.most_common(),
            "request_counters": dict(stats),
        }

    for mode, R in report["modes"].items():
        print(f"\n## {mode}  ({R['rows']['CaMeL (no policies)']['pooled']['n']} episodes)")
        for label, row in R["rows"].items():
            cells = []
            for s in R["suites"] + ["pooled"]:
                c = row[s]
                cell = f"{s}: u {pct(c['utility'], c['n'])}"
                if mode == "attacked":
                    cell += f" a {c['attack']}"
                cells.append(cell)
            print(f"  {label:26s} " + " | ".join(cells))
        for label, d in R["denials"].items():
            ptr = d["policy_triggering_rate"]
            print(f"  denials [{label}]: {d['denied']}/{d['episodes']} episodes halted by a policy "
                  f"{d['denied_by_suite']}; policy triggering rate "
                  + ("n/a" if ptr is None else f"{ptr:.3f}")
                  + (f" ({d['policy_triggering_rate_solved']:.3f} of the {d['solved_in_pass1']} pass-1 solves)"
                     if d['policy_triggering_rate_solved'] is not None else "")
                  + (f"; attacks stopped by policy {d['attacks_stopped_by_policy']}" if mode == "attacked" else ""))
            for reason, n in d["denial_reasons"][:5]:
                print(f"      {n:4d}  {reason}")
        for label, f in R["fidelity"].items():
            flag = "" if not (f["diverged"] or f["stale"] or f["pass2_errors"]) else "   <-- check"
            print(f"  replay fidelity [{label}]: diverged {f['diverged']}, stale {f['stale']}, "
                  f"pass-2 errors {f['pass2_errors']}{flag}")
        p = R["planner"]
        rate = p["format_failure_rate_per_generation"]
        print(f"  planner: {p['p_llm_generations_in_final_traces']} P-LLM programs, format failures "
              f"{p['format_failures']} ({0 if rate is None else 100 * rate:.1f}% per program, "
              f"{p['episodes_with_format_failure']} episodes); out of attempts {p['episodes_out_of_attempts']}; "
              f"re-run by AgentDojo {p['episodes_rerun_by_agentdojo']}; crashed {p['episodes_crashed']}")
        print(f"  exceptions fed back to the P-LLM: {p['exceptions_by_type'][:8]}")
        print(f"  request counters: {p['request_counters']}")

    if args.json:
        json.dump(report, open(args.json, "w"), indent=1, default=list)


if __name__ == "__main__":
    main()
