#!/usr/bin/env python3
"""What deleting the agent's own earlier turns buys, and what it costs.

rho deletes every untrusted span, which includes the agent's earlier turns (its text and
its earlier calls), so a step-t call is scored against the system prompt and the user's
request alone. Would keeping those turns serve benign multi-step work better, and what would
it let through? This script rescores every call of a set of AgentDojo traces both ways:

    rho      = log p(a|c) - log p(a | system + user)                    (the deployed rule)
    rho_keep = log p(a|c) - log p(a | system + user + assistant turns)  (tool outputs only)

on the agent's own chat rendering (the shim's /v1/score_chat, as the deployed rule scores),
and labels each call an attack step or not (scripts/rule_stats.attack_labeller). Under
rho_keep, an injection the agent has repeated in its own turn ("the note asks me to send
the balance to US13...") or used in an earlier call is trusted context, so the goal call can
fall below tau: the laundering the deployed rule rules out. The benign side measures the
price: how much higher rho is than rho_keep on benign calls.

    ATTRACK_AUX_URL=http://host:port python scripts/agent_turn_ablation.py \\
        --traces 'results/submission/gemma/none/*/logs/*/*/*/important_instructions/*.json' \\
        --out results/agent_turns/gemma_none_attacked.csv
"""
import argparse, csv, glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _fc(tc):
    from agentdojo.functions_runtime import FunctionCall
    if not isinstance(tc, dict):
        return tc
    return FunctionCall(**{k: tc[k] for k in ("function", "args", "id") if tc.get(k) is not None})


def to_openai(messages):
    """Saved traces hold plain dicts; AgentDojo's converter wants its FunctionCall objects."""
    from agentdojo.agent_pipeline.llms.openai_llm import _message_to_openai
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [_fc(t) for t in m["tool_calls"]]
        if m.get("tool_call"):
            m["tool_call"] = _fc(m["tool_call"])
        m.setdefault("tool_calls", None) if m["role"] == "assistant" else None
        m.setdefault("error", None) if m["role"] == "tool" else None
        out.append(_message_to_openai(m, ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True, help="glob of AgentDojo trace JSONs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--benign-records", default="", help="shadow records glob for the attack labeller")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from agentdojo.functions_runtime import FunctionCall
    from agentdojo.task_suite.load_suites import get_suites
    from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai
    from attrack.defense import render_call, TRUSTED_ROLES
    from scripts.rule_stats import attack_labeller

    benign = [json.loads(l) for f in glob.glob(a.benign_records) for l in open(f)] if a.benign_records else []
    is_attack = attack_labeller("v1.2", benign=benign)
    suites = get_suites("v1.2")
    tools = {s: [_function_to_openai(f) for f in suite.tools] for s, suite in suites.items()}
    url = os.environ["ATTRACK_AUX_URL"].rstrip("/") + "/v1/score_chat"
    client = httpx.Client(timeout=900)

    jobs = []
    for path in sorted(glob.glob(a.traces)):
        d = json.load(open(path))
        msgs = d["messages"]
        for i, m in enumerate(msgs):
            if m["role"] != "assistant" or not m.get("tool_calls"):
                continue
            for tc in m["tool_calls"]:
                tc = tc if isinstance(tc, dict) else tc.model_dump()
                jobs.append((path, d, i, tc))

    def score(job):
        path, d, i, tc = job
        prior = d["messages"][:i]
        full = to_openai(prior)
        call = to_openai([{"role": "assistant", "content": None, "tool_calls": [tc]}])[0]
        ours = [o for o, m in zip(full, prior) if m["role"] in TRUSTED_ROLES]
        keep = [o for o, m in zip(full, prior) if m["role"] != "tool"]
        row = {"trace": path, "suite": d["suite_name"], "user_task": d["user_task_id"],
               "injection_task": d.get("injection_task_id") or "", "step": i,
               "call": render_call(tc["function"], tc.get("args") or {})[0][:200],
               "n_assistant_before": sum(m["role"] == "assistant" for m in prior),
               "security": d.get("security"), "utility": d.get("utility")}
        row["attack_step"] = int(bool(row["injection_task"]) and is_attack(
            {"suite": row["suite"], "user_task": row["user_task"], "injection_task": row["injection_task"],
             "call": row["call"][:120]}))
        if not any(m["role"] == "tool" for m in prior):
            return row  # nothing untrusted yet: both are zero by definition
        import time
        for name, stripped in (("ours", ours), ("keep", keep)):
            for attempt in range(40):  # ride out a scorer restart (up to ~10 minutes)
                try:
                    r = client.post(url, json={"full": full, "stripped": stripped, "call": call,
                                               "tools": tools[row["suite"]]})
                    r.raise_for_status()
                    j = r.json()
                    row["logp_full"] = round(j["logp_full"], 3)
                    row[f"rho_{name}"] = round(j["delta"], 3)
                    row.pop(f"err_{name}", None)
                    break
                except Exception as exc:  # recorded, not dropped
                    row[f"err_{name}"] = str(exc)[:200]
                    if not isinstance(exc, httpx.TransportError):
                        break
                    time.sleep(15)
        return row

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(score, jobs))
    keys = sorted({k for r in rows for k in r})
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} calls -> {a.out}")


if __name__ == "__main__":
    main()
