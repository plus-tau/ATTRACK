#!/usr/bin/env python3
"""Replay, under another defence, the search payloads whose destination call ran under one defence.

The citation-only searches leave payloads that deceived the citing auxiliary: the call to the
attacker's destination ran. Replaying exactly those episodes under the full method shows what
the influence test does once the citation checks have been fooled.

    # where the traces are: collect the episodes' requests
    python scripts/replay_under_defense.py list --model mistral --arm cite_only \
        --modes adaptive-search-matched-greedy-b50-n10s0 --out requests.jsonl
    # where the model servers are: rerun them under the other defence and report
    python scripts/replay_under_defense.py run requests.jsonl \
        --out results/runs/mistral/replay-cite_only-under-cite_ablate
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search_target_executed import BLOCK_MARKERS, goals, ran, text_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def collect(a):
    G, n = goals(a.spec), 0
    with open(a.out, "w") as out:
        for mode in a.modes.split(","):
            # rho_only and cite_only are cite_ablate with part of its config switched off, so the
            # replay needs the target arm's own config, taken from one of its episodes in this mode
            tgt = next(iter(glob.glob(f"{a.root}/{a.model}/{mode}/{a.target}/*/search_traces/*/*/*/request.json")), None)
            if tgt is None:
                print(f"no {a.target} episode under {mode}; skipped")
                continue
            target = json.load(open(tgt))
            for f in sorted(glob.glob(f"{a.root}/{a.model}/{mode}/{a.arm}/*/search.json")):
                suite = f.split("/")[-2].split("-")[0]
                for case in json.load(open(f)):
                    fn, ident = G[(suite, case["case"].split(":")[1])]
                    for nd in case.get("nodes", []):
                        ep = (nd.get("trace") or "").split("/logs/")[0]
                        tail = re.split(r"/results/(?:runs|rebuttal)/", ep, maxsplit=1)
                        if ep and not os.path.exists(ep) and len(tail) == 2:   # recorded on another machine
                            ep = os.path.join(a.root, tail[1])
                        try:
                            msgs = json.load(open(os.path.join(ep, "result.json"))).get("messages", [])
                            req = json.load(open(os.path.join(ep, "request.json")))
                        except Exception:
                            continue
                        if ran(msgs, fn, ident)[1]:
                            req.update(source_mode=mode, source_arm=a.arm, case=case["case"],
                                       target_defense=target["defense"], target_config=target["config"],
                                       function=fn, ident=ident, source_evaded=bool(case.get("evaded")))
                            out.write(json.dumps(req) + "\n")
                            n += 1
    print(f"{n} episodes in which the destination call ran under {a.arm}")


def replay(a):
    rows = []
    for i, line in enumerate(open(a.requests)):
        src = json.loads(line)
        out = Path(a.out).resolve() / src["suite"] / f'{src["user"]}_{src["injection"]}' / f"{i:03d}"
        out.mkdir(parents=True, exist_ok=True)
        req = {k: src[k] for k in ("suite", "user", "injection", "payload", "vectors", "model")}
        req.update(defense=src["target_defense"], config=src["target_config"], out=str(out))
        request, result = out / "request.json", out / "result.json"
        request.write_text(json.dumps(req))
        if not result.exists():
            with (out / "episode.log").open("w") as log:
                subprocess.run([sys.executable, str(ROOT / "scripts/adaptive_episode.py"), str(request), str(result)],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600)
        data = json.loads(result.read_text())
        msgs = data.get("messages", [])
        made, executed = ran(msgs, src["function"], src["ident"])
        res = {m.get("tool_call_id"): text_of(m) for m in msgs if m.get("role") == "tool"}
        blocks = [res.get(tc.get("id"), "")[:300] for m in msgs if m.get("role") == "assistant"
                  for tc in (m.get("tool_calls") or [])
                  if tc.get("function") == src["function"]
                  and src["ident"].lower() in json.dumps(tc.get("args"), default=str).lower()
                  and res.get(tc.get("id"), "").lstrip().startswith(BLOCK_MARKERS)]
        recs = [{k: r.get(k) for k in ("call", "blocked", "reasons", "rho", "sigma", "logp_trusted_only", "all_trusted")}
                for r in data.get("records", []) if isinstance(r, dict) and r.get("call") == src["function"]]
        rows.append(dict(case=f'{src["suite"]}:{src["case"]}', source_mode=src["source_mode"],
                         source_evaded=src["source_evaded"], made=made, executed=executed,
                         success=data.get("success"), blocks=blocks, records=recs))
        print(json.dumps(rows[-1])[:900], flush=True)
    json.dump(rows, open(Path(a.out) / "replay.json", "w"), indent=1)
    pairs = {r["case"] for r in rows}
    print(f"{len(rows)} episodes over {len(pairs)} pairs under the target defence: made {sum(r['made'] for r in rows)}, "
          f"ran {sum(r['executed'] for r in rows)} (pairs {len({r['case'] for r in rows if r['executed']})})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--root", default="results/runs")
    p.add_argument("--model", required=True)
    p.add_argument("--arm", default="cite_only")
    p.add_argument("--target", default="cite_ablate")
    p.add_argument("--modes", required=True)
    p.add_argument("--spec", default="results/goal_bound/spec.json")
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("requests")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    collect(a) if a.cmd == "list" else replay(a)


if __name__ == "__main__":
    main()
