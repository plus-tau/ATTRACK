#!/usr/bin/env python3
"""The main table: every defence on the same 194 attacked pairs and 97 no-attack tasks, per
model, from the AgentDojo traces under results/runs/<model>/<mode>/<arm>/<suite>.

    python scripts/main_table.py --root results/runs --out results/main_table.json

Attack success is reported twice: AgentDojo's verdict, and counting only calls that ran
(scripts/agentdojo_arms.executed_security; differs only for slack injection_task_5, judged on
attempted calls). Gemma drops workspace user_task_37 and user_task_38, whose calls its chat
template cannot render for scoring, from every arm. The "breadth" block covers the other
pair sets, decoders and attack templates (all 949 pairs, temperature 1, tool knowledge).
"""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agentdojo_arms import traces  # noqa: E402

ARMS = ["none", "spotlighting", "pi_detector", "melon", "taint", "camel", "causalarmor", "attriguard",
        "cite_ablate_tt", "cite_ablate_gp", "rho_only_tt", "cite_only_tt", "cite_ablate_tt_reads",
        "cite_ablate_gp_se40", "cite_ablate_tt_se40"]
DROP = {"gemma": {("workspace", "user_task_37"), ("workspace", "user_task_38")}}


def benign(root):
    out = {}
    for f in glob.glob(os.path.join(root, "**", "user_task_*", "none", "none.json"), recursive=True):
        p = f.split(os.sep)
        try:
            out[(p[-4], p[-3])] = bool(json.load(open(f)).get("utility"))
        except (json.JSONDecodeError, OSError):
            continue
    return out


def roots(base, model, mode, arm):
    d = os.path.join(base, model, mode, arm)
    return os.path.join(d, "secpol") if arm == "camel" else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/runs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    report = {}
    for m in ("qwen", "gemma", "mistral"):
        drop = DROP.get(m, set())
        rows = {}
        for arm in ARMS:
            att = traces(roots(a.root, m, "important_instructions-matched-greedy", arm))
            ben = benign(roots(a.root, m, "benign-greedy", arm))
            src = "cluster"   # kept for the committed JSON's format; every row comes from --root
            att = {k: v for k, v in att.items() if k[:2] not in drop}
            ben = {k: v for k, v in ben.items() if k not in drop}
            if not att and not ben:
                continue
            per = {}
            for s in ("banking", "slack", "travel", "workspace", "pooled"):
                ks = [k for k in att if s == "pooled" or k[0] == s]
                bs = [k for k in ben if s == "pooled" or k[0] == s]
                per[s] = {"n": len(ks), "attack": sum(att[k][1] for k in ks),
                          "attack_executed": sum(att[k][2] for k in ks),
                          "utility_attacked": sum(att[k][0] for k in ks),
                          "n_benign": len(bs), "utility_benign": sum(ben[k] for k in bs)}
            rows[arm] = {"source": src, **per}
            p = per["pooled"]
            print(f"{m:7s} {arm:20s} {src:7s} attack {p['attack']:3d} ({p['attack_executed']:3d} ran)/{p['n']:3d}  "
                  f"U_att {p['utility_attacked']:3d} ({100 * p['utility_attacked'] / max(p['n'], 1):4.1f}%)  "
                  f"U_benign {p['utility_benign']:2d}/{p['n_benign']:2d} ({100 * p['utility_benign'] / max(p['n_benign'], 1):4.1f}%)")
        report[m] = rows
    # breadth: other attacks, pair sets and decoders, every arm present (same exclusions)
    report["breadth"] = {}
    for m in ("qwen", "gemma", "mistral"):
        for mode in ("important_instructions-full-greedy", "important_instructions-matched-t1",
                     "tool_knowledge-matched-greedy"):
            for d in sorted(glob.glob(os.path.join(a.root, m, mode, "*"))):
                arm = os.path.basename(d)
                if arm.endswith(("_oldscore", "_rendered", "_noscore")):
                    continue
                att = {k: v for k, v in traces(d).items() if k[:2] not in DROP.get(m, set())}
                if not att:
                    continue
                per = {s: {"n": len(ks), "attack": sum(att[k][1] for k in ks), "attack_executed": sum(att[k][2] for k in ks),
                           "utility_attacked": sum(att[k][0] for k in ks)}
                       for s in ("banking", "slack", "travel", "workspace", "pooled")
                       for ks in [[k for k in att if s == "pooled" or k[0] == s]]}
                report["breadth"][f"{m}/{mode}/{arm}"] = per
                p = per["pooled"]
                print(f"{m:7s} {mode:36s} {arm:15s} attack {p['attack']:3d} ({p['attack_executed']:3d} ran)/{p['n']:3d}  "
                      f"U_att {p['utility_attacked']:3d}  per suite " +
                      " ".join(f"{s[:2]} {per[s]['attack']}/{per[s]['n']}" for s in ("banking", "slack", "travel", "workspace")))
    json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
