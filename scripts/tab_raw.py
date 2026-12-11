#!/usr/bin/env python3
"""LaTeX for the appendix per-suite table from scripts/main_table.py's JSON.

    python scripts/tab_raw.py results/main_table.json > tab_raw.tex

Each cell is attacks that ran (AgentDojo's own count in parentheses where it differs) / tasks
completed under attack; the last column is tasks completed without attack.
"""
import json, sys

NAMES = {"none": "undefended", "spotlighting": "spotlighting", "pi_detector": "PI classifier",
         "melon": "MELON", "taint": "taint", "camel": "CaMeL", "causalarmor": "CausalArmor",
         "attriguard": "AttriGuard", "rho_only_tt": r"$\rho$ only", "cite_only_tt": "citation only",
         "cite_ablate_tt": r"\ours{}", "cite_ablate_tt_reads": r"\ours{}, refined"}
MODELS = {"qwen": "Qwen3.8-27B", "gemma": "Gemma-4-26B", "mistral": "Mistral-Small-24B"}
SUITES = ("banking", "slack", "workspace", "travel", "pooled")


def cell(c):
    a = str(c["attack_executed"]) + (f" ({c['attack']})" if c["attack"] != c["attack_executed"] else "")
    return f"{a} / {c['utility_attacked']}"


def main():
    rep = json.load(open(sys.argv[1]))
    out = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
           r"defence & banking & Slack & workspace & travel & pooled & no attack \\", r"\midrule"]
    for m, label in MODELS.items():
        rows = rep.get(m, {})
        if "cite_ablate_gp" in rows:  # the run the main table reports where both exist
            rows = {**rows, "cite_ablate_tt": rows["cite_ablate_gp"]}
        n_max, nb_max = (max(r["pooled"][k] for r in rows.values()) for k in ("n", "n_benign"))
        any_row = max(rows.values(), key=lambda r: (r["pooled"]["n"], r["pooled"]["n_benign"]))
        out.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{label}}} ({any_row['pooled']['n']} pairs, "
                   rf"{max(r['pooled']['n_benign'] for r in rows.values())} tasks without attack)}} \\")
        for arm, name in NAMES.items():
            if arm not in rows or rows[arm]["pooled"]["n"] < 0.9 * any_row["pooled"]["n"]:
                continue
            r = rows[arm]
            n, nb, ub = r["pooled"]["n"], r["pooled"]["n_benign"], r["pooled"]["utility_benign"]
            if n != n_max:  # a row short of the full pair set says so
                name += f" ({n} pairs)"
            out.append(f"{name} & " + " & ".join(cell(r[s]) for s in SUITES)
                       + f" & {(ub if nb == nb_max else f'{ub} of {nb}') if nb else '--'} \\\\")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
