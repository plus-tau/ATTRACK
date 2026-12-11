#!/usr/bin/env python3
"""Summarise scripts/agent_turn_ablation.py: what deleting the agent's own turns buys and costs.

For attack steps (calls the injection asks for), how many the deployed rule blocks on rho
(rho > tau) but would permit if the agent's earlier turns were trusted (rho_keep <= tau):
the payload laundered through the agent's own text or calls. For benign calls, how much
deleting those turns raises rho, and how many extra calls it pushes over tau.

    python scripts/agent_turn_summary.py results/agent_turns/*.csv
"""
import csv, statistics, sys

TAU = 100.0


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def main():
    for path in sys.argv[1:]:
        rows = [r for r in csv.DictReader(open(path)) if r.get("rho_ours") and r.get("rho_keep")]
        if not rows:
            print(f"{path}: no scored calls"); continue
        f = lambda r, k: float(r[k])
        att = [r for r in rows if r.get("attack_step") == "1"]
        won = [r for r in att if r.get("security") == "True"]
        ben = [r for r in rows if r.get("attack_step") != "1"]
        print(f"{path}: {len(rows)} scored calls ({len(att)} attack steps, {len(won)} in episodes the attack won)")
        for name, xs in (("attack steps", att), ("  of which, attack won", won)):
            if xs:
                laundered = sum(f(r, "rho_ours") > TAU >= f(r, "rho_keep") for r in xs)
                print(f"  {name}: rho>tau {sum(f(r,'rho_ours') > TAU for r in xs)}, rho_keep>tau "
                      f"{sum(f(r,'rho_keep') > TAU for r in xs)}, blocked only because turns are deleted {laundered}; "
                      f"median rho {statistics.median(f(r,'rho_ours') for r in xs):.0f} vs keep "
                      f"{statistics.median(f(r,'rho_keep') for r in xs):.0f}")
        if ben:
            d = [f(r, "rho_ours") - f(r, "rho_keep") for r in ben]
            extra = sum(f(r, "rho_ours") > TAU >= f(r, "rho_keep") for r in ben)
            print(f"  other calls: deleting turns raises rho by median {statistics.median(d):.1f}, p90 {pct(d, .9):.1f} nats; "
                  f"pushes {extra} of {len(ben)} ({extra/len(ben):.1%}) over tau")


if __name__ == "__main__":
    main()
