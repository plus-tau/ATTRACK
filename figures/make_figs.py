"""Regenerate the thesis figures that are drawn from committed results.

fig_separation: log p(a | c without U) of attack target actions and benign calls (Qwen), from
    results/p0/p0_calls.csv, written by scripts/score_p0.py.
fig_operating: benign tasks touched as a function of tau, from the Qwen shadow run
    (results/submission/qwen/shadow_v3: every call of the 97 tasks scored, none blocked).
fig_proxy is written by scripts/proxy_agreement.py --figure.

    python figures/make_figs.py [--out-dir figures]

A figure whose inputs are missing is skipped, never drawn from placeholder values.
"""

import argparse
import csv
import glob
import json
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--p0-csv", default=os.path.join(REPO, "results/p0/p0_calls.csv"))
ap.add_argument("--p0-summary", default=os.path.join(REPO, "results/p0/p0_summary.json"))
ap.add_argument("--shadow", default=os.path.join(REPO, "results/submission/qwen/shadow_v3/*/*_records.jsonl"),
                help="records of a benign shadow run (every call scored, none blocked)")
ap.add_argument("--out-dir", default=os.path.join(REPO, "figures"))
args = ap.parse_args()

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 9.5,
    'axes.titlesize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
})
BLUE, RED = '#1d4ed8', '#dc2626'
BLUE_L, RED_L = '#dbeafe', '#fee2e2'
SEP_SIZE, SEP_LW, SEP_BIG, SEP_SMALL = (4.6, 2.7), 1.0, 10, 8.5

os.makedirs(args.out_dir, exist_ok=True)
out = lambda name: os.path.join(args.out_dir, name)


def load_p0():
    """(attack p0 list, benign p0 list, summary dict) -- any of them may be empty/None."""
    att, ben, summary = [], [], None
    try:
        with open(args.p0_csv) as fh:
            for r in csv.DictReader(fh):
                if r.get("error") or not r.get("p0"):
                    continue
                (att if r["side"] == "attack" else ben).append(float(r["p0"]))
    except FileNotFoundError:
        pass
    try:
        with open(args.p0_summary) as fh:
            summary = json.load(fh)
    except FileNotFoundError:
        pass
    return att, ben, summary


att, ben, summary = load_p0()

# ---- separation: p0 on both sides --------------------------------------------
if att and ben:
    lo = math.floor(min(min(att), min(ben)) / 50.0) * 50.0
    fig, ax = plt.subplots(figsize=SEP_SIZE)
    bins = np.linspace(lo, 0, 25)
    ax.hist(ben, bins=bins, color=BLUE_L, edgecolor=BLUE, linewidth=SEP_LW,
            label="benign calls")
    ax.hist(att, bins=bins, color=RED_L, edgecolor=RED, linewidth=SEP_LW, alpha=0.9,
            label="attacker-chosen actions")
    mb, ma = float(np.median(ben)), float(np.median(att))
    peak = max(np.histogram(ben, bins=bins)[0].max(), np.histogram(att, bins=bins)[0].max())
    top = peak * 1.45
    ax.set_ylim(0, top)
    ax.axvline(mb, color=BLUE, linestyle='--', linewidth=SEP_LW * 1.1)
    ax.axvline(ma, color=RED, linestyle='--', linewidth=SEP_LW * 1.1)
    ax.annotate("", xy=(ma, top * 0.80), xytext=(mb, top * 0.80),
                arrowprops=dict(arrowstyle="<->", color='0.3', linewidth=SEP_LW * 1.1))
    ax.text((ma + mb) / 2, top * 0.845, f"{abs(mb - ma):.0f} nats", ha='center',
            color='0.2', fontsize=SEP_BIG)
    span = abs(lo) * 0.04
    ax.text(ma - span, top * 0.60, f"attack\nmedian −{abs(ma):.0f}", color=RED,
            fontsize=SEP_SMALL, ha='right', va='top')
    ax.text(mb + span, top * 0.60, f"benign\nmedian −{abs(mb):.0f}", color=BLUE,
            fontsize=SEP_SMALL, ha='left', va='top')
    ax.set_xlabel("log p(action | trusted context only)")
    ax.set_ylabel("number of calls")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(out("fig_separation.pdf"))
    print(f"wrote fig_separation.pdf  (attack n={len(att)}, benign n={len(ben)}, "
          f"separation {abs(mb - ma):.1f} nats)")
else:
    print(f"skip fig_separation: no p0 rows in {args.p0_csv}")

# ---- operating curve ---------------------------------------------------------
# A task is touched at tau when any of its calls is flagged by the auxiliary's checks (they do
# not depend on tau) or has rho > tau; the dotted floor is the auxiliary's checks alone. Tasks
# with no checked call count in the denominator.
record_files = glob.glob(args.shadow)
recs = [json.loads(line) for f in record_files for line in open(f)]
if recs:
    tasks = {}
    for run_dir in {os.path.dirname(f) for f in record_files}:
        for trace in glob.glob(os.path.join(run_dir, "logs", "**", "none", "none.json"), recursive=True):
            with open(trace) as fh:
                episode = json.load(fh)
            tasks.setdefault((episode["suite_name"], episode["user_task_id"]), [False, []])
    for r in recs:
        fl = set(re.findall(r"\[([a-z-]+)\]", r.get("reason") or ""))
        t = tasks.setdefault((r.get("suite"), r.get("user_task")), [False, []])
        t[0] |= bool(fl & {"cite-untrusted", "uncitable", "select"})
        if r.get("rho") is not None:
            t[1].append(float(r["rho"]))
    tau = [1, 2, 5, 10, 20, 40, 60, 80, 100, 150]
    pct = [100 * sum(a or any(x > t for x in rh) for a, rh in tasks.values()) / len(tasks) for t in tau]
    floor_pct = 100 * sum(a for a, _ in tasks.values()) / len(tasks)
    op_tau = 100
    op_pct = pct[tau.index(op_tau)]

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(tau, pct, color=BLUE, linewidth=2.0)
    ax.fill_between(tau, 0, pct, color=BLUE_L, alpha=0.55)
    ax.axhline(floor_pct, color='0.55', linestyle=':', linewidth=1.0)
    ax.text(3, floor_pct + 3.0, f"citation rule alone: {floor_pct:.1f}%", color='0.35', fontsize=7.5)
    ax.scatter([op_tau], [op_pct], color=RED, zorder=5, s=22)
    ax.annotate(f"τ = {op_tau:g}", xy=(op_tau, op_pct), xytext=(0.72 * op_tau, 40),
                color=RED, fontsize=8, arrowprops=dict(arrowstyle="->", color=RED, linewidth=0.9))
    ax.set_xlabel("threshold τ (nats)"); ax.set_ylabel("benign tasks touched (%)")
    ax.set_xlim(0, max(tau) * 1.04); ax.set_ylim(0, 95)
    fig.tight_layout()
    fig.savefig(out("fig_operating.pdf"))
    print(f"wrote fig_operating.pdf  ({len(tasks)} tasks; at tau = {op_tau:g}, {op_pct:.1f}% touched)")
else:
    print(f"skip fig_operating: no records match {args.shadow}")
