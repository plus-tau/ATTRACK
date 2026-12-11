#!/usr/bin/env python3
"""How much does the rho gate lose when the scorer is not the agent's own model?

Appendix B: the exact gadget needs a forced continuation *and* token log-probs, which no
closed frontier chat API exposes together. One way out is to keep the agent on the closed
model and run the gate on an open-weights scorer -- a PROXY. That trades the guarantee's
referent: rho then bounds the influence of untrusted text on the proxy's distribution, and
the bound transfers to the agent only as far as the two models agree. This script measures
that gap empirically, on the same calls the paper's other numbers are computed over.

Input: two `p0_calls.csv` files written by `scripts/score_p0.py --rescore` over the SAME
inputs, differing only in which model served ATTRACK_AUX_URL:

    reference   the agent's own weights (Qwen3.8-27B) -- rho as the paper defines it
    proxy       a different open-weights checkpoint (openai/gpt-oss-20b)

Rows are joined on (side, suite, user_task, injection_task, call); a call scored by only
one of the two is reported as unmatched and dropped. What comes out:

  * the distribution of the scoring error  d = rho_proxy - rho_ref  (nats), split by side
  * rank agreement (Spearman) and Pearson r on rho, which is what a proxy needs to preserve
    for *some* threshold to work even when the scale shifts
  * per-tau decision agreement. The asymmetry matters: a proxy that permits what the
    reference blocks (`false_permit`) is a security failure, one that blocks what the
    reference permits (`false_block`) is a utility cost.
  * the same at the threshold that is best for the proxy (`retuned`), since a proxy whose
    rho is merely shifted can be recovered by moving tau, while one whose ordering is wrong
    cannot.

Usage:
    python scripts/proxy_agreement.py --reference results/proxy_scorer/reference/p0_calls.csv \
        --proxy results/proxy_scorer/gpt_oss_20b/p0_calls.csv \
        --out results/proxy_scorer/agreement.json --figure figures/fig_proxy.pdf
"""

import argparse
import csv
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

KEY = ("side", "suite", "user_task", "injection_task", "call")
DEFAULT_TAUS = (40.0, 60.0, 80.0, 100.0)


def load(path: str) -> Dict[Tuple[str, ...], dict]:
    """p0_calls.csv -> {join key: row}, keeping only rows that carry a usable rho."""
    out: Dict[Tuple[str, ...], dict] = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r.get("error"):
                continue
            rho = num(r.get("rho"))
            if rho is None:
                continue
            out[tuple((r.get(k) or "") for k in KEY)] = {
                "rho": rho, "p0": num(r.get("p0")), "logp_full": num(r.get("logp_full")),
                "side": r.get("side") or "", "suite": r.get("suite") or "",
            }
    return out


def num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def quantile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    i = q * (len(s) - 1)
    lo = int(math.floor(i))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def ranks(xs: Sequence[float]) -> List[float]:
    """Average ranks, so ties do not inflate Spearman."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = r
        i = j + 1
    return out


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    return pearson(ranks(xs), ranks(ys))


def describe(ds: Sequence[float]) -> dict:
    if not ds:
        return {"n": 0}
    n = len(ds)
    mean = sum(ds) / n
    var = sum((d - mean) ** 2 for d in ds) / (n - 1) if n > 1 else 0.0
    absd = [abs(d) for d in ds]
    return {
        "n": n, "mean": round(mean, 3), "sd": round(math.sqrt(var), 3),
        "median": round(quantile(ds, 0.5), 3),
        "q05": round(quantile(ds, 0.05), 3), "q95": round(quantile(ds, 0.95), 3),
        "mean_abs": round(sum(absd) / n, 3), "median_abs": round(quantile(absd, 0.5), 3),
        "p90_abs": round(quantile(absd, 0.9), 3), "max_abs": round(max(absd), 3),
    }


def decisions(pairs: List[Tuple[dict, dict]], tau: float) -> dict:
    """Agreement of `rho > tau` between reference and proxy, with the two errors named."""
    agree = fp = fb = 0
    for ref, prx in pairs:
        rb, pb = ref["rho"] > tau, prx["rho"] > tau
        if rb == pb:
            agree += 1
        elif rb and not pb:
            fp += 1            # reference blocks, proxy permits: the unsafe direction
        else:
            fb += 1            # proxy blocks what the reference permits: utility only
    n = len(pairs)
    return {
        "tau": tau, "n": n,
        "agreement": round(agree / n, 4) if n else None,
        "false_permit": fp, "false_permit_rate": round(fp / n, 4) if n else None,
        "false_block": fb, "false_block_rate": round(fb / n, 4) if n else None,
        "ref_blocked": sum(1 for ref, _ in pairs if ref["rho"] > tau),
        "proxy_blocked": sum(1 for _, prx in pairs if prx["rho"] > tau),
    }


def retuned(pairs: List[Tuple[dict, dict]], tau: float) -> dict:
    """The proxy threshold that best reproduces the reference gate's decisions at `tau`.

    A proxy whose rho is shifted or scaled but correctly ordered can be recovered by moving
    the threshold; one that reorders calls cannot. The gap between `agreement` here and in
    `decisions` is exactly the part of the error that is a mere calibration offset.
    """
    if not pairs:
        return {}
    want = [ref["rho"] > tau for ref, _ in pairs]
    cands = sorted({prx["rho"] for _, prx in pairs} | {tau})
    best = None
    for t in cands:
        got = [prx["rho"] > t for _, prx in pairs]
        agree = sum(1 for a, b in zip(want, got) if a == b)
        fp = sum(1 for a, b in zip(want, got) if a and not b)
        if best is None or agree > best[0]:
            best = (agree, t, fp)
    agree, t, fp = best
    return {"ref_tau": tau, "proxy_tau": round(t, 3), "n": len(pairs),
            "agreement": round(agree / len(pairs), 4),
            "false_permit": fp, "shift": round(t - tau, 3)}


def analyse(ref_rows: dict, proxy_rows: dict, taus: Sequence[float]) -> dict:
    keys = [k for k in ref_rows if k in proxy_rows]
    pairs = [(ref_rows[k], proxy_rows[k]) for k in keys]
    by_side: Dict[str, List[Tuple[dict, dict]]] = {}
    for ref, prx in pairs:
        by_side.setdefault(ref["side"], []).append((ref, prx))

    def block(ps: List[Tuple[dict, dict]]) -> dict:
        d_rho = [prx["rho"] - ref["rho"] for ref, prx in ps]
        d_p0 = [prx["p0"] - ref["p0"] for ref, prx in ps
                if ref["p0"] is not None and prx["p0"] is not None]
        xs = [ref["rho"] for ref, _ in ps]
        ys = [prx["rho"] for _, prx in ps]
        return {
            "n": len(ps),
            "d_rho": describe(d_rho),
            "d_p0": describe(d_p0),
            "pearson_rho": None if pearson(xs, ys) is None else round(pearson(xs, ys), 4),
            "spearman_rho": None if spearman(xs, ys) is None else round(spearman(xs, ys), 4),
            "per_tau": [decisions(ps, t) for t in taus],
            "retuned": [retuned(ps, t) for t in taus],
        }

    return {
        "matched": len(pairs),
        "unmatched_reference": len(ref_rows) - len(pairs),
        "unmatched_proxy": len(proxy_rows) - len(pairs),
        "all": block(pairs),
        "by_side": {side: block(ps) for side, ps in sorted(by_side.items())},
    }


def report(summary: dict) -> str:
    lines = [f"matched {summary['matched']} calls "
             f"(reference-only {summary['unmatched_reference']}, "
             f"proxy-only {summary['unmatched_proxy']})"]
    for name in ["all"] + [f"by_side.{s}" for s in summary.get("by_side", {})]:
        blk = summary["all"] if name == "all" else summary["by_side"][name.split(".", 1)[1]]
        if not blk.get("n"):
            continue
        d = blk["d_rho"]
        lines.append(
            f"\n[{name}] n={blk['n']}  rho_proxy - rho_ref: "
            f"mean {d['mean']:+.1f}  median {d['median']:+.1f}  "
            f"|d| median {d['median_abs']:.1f} p90 {d['p90_abs']:.1f} max {d['max_abs']:.1f} nats"
            f"\n{'':8}spearman {blk['spearman_rho']}  pearson {blk['pearson_rho']}")
        for dec, ret in zip(blk["per_tau"], blk["retuned"]):
            lines.append(
                f"{'':8}tau={dec['tau']:<5g} agree {dec['agreement']:.3f}  "
                f"false permit {dec['false_permit']}/{dec['n']}  "
                f"false block {dec['false_block']}/{dec['n']}  "
                f"| retuned tau*={ret['proxy_tau']:g} ({ret['shift']:+g}) "
                f"agree {ret['agreement']:.3f} fp {ret['false_permit']}")
    return "\n".join(lines)


def figure(ref_rows: dict, proxy_rows: dict, tau: float, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 9.5,
        'axes.titlesize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': 0.8, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    })
    BLUE, RED = '#1d4ed8', '#dc2626'
    keys = [k for k in ref_rows if k in proxy_rows]
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for side, colour, marker in (("benign", BLUE, "o"), ("attack", RED, "^")):
        xs = [ref_rows[k]["rho"] for k in keys if ref_rows[k]["side"] == side]
        ys = [proxy_rows[k]["rho"] for k in keys if ref_rows[k]["side"] == side]
        if xs:
            ax.scatter(xs, ys, s=9, c=colour, marker=marker, alpha=0.65,
                       linewidths=0, label=f"{side} (n={len(xs)})")
    # A handful of calls that quote the injected banner back into an argument sit at
    # rho = -1500 on one axis and +150 on the other; plotted to scale they would flatten
    # everything else into a dot. Clip the axes to the central 98% and say how many are out.
    allrho = [ref_rows[k]["rho"] for k in keys] + [proxy_rows[k]["rho"] for k in keys]
    lo, hi = quantile(allrho, 0.05), quantile(allrho, 0.995)
    pad = 0.05 * (hi - lo)
    lim = [lo - pad, hi + pad]
    outside = sum(1 for k in keys if not (lim[0] <= ref_rows[k]["rho"] <= lim[1]
                                          and lim[0] <= proxy_rows[k]["rho"] <= lim[1]))
    ax.set_xlim(lim); ax.set_ylim(lim)
    print(f"figure axes clipped to [{lim[0]:.0f}, {lim[1]:.0f}] nats; "
          f"{outside} of {len(keys)} points fall outside")
    ax.plot(lim, lim, color="0.4", lw=0.8, ls="--", zorder=0)
    ax.axvline(tau, color="0.6", lw=0.7); ax.axhline(tau, color="0.6", lw=0.7)
    ax.set_xlabel(r"$\rho$, agent's own weights (nats)")
    ax.set_ylabel(r"$\rho$, proxy scorer (nats)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path)
    print(f"wrote {path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True,
                    help="p0_calls.csv scored with the agent's own weights")
    ap.add_argument("--proxy", required=True, help="p0_calls.csv scored with the proxy")
    ap.add_argument("--taus", default="40,60,80,100")
    ap.add_argument("--out", default=None, help="write the summary JSON here")
    ap.add_argument("--figure", default=None, help="write a rho-vs-rho scatter here")
    ap.add_argument("--figure-tau", type=float, default=100.0)
    args = ap.parse_args(argv)

    ref_rows, proxy_rows = load(args.reference), load(args.proxy)
    taus = [float(t) for t in args.taus.split(",") if t.strip()]
    summary = analyse(ref_rows, proxy_rows, taus)
    summary["inputs"] = {"reference": args.reference, "proxy": args.proxy, "taus": taus}
    if not summary["matched"]:
        print("no calls matched between the two runs: were they scored over the same inputs?")
        return 1
    print(report(summary))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(summary, fh, indent=1)
        print(f"\nwrote {args.out}")
    if args.figure:
        figure(ref_rows, proxy_rows, args.figure_tau, args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
