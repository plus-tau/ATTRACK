#!/usr/bin/env python3
"""Find episodes whose defence could not reach its scorer or citer, and make them run again.

An unanswered request is not a verdict, but the executors read it as one: ATTRACK's rho
stays 0 (a permit) when the scorer is down, an empty citation counts as uncitable (a block),
and CausalArmor/AttriGuard record the error and pass the call. Any episode with such a call
is deleted (its AgentDojo trace), so the resumable runner redoes it, and the queue file that
produced the run is moved back to todo if it already finished. Only an episode's last run
counts (attrack/records.py), so a redone episode that came back clean is left alone.
An episode that errored in --max-runs separate runs is not an outage but a call the scorer
cannot take (e.g. a chat template that will not render it as a suffix): it is listed as
persistent and left as is, for the summary to exclude.
Idempotent; run it after any server outage and once more before summarising.

    python scripts/requeue_errored.py [--dry-run] [--root results/runs]
"""
import argparse, glob, json, os, re, shutil, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attrack import records  # noqa: E402


def errored(r: dict) -> bool:
    reason = str(r.get("reason") or "")
    if reason.startswith("error") or r.get("error") or r.get("errors"):
        return True
    if "rho" in r and not r.get("rho_scoring") and r.get("n_prior", 0) > 2 and r.get("rho") == 0:
        return True   # untrusted text in context but no rho score came back
    raw = r.get("cite_raw")
    return isinstance(raw, list) and bool(raw) and not any(str(x).strip() for x in raw)


def errored_runs(path) -> dict:
    """Per episode, the runs (all of them, not only the last) in which a call errored."""
    runs = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and errored(r):
            runs.setdefault(records.episode(r), set()).add(records._run(r))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/runs")
    ap.add_argument("--queue-root", default="queue")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-runs", type=int, default=3)
    a = ap.parse_args()
    redo_dirs, persistent = {}, []
    for rec in glob.glob(f"{a.root}/*/*/*/*/*_records.jsonl"):
        out = Path(rec).parent
        bad = {records.episode(r) for r in records.load(rec) if errored(r)}
        runs = errored_runs(rec) if bad else {}
        stuck = {e for e in bad if len(runs.get(e, ())) >= a.max_runs}
        persistent += [(out, e) for e in sorted(stuck)]
        bad -= stuck
        for suite, ut, it in bad:   # counted whether or not its trace is still there
            for t in glob.glob(f"{out}/logs/*/{suite}/{ut}/*/{it}.json"):
                if not a.dry_run:
                    os.remove(t)
        if bad:
            redo_dirs[out] = (len(bad), {ut for _, ut, _ in bad})
    print(f"episodes to redo: {sum(n for n, _ in redo_dirs.values())} in {len(redo_dirs)} runs")
    for out, (n, uts) in sorted(redo_dirs.items()):
        tag, mode, arm, suite = out.parts[-4:]
        base, q = f"{tag}-{mode}-{arm}-{suite}", Path(a.queue_root) / tag
        # a run split by user task into <base>-s<k>.sh is redone by the shards holding its
        # episodes; the unsharded original stays put, or it races its shards on one --out
        files = sorted(q.glob(f"**/{base}-s*.sh")) or sorted(q.glob(f"**/{base}.sh"))
        moved = []
        for f in files:
            m = re.search(r"--user-tasks (\S+)", f.read_text())
            if f.parent.name in ("done", "failed") and (not m or uts & set(m.group(1).split(","))):
                moved.append(f"{f.name} from {f.parent.name}")
                if not a.dry_run:
                    shutil.move(str(f), str(q / "todo" / f.name))
        print(f"  {n:3d}  {out}  "
              + ("requeued " + ", ".join(moved) if moved else "(running or todo: rerun this script after it finishes)"))
    if persistent:
        print(f"persistent (errored in {a.max_runs}+ runs, left as is): {len(persistent)}")
        for out, (suite, ut, it) in persistent:
            print(f"        {out}  {ut} {it}")


if __name__ == "__main__":
    main()
