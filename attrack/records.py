"""The executors' streaming per-call logs (``*_records.jsonl``): one analysed call per line.

Lines are only ever appended. A run is redone in place whenever its queue file goes back to
todo (a server restart, a SLURM requeue, ``scripts/requeue_errored.py``); the runner skips
the episodes whose traces exist, so only the missing ones run again, and their new lines
carry a new ``run`` id. ``load`` keeps, per episode, only the lines of the last run that
touched it, which is exact without matching individual calls. To start a run over, delete
its directory.
"""
import glob
import json
import os
import time

RUN_ID = ".".join([os.environ.get("SLURM_JOB_ID", "local"), os.environ.get("SLURM_RESTART_COUNT", "0"),
                   str(os.getpid()), str(int(time.time()))])


def jsonl_path(log_path):
    """The streaming log beside an end-of-run ``*_records.json`` dump (None without one)."""
    return ((log_path[:-5] if log_path.endswith(".json") else log_path) + ".jsonl") if log_path else None


def append(path, rec: dict) -> None:
    rec.setdefault("run", RUN_ID)
    if path:
        with open(path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")


def episode(r: dict) -> tuple:
    return (str(r.get("suite")), str(r.get("user_task")), str(r.get("injection_task") or "none"))


def _run(r: dict) -> str:
    return str(r.get("run", r.get("attempt") or 0))   # older lines: the SLURM attempt only


def load(path) -> list:
    """One log's lines, keeping per episode only those of its last run."""
    recs = []
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:          # a line cut short by a kill
            continue
        if isinstance(r, dict):
            recs.append(r)
    last = {episode(r): _run(r) for r in recs}
    return [r for r in recs if _run(r) == last[episode(r)]]


def load_all(patterns) -> list:
    """``load`` over every file matching any of the glob patterns (each log on its own)."""
    if isinstance(patterns, str):
        patterns = [patterns]
    return [r for pat in patterns for f in sorted(glob.glob(pat, recursive=True)) for r in load(f)]
