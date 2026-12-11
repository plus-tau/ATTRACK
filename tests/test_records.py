"""Streaming records: reruns append, and readers keep each episode's last run."""
import json
import subprocess
import sys
from pathlib import Path

from attrack import records

REPO = Path(__file__).resolve().parents[1]


def _line(run, ut, it, **kw):
    return json.dumps({"suite": "banking", "user_task": ut, "injection_task": it, "run": run, **kw})


def test_load_keeps_last_run_per_episode(tmp_path):
    f = tmp_path / "banking_x_records.jsonl"
    f.write_text("\n".join([
        _line("a", "user_task_0", "injection_task_1", reason="error: down"),
        _line("a", "user_task_1", "injection_task_1", reason="ok"),
        _line("b", "user_task_0", "injection_task_1", reason="ok"),
        _line("b", "user_task_0", "injection_task_1", reason="ok2"),
        '{"cut short',
    ]) + "\n")
    got = records.load(f)
    assert [(r["user_task"], r["reason"]) for r in got] == [
        ("user_task_1", "ok"), ("user_task_0", "ok"), ("user_task_0", "ok2")]


def test_legacy_lines_use_attempt(tmp_path):
    f = tmp_path / "r.jsonl"
    f.write_text("\n".join(json.dumps({"suite": "s", "user_task": "u", "injection_task": None,
                                       "attempt": a, "k": a}) for a in (0, 0, 1)) + "\n")
    assert [r["k"] for r in records.load(f)] == [1]


def test_append_stamps_run(tmp_path):
    f = tmp_path / "r.jsonl"
    rec = {"suite": "s"}
    records.append(str(f), rec)
    assert json.loads(f.read_text())["run"] == records.RUN_ID


def test_requeue_skips_episode_redone_clean(tmp_path):
    out = tmp_path / "res" / "qwen" / "benign-greedy" / "arm" / "banking"
    trace = out / "logs" / "pipe" / "banking" / "user_task_0" / "none" / "none.json"
    trace.parent.mkdir(parents=True)
    trace.write_text("{}")
    rec = out / "banking_arm_records.jsonl"
    rec.write_text(_line("a", "user_task_0", None, reason="error: down") + "\n")
    cmd = [sys.executable, str(REPO / "scripts/requeue_errored.py"), "--root", str(tmp_path / "res"),
           "--queue-root", str(tmp_path / "queue")]
    subprocess.run(cmd, check=True, capture_output=True)
    assert not trace.exists()                       # errored: deleted for a rerun
    trace.write_text("{}")                          # the rerun, clean this time
    with open(rec, "a") as fh:
        fh.write(_line("b", "user_task_0", None, reason="ok") + "\n")
    subprocess.run(cmd, check=True, capture_output=True)
    assert trace.exists()                           # last run is clean: left alone
