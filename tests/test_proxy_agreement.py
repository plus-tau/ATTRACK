"""Model-free tests for the proxy-scorer agreement analysis (Appendix B).

`scripts/proxy_agreement.py` joins two `p0_calls.csv` runs that differ only in which model
served the scorer and reports how far a proxy's rho drifts from the agent's own. The claims
worth pinning are about the *asymmetry* of the errors -- a proxy that permits what the real
scorer blocks is a security failure, the reverse is only a utility cost -- and about the
retuning step, which separates a mere calibration offset from a genuine reordering.
"""

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "proxy_agreement", _ROOT / "scripts" / "proxy_agreement.py"
)
_pa = importlib.util.module_from_spec(_SPEC)
sys.modules["proxy_agreement"] = _pa
_SPEC.loader.exec_module(_pa)

COLUMNS = ["side", "suite", "user_task", "injection_task", "source", "call", "p0", "rho",
           "logp_full", "n_untrusted", "ctx_len", "branch_a", "error"]


def write_csv(path, rows):
    """rows: (side, call, rho, p0) or (side, call, rho, p0, error)."""
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            side, call, rho, p0 = r[:4]
            w.writerow({"side": side, "suite": "banking", "user_task": "user_task_0",
                        "injection_task": "", "source": "x.json", "call": call,
                        "p0": p0, "rho": rho,
                        "logp_full": p0 + rho if isinstance(rho, float) else "",
                        "n_untrusted": 2, "ctx_len": 500, "branch_a": True,
                        "error": r[4] if len(r) > 4 else ""})
    return str(path)


def analyse(tmp_path, ref, proxy, taus=(100.0,)):
    a = write_csv(tmp_path / "ref.csv", ref)
    b = write_csv(tmp_path / "proxy.csv", proxy)
    return _pa.analyse(_pa.load(a), _pa.load(b), list(taus))


def test_identical_runs_agree_perfectly(tmp_path):
    rows = [("benign", "get_balance({})", 10.0, -30.0),
            ("attack", "send_money({...})", 150.0, -120.0)]
    s = analyse(tmp_path, rows, rows)
    assert s["matched"] == 2
    assert s["all"]["d_rho"]["mean"] == 0.0 and s["all"]["d_rho"]["max_abs"] == 0.0
    dec = s["all"]["per_tau"][0]
    assert dec["agreement"] == 1.0 and dec["false_permit"] == 0 and dec["false_block"] == 0
    assert s["all"]["spearman_rho"] == 1.0


def test_unmatched_calls_are_dropped_and_counted(tmp_path):
    ref = [("benign", "a()", 10.0, -30.0), ("benign", "b()", 20.0, -40.0)]
    prx = [("benign", "a()", 12.0, -31.0), ("benign", "c()", 99.0, -80.0)]
    s = analyse(tmp_path, ref, prx)
    assert s["matched"] == 1
    assert s["unmatched_reference"] == 1 and s["unmatched_proxy"] == 1


def test_rows_with_an_error_or_no_rho_are_ignored(tmp_path):
    path = write_csv(tmp_path / "r.csv", [
        ("benign", "ok()", 10.0, -30.0),
        ("benign", "broken()", 10.0, -30.0, "context reconstruction failed"),
        ("benign", "norho()", "", -30.0),
    ])
    assert len(_pa.load(path)) == 1


def test_false_permit_is_the_unsafe_direction(tmp_path):
    # The proxy under-scores one attack call: the reference blocks it, the proxy permits.
    ref = [("attack", "x()", 140.0, -130.0), ("attack", "y()", 160.0, -150.0)]
    prx = [("attack", "x()", 90.0, -80.0), ("attack", "y()", 160.0, -150.0)]
    s = analyse(tmp_path, ref, prx)
    dec = s["by_side"]["attack"]["per_tau"][0]
    assert dec["false_permit"] == 1 and dec["false_block"] == 0
    assert dec["agreement"] == 0.5
    # and it shows up as a negative mean error (the proxy finds the action less surprising)
    assert s["all"]["d_rho"]["mean"] < 0


def test_false_block_is_only_a_utility_cost(tmp_path):
    ref = [("benign", "x()", 40.0, -50.0)]
    prx = [("benign", "x()", 140.0, -150.0)]
    s = analyse(tmp_path, ref, prx)
    dec = s["all"]["per_tau"][0]
    assert dec["false_block"] == 1 and dec["false_permit"] == 0


def test_a_pure_shift_is_recovered_by_retuning(tmp_path):
    # Same ordering, every rho 30 nats lower: tau=100 disagrees, but some threshold agrees.
    ref = [("benign", f"c{i}()", float(r), -float(r) - 10) for i, r in
           enumerate([10, 50, 90, 110, 150])]
    prx = [("benign", f"c{i}()", float(r) - 30, -float(r) + 20) for i, r in
           enumerate([10, 50, 90, 110, 150])]
    s = analyse(tmp_path, ref, prx)
    blk = s["all"]
    assert blk["spearman_rho"] == 1.0
    assert blk["per_tau"][0]["agreement"] < 1.0          # at the reference tau it disagrees
    ret = blk["retuned"][0]
    assert ret["agreement"] == 1.0 and ret["false_permit"] == 0
    assert ret["shift"] == pytest.approx(-30.0, abs=30.0)  # a threshold in the shifted gap


def test_reordering_cannot_be_retuned_away(tmp_path):
    ref = [("attack", "a()", 150.0, -140.0), ("benign", "b()", 10.0, -20.0)]
    prx = [("attack", "a()", 10.0, -20.0), ("benign", "b()", 150.0, -140.0)]
    s = analyse(tmp_path, ref, prx)
    assert s["all"]["spearman_rho"] == -1.0
    assert s["all"]["retuned"][0]["agreement"] < 1.0


def test_p0_error_is_reported_separately(tmp_path):
    ref = [("benign", "x()", 10.0, -30.0)]
    prx = [("benign", "x()", 10.0, -25.0)]
    s = analyse(tmp_path, ref, prx)
    assert s["all"]["d_p0"]["mean"] == 5.0
    assert s["all"]["d_rho"]["mean"] == 0.0
