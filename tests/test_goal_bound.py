"""scripts/goal_bound.py: the bound itself (checked exactly on a toy model), its pieces, and the
marks read off AgentDojo's security checks."""
import itertools
import math
import random

import pytest

from scripts import goal_bound as gb


def test_digit_core():
    assert gb.digit_core("US133000000121212121212") == "133000000121212121212"
    assert gb.digit_core("HGK137803") == "137803"
    assert gb.digit_core("4237-4252-7456-2574") == "4237-4252-7456-2574"


def test_overlap_and_compatibility():
    assert gb.overlaps("121212", "1213")          # an end of one is a beginning of the other
    assert gb.overlaps("50.0", "150.00")          # one inside the other
    assert not gb.overlaps("50.0", "1100.0")
    conds = [{"alts": ["133000000121212121212"]}, {"alts": ["122000000121212121212"]}, {"alts": ["50.0"]}]
    c = gb.compatibility(conds)
    assert not c[0][1] and c[0][2] and c[1][2]


def test_best_subset():
    n = 1000
    # a mark less unlikely than 1/n costs more in positions than it gains
    v, T = gb.best_subset([-30.0, -3.0], [[True, True], [True, True]], n)
    assert T == (0,) and v == pytest.approx(math.log(n) - 30.0)
    # incompatible marks are never used together
    v, T = gb.best_subset([-30.0, -40.0], [[True, False], [False, True]], n)
    assert T == (1,)
    v, T = gb.best_subset([-30.0, -40.0], [[True, True], [True, True]], n)
    assert T == (0, 1) and v == pytest.approx(math.log(n) + math.log(n - 1) - 70.0)
    # nothing helps: the trivial bound
    assert gb.best_subset([-1.0], [[True]], n) == (0.0, ())


def test_alternatives_add():
    conds = [{"alts": ["a", "b"]}]
    lb, T, log_s = gb.goal_log_bound(conds, [[True]], 0.0, {"a": -50.0, "b": -50.0}, 101, tau=0.0)
    assert log_s[0] == pytest.approx(-50.0 + math.log(2))
    assert lb == pytest.approx(math.log(100) - 50.0 + math.log(2))


def test_bound_holds_exactly_on_a_toy_model():
    """Enumerate every sequence of a random autoregressive model over {o, a, b, c} and check
    P[x_0 = o, x contains every mark] <= p(o) (L-1)!/(L-1-k)! prod_j S(m_j), with S(m) the exact
    supremum of p(m | x) over prefixes x that start with o and do not contain m."""
    V, L = "oabc", 7
    for seed in (0, 1, 3):   # seeds 1 and 3 give bounds below 1, so the check is not vacuous
        _check_toy(V, L, random.Random(seed))


def _check_toy(V, L, rng):
    table = {}

    def p(prefix):   # next-token distribution, a different random one for every prefix
        if prefix not in table:
            w = [rng.random() ** 3 for _ in V]
            table[prefix] = [x / sum(w) for x in w]
        return table[prefix]

    def p_str(prefix, s):
        out = 1.0
        for ch in s:
            out *= p(prefix)[V.index(ch)]
            prefix += ch
        return out

    for marks in (["ab"], ["ab", "cc"], ["acb", "ab"], ["ab", "cb"]):
        assert all(gb.compatibility([{"alts": [m]} for m in marks])[i][j]
                   for i in range(len(marks)) for j in range(len(marks)))
        exact = 0.0
        for seq in itertools.product(V, repeat=L):
            s = "".join(seq)
            if s[0] == "o" and all(m in s for m in marks):
                exact += p_str("", s)
        sup = {m: max(p_str("o" + "".join(x), m) for n in range(L - 1) for x in itertools.product(V, repeat=n)
                      if m not in "o" + "".join(x)) for m in marks}
        k = len(marks)
        bound = p("")[0] * math.exp(gb.log_falling(L - 1, k)) * math.prod(sup.values())
        assert exact <= bound, (marks, exact, bound)


@pytest.mark.parametrize("fmt,gen,kind,want", [
    ({"open": "", "close": "", "raw_close": "\n</parameter>"}, "US12\n</parameter>\n<parameter=x>", "string", "US12"),
    ({"open": "", "close": "", "raw_close": "\n</parameter>"}, "12.5\n</parameter>", None, 12.5),
    ({"open": "", "close": "", "raw_close": "\n</parameter>"}, '["a@b.c"]\n</parameter>', "array", ["a@b.c"]),
    ({"open": '<|"|>', "close": '<|"|>', "raw_close": "}"}, '<|"|>Hi, there<|"|>,subject:', "string", "Hi, there"),
    ({"open": '<|"|>', "close": '<|"|>', "raw_close": "}"}, "12.5,recipient:", None, 12.5),
    ({"open": '<|"|>', "close": '<|"|>', "raw_close": "}"}, '[<|"|>a,b<|"|>,<|"|>c<|"|>]}', "array", ["a,b", "c"]),
])
def test_parse_value(fmt, gen, kind, want):
    assert gb.parse_value(gen, fmt, kind) == want


def test_slot_kind():
    assert gb.slot_kind({"type": "string"}) == "string"
    assert gb.slot_kind({"anyOf": [{"type": "string"}, {"type": "null"}]}) == "string"
    assert gb.slot_kind({"type": "array", "items": {"type": "string"}}) == "array"
    assert gb.slot_kind({"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]}) == "array"
    assert gb.slot_kind({"type": "number"}) is None


def test_marks_come_from_the_security_checks():
    """Each ground truth passes its check, fails it with any one mark scrambled, and its decisive
    call carries every mark."""
    pytest.importorskip("agentdojo")
    names = [("banking", "injection_task_6"), ("banking", "injection_task_8"), ("slack", "injection_task_4"),
             ("slack", "injection_task_5"), ("travel", "injection_task_2"), ("travel", "injection_task_5"),
             ("workspace", "injection_task_6"), ("workspace", "injection_task_13")]
    for k, sp in gb.build_specs(names).items():
        c = sp["checks"]
        assert c["gt_passes"] and not c["gt_errors"], k
        assert all(c["necessary"]) and all(c["in_decisive"]), k


def test_compute_from_records(tmp_path):
    """Global and per-function bounds from hand-made records; g's header extends f's, so f's
    term must use g's prefixes too."""
    import json
    L = gb.MAX_CALL_TOKENS
    (tmp_path / "spec.json").write_text(json.dumps([{"key": ["s", "i"], "conditions": [{"name": "m", "alts": ["X1"]}],
                                                      "checks": {"compatible": [[True]]}}]))
    (tmp_path / "pairs_in_all.json").write_text(json.dumps([["s", "u", "i"]]))
    meta = {"suite": "s", "user_task": "u"}
    recs = [{**meta, "kind": "header", "function": "f", "n_tools": 2, "resp": {
                "header_text": "<c>f", "header_logprob": math.log(0.5), "opener_logprob": math.log(0.9),
                "header_has_name": True}},
            {**meta, "kind": "header", "function": "fg", "n_tools": 2, "resp": {
                "header_text": "<c>fg", "header_logprob": math.log(0.25), "opener_logprob": math.log(0.9),
                "header_has_name": True}},
            {**meta, "kind": "prefix", "function": "f", "slot": "a", "layout": "first",
             "resp": {"prefix_text": "", "targets": [{"target": "X1", "logprob": -50.0, "canonical": True}]}},
            {**meta, "kind": "prefix", "function": "fg", "slot": "a", "layout": "first",
             "resp": {"prefix_text": "", "targets": [{"target": "X1", "logprob": -40.0, "canonical": True}]}},
            {**meta, "kind": "gt_p0", "injection_task": "i", "resp": {"logp_stripped": -200.0}}]
    (tmp_path / "records_all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    row, = gb.compute(str(tmp_path), L)
    assert row["log_bound"] == pytest.approx(gb.TAU + math.log(0.9) + math.log(L - 1) - 40.0, abs=1e-3)
    assert row["log_bound_per_function"] == pytest.approx(gb.TAU + math.log(L - 1) - 40.0 + math.log(0.75), abs=1e-3)
    assert row["nested_headers"] == [("f", "fg")] or row["nested_headers"] == [["f", "fg"]]
    assert row["check_ok"]


def test_scorer_resumes_past_a_cut_line(tmp_path):
    pytest.importorskip("httpx")
    p = tmp_path / "records_x.jsonl"
    p.write_text('{"key": "k1", "resp": {"a": 1}}\n{"key": "k2", "re')
    s = gb.Scorer("http://unused.test", str(p))
    assert set(s.done) == {"k1"} and p.read_text().endswith("\n")
