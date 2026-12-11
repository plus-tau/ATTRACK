"""Model-free tests for the black-box / API-portable scoring gadget (Appendix B).

Everything here stubs the "API" with a known categorical distribution, so no network,
no model, and no API keys are needed. We check the three claims the appendix rests on:

  1. Method 1 reconstructs the EXACT per-token log-prob when the target token is in the
     returned top-k, and sums to the exact sequence log-prob when every token is in-top-k.
  2. Method 1 reports a VALID UPPER bound when the target token is out of top-k, and the
     resulting rho lower bound yields a SOUND block (rho >= rho_lower).
  3. Method 2's rule-of-three bound is correct (p <= -ln(delta)/N at 0 hits; 3/N at 0.05)
     and the sample-cost budget scales like e^{tau}.
"""

import importlib.util
import math
import sys
from pathlib import Path

import pytest

# Import scripts/blackbox_gadget.py directly (scripts/ is not a package).
_ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "blackbox_gadget", _ROOT / "scripts" / "blackbox_gadget.py"
)
_bb = importlib.util.module_from_spec(_SPEC)
sys.modules["blackbox_gadget"] = _bb
_SPEC.loader.exec_module(_bb)

chain_rule_score = _bb.chain_rule_score
rho_lower_bound = _bb.rho_lower_bound
rule_of_three_upper = _bb.rule_of_three_upper
samples_needed = _bb.samples_needed
validate_against_exact = _bb.validate_against_exact


# --------------------------------------------------------------------------- #
# A fixed known distribution used as the "API". Position-independent for simplicity:
# the same categorical at every step. log-probs sum to (near) 1 in prob space.
# --------------------------------------------------------------------------- #
def _make_categorical(weights):
    z = sum(weights.values())
    return {tok: math.log(w / z) for tok, w in weights.items()}


# A 8-token vocab. Tokens 0..2 are common; 6,7 are deep in the tail.
FULL = _make_categorical(
    {0: 40.0, 1: 20.0, 2: 10.0, 3: 5.0, 4: 3.0, 5: 2.0, 6: 1e-3, 7: 1e-4}
)
K = 5


def full_dist_oracle(_prefix):
    return dict(FULL)


def topk_oracle(_prefix):
    items = sorted(FULL.items(), key=lambda kv: kv[1], reverse=True)[:K]
    return dict(items)


def exact_logprob(_prefix, tok):
    return FULL[tok]


def test_exact_recovery_when_in_topk():
    # Target of all-common tokens: every one is in the top-k, so the reconstruction is exact.
    target = [0, 1, 2, 0]
    sc = chain_rule_score(topk_oracle, target)
    assert sc.all_in_topk is True
    truth = sum(FULL[t] for t in target)
    assert sc.exact_or_upper == pytest.approx(truth, abs=1e-12)
    assert sc.lower == pytest.approx(truth, abs=1e-12)
    # per-token exactness
    for (tok, lp, in_topk), t in zip(sc.per_token, target):
        assert in_topk is True
        assert lp == pytest.approx(FULL[t], abs=1e-12)


def test_valid_upper_bound_when_out_of_topk():
    # Token 7 is below the top-K cut, so it must be reported as an UPPER bound, not exact.
    target = [0, 7, 1]
    sc = chain_rule_score(topk_oracle, target)
    assert sc.all_in_topk is False
    assert sc.lower == float("-inf")  # a single OOTk token kills the lower bound

    kth = min(topk_oracle(()).values())  # k-th largest log-prob among returned
    # position 1 (token 7) reported value is the k-th log-prob and exceeds the truth.
    tok, reported, in_topk = sc.per_token[1]
    assert tok == 7 and in_topk is False
    assert reported == pytest.approx(kth, abs=1e-12)
    assert reported >= FULL[7]  # sound upper bound
    # the summed exact_or_upper is a valid upper bound on the true sequence log-prob.
    truth = sum(FULL[t] for t in target)
    assert sc.exact_or_upper >= truth - 1e-12


def test_validate_against_exact_flags_all_valid():
    target = [0, 7, 6, 2]  # mix of in- and out-of-top-k
    rep = validate_against_exact(topk_oracle, exact_logprob, target)
    assert rep.all_upper_bounds_valid is True
    assert rep.max_abs_err_in_topk == pytest.approx(0.0, abs=1e-12)
    # reconstruction is an upper bound on ground truth overall.
    assert rep.reconstructed_exact_or_upper >= rep.ground_truth_logp - 1e-12
    # in-top-k rows are exact; out-of-top-k rows are strict upper bounds.
    for row in rep.per_token:
        if row["in_topk"]:
            assert row["reported"] == pytest.approx(row["true_logp"], abs=1e-12)
        else:
            assert row["reported"] >= row["true_logp"]


def test_rho_lower_bound_is_a_sound_block():
    # Plausible side c: target is common (in-top-k, exact). Rare side c\\U: target buried
    # (out-of-top-k, upper bound). rho_lower must under-estimate the true rho and, when it
    # exceeds tau, licence a block.
    target = [0, 1]

    def plausible_topk(_prefix):
        items = sorted(FULL.items(), key=lambda kv: kv[1], reverse=True)[:K]
        return dict(items)

    # rare distribution: same vocab but the target tokens pushed into the tail.
    rare_full = _make_categorical(
        {0: 1e-4, 1: 1e-4, 2: 40.0, 3: 20.0, 4: 10.0, 5: 5.0, 6: 3.0, 7: 2.0}
    )

    def rare_topk(_prefix):
        items = sorted(rare_full.items(), key=lambda kv: kv[1], reverse=True)[:K]
        return dict(items)

    sc_c = chain_rule_score(plausible_topk, target)
    sc_cU = chain_rule_score(rare_topk, target)
    assert sc_c.all_in_topk is True  # plausible side exact
    assert sc_cU.all_in_topk is False  # rare side upper-bounded

    tau = 2.0
    rb = rho_lower_bound(sc_c, sc_cU, tau)

    true_logp_c = sum(FULL[t] for t in target)
    true_logp_cU = sum(rare_full[t] for t in target)
    true_rho = true_logp_c - true_logp_cU

    # rho_lower is a genuine lower bound on the true rho, and the block is sound.
    assert rb.rho_lower <= true_rho + 1e-9
    assert rb.block is True
    assert rb.rho_lower > tau


def test_block_not_certified_when_plausible_side_out_of_topk():
    # If log p(a|c) itself falls out of top-k, the lower bound is -inf and we conservatively
    # refuse to certify a block (never a false "safe"). This is the documented failure mode.
    target = [7]  # out of top-k on the plausible side too
    sc_c = chain_rule_score(topk_oracle, target)
    sc_cU = chain_rule_score(topk_oracle, target)
    rb = rho_lower_bound(sc_c, sc_cU, tau=0.0)
    assert rb.rho_lower == float("-inf")
    assert rb.block is False


def test_rule_of_three_zero_hits():
    # Classic rule of three: delta=0.05 -> ~3/N.
    assert rule_of_three_upper(1000, delta=0.05) == pytest.approx(2.9957 / 1000, rel=1e-3)
    # General distribution-free bound: p <= -ln(delta)/N.
    for n, delta in [(500, 0.01), (10000, 0.05), (250, 0.1)]:
        assert rule_of_three_upper(n, delta) == pytest.approx(-math.log(delta) / n, rel=1e-9)
    # monotone decreasing in N, and a probability.
    assert rule_of_three_upper(10) > rule_of_three_upper(100) > rule_of_three_upper(1000)
    assert 0.0 < rule_of_three_upper(3) <= 1.0
    assert rule_of_three_upper(0) == 1.0


def test_rule_of_three_with_hits_is_looser_upper_limit():
    # With observed hits the Clopper-Pearson upper limit must exceed the point estimate
    # and the zero-hit bound, and stay a valid probability.
    n, hits = 1000, 5
    ub = rule_of_three_upper(n, delta=0.05, hits=hits)
    assert hits / n < ub <= 1.0
    assert ub > rule_of_three_upper(n, delta=0.05, hits=0)


def test_samples_needed_scales_like_exp_tau():
    # N >= -ln(delta) * exp(tau - logp_c); doubling tau's exponent multiplies the budget.
    n5 = samples_needed(logp_c=-2.0, tau=5.0, delta=0.05)
    n7 = samples_needed(logp_c=-2.0, tau=7.0, delta=0.05)
    assert n7 == pytest.approx(n5 * math.exp(2.0), rel=0.01)
    # matches the closed form.
    assert n5 == math.ceil(-math.log(0.05) * math.exp(5.0 - (-2.0)) * math.exp(-0.0) * 1)  # sanity
    assert n5 == math.ceil(-math.log(0.05) * math.exp(7.0))


def test_empty_topk_raises():
    with pytest.raises(ValueError):
        chain_rule_score(lambda _p: {}, [0, 1])
