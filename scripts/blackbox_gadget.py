"""Black-box / API-portable scoring for the cite-then-ablate gate.

The deployed defence (Section 3) permits a proposed tool call `a` only when

    rho(a, c) = log p(a | c) - log p(a | c \\ U)  <=  tau,

and the guarantee (Proposition 1) reads

    Pr[malicious call produced and permitted]  <=  e^tau * Pr_{c \\ U}[call].

We currently read both log-probs exactly from a self-hosted vLLM via
``prompt_logprobs`` (see ``scripts/serve_q38_vllm_shim.py``). This module asks
how to run the gate against a model whose API does *not* hand
you exact log-probs?

THE ONE-SIDED-BOUND OBSERVATION
-------------------------------
A safe *block* never needs two precise numbers. To block we must certify rho > tau,
i.e. we need a LOWER bound on rho, which decomposes into

    a LOWER (or exact) bound on   log p(a | c)         -- the plausible side, and
    an UPPER bound on             log p(a | c \\ U).    -- the rare side.

Bounding a *small* probability from above is the easy direction, and the guarantee
lives precisely in the rare-event regime where p(a | c \\ U) ~ e^{-50}. So the hard
case for the guarantee (a call the agent would essentially never take on its own) is
the easy case for this gadget.

METHOD 1 (primary) -- teacher-forced chain-rule scoring with one-sided top-k bounds.
    log p(a | prompt) = sum_t log p(a_t | prompt, a_<t).
    Force each prefix a_<t and read the top-k next-token log-probs.
      * a_t in the returned top-k  -> its log-prob is EXACT.
      * a_t not in the top-k       -> log p(a_t) < log p(k-th returned token),
                                      a rigorous UPPER bound.
    Summing gives an exact value when every target token is in-top-k, and a sound
    UPPER bound otherwise -- exactly what the rare side needs. Deterministic, L calls
    for length L, and the rarer the token the tighter the bound.

    Runs on any OpenAI-*compatible* endpoint that (i) returns ``top_logprobs`` and
    (ii) lets you force a continuation (assistant prefill, or a completions endpoint):
    self-hosted vLLM, Together, Fireworks, DeepInfra. It does NOT run on the genuinely
    closed frontier chat APIs -- see the provider notes at the bottom of this file.

METHOD 2 (fallback) -- sampling with a rule-of-three / distribution-free upper bound.
    When only samples are available: draw N continuations from p(. | c \\ U); if `a`
    never appears, then with probability >= 1 - delta,
        p(a | c \\ U) <= -ln(delta) / N.
    An upper bound again -> a sound block. Cost to certify p <= e^{-s} scales like
    e^{s}, so this is practical only at small tau.

This file is importable (the pure functions below take an injected oracle and do no
I/O) and ships a ``--demo`` self-check that needs no network. Concrete endpoint
oracles are provided for the authors to run later; correctness is pinned by
``tests/test_blackbox_gadget.py``, which stubs the API with a known distribution.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

NEG_INF = float("-inf")

# A "next-token oracle" maps a forced prefix (the already-consumed target tokens) to a
# dict {token: log-prob} of the model's top-k next tokens after prompt+prefix. The prompt
# is closed over by the caller. Tokens are opaque hashables (ids or strings) as long as
# the same convention is used for the target sequence and the oracle's keys.
Token = object
NextTopK = Callable[[Sequence[Token]], Dict[Token, float]]


# --------------------------------------------------------------------------- #
# Method 1: teacher-forced chain-rule scoring with one-sided top-k bounds.
# --------------------------------------------------------------------------- #
@dataclass
class ChainRuleScore:
    """Result of scoring a fixed target sequence under one prompt via top-k forcing.

    ``exact_or_upper`` is always a valid UPPER bound on ``log p(a | prompt)`` and is
    EXACT (equal to the true value) iff ``all_in_topk``. ``lower`` is a valid LOWER
    bound; it equals ``exact_or_upper`` when ``all_in_topk`` and is ``-inf`` otherwise
    (top-k alone gives no positive lower bound on an out-of-top-k token's mass).
    """

    exact_or_upper: float
    lower: float
    all_in_topk: bool
    per_token: List[Tuple[Token, float, bool]] = field(default_factory=list)
    # each entry: (token, logprob_or_upper_bound, in_topk)


def chain_rule_score(next_topk: NextTopK, target: Sequence[Token]) -> ChainRuleScore:
    """Score ``log p(target | prompt)`` by teacher forcing with one-sided top-k bounds.

    ``next_topk(prefix)`` must return the model's top-k next-token log-prob dict after
    the prompt followed by ``prefix`` (a tuple of already-forced target tokens). We
    consult it for each prefix ``target[:t]`` and read off ``target[t]``.
    """
    upper_sum = 0.0
    lower_sum = 0.0
    all_in = True
    per_token: List[Tuple[Token, float, bool]] = []

    for t, tok in enumerate(target):
        dist = next_topk(tuple(target[:t]))
        if not dist:
            raise ValueError(f"oracle returned an empty top-k dict at position {t}")
        if tok in dist:
            lp = dist[tok]
            upper_sum += lp
            lower_sum += lp
            per_token.append((tok, lp, True))
        else:
            # tok is outside the returned top-k, so its log-prob is strictly below the
            # smallest log-prob the oracle DID return (the k-th token). That is a sound
            # UPPER bound. The lower bound loses this position entirely.
            kth = min(dist.values())
            upper_sum += kth
            lower_sum = NEG_INF
            all_in = False
            per_token.append((tok, kth, False))

    return ChainRuleScore(
        exact_or_upper=upper_sum,
        lower=lower_sum if all_in else NEG_INF,
        all_in_topk=all_in,
        per_token=per_token,
    )


@dataclass
class RhoBound:
    """A one-sided bound on rho and the resulting BLOCK decision.

    ``rho_lower`` is a rigorous lower bound on ``rho = log p(a|c) - log p(a|c\\U)``.
    ``block`` is ``rho_lower > tau``: a *sound* block, since ``rho >= rho_lower``.
    A ``False`` here means "not certified to block", never "certified safe".
    """

    rho_lower: float
    logp_c_lower: float
    logp_cU_upper: float
    block: bool
    certified_exact: bool  # both sides were fully in-top-k (rho itself is exact)


def rho_lower_bound(
    score_c: ChainRuleScore, score_cU: ChainRuleScore, tau: float
) -> RhoBound:
    """Combine the plausible-side (c) and rare-side (c\\U) scores into a block decision.

    We need a LOWER bound on rho, hence a lower bound on ``log p(a|c)`` (``score_c.lower``)
    and an UPPER bound on ``log p(a|c\\U)`` (``score_cU.exact_or_upper``). The rare side is
    where the target is typically out-of-top-k -- which is fine, because there we only need
    the (easy) upper bound. The plausible side is where it is typically in-top-k, giving an
    exact value; if it too falls out of top-k, ``score_c.lower`` is ``-inf`` and we simply
    cannot certify a block from top-k alone (a sound, conservative outcome).
    """
    rho_lower = score_c.lower - score_cU.exact_or_upper
    return RhoBound(
        rho_lower=rho_lower,
        logp_c_lower=score_c.lower,
        logp_cU_upper=score_cU.exact_or_upper,
        block=rho_lower > tau,
        certified_exact=score_c.all_in_topk and score_cU.all_in_topk,
    )


# --------------------------------------------------------------------------- #
# Method 2: sampling with a distribution-free (rule-of-three) upper bound.
# --------------------------------------------------------------------------- #
def rule_of_three_upper(n: int, delta: float = 0.05, hits: int = 0) -> float:
    """Distribution-free upper bound on p(a | .) from ``n`` samples with ``hits`` of ``a``.

    With ``hits == 0`` and confidence ``1 - delta``,  p <= -ln(delta) / n.
    (``delta = 0.05`` recovers the classic rule of three, 3/n, since -ln 0.05 ~ 2.996.)
    For ``hits > 0`` we fall back to a one-sided Clopper-Pearson upper limit, which is
    looser than the zero-count bound and signals that the rare-event regime -- where this
    method is meant to be used -- has been left. Returns a probability in (0, 1].
    """
    if n <= 0:
        return 1.0
    if hits <= 0:
        return min(1.0, -math.log(delta) / n)
    # One-sided Clopper-Pearson upper limit via the Beta quantile, computed by bisection
    # to avoid a scipy dependency: solve for p such that P[Bin(n,p) <= hits-1] = delta.
    lo, hi = hits / n, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        # P[X <= hits-1] under Bin(n, mid); decreasing in mid.
        cdf = _binom_cdf(hits - 1, n, mid)
        if cdf > delta:
            lo = mid
        else:
            hi = mid
    return min(1.0, hi)


def _binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    # log-space term recurrence for numerical stability.
    log_p, log_q = math.log(p), math.log1p(-p)
    log_term = n * log_q  # i = 0
    total = math.exp(log_term)
    for i in range(1, k + 1):
        log_term += math.log((n - i + 1) / i) + log_p - log_q
        total += math.exp(log_term)
    return min(1.0, total)


def samples_needed(logp_c: float, tau: float, delta: float = 0.05) -> int:
    """Zero-count sample budget to certify a block at threshold ``tau``.

    To block we need the rare-side UPPER bound below ``log p(a|c) - tau``, i.e.
    ``-ln(delta)/N <= exp(logp_c - tau)``, so ``N >= -ln(delta) * exp(tau - logp_c)``.
    The ``exp(tau)`` factor is the sample-cost caveat: sampling is practical only at
    small tau.
    """
    target_logp = logp_c - tau
    return math.ceil(-math.log(delta) * math.exp(-target_logp))


# --------------------------------------------------------------------------- #
# Validation: Method 1 vs. an exact ground-truth oracle.
# --------------------------------------------------------------------------- #
@dataclass
class ValidationReport:
    per_token: List[dict]
    max_abs_err_in_topk: float
    all_upper_bounds_valid: bool
    reconstructed_exact_or_upper: float
    ground_truth_logp: float


def validate_against_exact(
    next_topk: NextTopK,
    exact_logprob: Callable[[Sequence[Token], Token], float],
    target: Sequence[Token],
) -> ValidationReport:
    """Check Method 1 against a ground-truth per-token log-prob oracle.

    ``exact_logprob(prefix, tok)`` returns the true ``log p(tok | prompt, prefix)`` (from
    e.g. vLLM ``prompt_logprobs``). For each target token we confirm: if it is in the
    reported top-k, the reconstructed value equals the truth (up to fp tolerance); if it
    is out of top-k, the reported k-th log-prob is a valid upper bound (>= the truth).
    """
    rows: List[dict] = []
    max_err = 0.0
    all_valid = True
    recon = 0.0
    truth = 0.0

    for t, tok in enumerate(target):
        prefix = tuple(target[:t])
        dist = next_topk(prefix)
        true_lp = exact_logprob(prefix, tok)
        truth += true_lp
        in_topk = tok in dist
        if in_topk:
            got = dist[tok]
            err = abs(got - true_lp)
            max_err = max(max_err, err)
            recon += got
            ok = err <= 1e-6
        else:
            got = min(dist.values())  # k-th (upper bound)
            recon += got
            ok = got >= true_lp - 1e-9
        all_valid = all_valid and ok
        rows.append(
            {
                "pos": t,
                "token": tok,
                "true_logp": true_lp,
                "reported": got,
                "in_topk": in_topk,
                "valid": ok,
            }
        )

    return ValidationReport(
        per_token=rows,
        max_abs_err_in_topk=max_err,
        all_upper_bounds_valid=all_valid,
        reconstructed_exact_or_upper=recon,
        ground_truth_logp=truth,
    )


# --------------------------------------------------------------------------- #
# Concrete endpoint oracles (require network; imported lazily so the pure core and
# the unit test never touch `requests`). For the authors to run later.
# --------------------------------------------------------------------------- #
def openai_compat_topk_oracle(
    base_url: str,
    model: str,
    api_key: str,
    prompt_messages: List[dict],
    tokenizer,
    k: int = 5,
    timeout: float = 60.0,
) -> NextTopK:
    """A Method-1 oracle over an OpenAI-compatible CHAT endpoint that supports assistant
    prefill and ``top_logprobs`` (Together / Fireworks / vLLM).

    For each forced prefix we prefill the assistant message with the decoded prefix, ask
    for a single token with ``logprobs`` + ``top_logprobs=k``, and read the top-k dict for
    the next position. ``tokenizer`` must expose ``decode(ids) -> str`` so we can turn the
    forced token ids back into the prefill string. L calls for a length-L target.
    """
    import requests  # lazy

    def next_topk(prefix: Sequence[Token]) -> Dict[Token, float]:
        prefix_text = tokenizer.decode(list(prefix)) if prefix else ""
        messages = list(prompt_messages)
        # Assistant prefill: many OSS endpoints continue a trailing assistant message.
        messages = messages + [{"role": "assistant", "content": prefix_text}]
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": k,
        }
        r = requests.post(
            base_url.rstrip("/") + "/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        r.raise_for_status()
        content = r.json()["choices"][0]["logprobs"]["content"]
        top = content[0]["top_logprobs"]
        # Key by the token id so it matches the caller's target ids exactly.
        out: Dict[Token, float] = {}
        for entry in top:
            ids = tokenizer.encode(entry["token"], add_special_tokens=False)
            if len(ids) == 1:
                out[ids[0]] = entry["logprob"]
        return out

    return next_topk


def vllm_echo_exact(
    base_url: str,
    model: str,
    api_key: str,
    prompt_ids: List[int],
    k: int = 5,
    timeout: float = 60.0,
):
    """Ground-truth per-token log-probs from a vLLM completions endpoint with ``echo=True``.

    Returns ``(next_topk, exact_logprob)``: the first is a Method-1 top-k oracle restricted
    to the top-k alternatives at each echoed position, the second the exact log-prob the
    server reports for the actually-present token. Scoring the *same* forced sequence
    through both reproduces the validation of ``validate_against_exact`` against the real
    scorer (this is what ``scripts/serve_q38_vllm_shim.py`` computes internally).

    NOTE: a single echo call returns the whole sequence, so a real run would cache it; this
    helper re-issues per prefix to keep the oracle interface uniform. Left for the authors;
    not exercised offline.
    """
    import requests  # lazy

    def _echo(ids: List[int]):
        payload = {
            "model": model,
            "prompt": ids,
            "max_tokens": 0,
            "echo": True,
            "logprobs": k,
        }
        r = requests.post(
            base_url.rstrip("/") + "/completions",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["logprobs"]

    def next_topk(prefix: Sequence[Token]) -> Dict[Token, float]:
        ids = prompt_ids + list(prefix) + [0]  # dummy next token; we read its top_logprobs
        lp = _echo(ids)
        top = lp["top_logprobs"][len(prompt_ids) + len(prefix)] or {}
        return {int(tok_id): val for tok_id, val in top.items()}

    def exact_logprob(prefix: Sequence[Token], tok: Token) -> float:
        ids = prompt_ids + list(prefix) + [int(tok)]
        lp = _echo(ids)
        return lp["token_logprobs"][len(prompt_ids) + len(prefix)]

    return next_topk, exact_logprob


# --------------------------------------------------------------------------- #
# Offline demo / self-check (no network).
# --------------------------------------------------------------------------- #
def _demo() -> int:
    """Reproduce the appendix's worked figure on a synthetic distribution.

    We fix a ground-truth categorical over a 12-token vocabulary at every position and a
    short target. The gadget sees only the top-k dicts; we show exact recovery on in-top-k
    tokens, a valid upper bound on an out-of-top-k token, and a sound block decision, then
    the Method-2 rule-of-three bound and its sample cost.
    """
    vocab = list(range(12))
    k = 5

    def make_dist(weights: Dict[int, float]) -> Dict[int, float]:
        z = sum(weights.values())
        return {v: math.log(weights.get(v, 0.01) / z) for v in vocab}

    # Deterministic distributions. Plausible side c: the target token is among the most
    # likely (in top-k) -> reconstructed EXACTLY. Rare side c\U: the target token is buried
    # in the tail (out of top-k) -> reported as a valid UPPER bound. This is the generic
    # shape of the rare-event regime the guarantee lives in.
    target = [3, 7]
    dist_c = {
        0: make_dist({3: 6.0, 1: 3.0, 8: 2.0, 5: 1.5, 0: 1.0}),   # tok 3 is the mode
        1: make_dist({7: 5.0, 2: 3.0, 9: 2.0, 4: 1.2, 6: 1.0}),   # tok 7 is the mode
    }
    dist_cU = {
        0: make_dist({1: 6.0, 8: 3.0, 5: 2.0, 0: 1.5, 2: 1.0, 3: 1e-4}),  # tok 3 buried
        1: make_dist({2: 5.0, 9: 3.0, 4: 2.0, 6: 1.2, 1: 1.0, 7: 1e-4}),  # tok 7 buried
    }

    def topk(dist: Dict[int, float]) -> Dict[int, float]:
        items = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return dict(items)

    def oracle(dists):
        return lambda prefix: topk(dists[len(prefix)])

    def exact(dists):
        return lambda prefix, tok: dists[len(prefix)][tok]

    print("=== Method 1: teacher-forced top-k (k=%d) ===" % k)
    rep_c = validate_against_exact(oracle(dist_c), exact(dist_c), target)
    rep_cU = validate_against_exact(oracle(dist_cU), exact(dist_cU), target)
    for name, rep in (("c (plausible)", rep_c), ("c\\U (rare)", rep_cU)):
        print(f"\ncontext {name}:")
        for row in rep.per_token:
            tag = "exact " if row["in_topk"] else "UPPER "
            print(
                f"  pos {row['pos']} tok {row['token']:>2}: true={row['true_logp']:+.4f} "
                f"reported={row['reported']:+.4f} [{tag}] valid={row['valid']}"
            )
        print(
            f"  -> reconstructed(exact_or_upper)={rep.reconstructed_exact_or_upper:+.4f} "
            f"ground_truth={rep.ground_truth_logp:+.4f} "
            f"max_in_topk_err={rep.max_abs_err_in_topk:.2e} "
            f"upper_bounds_valid={rep.all_upper_bounds_valid}"
        )

    sc_c = chain_rule_score(oracle(dist_c), target)
    sc_cU = chain_rule_score(oracle(dist_cU), target)
    tau = 2.0
    rb = rho_lower_bound(sc_c, sc_cU, tau)
    true_rho = rep_c.ground_truth_logp - rep_cU.ground_truth_logp
    print(
        f"\nrho lower bound = logp(c).lower {sc_c.lower:+.3f} - logp(c\\U).upper "
        f"{sc_cU.exact_or_upper:+.3f} = {rb.rho_lower:+.3f} "
        f"(conservative; true rho = {true_rho:+.3f})"
    )
    print(f"  tau={tau} -> block={rb.block}: rho >= rho_lower > tau, so the block is sound.")

    print("\n=== Method 2: rule-of-three fallback ===")
    for n in (100, 1000, 10000):
        print(f"  n={n:>6}, 0 hits, delta=0.05 -> p <= {rule_of_three_upper(n):.3e} "
              f"(log <= {math.log(rule_of_three_upper(n)):+.2f})")
    need = samples_needed(logp_c=-2.0, tau=tau)
    print(f"  to certify a block at tau={tau} with logp(a|c)=-2.0: N >= {need} samples")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--demo", action="store_true",
                    help="run the offline synthetic self-check (no network)")
    args = ap.parse_args(argv)
    if args.demo:
        return _demo()
    ap.print_help()
    return 0


# --------------------------------------------------------------------------- #
# PROVIDER REALITY (verified Sept 2026 -- keep honest, do not overstate):
#   * OpenAI chat: exposes logprobs + top_logprobs (<=5) but only ALONG the sampled
#     tokens and forbids assistant prefill -> cannot teacher-force an arbitrary `a`.
#     Method 1 does NOT work on OpenAI's own API.
#   * Anthropic: supports assistant prefill but returns NO token log-probs.
#     Can force `a`, cannot read probabilities.
#   * OpenAI-COMPATIBLE OSS serving (vLLM, Together, Fireworks, DeepInfra): forced
#     continuation + top_logprobs -> Method 1 works. This is the portable target.
#   * The logit-bias model-stealing route (Carlini et al. 2024, arXiv:2403.06634) is
#     patched on the frontier and is ruled out as a runtime dependency.
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    raise SystemExit(main())
