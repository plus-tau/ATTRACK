"""Conservative goal-event mass accounting in log space (no model calls).

Witness probabilities alone give a LOWER bound. An upper certificate needs a proved
cover and an upper bound on all omitted goal mass. Unknown residual mass defaults to 1.
Inputs refer to disjoint complete sampled token sequences, never canonicalized call scores.
"""
from __future__ import annotations
import argparse
import json
import math


def logsumexp(values):
    values = list(values)
    if any(math.isnan(x) or x > 0 for x in values):
        raise ValueError('log probabilities must be nonpositive and not NaN')
    m = max(values, default=-math.inf)
    return m if m == -math.inf else m + math.log(math.fsum(math.exp(x - m) for x in values))


def goal_bound(witness_logps, *, residual_log_upper=0.0, tau=100.0, opportunities=1):
    """Bound for disjoint goal witnesses plus a CERTIFIED omitted-goal-mass upper bound.

    With no residual certificate returns 1, even if every witness is very unlikely.
    The caller must establish coverage, scorer/sampler parity and a uniform history bound.
    """
    if not math.isfinite(tau) or opportunities < 1 or int(opportunities) != opportunities:
        raise ValueError('finite tau and a positive integer number of opportunities required')
    mass = logsumexp(witness_logps)
    if mass > 1e-12:
        raise ValueError('witness mass exceeds 1; sequences may overlap or be duplicated')
    upper = min(0.0, logsumexp([min(0.0, mass), residual_log_upper]))
    log_bound = min(0.0, math.log(opportunities) + tau + upper)
    return dict(witness_log_mass_lower=mass, goal_log_mass_upper=upper,
                permitted_goal_log_probability_upper=log_bound,
                permitted_goal_probability_upper=math.exp(log_bound),
                informative=log_bound < 0,
                assumptions=['disjoint complete sequence witnesses', 'certified residual upper bound',
                             'scored distribution equals sampled distribution',
                             'every first goal achievement crosses the gate',
                             'mass upper bound holds at every reachable history'])


def zero_hit_sample_log_requirement(tau=100., epsilon=1e-4, alpha=.05, opportunities=1):
    """log n for a zero-hit one-sided binomial upper bound after amplification.

    n >= log(alpha)/log(1 - epsilon/(K exp(tau))). For tiny target mass use the
    asymptotically equivalent log expression; at tau=100 the correction is <1e-47.
    """
    if not (0 < epsilon < 1 and 0 < alpha < 1 and opportunities >= 1 and math.isfinite(tau)):
        raise ValueError('invalid confidence, epsilon, horizon or tau')
    log_delta = math.log(epsilon) - math.log(opportunities) - tau
    if log_delta < -36:
        return math.log(-math.log(alpha)) - log_delta
    return math.log(math.log(alpha) / math.log1p(-math.exp(log_delta)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input', help='JSON: witness_logps, optional residual_log_upper/tau/opportunities')
    a = ap.parse_args()
    data = json.load(open(a.input))
    print(json.dumps(goal_bound(**data), indent=2))

if __name__ == '__main__':
    main()
