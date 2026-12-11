# Machine-checked proofs

Lean 4 + Mathlib formalization of the paper's guarantee (§4 and the appendix "Proof and
trajectory extension"). `AttrackProofs/Basic.lean` has no `sorry`, and every theorem
depends only on Lean's three standard axioms (`propext`, `Classical.choice`,
`Quot.sound`).

    cd lean
    lake exe cache get      # prebuilt Mathlib; pinned to v4.30.0, whose cache exists
    lake build              # "Build completed successfully"

| paper statement | Lean |
|---|---|
| ρ ≤ τ implies p(a\|c) ≤ e^τ p(a\|c\U) | `mul_form_of_rho_le`, `Permitted.le` |
| positive under c, zero under the reference: blocked | `not_permitted_of_ref_zero` |
| Proposition 1 | `prop1` (for the influence test), `prop1_of_rule` (any rule with the multiplicative property) |
| any further blocking rule preserves the bound | `prop1_stricter` |
| single fixed target: min{1, e^{τ + log p(a\|c\U)}} | `fixed_target` |
| trajectory: Pr(∪ E_t) ≤ e^τ Σ_t E[p(M \| C_t\U_t)] | `trajectory_bound` (with `step_bound`, `prob_biUnion_le`) |
| fixed reference: min{1, K e^τ p(M\|c₀)} | `trajectory_bound_fixed` |

Setting and modelling choices, stated so they can be checked against the paper:

* Everything is finite. An action is a finite token string from a finite vocabulary up to a
  finite length, so a distribution over actions is a finite family of nonnegative reals, and
  a trajectory distribution is a finite sample space `Ω` with weights `μ`.
* The influence test keeps the paper's conventions for zeros: `p(a|c) = 0` contributes
  nothing and is let through; `p(a|c) > 0 = p(a|c\U)` is infinite influence and blocked.
* The trajectory step's hypothesis is Proposition 1 applied conditional on the history,
  written without division: `Pr(E_t ∩ {H_t = h}) ≤ e^τ r_t(h) Pr(H_t = h)`. That is the
  modelling assumption the paper states ("the call is sampled from the scored distribution
  conditional on H_t"); Lean checks everything downstream of it. Nothing is assumed about
  dependence between steps, so an attacker adapting to earlier outcomes is covered, and a
  trajectory that stops early simply has no event at later steps.
