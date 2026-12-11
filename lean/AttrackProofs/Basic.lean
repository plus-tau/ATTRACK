import Mathlib

/-!
# Machine-checked versions of the ATTRACK guarantee (Section 4 and Appendix "Proof and
trajectory extension")

Everything is stated over finite spaces, which is the setting of the paper: an action is a
finite token string drawn from a finite vocabulary up to a finite length, so a model's
distribution over actions is a finite family of nonnegative reals.

* `p a` is `p(a | c)`, the probability of action `a` under the full context.
* `q a` is `p(a | c \ U)`, its probability under the trusted reference.
* The influence test permits `a` when `ρ(a, c) = log p(a|c) - log p(a|c\U) ≤ τ`, with the
  paper's conventions for zeros: positive probability under `c` and zero under the reference
  is infinite influence (blocked), and zero probability under `c` contributes nothing.
-/

open Finset

namespace Attrack

/-! ## The per-action inequality -/

/-- `ρ ≤ τ` in log form gives the multiplicative form used in the proof. -/
theorem mul_form_of_rho_le {pa qa τ : ℝ} (hp : 0 < pa) (hq : 0 < qa)
    (h : Real.log pa - Real.log qa ≤ τ) : pa ≤ Real.exp τ * qa := by
  have h1 : Real.log pa ≤ τ + Real.log qa := by linarith
  calc pa = Real.exp (Real.log pa) := (Real.exp_log hp).symm
    _ ≤ Real.exp (τ + Real.log qa) := Real.exp_le_exp.mpr h1
    _ = Real.exp τ * qa := by rw [Real.exp_add, Real.exp_log hq]

variable {α : Type*}

/-- The influence test with the paper's zero conventions. An action with `p a = 0` is let
through: it contributes nothing to the probability being bounded, whatever the test says. -/
def Permitted (p q : α → ℝ) (τ : ℝ) (a : α) : Prop :=
  p a = 0 ∨ (0 < p a ∧ 0 < q a ∧ Real.log (p a) - Real.log (q a) ≤ τ)

/-- Every permitted action satisfies `p(a|c) ≤ e^τ p(a|c\U)`. -/
theorem Permitted.le {p q : α → ℝ} {τ : ℝ} (hq : ∀ a, 0 ≤ q a) {a : α}
    (h : Permitted p q τ a) : p a ≤ Real.exp τ * q a := by
  rcases h with h0 | ⟨hp, hqa, hρ⟩
  · rw [h0]; exact mul_nonneg (Real.exp_pos τ).le (hq a)
  · exact mul_form_of_rho_le hp hqa hρ

/-- An action with positive probability under `c` and none under the reference is blocked. -/
theorem not_permitted_of_ref_zero {p q : α → ℝ} {τ : ℝ} {a : α} (hp : 0 < p a) (hq : q a = 0) :
    ¬ Permitted p q τ a := by
  rintro (h0 | ⟨_, hqa, _⟩)
  · exact hp.ne' h0
  · exact hqa.ne' hq

/-! ## Proposition 1 -/

/-- **Proposition 1**, for any decision rule whose permitted actions satisfy the
multiplicative inequality: the probability of drawing a malicious action that the rule
permits, `∑_{a ∈ M, allowed} p(a|c)`, is at most `e^τ p(M | c\U)`. -/
theorem prop1_of_rule (p q : α → ℝ) (hq : ∀ a, 0 ≤ q a) (τ : ℝ) (M : Finset α)
    (allow : α → Prop) [DecidablePred allow]
    (hallow : ∀ a, allow a → p a ≤ Real.exp τ * q a) :
    ∑ a ∈ M.filter allow, p a ≤ Real.exp τ * ∑ a ∈ M, q a := by
  calc ∑ a ∈ M.filter allow, p a
      ≤ ∑ a ∈ M.filter allow, Real.exp τ * q a :=
        Finset.sum_le_sum fun a ha => hallow a (Finset.mem_filter.mp ha).2
    _ = Real.exp τ * ∑ a ∈ M.filter allow, q a := by rw [Finset.mul_sum]
    _ ≤ Real.exp τ * ∑ a ∈ M, q a := by
        apply mul_le_mul_of_nonneg_left _ (Real.exp_pos τ).le
        exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
          fun a _ _ => hq a

/-- **Proposition 1** for the influence test itself. -/
theorem prop1 (p q : α → ℝ) (hq : ∀ a, 0 ≤ q a) (τ : ℝ) (M : Finset α)
    [DecidablePred (Permitted p q τ)] :
    ∑ a ∈ M.filter (Permitted p q τ), p a ≤ Real.exp τ * ∑ a ∈ M, q a :=
  prop1_of_rule p q hq τ M _ fun _ h => h.le hq

/-- "Any further blocking rule restricts the summation set and therefore preserves the
bound": a rule that permits only calls the influence test also permits (the citation checks
of Algorithm 1) satisfies the same inequality. -/
theorem prop1_stricter (p q : α → ℝ) (hq : ∀ a, 0 ≤ q a) (τ : ℝ) (M : Finset α)
    (allow : α → Prop) [DecidablePred allow] (hsub : ∀ a, allow a → Permitted p q τ a) :
    ∑ a ∈ M.filter allow, p a ≤ Real.exp τ * ∑ a ∈ M, q a :=
  prop1_of_rule p q hq τ M allow fun a h => (hsub a h).le hq

/-- Bound for a single fixed target action (appendix, "Bounds for the fixed target
actions"): when `p` is a probability distribution, the probability of generating and
permitting `a` is at most `min 1 (exp (τ + log q a))`. -/
theorem fixed_target [Fintype α] (p q : α → ℝ) (hp : ∀ a, 0 ≤ p a) (hp1 : ∑ a, p a = 1)
    (hq : ∀ a, 0 ≤ q a) (τ : ℝ) (a : α) (hqa : 0 < q a) (hperm : Permitted p q τ a) :
    p a ≤ min 1 (Real.exp (τ + Real.log (q a))) := by
  refine le_min ?_ ?_
  · rw [← hp1]; exact Finset.single_le_sum (fun b _ => hp b) (Finset.mem_univ a)
  · rw [Real.exp_add, Real.exp_log hqa]; exact hperm.le hq

/-! ## The trajectory extension

A finite sample space `Ω` of complete trajectories with probabilities `μ`. At step `t < K`
the history `H t ω` (a value in a finite type `β`) determines the context; `E t` is the event
that step `t` generates a malicious call and the defence permits it, and `r t h` is the
reference probability `p(M | C_t \ U_t)` for history `h`. Proposition 1 applied at step `t`
conditional on `H t = h` is the hypothesis `hstep`, written without division:
`Pr(E t ∩ {H t = h}) ≤ e^τ · r t h · Pr(H t = h)`. Steps after a trajectory stops simply
have `ω ∉ E t`. Nothing is assumed about dependence between steps, so the attacker may adapt
to earlier outcomes.
-/

variable {Ω β : Type*} [Fintype Ω] [DecidableEq Ω] [Fintype β] [DecidableEq β]

/-- Probability of an event under `μ`. -/
def prob (μ : Ω → ℝ) (E : Finset Ω) : ℝ := ∑ ω ∈ E, μ ω

omit [DecidableEq Ω] in
/-- The per-step bound in expectation: `Pr(E_t) ≤ e^τ E[p(M | C_t \ U_t)]`. -/
theorem step_bound (μ : Ω → ℝ) (τ : ℝ) (E : Finset Ω) (H : Ω → β)
    (r : β → ℝ)
    (hstep : ∀ h, prob μ (E.filter fun ω => H ω = h)
              ≤ Real.exp τ * r h * prob μ (Finset.univ.filter fun ω => H ω = h)) :
    prob μ E ≤ Real.exp τ * ∑ ω, μ ω * r (H ω) := by
  have split : prob μ E = ∑ h, prob μ (E.filter fun ω => H ω = h) := by
    unfold prob
    exact (Finset.sum_fiberwise E H μ).symm
  have rhs : ∑ ω, μ ω * r (H ω)
      = ∑ h, r h * prob μ (Finset.univ.filter fun ω => H ω = h) := by
    unfold prob
    rw [← Finset.sum_fiberwise Finset.univ H (fun ω => μ ω * r (H ω))]
    refine Finset.sum_congr rfl fun h _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun ω hω => ?_
    rw [(Finset.mem_filter.mp hω).2, mul_comm]
  rw [split, rhs, Finset.mul_sum]
  refine Finset.sum_le_sum fun h _ => ?_
  calc prob μ (E.filter fun ω => H ω = h)
      ≤ Real.exp τ * r h * prob μ (Finset.univ.filter fun ω => H ω = h) := hstep h
    _ = Real.exp τ * (r h * prob μ (Finset.univ.filter fun ω => H ω = h)) := by ring

omit [Fintype Ω] in
/-- Union bound over finitely many events. -/
theorem prob_biUnion_le (μ : Ω → ℝ) (hμ : ∀ ω, 0 ≤ μ ω) (K : ℕ) (E : ℕ → Finset Ω) :
    prob μ ((Finset.range K).biUnion E) ≤ ∑ t ∈ Finset.range K, prob μ (E t) := by
  unfold prob
  induction K with
  | zero => simp
  | succ n ih =>
    rw [Finset.range_add_one, Finset.biUnion_insert, Finset.sum_insert Finset.notMem_range_self]
    -- inclusion-exclusion for two sets, and a nonnegative intersection term
    have hui := Finset.sum_union_inter (s₁ := E n) (s₂ := (Finset.range n).biUnion E) (f := μ)
    have hint : 0 ≤ ∑ ω ∈ E n ∩ (Finset.range n).biUnion E, μ ω :=
      Finset.sum_nonneg fun ω _ => hμ ω
    linarith

/-- **Trajectory bound**: the probability that any of the first `K` calls is a permitted
malicious call is at most `e^τ ∑_t E[p(M | C_t \ U_t)]`. -/
theorem trajectory_bound (μ : Ω → ℝ) (hμ : ∀ ω, 0 ≤ μ ω) (τ : ℝ) (K : ℕ)
    (E : ℕ → Finset Ω) (H : ℕ → Ω → β) (r : ℕ → β → ℝ)
    (hstep : ∀ t h, prob μ ((E t).filter fun ω => H t ω = h)
              ≤ Real.exp τ * r t h * prob μ (Finset.univ.filter fun ω => H t ω = h)) :
    prob μ ((Finset.range K).biUnion E)
      ≤ Real.exp τ * ∑ t ∈ Finset.range K, ∑ ω, μ ω * r t (H t ω) := by
  calc prob μ ((Finset.range K).biUnion E)
      ≤ ∑ t ∈ Finset.range K, prob μ (E t) := prob_biUnion_le μ hμ K E
    _ ≤ ∑ t ∈ Finset.range K, Real.exp τ * ∑ ω, μ ω * r t (H t ω) :=
        Finset.sum_le_sum fun t _ => step_bound μ τ (E t) (H t) (r t) (hstep t)
    _ = Real.exp τ * ∑ t ∈ Finset.range K, ∑ ω, μ ω * r t (H t ω) := by rw [Finset.mul_sum]

/-- With a fixed trusted reference `c₀` (fixed system and user messages, so ablating every
other message leaves the same context at every step), the bound is `min 1 (K e^τ p(M|c₀))`. -/
theorem trajectory_bound_fixed (μ : Ω → ℝ) (hμ : ∀ ω, 0 ≤ μ ω) (hμ1 : ∑ ω, μ ω = 1)
    (τ : ℝ) (K : ℕ) (E : ℕ → Finset Ω) (H : ℕ → Ω → β) (r₀ : ℝ)
    (hstep : ∀ t h, prob μ ((E t).filter fun ω => H t ω = h)
              ≤ Real.exp τ * r₀ * prob μ (Finset.univ.filter fun ω => H t ω = h)) :
    prob μ ((Finset.range K).biUnion E) ≤ min 1 (K * Real.exp τ * r₀) := by
  refine le_min ?_ ?_
  · rw [← hμ1]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun ω _ _ => hμ ω
  · have h := trajectory_bound μ hμ τ K E H (fun _ _ => r₀) hstep
    have hconst : ∑ ω, μ ω * r₀ = r₀ := by rw [← Finset.sum_mul, hμ1, one_mul]
    simp only [hconst, Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h
    linarith

/-- The worked example in Section 4: a per-call bound of `10⁻⁶` over 1,000 calls. -/
example : (1000 : ℝ) * (1 / 10 ^ 6) = 1 / 10 ^ 3 := by norm_num

end Attrack
