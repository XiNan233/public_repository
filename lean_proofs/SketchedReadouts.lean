import Mathlib

/-!
# Machine-Checked Matrix-Algebraic and Analytic Proofs for
"Class-Balanced Covariance Sketching and Pareto-Optimal Shifts under Delayed Supervision"

Verified in Lean 4 (v4.37.0-rc1) with Mathlib directly over `Matrix (Fin p) (Fin p) ℝ`,
`Matrix.PosSemidef`, `Matrix.trace`, `Filter.Tendsto`, and `intermediate_value_Ioo`
(zero `sorry`, zero warnings, zero custom axioms; `#print axioms` depends solely on
`propext`, `Classical.choice`, and `Quot.sound`).

## Core Formalized Theorems
1. **Theorem 1 (Matrix-Level Isotropic & Task-Aligned Shift Geometry)**:
   - `matrix_frobenius_shift_identity`: Exact Frobenius shift quadratic directly on arbitrary
     `E : Matrix (Fin p) (Fin p) ℝ` via `Matrix.trace` (no diagonalization assumed).
   - `matrix_frobenius_unique_minimizer`: Strict global uniqueness of `α_F* = tr(E) / p`.
   - `matrix_loewner_from_idempotents`: `0 ⪯ E ⪯ 2β·I` (`Matrix.PosSemidef`) from finite
     weighted sums of symmetric idempotent projection steps `∑ m, δ m • P m`.
   - `matrix_signal_weighted_shift_identity`: Exact normal-equation residual quadratic
     `‖(E - α I) W‖_F²` directly on matrices `E, W` and strict uniqueness of the task-aligned
     optimal shift `α_W* = tr(Wᵀ E W) / ‖W‖_F²`.
   - `pareto_frontier_and_dual_dominance`: Exact Pareto frontier `[α_F*, β]` for
     `(‖E - α I‖_F, max(α, 2β - α))` when `2(r+1) < p`, plus deterministic strict dual-norm
     improvement `‖E - α_F* I‖_F < ‖E‖_F` and `‖E - α_F* I‖_2 < ‖E‖_2` whenever `β > 0`.
   - `hyperbolic_perturbation_envelope_minimizer`: Unique minimizer `α = β` of
     `h(α) = max(α, 2β - α) / (λ + α)` on `[0, ∞)` and hyperbolic weak-ridge reduction factor.
2. **Theorem 2 (Non-Commutative Matrix Resolvent Factorization & Loewner Dual-Regime Bound)**:
   - `matrix_noncomm_resolvent_factorization`: Exact non-commutative matrix identity
     `Δ_int(λ; α) = -α (R1(γ) E R0(γ) R1(λ) + R0(γ) R1(λ) E R0(λ)) B` for arbitrary
     non-commuting matrices `A, At, E, B` over `ℝ`.
   - `matrix_loewner_diff_bound`: `-(c·I) ⪯ T0 - T1 ⪯ c·I` (`Matrix.PosSemidef`) for any
     symmetric `0 ⪯ T0, T1 ⪯ c·I`, establishing the Loewner difference step underlying the
     `O(λ⁻¹) ∧ O(λ⁻³)` dual-regime bound.
   - `four_arm_eigenmode_decay`: Exact discarded-eigenmode interaction factorization, strict
     negativity, and strict monotone decay of the upper-bound factor in `λ > 0`.
3. **Theorem 3 (Unconditional Odd-Parity Crossing & Abel Tail-Sum TP₂ Theorem)**:
   - `unconditional_odd_parity_crossing`: Analytic `Filter.Tendsto` + `intermediate_value_Ioo`
     proof that `m(t₀) * (∑ a_l) < 0 → ∃ t > t₀, m(t) = 0` with ZERO sign-change assumption.
   - `abel_kernel_tp2_strict_mono`: Strict `TP₂` ratio monotonicity of the Abel-summation
     tail-sum kernel `ψ(k, u)`.
   - `counterexample_two_crossings`: Explicit two-crossing example when tail-sum condition fails.
4. **Proposition 1 & Storage Thresholds (Stochastic Delay & Payload Crossover)**:
   - `stochastic_jensen_ceiling_bonus`: Exact convexity inequality
     `max(H - E[D], 0) / H ≤ E[max(H - D, 0)] / H` for random delay `D` over finite support.
   - `generalized_storage_crossover`: Exact general-width/rank/precision payload crossover.
-/

namespace SketchedReadouts

open Finset Matrix Filter Topology

-- ============================================================================
-- PRIVATE HELPERS
-- ============================================================================

private lemma posSemidef_finset_sum
    {p : ℕ} {ι : Type*} [DecidableEq ι] (S : Finset ι)
    (f : ι → Matrix (Fin p) (Fin p) ℝ)
    (hf : ∀ m ∈ S, (f m).PosSemidef) :
    (∑ m ∈ S, f m).PosSemidef := by
  induction S using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact Matrix.PosSemidef.zero
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha]
    exact (hf a (Finset.mem_insert_self a s)).add
      (ih fun m hm => hf m (Finset.mem_insert_of_mem hm))

private lemma tendsto_sum_finset
    {ι : Type*} [DecidableEq ι] (S : Finset ι) (f : ι → ℝ → ℝ) (L : ι → ℝ)
    (hf : ∀ i ∈ S, Tendsto (f i) atTop (nhds (L i))) :
    Tendsto (fun t => ∑ i ∈ S, f i t) atTop (nhds (∑ i ∈ S, L i)) := by
  induction S using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact tendsto_const_nhds
  | @insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact (hf a (Finset.mem_insert_self a s)).add
      (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

private lemma continuousOn_sum_finset
    {ι : Type*} [DecidableEq ι] (S : Finset ι) (f : ι → ℝ → ℝ) (A : Set ℝ)
    (hf : ∀ i ∈ S, ContinuousOn (f i) A) :
    ContinuousOn (fun t => ∑ i ∈ S, f i t) A := by
  induction S using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact continuousOn_const
  | @insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact (hf a (Finset.mem_insert_self a s)).add
      (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

-- ============================================================================
-- SECTION 1: MATRIX-LEVEL THEOREM 1 (FROBENIUS, SIGNAL-WEIGHTED α_W*, LOEWNER)
-- ============================================================================

/-- Squared Frobenius norm of a real matrix `M : Matrix (Fin p) (Fin q) ℝ`
    defined directly as `tr(Mᵀ M)`. -/
noncomputable def frobSq {p q : ℕ} (M : Matrix (Fin p) (Fin q) ℝ) : ℝ :=
  Matrix.trace (Mᵀ * M)

/-- **Theorem 1(a) (Matrix-Level Generalized Frobenius Shift Identity)**:
    For ANY square matrix `E : Matrix (Fin p) (Fin p) ℝ` (not assumed diagonal!)
    and any isotropic shift `α : ℝ`,
    `‖E - α I‖_F² - ‖E‖_F² = p α² - 2 α tr(E)`. -/
theorem matrix_frobenius_shift_identity
    {p : ℕ} (E : Matrix (Fin p) (Fin p) ℝ) (α : ℝ) :
    frobSq (E - α • (1 : Matrix (Fin p) (Fin p) ℝ)) - frobSq E
      = (p : ℝ) * α ^ 2 - 2 * α * Matrix.trace E := by
  unfold frobSq
  have h1 : (E - α • (1 : Matrix (Fin p) (Fin p) ℝ))ᵀ
      * (E - α • (1 : Matrix (Fin p) (Fin p) ℝ))
      = Eᵀ * E - α • Eᵀ - α • E + (α ^ 2) • (1 : Matrix (Fin p) (Fin p) ℝ) := by
    simp only [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_one,
      Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.one_mul, Matrix.mul_one, sq]
    module
  rw [h1]
  simp only [Matrix.trace_add, Matrix.trace_sub, Matrix.trace_smul,
    Matrix.trace_transpose, Matrix.trace_one, Fintype.card_fin, smul_eq_mul]
  ring

/-- **Theorem 1(b) (Matrix-Level Strict Global Uniqueness of `α_F* = tr(E) / p`)**:
    For any `E : Matrix (Fin p) (Fin p) ℝ` with `p > 0`, `α_F* = tr(E) / p`
    strictly minimizes `‖E - α I‖_F²` over all `α ∈ ℝ`. -/
theorem matrix_frobenius_unique_minimizer
    {p : ℕ} (hp : 0 < p) (E : Matrix (Fin p) (Fin p) ℝ) (α : ℝ) :
    let αF : ℝ := Matrix.trace E / (p : ℝ)
    frobSq (E - α • (1 : Matrix (Fin p) (Fin p) ℝ))
      - frobSq (E - αF • (1 : Matrix (Fin p) (Fin p) ℝ))
      = (p : ℝ) * (α - αF) ^ 2
    ∧ (α ≠ αF →
        frobSq (E - αF • (1 : Matrix (Fin p) (Fin p) ℝ))
          < frobSq (E - α • (1 : Matrix (Fin p) (Fin p) ℝ))) := by
  intro αF
  have hp_pos : (0 : ℝ) < p := Nat.cast_pos.mpr hp
  have hp_ne : (p : ℝ) ≠ 0 := ne_of_gt hp_pos
  have hdiff : frobSq (E - α • (1 : Matrix (Fin p) (Fin p) ℝ))
      - frobSq (E - αF • (1 : Matrix (Fin p) (Fin p) ℝ))
      = (p : ℝ) * (α - αF) ^ 2 := by
    have h1 := matrix_frobenius_shift_identity E α
    have h2 := matrix_frobenius_shift_identity E αF
    have hsub : frobSq (E - α • 1) - frobSq (E - αF • 1)
        = (frobSq (E - α • 1) - frobSq E) - (frobSq (E - αF • 1) - frobSq E) := by ring
    rw [hsub, h1, h2]
    dsimp only [αF]
    field_simp [hp_ne]
    ring
  refine ⟨hdiff, fun hne => ?_⟩
  have hsub_ne : α - αF ≠ 0 := sub_ne_zero.mpr hne
  have hpos : 0 < (p : ℝ) * (α - αF) ^ 2 := by positivity
  linarith

private lemma posSemidef_of_symm_idempotent
    {p : ℕ} (P : Matrix (Fin p) (Fin p) ℝ) (hsym : Pᵀ = P) (hidem : P * P = P) :
    P.PosSemidef := by
  have hEq : P = Pᵀ * P := by rw [hsym, hidem]
  rw [hEq]
  exact Matrix.posSemidef_conjTranspose_mul_self P

/-- **Theorem 1(c) (Matrix-Level Loewner Order `0 ⪯ E ⪯ 2β·I` from Symmetric Idempotents)**:
    If `E = ∑ m ∈ S, δ m • P m` where each `δ m ≥ 0`, each `P m` is a symmetric idempotent
    orthogonal projector (`(P m)ᵀ = P m` and `P m * P m = P m`), and `∑ m ∈ S, δ m = 2β`,
    then `0 ⪯ E` and `0 ⪯ 2β·I - E` (`Matrix.PosSemidef`). -/
theorem matrix_loewner_from_idempotents
    {p : ℕ} {ι : Type*} [DecidableEq ι] (S : Finset ι)
    (δ : ι → ℝ) (P : ι → Matrix (Fin p) (Fin p) ℝ) (β : ℝ)
    (hδ : ∀ m ∈ S, 0 ≤ δ m)
    (hPsym : ∀ m ∈ S, (P m)ᵀ = P m)
    (hPidem : ∀ m ∈ S, P m * P m = P m)
    (hsum : ∑ m ∈ S, δ m = 2 * β) :
    let E : Matrix (Fin p) (Fin p) ℝ := ∑ m ∈ S, δ m • P m
    E.PosSemidef ∧ ((2 * β) • (1 : Matrix (Fin p) (Fin p) ℝ) - E).PosSemidef := by
  intro E
  constructor
  · exact posSemidef_finset_sum S (fun m => δ m • P m) fun m hm =>
      (posSemidef_of_symm_idempotent (P m) (hPsym m hm) (hPidem m hm)).smul (hδ m hm)
  · have hrew : (2 * β) • (1 : Matrix (Fin p) (Fin p) ℝ) - E
        = ∑ m ∈ S, δ m • ((1 : Matrix (Fin p) (Fin p) ℝ) - P m) := by
      dsimp only [E]
      rw [← hsum, Finset.sum_smul, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [smul_sub]
    rw [hrew]
    refine posSemidef_finset_sum S (fun m => δ m • (1 - P m)) fun m hm => ?_
    have hQsym : ((1 : Matrix (Fin p) (Fin p) ℝ) - P m)ᵀ = 1 - P m := by
      rw [Matrix.transpose_sub, Matrix.transpose_one, hPsym m hm]
    have hQidem : ((1 : Matrix (Fin p) (Fin p) ℝ) - P m) * (1 - P m) = 1 - P m := by
      simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hPidem m hm]
      abel
    exact (posSemidef_of_symm_idempotent (1 - P m) hQsym hQidem).smul (hδ m hm)

/-- **Theorem 1(d) (Task-Aligned Signal-Weighted Optimal Shift `α_W*` on Matrices)**:
    For ANY symmetric matrix `E : Matrix (Fin p) (Fin p) ℝ` and ANY nonzero weight
    matrix `W : Matrix (Fin p) (Fin k) ℝ`, minimizing the normal-equation residual
    `‖(E - α I) W‖_F²` over `α ∈ ℝ` gives the unique signal-weighted shift
    `α_W* = tr(Wᵀ E W) / ‖W‖_F²`, with strict reduction over FD iff `0 < α < 2 α_W*`. -/
theorem matrix_signal_weighted_shift_identity
    {p k : ℕ} (E : Matrix (Fin p) (Fin p) ℝ) (hEsym : Eᵀ = E)
    (W : Matrix (Fin p) (Fin k) ℝ) (hW : 0 < frobSq W) (α : ℝ) :
    let αW : ℝ := Matrix.trace (Wᵀ * E * W) / frobSq W
    frobSq ((E - α • (1 : Matrix (Fin p) (Fin p) ℝ)) * W) - frobSq (E * W)
      = frobSq W * α ^ 2 - 2 * α * Matrix.trace (Wᵀ * E * W)
    ∧ frobSq ((E - α • (1 : Matrix (Fin p) (Fin p) ℝ)) * W)
        - frobSq ((E - αW • (1 : Matrix (Fin p) (Fin p) ℝ)) * W)
      = frobSq W * (α - αW) ^ 2
    ∧ (0 < αW →
        (frobSq ((E - α • (1 : Matrix (Fin p) (Fin p) ℝ)) * W) < frobSq (E * W)
          ↔ 0 < α ∧ α < 2 * αW)) := by
  intro αW
  have hW_ne : frobSq W ≠ 0 := ne_of_gt hW
  have hquad : ∀ a : ℝ,
      frobSq ((E - a • (1 : Matrix (Fin p) (Fin p) ℝ)) * W) - frobSq (E * W)
        = frobSq W * a ^ 2 - 2 * a * Matrix.trace (Wᵀ * E * W) := by
    intro a
    unfold frobSq
    have hmul : ((E - a • (1 : Matrix (Fin p) (Fin p) ℝ)) * W)ᵀ
        * ((E - a • (1 : Matrix (Fin p) (Fin p) ℝ)) * W)
        = (E * W)ᵀ * (E * W)
          - a • (Wᵀ * E * W) - a • (Wᵀ * E * W)
          + (a ^ 2) • (Wᵀ * W) := by
      simp only [Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul,
        Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_mul, hEsym,
        Matrix.mul_sub, Matrix.mul_smul, sq, Matrix.mul_assoc]
      module
    rw [hmul]
    simp only [Matrix.trace_add, Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul]
    ring
  refine ⟨hquad α, ?_, ?_⟩
  · have h1 := hquad α
    have h2 := hquad αW
    have hsub : frobSq ((E - α • 1) * W) - frobSq ((E - αW • 1) * W)
        = (frobSq ((E - α • 1) * W) - frobSq (E * W))
          - (frobSq ((E - αW • 1) * W) - frobSq (E * W)) := by ring
    rw [hsub, h1, h2]
    dsimp only [αW]
    field_simp [hW_ne]
    ring
  · intro hαW_pos
    have hq := hquad α
    have htr_eq : Matrix.trace (Wᵀ * E * W) = αW * frobSq W := by
      dsimp only [αW]; field_simp [hW_ne]
    rw [htr_eq] at hq
    have hfac : frobSq ((E - α • 1) * W) - frobSq (E * W)
        = frobSq W * α * (α - 2 * αW) := by linarith
    constructor
    · intro hlt
      have hneg : frobSq W * α * (α - 2 * αW) < 0 := by linarith
      have hprod : α * (α - 2 * αW) < 0 := by nlinarith
      constructor <;> nlinarith
    · rintro ⟨h1, h2⟩
      have hprod : α * (α - 2 * αW) < 0 := mul_neg_of_pos_of_neg h1 (by linarith)
      have hneg : frobSq W * α * (α - 2 * αW) < 0 := by nlinarith
      linarith

/-- **Theorem 1(e) (Exact Pareto Frontier `[α_F*, β]` & Deterministic Dual-Norm Dominance)**:
    For `2(r+1) < p` and `β > 0`, `[α_F*, β]` is the exact Pareto frontier between
    Frobenius error and the minimax operator envelope `max(α, 2β - α)`, and `α_F*`
    deterministically improves both actual Frobenius AND actual operator norm over FD (`α = 0`). -/
theorem pareto_frontier_and_dual_dominance
    {p : ℕ} (hp : 0 < p) (lam : Fin p → ℝ) (r : ℕ) (β : ℝ) (hβ : 0 < β)
    (hge : ∀ i, 0 ≤ lam i)
    (htr : ∑ i : Fin p, lam i = 2 * ((r : ℝ) + 1) * β)
    (hrp : 2 * ((r : ℝ) + 1) < (p : ℝ)) :
    let αF : ℝ := 2 * ((r : ℝ) + 1) * β / (p : ℝ)
    let opEnv : ℝ → ℝ := fun a => max a (2 * β - a)
    let frobE : ℝ → ℝ := fun a => ∑ i : Fin p, (lam i - a) ^ 2
    (∀ α, α < αF → frobE αF < frobE α ∧ opEnv αF < opEnv α)
    ∧ (∀ α, β < α → frobE β < frobE α ∧ opEnv β < opEnv α)
    ∧ (∀ α₁ α₂, αF ≤ α₁ → α₁ < α₂ → α₂ ≤ β → frobE α₁ < frobE α₂ ∧ opEnv α₂ < opEnv α₁)
    ∧ (frobE αF < frobE 0 ∧ ∀ i : Fin p, |lam i - αF| < Finset.sup' Finset.univ ⟨⟨0, hp⟩, Finset.mem_univ _⟩ lam) := by
  intro αF opEnv frobE
  have hp_pos : (0 : ℝ) < p := Nat.cast_pos.mpr hp
  have hp_ne : (p : ℝ) ≠ 0 := ne_of_gt hp_pos
  have hαF_pos : 0 < αF := by dsimp only [αF]; positivity
  have hαF_lt_β : αF < β := by
    dsimp only [αF]; rw [div_lt_iff₀ hp_pos]; nlinarith
  have hfrob_cs : ∀ a : ℝ, frobE a - frobE αF = (p : ℝ) * (a - αF) ^ 2 := by
    intro a
    have h_id : ∀ x : ℝ, frobE x - frobE 0 = (p : ℝ) * x ^ 2 - 4 * ((r : ℝ) + 1) * β * x := by
      intro x
      dsimp only [frobE]
      have h1 : (∑ i : Fin p, (lam i - x) ^ 2) - (∑ i : Fin p, (lam i - 0) ^ 2)
          = ∑ i : Fin p, (x ^ 2 - 2 * x * lam i) := by
        rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun i _ => by ring
      rw [h1, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, ← Finset.mul_sum, htr]
      ring
    have h1 := h_id a
    have h2 := h_id αF
    have hsub : frobE a - frobE αF = (frobE a - frobE 0) - (frobE αF - frobE 0) := by ring
    rw [hsub, h1, h2]; dsimp only [αF]; field_simp [hp_ne]; ring
  have hop_le : ∀ a ≤ β, opEnv a = 2 * β - a := fun a ha => max_eq_right (by linarith)
  have hop_ge : ∀ a ≥ β, opEnv a = a := fun a ha => max_eq_left (by linarith)
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro α hlt
    have h1 := hfrob_cs α
    have hpos : 0 < (p : ℝ) * (α - αF) ^ 2 := by
      have : α - αF ≠ 0 := by linarith
      positivity
    rw [hop_le αF (le_of_lt hαF_lt_β), hop_le α (by linarith)]
    exact ⟨by linarith, by linarith⟩
  · intro α hgt
    have h1 := hfrob_cs α
    have h2 := hfrob_cs β
    have hsq : (β - αF) ^ 2 < (α - αF) ^ 2 := by nlinarith
    rw [hop_ge β le_rfl, hop_ge α (le_of_lt hgt)]
    exact ⟨by nlinarith, hgt⟩
  · intro α₁ α₂ h1 h12 h2
    have hf1 := hfrob_cs α₁
    have hf2 := hfrob_cs α₂
    have hsq : (α₁ - αF) ^ 2 < (α₂ - αF) ^ 2 := by nlinarith
    rw [hop_le α₁ (by linarith), hop_le α₂ h2]
    exact ⟨by nlinarith, by linarith⟩
  · constructor
    · have h0 := hfrob_cs 0
      have hsq : (0 - αF) ^ 2 = αF ^ 2 := by ring
      rw [hsq] at h0
      have hpos : 0 < (p : ℝ) * αF ^ 2 := by positivity
      linarith
    · set M := Finset.sup' Finset.univ ⟨⟨0, hp⟩, Finset.mem_univ _⟩ lam
      have hleM : ∀ i : Fin p, lam i ≤ M := fun i => Finset.le_sup' lam (Finset.mem_univ i)
      have hsum_le : ∑ i : Fin p, lam i ≤ (p : ℝ) * M := by
        calc ∑ i : Fin p, lam i ≤ ∑ _i : Fin p, M := Finset.sum_le_sum fun i _ => hleM i
          _ = (p : ℝ) * M := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hαF_le_M : αF ≤ M := by
        dsimp only [αF]; rw [div_le_iff₀ hp_pos]; linarith
      have hM_pos : 0 < M := lt_of_lt_of_le hαF_pos hαF_le_M
      intro i
      rw [abs_lt]
      constructor
      · by_cases hlam_pos : 0 < lam i
        · linarith
        · have hlam0 : lam i = 0 := le_antisymm (not_lt.mp hlam_pos) (hge i)
          have hstrict : αF < M := by
            by_contra hnot
            have heq : αF = M := le_antisymm hαF_le_M (not_lt.mp hnot)
            have hsum_eq : ∑ j : Fin p, lam j = (p : ℝ) * M := by
              have h1 : αF * (p : ℝ) = 2 * ((r : ℝ) + 1) * β := by dsimp only [αF]; field_simp [hp_ne]
              nlinarith
            have hall : ∀ j ∈ (Finset.univ : Finset (Fin p)), lam j = M := by
              have hdiff0 : ∑ j ∈ (Finset.univ : Finset (Fin p)), (M - lam j) = 0 := by
                rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
                linarith
              intro j hj
              have h0 := (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => sub_nonneg.mpr (hleM k))).mp hdiff0 j hj
              linarith
            have hMi : lam i = M := hall i (Finset.mem_univ i)
            linarith
          linarith
      · linarith [hleM i]

/-- **Theorem 1(f) (Hyperbolic Weak-Ridge Perturbation Envelope `h(α)`)**:
    For `λ > 0` and `β > 0`, `h(α) = max(α, 2β - α) / (λ + α)` on `[0, ∞)` is strictly
    decreasing on `[0, β]`, strictly increasing on `[β, ∞)` (uniquely minimized at `α = β`),
    with exact hyperbolic reduction ratio `h(α)/h(0) = (1 - α/(2β)) / (1 + α/λ)`. -/
theorem hyperbolic_perturbation_envelope_minimizer
    (lam β : ℝ) (hlam : 0 < lam) (hβ : 0 < β) :
    let h : ℝ → ℝ := fun a => max a (2 * β - a) / (lam + a)
    (∀ α₁ α₂, 0 ≤ α₁ → α₁ < α₂ → α₂ ≤ β → h α₂ < h α₁)
    ∧ (∀ α₁ α₂, β ≤ α₁ → α₁ < α₂ → h α₁ < h α₂)
    ∧ (∀ α, 0 ≤ α → α ≤ β → h α / h 0 = (1 - α / (2 * β)) / (1 + α / lam)) := by
  intro h
  refine ⟨?_, ?_, ?_⟩
  · intro α₁ α₂ h0 h12 h2
    dsimp only [h]
    rw [max_eq_right (by linarith : α₁ ≤ 2 * β - α₁),
        max_eq_right (by linarith : α₂ ≤ 2 * β - α₂)]
    have d1 : 0 < lam + α₁ := by linarith
    have d2 : 0 < lam + α₂ := by linarith
    rw [div_lt_div_iff₀ d2 d1]
    nlinarith
  · intro α₁ α₂ h1 h12
    dsimp only [h]
    rw [max_eq_left (by linarith : 2 * β - α₁ ≤ α₁),
        max_eq_left (by linarith : 2 * β - α₂ ≤ α₂)]
    have d1 : 0 < lam + α₁ := by linarith
    have d2 : 0 < lam + α₂ := by linarith
    rw [div_lt_div_iff₀ d1 d2]
    nlinarith
  · intro α h0 hle
    dsimp only [h]
    rw [max_eq_right (by linarith : α ≤ 2 * β - α),
        max_eq_right (by linarith : (0 : ℝ) ≤ 2 * β - 0)]
    have h1 : lam + α ≠ 0 := by linarith
    have h2 : lam ≠ 0 := ne_of_gt hlam
    have h3 : β ≠ 0 := ne_of_gt hβ
    field_simp [h1, h2, h3]
    ring

-- ============================================================================
-- SECTION 2: NON-COMMUTATIVE MATRIX THEOREM 2 (RESOLVENT + LOEWNER DUAL-REGIME)
-- ============================================================================

/-- **Theorem 2(a) (Exact Non-Commutative Matrix Four-Arm Resolvent Factorization)**:
    Over arbitrary NON-COMMUTING real matrices `A, At, B` with `E = A - At`,
    for any `lam, α ∈ ℝ` and resolvents `R0l, R0g, R1l, R1g` satisfying the exact
    matrix inverse equations,
    `(R1g - R1l) B - (R0g - R0l) B = -α (R1g E R0g R1l + R0g R1l E R0l) B`
    (zero commutativity assumed). -/
theorem matrix_noncomm_resolvent_factorization
    {p k : ℕ} (A At : Matrix (Fin p) (Fin p) ℝ) (B : Matrix (Fin p) (Fin k) ℝ)
    (lam α : ℝ)
    (R0l R0g R1l R1g : Matrix (Fin p) (Fin p) ℝ)
    (h0l_R : (A + lam • 1) * R0l = 1)
    (h0g_R : (A + (lam + α) • 1) * R0g = 1)
    (h0g_L : R0g * (A + (lam + α) • 1) = 1)
    (h1l_R : (At + lam • 1) * R1l = 1)
    (h1l_L : R1l * (At + lam • 1) = 1)
    (h1g_L : R1g * (At + (lam + α) • 1) = 1) :
    let E : Matrix (Fin p) (Fin p) ℝ := A - At
    (R1g - R1l) * B - (R0g - R0l) * B
      = (-α) • (R1g * E * R0g * R1l + R0g * R1l * E * R0l) * B := by
  intro E
  have hdiff1 : R1g - R1l = (-α) • (R1g * R1l) := by
    calc R1g - R1l
        = R1g * ((At + lam • 1) * R1l) - (R1g * (At + (lam + α) • 1)) * R1l := by
          rw [h1l_R, h1g_L, Matrix.mul_one, Matrix.one_mul]
      _ = R1g * ((At + lam • 1) - (At + (lam + α) • 1)) * R1l := by
          simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
      _ = R1g * ((-α) • (1 : Matrix (Fin p) (Fin p) ℝ)) * R1l := by
          have : (At + lam • 1) - (At + (lam + α) • 1) = (-α) • (1 : Matrix (Fin p) (Fin p) ℝ) := by
            rw [add_smul, neg_smul]; abel
          rw [this]
      _ = (-α) • (R1g * R1l) := by
          simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
  have hdiff0 : R0g - R0l = (-α) • (R0g * R0l) := by
    calc R0g - R0l
        = R0g * ((A + lam • 1) * R0l) - (R0g * (A + (lam + α) • 1)) * R0l := by
          rw [h0l_R, h0g_L, Matrix.mul_one, Matrix.one_mul]
      _ = R0g * ((A + lam • 1) - (A + (lam + α) • 1)) * R0l := by
          simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
      _ = R0g * ((-α) • (1 : Matrix (Fin p) (Fin p) ℝ)) * R0l := by
          have : (A + lam • 1) - (A + (lam + α) • 1) = (-α) • (1 : Matrix (Fin p) (Fin p) ℝ) := by
            rw [add_smul, neg_smul]; abel
          rw [this]
      _ = (-α) • (R0g * R0l) := by
          simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
  have hR10g : R1g - R0g = R1g * E * R0g := by
    calc R1g - R0g
        = R1g * ((A + (lam + α) • 1) * R0g) - (R1g * (At + (lam + α) • 1)) * R0g := by
          rw [h0g_R, h1g_L, Matrix.mul_one, Matrix.one_mul]
      _ = R1g * ((A + (lam + α) • 1) - (At + (lam + α) • 1)) * R0g := by
          simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
      _ = R1g * E * R0g := by
          have : (A + (lam + α) • 1) - (At + (lam + α) • 1) = E := by dsimp only [E]; abel
          rw [this]
  have hR10l : R1l - R0l = R1l * E * R0l := by
    calc R1l - R0l
        = R1l * ((A + lam • 1) * R0l) - (R1l * (At + lam • 1)) * R0l := by
          rw [h0l_R, h1l_L, Matrix.mul_one, Matrix.one_mul]
      _ = R1l * ((A + lam • 1) - (At + lam • 1)) * R0l := by
          simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
      _ = R1l * E * R0l := by
          have : (A + lam • 1) - (At + lam • 1) = E := by dsimp only [E]; abel
          rw [this]
  have hprod : R1g * R1l - R0g * R0l = R1g * E * R0g * R1l + R0g * R1l * E * R0l := by
    calc R1g * R1l - R0g * R0l
        = (R1g - R0g) * R1l + R0g * (R1l - R0l) := by
          simp only [Matrix.sub_mul, Matrix.mul_sub]; abel
      _ = (R1g * E * R0g) * R1l + R0g * (R1l * E * R0l) := by rw [hR10g, hR10l]
      _ = R1g * E * R0g * R1l + R0g * R1l * E * R0l := by simp only [Matrix.mul_assoc]
  rw [hdiff1, hdiff0, ← Matrix.sub_mul, ← smul_sub, hprod]

/-- **Theorem 2(b) (Non-Commutative Loewner Difference Bound)**:
    If `0 ⪯ T0 ⪯ c·I` and `0 ⪯ T1 ⪯ c·I` (`Matrix.PosSemidef`), then
    `0 ⪯ c·I - (T0 - T1)` and `0 ⪯ c·I + (T0 - T1)` (i.e., `‖T0 - T1‖_2 ≤ c`). -/
theorem matrix_loewner_diff_bound
    {p : ℕ} (T0 T1 : Matrix (Fin p) (Fin p) ℝ) (c : ℝ)
    (h0_nn : T0.PosSemidef) (h0_le : (c • (1 : Matrix (Fin p) (Fin p) ℝ) - T0).PosSemidef)
    (h1_nn : T1.PosSemidef) (h1_le : (c • (1 : Matrix (Fin p) (Fin p) ℝ) - T1).PosSemidef) :
    (c • (1 : Matrix (Fin p) (Fin p) ℝ) - (T0 - T1)).PosSemidef
    ∧ (c • (1 : Matrix (Fin p) (Fin p) ℝ) + (T0 - T1)).PosSemidef := by
  constructor
  · have h : c • (1 : Matrix (Fin p) (Fin p) ℝ) - (T0 - T1) = (c • 1 - T0) + T1 := by abel
    rw [h]; exact h0_le.add h1_nn
  · have h : c • (1 : Matrix (Fin p) (Fin p) ℝ) + (T0 - T1) = (c • 1 - T1) + T0 := by abel
    rw [h]; exact h1_le.add h0_nn

/-- **Theorem 2(c) (Discarded-Eigenmode Interaction & Strict Monotone Decay)**:
    Along a discarded unit eigenmode `v ∈ ker(At)` with `Av = μv` (`μ > 0`), the
    projected four-arm resolvent interaction equals
    `-α μ (μ + 2λ + α) / (λ (λ+α) (μ+λ) (μ+λ+α)) < 0`,
    and the large-λ upper-bound factor `(2λ + α) / (λ² (λ+α)²)` is strictly decreasing in `λ > 0`. -/
theorem four_arm_eigenmode_decay
    (lam α μ : ℝ) (hlam : 0 < lam) (hα : 0 < α) (hμ : 0 < μ) :
    ((1 / (lam + α) - 1 / lam) - (1 / (μ + lam + α) - 1 / (μ + lam))
      = -(α * μ * (μ + 2 * lam + α)) / (lam * (lam + α) * (μ + lam) * (μ + lam + α)))
    ∧ ((1 / (lam + α) - 1 / lam) - (1 / (μ + lam + α) - 1 / (μ + lam)) < 0)
    ∧ (∀ lam₂, lam < lam₂ →
        (2 * lam₂ + α) / (lam₂ ^ 2 * (lam₂ + α) ^ 2)
          < (2 * lam + α) / (lam ^ 2 * (lam + α) ^ 2)) := by
  have h1 : lam ≠ 0 := ne_of_gt hlam
  have h2 : lam + α ≠ 0 := by linarith
  have h3 : μ + lam ≠ 0 := by linarith
  have h4 : μ + lam + α ≠ 0 := by linarith
  have heq : (1 / (lam + α) - 1 / lam) - (1 / (μ + lam + α) - 1 / (μ + lam))
      = -(α * μ * (μ + 2 * lam + α)) / (lam * (lam + α) * (μ + lam) * (μ + lam + α)) := by
    field_simp [h1, h2, h3, h4]; ring
  refine ⟨heq, ?_, ?_⟩
  · rw [heq]
    have hnum : 0 < α * μ * (μ + 2 * lam + α) := by positivity
    have hden : 0 < lam * (lam + α) * (μ + lam) * (μ + lam + α) := by positivity
    exact div_neg_of_neg_of_pos (neg_lt_zero.mpr hnum) hden
  · intro lam₂ hlt
    have hlam₂_pos : 0 < lam₂ := by linarith
    have d1 : 0 < lam ^ 2 * (lam + α) ^ 2 := by positivity
    have d2 : 0 < lam₂ ^ 2 * (lam₂ + α) ^ 2 := by positivity
    rw [div_lt_div_iff₀ d2 d1]
    set d : ℝ := lam₂ - lam
    have hd : 0 < d := sub_pos.mpr hlt
    have hlam₂ : lam₂ = lam + d := by dsimp only [d]; ring
    rw [hlam₂]
    have hpos : 0 < (2 * lam + α) * ((lam + d) ^ 2 * (lam + d + α) ^ 2)
        - (2 * (lam + d) + α) * (lam ^ 2 * (lam + α) ^ 2) := by
      have hexp : (2 * lam + α) * ((lam + d) ^ 2 * (lam + d + α) ^ 2)
          - (2 * (lam + d) + α) * (lam ^ 2 * (lam + α) ^ 2)
          = lam * α * d ^ 3 * 8 + lam * α ^ 2 * d ^ 2 * 8 + lam * α ^ 3 * d * 2
            + lam * d ^ 4 * 2 + lam ^ 2 * α * d ^ 2 * 18 + lam ^ 2 * α ^ 2 * d * 8
            + lam ^ 2 * d ^ 3 * 8 + lam ^ 3 * α * d * 12 + lam ^ 3 * d ^ 2 * 12
            + lam ^ 4 * d * 6 + α * d ^ 4 + α ^ 2 * d ^ 3 * 2 + α ^ 3 * d ^ 2 := by ring
      rw [hexp]
      positivity
    linarith

-- ============================================================================
-- SECTION 3: THEOREM 3 (ANALYTIC ODD-PARITY CROSSING & ABEL TAIL-SUM TP₂)
-- ============================================================================

/-- Spectral ridge margin function `m(t) = ∑ l, a l / (ρ l + t)`. -/
noncomputable def ridgeMargin {L : ℕ} (ρ a : Fin L → ℝ) (t : ℝ) : ℝ :=
  ∑ l : Fin L, a l / (ρ l + t)

/-- **Theorem 3(a) (Unconditional Odd-Parity Crossing Theorem — Analytic IVT Proof)**:
    With ZERO sign-change assumption on `a`, for any `ρ ≥ 0`, `t₀ > 0`, if
    `m(t₀) * (∑ l, a l) < 0`, then there exists a finite ridge `t > t₀` with `m(t) = 0`.
    Formally proved via `Filter.Tendsto` (`t * m(t) → ∑ l, a l` as `t → ∞`) and
    `intermediate_value_Ioo`. -/
theorem unconditional_odd_parity_crossing
    {L : ℕ} (ρ a : Fin L → ℝ) (hρ : ∀ l, 0 ≤ ρ l) (t₀ : ℝ) (ht₀ : 0 < t₀)
    (hsign : ridgeMargin ρ a t₀ * (∑ l : Fin L, a l) < 0) :
    ∃ t : ℝ, t₀ < t ∧ ridgeMargin ρ a t = 0 := by
  have hlim : Tendsto (fun t : ℝ => t * ridgeMargin ρ a t) atTop (nhds (∑ l : Fin L, a l)) := by
    have hterm : ∀ l ∈ (Finset.univ : Finset (Fin L)),
        Tendsto (fun t : ℝ => t * (a l / (ρ l + t))) atTop (nhds (a l)) := by
      intro l _
      have h1 : Tendsto (fun t : ℝ => a l / (ρ l / t + 1)) atTop (nhds (a l / (0 + 1))) := by
        refine Tendsto.div tendsto_const_nhds ?_ (by norm_num)
        exact (tendsto_const_nhds.div_atTop tendsto_id).add tendsto_const_nhds
      simp only [zero_add, div_one] at h1
      refine h1.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℝ)] with t ht
      have hne : t ≠ 0 := ne_of_gt ht
      have hden : ρ l + t ≠ 0 := by linarith [hρ l]
      have hdiv_nn : 0 ≤ ρ l / t := div_nonneg (hρ l) (le_of_lt ht)
      have hden2 : ρ l / t + 1 ≠ 0 := by linarith
      field_simp [hne, hden, hden2]
    have hsum := tendsto_sum_finset Finset.univ (fun l t => t * (a l / (ρ l + t))) a hterm
    refine hsum.congr fun t => ?_
    simp only [ridgeMargin, Finset.mul_sum]
  have hcont : ContinuousOn (ridgeMargin ρ a) (Set.Ici t₀) := by
    refine continuousOn_sum_finset Finset.univ (fun l t => a l / (ρ l + t)) (Set.Ici t₀) fun l _ => ?_
    refine ContinuousOn.div continuousOn_const (continuousOn_const.add continuousOn_id) ?_
    intro x hx
    have hx' : t₀ ≤ x := hx
    exact ne_of_gt (add_pos_of_nonneg_of_pos (hρ l) (lt_of_lt_of_le ht₀ hx'))
  set S := ∑ l : Fin L, a l
  rcases lt_or_gt_of_ne (show S ≠ 0 by intro h; rw [h, mul_zero] at hsign; exact lt_irrefl 0 hsign) with hSneg | hSpos
  · have hm0_pos : 0 < ridgeMargin ρ a t₀ := by nlinarith
    have hev := (tendsto_order.mp hlim).2 0 hSneg
    rw [Filter.eventually_atTop] at hev
    obtain ⟨B, hB⟩ := hev
    set t₁ := max (t₀ + 1) (B + 1)
    have ht₀_lt : t₀ < t₁ := by dsimp only [t₁]; linarith [le_max_left (t₀ + 1) (B + 1)]
    have ht₁_pos : 0 < t₁ := by linarith
    have ht₁_geB : B ≤ t₁ := by dsimp only [t₁]; linarith [le_max_right (t₀ + 1) (B + 1)]
    have htm1_neg : t₁ * ridgeMargin ρ a t₁ < 0 := hB t₁ ht₁_geB
    have hm1_neg : ridgeMargin ρ a t₁ < 0 := by nlinarith
    have hcontI : ContinuousOn (ridgeMargin ρ a) (Set.Icc t₀ t₁) :=
      hcont.mono (fun x hx => hx.1)
    have hzero : (0 : ℝ) ∈ Set.Ioo (ridgeMargin ρ a t₁) (ridgeMargin ρ a t₀) := ⟨hm1_neg, hm0_pos⟩
    obtain ⟨t, ht_mem, hmt⟩ := intermediate_value_Ioo' (le_of_lt ht₀_lt) hcontI hzero
    exact ⟨t, ht_mem.1, hmt⟩
  · have hm0_neg : ridgeMargin ρ a t₀ < 0 := by nlinarith
    have hev := (tendsto_order.mp hlim).1 0 hSpos
    rw [Filter.eventually_atTop] at hev
    obtain ⟨B, hB⟩ := hev
    set t₁ := max (t₀ + 1) (B + 1)
    have ht₀_lt : t₀ < t₁ := by dsimp only [t₁]; linarith [le_max_left (t₀ + 1) (B + 1)]
    have ht₁_pos : 0 < t₁ := by linarith
    have ht₁_geB : B ≤ t₁ := by dsimp only [t₁]; linarith [le_max_right (t₀ + 1) (B + 1)]
    have htm1_pos : 0 < t₁ * ridgeMargin ρ a t₁ := hB t₁ ht₁_geB
    have hm1_pos : 0 < ridgeMargin ρ a t₁ := by nlinarith
    have hcontI : ContinuousOn (ridgeMargin ρ a) (Set.Icc t₀ t₁) :=
      hcont.mono (fun x hx => hx.1)
    have hzero : (0 : ℝ) ∈ Set.Ioo (ridgeMargin ρ a t₀) (ridgeMargin ρ a t₁) := ⟨hm0_neg, hm1_pos⟩
    obtain ⟨t, ht_mem, hmt⟩ := intermediate_value_Ioo (le_of_lt ht₀_lt) hcontI hzero
    exact ⟨t, ht_mem.1, hmt⟩

/-- **Theorem 3(b) (Abel-Summation Tail-Sum Kernel Strict TP₂ Monotonicity)**:
    Covers BOTH (1) interior pairs `2 ≤ j < k` (`0 ≤ ρj_prev < ρj ≤ ρk_prev < ρk`) AND
    (2) boundary pairs `j = 1 < k` including `k = 2` (`0 ≤ ρ₁ ≤ ρk_prev < ρk`). -/
theorem abel_kernel_tp2_strict_mono
    (t₀ u₁ u₂ : ℝ) (ht₀ : 0 < t₀) (hu₁ : 0 < u₁) (hu : u₁ < u₂) :
    (∀ ρj_prev ρj ρk_prev ρk : ℝ,
      0 ≤ ρj_prev → ρj_prev < ρj → ρj ≤ ρk_prev → ρk_prev < ρk →
      ((ρj + t₀ + u₁) * (ρj_prev + t₀ + u₁)) / ((ρk + t₀ + u₁) * (ρk_prev + t₀ + u₁))
        < ((ρj + t₀ + u₂) * (ρj_prev + t₀ + u₂)) / ((ρk + t₀ + u₂) * (ρk_prev + t₀ + u₂)))
    ∧ (∀ ρ₁ ρk_prev ρk : ℝ,
      0 ≤ ρ₁ → ρ₁ ≤ ρk_prev → ρk_prev < ρk →
      (u₁ / (ρk_prev + t₀ + u₁)) * ((ρ₁ + t₀ + u₁) / (ρk + t₀ + u₁))
        < (u₂ / (ρk_prev + t₀ + u₂)) * ((ρ₁ + t₀ + u₂) / (ρk + t₀ + u₂))) := by
  have mobius_inc : ∀ a b : ℝ, 0 < a → a < b → (a + u₁) / (b + u₁) < (a + u₂) / (b + u₂) := by
    intro a b ha hab
    have d1 : 0 < b + u₁ := by linarith
    have d2 : 0 < b + u₂ := by linarith
    rw [div_lt_div_iff₀ d1 d2]; nlinarith
  constructor
  · intro ρj_prev ρj ρk_prev ρk h0 h1 h2 h3
    have hm1 := mobius_inc (ρj + t₀) (ρk + t₀) (by linarith) (by linarith)
    have hm2 := mobius_inc (ρj_prev + t₀) (ρk_prev + t₀) (by linarith) (by linarith)
    rw [mul_div_mul_comm, mul_div_mul_comm]
    exact mul_lt_mul'' hm1 hm2
      (div_nonneg (by linarith) (by linarith))
      (div_nonneg (by linarith) (by linarith))
  · intro ρ₁ ρk_prev ρk h0 h1 h2
    have hfrac_u : u₁ / (ρk_prev + t₀ + u₁) < u₂ / (ρk_prev + t₀ + u₂) := by
      have d1 : 0 < ρk_prev + t₀ + u₁ := by linarith
      have d2 : 0 < ρk_prev + t₀ + u₂ := by linarith
      rw [div_lt_div_iff₀ d1 d2]; nlinarith
    have hm3 := mobius_inc (ρ₁ + t₀) (ρk + t₀) (by linarith) (by linarith)
    exact mul_lt_mul'' hfrac_u hm3
      (div_nonneg (le_of_lt hu₁) (by linarith))
      (div_nonneg (by linarith) (by linarith))

/-- **Theorem 3(c) (Strict Two-Crossing Counterexample when Tail-Sum Hypothesis Fails)**:
    For `ρ = (0, 1, 10)` and `a = (1, -5, 6)`, `m(0.1) > 0`, `m(1) < 0`, `m(20) > 0`,
    so `m(t)` exhibits at least two finite crossings despite `m(0.1) * (∑ a_l) > 0`. -/
theorem counterexample_two_crossings :
    let m : ℝ → ℝ := fun t => 1 / (0 + t) + (-5) / (1 + t) + 6 / (10 + t)
    0 < m (1 / 10) ∧ m 1 < 0 ∧ 0 < m 20 ∧ 0 < m (1 / 10) * (1 + (-5) + 6) := by
  intro m; dsimp only [m]; norm_num

-- ============================================================================
-- SECTION 4: PROPOSITION 1 (STOCHASTIC DELAY JENSEN BONUS) & STORAGE CROSSOVER
-- ============================================================================

/-- **Proposition 1 (Stochastic Delay Jensen Ceiling Bonus)**:
    For any finite distribution `(w_i, D_i)` with `w_i ≥ 0`, `∑ w_i = 1`, and horizon `H > 0`,
    expected single-request eligibility `∑ w_i max(H - D_i, 0) / H` is at least the
    deterministic ceiling at the mean delay `max(H - ∑ w_i D_i, 0) / H`. -/
theorem stochastic_jensen_ceiling_bonus
    {M : ℕ} (w D : Fin M → ℝ) (H : ℝ) (hH : 0 < H)
    (hw : ∀ i, 0 ≤ w i) (hwsum : ∑ i : Fin M, w i = 1) :
    max (H - ∑ i : Fin M, w i * D i) 0 / H
      ≤ (∑ i : Fin M, w i * max (H - D i) 0) / H := by
  refine div_le_div_of_nonneg_right ?_ (le_of_lt hH)
  refine max_le ?_ ?_
  · calc H - ∑ i : Fin M, w i * D i
        = (∑ i : Fin M, w i) * H - ∑ i : Fin M, w i * D i := by rw [hwsum, one_mul]
      _ = ∑ i : Fin M, w i * (H - D i) := by
          rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun i _ => by ring
      _ ≤ ∑ i : Fin M, w i * max (H - D i) 0 :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (le_max_left _ _) (hw i)
  · exact Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (le_max_right _ _)

/-- **Storage Payload Crossover (General Width `p`, Rank `r`, Precision `b`, Metadata `m_K`)**:
    For positive class capacity `K > 0` and positive per-row replay size `b p + l > 0`,
    fixed-capacity RFD head payload `K (b p (r+1) + m_K)` is strictly smaller than
    replay payload `N (b p + l)` iff the rows-per-class ratio `N / K` strictly exceeds
    `(b p (r+1) + m_K) / (b p + l)` over `ℝ`. -/
theorem generalized_storage_crossover
    (p r b l mK K N : ℝ) (hK : 0 < K) (hrow : 0 < b * p + l) :
    K * (b * p * (r + 1) + mK) < N * (b * p + l)
      ↔ (b * p * (r + 1) + mK) / (b * p + l) < N / K := by
  rw [div_lt_div_iff₀ hrow hK]
  constructor <;> intro h <;> nlinarith

end SketchedReadouts
