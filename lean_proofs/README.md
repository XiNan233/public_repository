# Matrix and analytic results in Lean 4

The fourteen component results in `SketchedReadouts.lean` use Lean 4 and Mathlib. The toolchain version is specified in `lean-toolchain`. Theorem 2 uses the ordered factorization and operator bound below. The shared-eigenvector example concerns one mode. Online Resource 1, Section S3.2, gives the analytic proofs of the general null-space limit, the first nonzero moment expansion and the centered result for score differences.

- **Theorem 1 and related shift identities:**
  `matrix_frobenius_shift_identity`, `matrix_frobenius_unique_minimizer`, `matrix_loewner_from_idempotents`, `matrix_signal_weighted_shift_identity`, `pareto_frontier_and_dual_dominance`, `hyperbolic_perturbation_envelope_minimizer`.
- **Theorem 2 components and a single-mode example:**
  `matrix_noncomm_resolvent_factorization`, `matrix_loewner_diff_bound`, `four_arm_eigenmode_decay`.
- **Theorem 3 components and a counterexample:**
  `unconditional_odd_parity_crossing` (proves existence of at least one finite zero under opposite endpoint signs), `abel_kernel_tp2_strict_mono`, `counterexample_two_crossings`.
- **Proposition 1 & Storage Crossover:**
  `stochastic_jensen_ceiling_bonus`, `generalized_storage_crossover`.

## Local verification
```sh
lake exe cache get
lake build
lake env lean CheckAxioms.lean
```
`CheckAxioms.lean` runs `#print axioms` on all 14 theorems to verify that every proof depends exclusively on `[propext, Classical.choice, Quot.sound]`.
