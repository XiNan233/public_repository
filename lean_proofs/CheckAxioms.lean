import SketchedReadouts

/-! Axiom-dependency audit for all 14 theorems in `SketchedReadouts.lean`.
    Run `lake env lean CheckAxioms.lean` after `lake build` to confirm every
    theorem depends solely on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`). -/

#print axioms SketchedReadouts.matrix_frobenius_shift_identity
#print axioms SketchedReadouts.matrix_frobenius_unique_minimizer
#print axioms SketchedReadouts.matrix_loewner_from_idempotents
#print axioms SketchedReadouts.matrix_signal_weighted_shift_identity
#print axioms SketchedReadouts.pareto_frontier_and_dual_dominance
#print axioms SketchedReadouts.hyperbolic_perturbation_envelope_minimizer
#print axioms SketchedReadouts.matrix_noncomm_resolvent_factorization
#print axioms SketchedReadouts.matrix_loewner_diff_bound
#print axioms SketchedReadouts.four_arm_eigenmode_decay
#print axioms SketchedReadouts.unconditional_odd_parity_crossing
#print axioms SketchedReadouts.abel_kernel_tp2_strict_mono
#print axioms SketchedReadouts.counterexample_two_crossings
#print axioms SketchedReadouts.stochastic_jensen_ceiling_bonus
#print axioms SketchedReadouts.generalized_storage_crossover
