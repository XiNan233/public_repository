# Dimension-dependent correction geometry

For the class-balanced sketch with four retained rows, five working rows and width 128, let E = A - A_sketch and beta be the summed class-normalized half-shrinkage correction. The paper derives trace(E) = 10 beta and trace(E - beta I) = -118 beta. The squared Frobenius error changes by exactly 108 beta squared. The inherited operator bounds are ||E|| <= 2 beta and ||E - beta I|| <= beta.

These statements distinguish an isotropic correction's spectral and Frobenius effects. A tighter available operator bound does not guarantee that the actual operator error falls on every possible stream. The article supplies its exact eigenvalue condition; a class-balanced spectral sign-change criterion separately characterizes fixed-prefix ridge ranking reversals.

## Reproduce the recorded-operand check

Only the Python standard library is required:

```sh
python -B -S -m delayed_readouts recorded-geometry --input-dir reference_results --output runs/correction_geometry
```

The command reads only `snapshot_diagnostics_scalars.csv`, verifies all 24 expected final-snapshot pairs at common base ridge 100 and width 128, and checks five relations per pair using Decimal precision 50 and fixed scale tolerance 1e-8. It writes every pair and numerical failure into a new directory. No raw features, models, labels, predictions, fits, solves, decompositions, parameter choices or GPU resources are used by this command.

The recorded operands came from separate moment reconstructions of the existing exact and RFD heads. They are independent of the learner's programmed `10 * beta` diagnostic. Their values are rounded FP64 observations rather than interval bounds for exact arithmetic.

All 120 checks passed in the one completed analysis. The largest equality scaled residual was 2.15e-15. Observed corrected/uncorrected operator ratios were 0.6343–0.9331, and Frobenius ratios were 4.7246–6.7982. These ranges describe the supplied snapshots; the exact theorem establishes the dimension-dependent identity. The fixed-prefix spectral sign-pattern hypothesis was not measured in this scalar check.

`correction_geometry_pairs.csv` and `correction_geometry_summary.csv` retain the completed analysis. The actual child-process wall window was 0.177539 seconds, and the reader retained 23,462 bytes of explicit result text. The sampled parent-plus-child peak process commit was 26,071,040 bytes; the reader also recorded its own peak. Ordinary startup/standard-library and physical I/O were not measured. A new invocation records its own positive costs, including Decimal arithmetic and text I/O.

This is a consistency analysis of recorded operands, separate from the nine-trajectory endpoint replay and from independent-data validation. Its source-specific correction identities concern shared-base matrices, rather than selected policies using unequal base ridge values.
