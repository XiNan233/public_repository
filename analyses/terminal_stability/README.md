# Terminal Image score stability

`image_terminal_decision_stability.csv` compares ordinary Exact and corrected RFD at common base ridge 100 and episode 39. Each of four protocol seeds has 800 historical Image validation positions at each of two delays. The reporting aggregate uses the two originally assigned reporting seeds (64513 and 64514) at both delays. Validation samples recur across delays, so these descriptive summaries count scored positions. The arriving-class quality window ends at episode 19.

## Reproduce the reporting tables

From the repository root, run this command with Python 3.10 or later. It uses the standard library and the supplied per-position observations.

```sh
python analyses/terminal_stability/pool_terminal_queries.py summarize analyses/terminal_stability/image_terminal_reporting_queries.csv outputs/terminal_reporting --verify
```

The new output directory contains `reporting_margins.csv` (four contrasts for each pair and the pool) and `reporting_decisions.csv` (one row for each pair and the pool). The command checks all 800 positions in each seed–delay pair and rejects missing or repeated positions. It concatenates the individual observations, retains the defined values for each metric, and calculates linearly interpolated 10th, 50th and 90th percentiles. `--verify` compares all 20 rows with `image_terminal_margin_diagnostics.csv` and all five reporting rows with `image_terminal_decision_stability.csv`. Counts and missing fields must match exactly. Floating-point comparisons use relative tolerance `1e-11` and absolute tolerance `1e-13`.

Of the 3,200 positions, 123 change winner. With the Exact runner-up as challenger, the median cancellation ratio among those 123 is 0.0365686030. With the actual RFD winner as challenger it is 0.0390763736. The two challengers coincide on 114 of the 123 positions.

### Position fields

- `position` runs from 1 to 800 in the recorded panel order within each seed and delay. Each row carries its episode and base ridge. The release contains scalar diagnostics without sample identifiers, labels or input features.
- `rfd_challenger` records `agreement`, `exact_runner_up` or `other`. On a disagreement the last two values identify whether the RFD winner was the Exact runner-up. The `runner_*` columns compare the Exact winner with its original runner-up, summarized over all positions, agreements and disagreements. The `challenger_*` columns compare the Exact winner with the RFD winner on disagreements and are blank on agreements.
- Within either contrast, `exact_gap` is the original score difference. `signed_gap_change` is the RFD difference minus the Exact difference. Consecutive eigenvalues of the uncorrected residual `E` within `1e-10*max(1, ||E||_2)` are grouped. `grouped_signed_change` sums the signed eigenspace terms, while `absolute_directional_mass` sums the magnitudes of those grouped terms. The cancellation ratio is the magnitude of the first sum divided by the second, defined for mass above `1e-14`.
- `accepted` records the shared gate. `correct_acceptance_change` is the RFD correct-acceptance indicator minus the Exact indicator. `moment_score_bound` and `max_score_change` give the covariance-based per-score bound and the largest observed absolute score shift. The two certificate counts use an original top-two gap strictly greater than twice the corresponding value. The bound-to-shift ratio is defined above an observed shift of `1e-14`.
- `query_energy_top` and `adjoint_energy_top` give the leading-eigenspace share for the query and the inverse-system query, respectively. This eigenspace includes eigenvalues at least 90% of the largest eigenvalue of `E`. Energy shares are blank if the corresponding squared norm is at most `1e-28`. `dominant_subspace_dimension` is the dimension of that eigenspace for the paired terminal state.

## Weight scaling

The accompanying CSVs also decompose the Frobenius weight change into a scalar contraction of the original exact weights and an orthogonal residual. Run this arithmetic from the repository root with the already supplied snapshot scalar table.

```sh
python analyses/terminal_stability/summarize_weight_scaling.py reference_results/snapshot_diagnostics_scalars.csv reproduced_weights.csv --summary reproduced_ranges.csv
```

## Extract positions from numerical replay outputs

The archived query scalars were recovered from the stored terminal readouts and their recorded historical Image validation panels. To extract a new position CSV from a numerical replay, supply its output root and the corresponding validation features. The command reads the ordinary Exact and RFD directories for the four reporting pairs and checks their dataset, seed, delay, ridge, arms, terminal class maps and shared panel.

```sh
python analyses/terminal_stability/pool_terminal_queries.py from-replay outputs/image_replay data/historical_features/cifar100_dinov2/validation/features.npy outputs/replayed_terminal_queries.csv
python analyses/terminal_stability/pool_terminal_queries.py summarize outputs/replayed_terminal_queries.csv outputs/replayed_terminal_reporting
```

The Image ridge-sensitivity configuration produces numerical replay outputs. A local copy with `ridge_grid` restricted to `[100]` reduces replay work. The original single-pair command also remains available and returns `gap_diagnostics` for that pair.

```sh
python -m delayed_readouts run --config configs/cifar100_ridge_sensitivity.json --features data/historical_features/cifar100_dinov2 --output outputs/image_replay
python analyses/terminal_stability/analyze_terminal_pair.py outputs/image_replay/seed_64513_delay_4_exact_replay_ridge_100 outputs/image_replay/seed_64513_delay_4_robust_frequent_directions_ridge_100 data/historical_features/cifar100_dinov2/validation/features.npy
```

The numerical adapter uses the retained replay rows, sketch stacks, class sums and counts, and final weights from the two `model.npz` files. It reconstructs the common cross-statistic and checks both systems' residuals, uses the final recorded held-out query positions and gates from their episode records, and checks that the score computation reproduces their recorded decisions. A fresh replay's results depend on the supplied numerical environment and record.
