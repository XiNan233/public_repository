# Factorial delayed readouts

This package reproduces the development selection and fixed confirmation workflow for class-balanced readouts under delayed labels. It evaluates covariance compression and isotropic ridge correction as separate factors. Exact class moments are stored as full per-class Gram matrices; this diagnostic implementation does not claim the storage cost of a replay-based Exact method.

Run these commands in a virtual environment from the full reproduction repository root, where `pyproject.toml` is located.

```console
python -m pip install -e ".[test]"
python -m pytest -q
python -m factorial_readouts plan
```

`requirements-tested.txt` records the tested versions. The package uses one numerical worker, one numerical-library thread and no GPU. The CLI constrains BLAS threads during numerical work. Use a fresh output directory for every execution; partial output and incurred costs are retained on failure.

## Data and commands

Use the supplied arrays under `data/dsads`. To regenerate the arrays from the official UCI archive, follow the [DSADS extraction guide](DSADS.md). Paths below are relative to the directory supplied with `--data`.

| Split | Persons | Rows | Arrays |
| --- | --- | ---: | --- |
| `train` | 1–4 | 4560 | `features.npy`, `labels.npy`, `subject_ids.npy` |
| `development` | 5–6 | 2280 | same three arrays |
| `confirmation` | 7–8 | 2280 | same three arrays plus `eligible_mask.npy` |

Features have shape `[N,135]` and dtype `float32`: 45 axis means, 45 population standard deviations (`ddof=0`), then 45 RMS values. Upstream summary calculations use float64 before the float32 cast. Labels and subject IDs have shape `[N]` and dtype `int64`; labels are activity numbers minus one, from 0 through 18. Each full person/activity group retains all 60 segments. Row order is ascending activity, person, segment. The confirmation mask has shape `[2280]`, dtype `bool`, and is aligned to these full vectors without renumbering.

A mask entry is true when the input has no exact raw-segment or exact summary-feature match to any of the 6840 source segments from persons 1–6. Mask construction uses inputs only, independently of labels, model predictions and confirmation outcomes. The data preparation tool retains the full membership and 38 person/activity support groups. The readout program consumes this supplied mask; it does not recompute raw-input contacts.

Run the complete development workflow and derive a protocol from its complete selection record:

```console
python -m factorial_readouts develop --data data/dsads --output outputs/development
python -m factorial_readouts freeze --selection outputs/development/development_selection.json --output outputs/study_protocol.json
python -m factorial_readouts confirm --data data/dsads --protocol outputs/study_protocol.json --output outputs/confirmation
python -m factorial_readouts coverage --source outputs/development --output outputs/development_coverage.csv
python -m factorial_readouts coverage --source outputs/confirmation --output outputs/confirmation_coverage.csv
```

The first command opens only `train` and `development`. `freeze`, `plan` and `coverage` never open dataset arrays. Confirmation opens only `train` and `confirmation`. Omit `--protocol` to use the packaged scientific protocol: ordinary Exact ridge 10, corrected FD ridge 1, and bases `{.001,1,10}`. The packaged protocol was fixed from development; confirmation performs no selection. The included protocol records scientific parameters and analysis definitions, without requiring machine-specific verification files.

## Estimators and comparisons

For supported class counts `n_c`, shared projected rows `phi_i`, and class indicator vectors `e_c`, let

```text
A = sum_c (sum_{i:y_i=c} phi_i phi_i^T) / n_c
B[:,c] = (sum_{i:y_i=c} phi_i) / n_c
```

Ordinary Exact solves `(A + lambda I) W = B`, the normal equations for the class-balanced squared-error objective plus `lambda ||W||_F^2`. Mean uses `W=B`. A rank-four sketch with a fifth working row supplies `A_tilde`; `beta` is the sum of each class's accumulated half-delta correction divided by its current count. The four arms use identical `B`, feature projection, received-label prefix, class order and gate:

| Arm | Left-hand matrix |
| --- | --- |
| `exact` | `A + lambda I` |
| `exact_plus_beta` | `A + (lambda + beta) I` |
| `fd` | `A_tilde + lambda I` |
| `fd_plus_beta` | `A_tilde + (lambda + beta) I` |

For any metric `Q`, the interaction is `Q11-Q10-Q01+Q00`. Outputs retain both conditional paths from Exact to corrected FD. These paths do not identify a unique allocation of gains. The half-delta geometry statement concerns this implemented shrinkage rule and exact arithmetic; its sign alone does not guarantee score, ranking or prediction improvement.

Development evaluates the fixed eight-value grid `.001,.01,.1,1,10,100,1000,10000` for all four arms, plus Mean and fixed Exact ridge 1. Each arm selects the largest exact rational mean primary score over three protocol seeds and two delays; an exact tie selects the smallest ridge. Near-optimal sets use 0.5 percentage points. A boundary optimum is only a finite-grid result. Two additional Exact rules use the ordinary Exact winner as their single anchor: `lambda_t=anchor*K_t/K_warm` and `lambda_t=anchor*trace(A_t)/trace(A_warm)`. Development computes these from the saved shared prefixes and query packets, without another data pass or independent anchor search.

Confirmation uses four arms at the unique values `{.001, ordinary-Exact winner, corrected-FD winner}`, Mean and those two dynamic rules: at most 15 policies across six shared trajectories. The principal comparison is development-selected corrected FD versus development-selected ordinary Exact. Same-base paths/interactions, Mean and dynamic comparisons remain in the output. A practical marker requires primary improvement strictly above 0.5 percentage points and old closed-accuracy loss at most 1 percentage point; report the two quantities as a tradeoff.

## Protocol, support and diagnostics

Each seed assigns 3 old, 11 arriving and 5 permanently withheld activities. There are 20 episodes, arrival waves at episodes 2, 5 and 8, and delays 4 and 8. Warm training and calibration each use two rows per old class. The fixed schedule uses six stream rows per class and 24 offers per episode, split into 6 calibration and 18 training offers. No readout changes the clock, admission, density, calibration or gate. The 128-dimensional random ReLU projection uses fixed 32-column blocks. Normalization uses only warm training rows, a `1e-6` scale floor and clipping at 6.

Development uses an eight-row-per-class evaluation panel. Confirmation predicts all full segments once and reduces the same predictions into eligible-primary and full-sensitivity views. The mask changes neither fitting nor calibration. Primary `Q` averages required arriving class/age cells over ages 0–11, equally within each person and then equally across the two persons. Missing required cells propagate `NULL_REQUIRED`. Seed, delay, age and segment repeat prediction opportunities; they do not create additional independent people. Per-person outputs and unique-segment counts accompany repeated event totals.

Old closed accuracy retains its original pooled numeric definition. If any required old activity/person has zero eligible support, the practical old-loss guard is undefined even when that pooled number remains computable. Equal-person old accuracy is separately labelled descriptive. Every arriving class/age cell retains four counts: unadmitted (first, regardless of gate), admitted/rejected, accepted/wrong and accepted/correct. They sum to the cell population `N`. With `H=accepted_wrong+accepted_correct`, cellwise `Q=(H/N)*Accuracy_H`; `H=0` makes conditional accuracy undefined while `Q=0`, and `N=0` makes the required cell null. Under unequal masks, a pooled product is not the equal-cell macro score.

Episode records include ridge/spectral-scale trajectories, actual score perturbations, disagreement, reference top-two margins, margin crossings, and sufficient-condition coverage. `coverage` aggregates existing scalar counts separately for `beta==0` and `beta>0`, by scope, population, person, base and comparison. It does no fitting or array reads. A zero-row stratum has undefined coverage. Same-base, pre-shrink equality at `beta==0` must not be used as evidence of useful positive-correction coverage. Computed FP64 checks are not formal floating-point certificates.

## Cost and output scope

Development has six shared statistic trajectories, 210 readout trajectories and 120 episodes; confirmation has at most 90 readouts and 120 episodes. Default ceilings are 1800 seconds per run, 2000 sketch SVD attempts, 240 eigendecomposition attempts, and respectively 4080/1680 solve attempts. Residual checks use `1e-10*(1+||B||_inf)`; geometry uses scaled tolerance `1e-8`, prediction diagnostics `1e-10`. The code stops on failures rather than changing a solver, dropping a cell or extending the grid.

Logical input and known numerical-work ceilings are each 128 MiB. Development score packets are capped at 2 MiB each, 256 MiB total uncompressed members and 512 MiB output files. Confirmation allows 16 MiB per packet, 512 MiB uncompressed and 1 GiB output files. Completion receipts record operation counts, worker CPU time, wall time, logical work and output bytes. Known array accounting is distinct from full-process RAM; physical disk I/O and energy are not measured. For the recorded study, development used 3120 solves, 664 SVDs and 180 eigendecompositions (58.23 s); confirmation used 1260, 664 and 180 (165.613 s outer wall). Timings depend on the machine and measurement boundary.

Main outputs include complete endpoint tables, both factorial paths and interactions, development selection, person-level results, practical tradeoffs, paired events, confirmation age partitions, and per-episode JSON plus non-pickled compressed score packets. The JSON protocol and package data are installed with the module. `python -m factorial_readouts --help` lists commands.
