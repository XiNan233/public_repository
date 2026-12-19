# When Does a Ridge Correction Help a Sketched Classifier under Delayed Supervision?

A classifier can change when its covariance estimate is compressed and when its ridge penalty increases. This repository isolates both changes under delayed feedback. The examples use wearable activity recognition, images, text and audio.

## Reproduce the figures and tables

Use Python 3.10 or later in an isolated environment. Run these commands from the repository root. The commands below use saved summaries and need no model training. The data directory contains 40 NumPy arrays for the separate feature-based workflows. To check a copy, run the following command from the repository root.

```sh
python -c "from pathlib import Path; print(len(list(Path('data').rglob('*.npy'))))"
```

For the table and figure scripts, use new output directories.

```sh
python -m pip install -e ".[test,plots]"
python analyses/delayed_benchmarks/reported_comparisons.py --output comparisons
python analyses/delayed_benchmarks/render_benchmark_figs.py --output figures
python analyses/manuscript_figures/render.py --output figures
```

The first analysis reads stored scores and counts. It produces the four-readout decomposition, development comparisons by rank and width, paired effects and errors, Holm families, participant averages, policy feasibility, admission probabilities and window peaks. In `peaks.csv`, `cross_ep` reports the first episode when replay uses more storage than the fixed sketch. The paired request episode is obtained by subtracting the fixed delay. Figure 1 requires pdfLaTeX with TikZ. The other figures use Matplotlib. See the [table and figure guide](analyses/delayed_benchmarks/README.md) for the inputs and statistical units.

## Study guides

| Question | Inputs and procedure |
| --- | --- |
| How does the correction change a sketch? | [HAPT development geometry](analyses/shift_geometry/README.md) and [participant-separated comparisons](analyses/hapt_multimodal/README.md) |
| Which labels arrive during scoring? | [HAPT schedule comparison](analyses/hapt_multimodal/ridge_selection/README.md) and [DSADS endpoints](docs/SENSOR_TABLE_INDEX.md) |
| Does a selected penalty transfer? | [WISDM](analyses/wisdm_policy/README.md) and [frozen feature streams](analyses/delayed_benchmarks/README.md) |
| Which state enters a peak? | [HAPT transitions](analyses/hapt_multimodal/switch_conditions.csv) and the two CIFAR-100 windows in [the comparison guide](analyses/delayed_benchmarks/README.md) |
| What is proved formally? | [Lean sources](lean_proofs/README.md) cover 14 component results. The full signal-dependent limits and centered extension of Theorem 2 have their analytic proof in Online Resource 1. |

[Coverage](docs/COVERAGE.md) also describes supporting studies with their original populations and accounting rules. In particular, the historical Image state traces and the current CIFAR-100 payload comparison have different definitions. Figure 6 uses the latter.

To run software tests, use `python -m pytest -q`. See `requirements-tested.txt` for the numerical and plotting environment.

## DSADS development and frozen confirmation

The source-separated inputs and official memberships are in `data/dsads/`; see [docs/DSADS.md](docs/DSADS.md) and [docs/FACTORIAL_STUDY.md](docs/FACTORIAL_STUDY.md).

```sh
python -m factorial_readouts plan
python -m factorial_readouts develop --data data/dsads --output outputs/development
python -m factorial_readouts freeze --selection outputs/development/development_selection.json --output outputs/study_protocol.json
python -m factorial_readouts confirm --data data/dsads --protocol outputs/study_protocol.json --output outputs/confirmation
```

## Layout

```text
factorial_readouts/          source-separated four-arm development and confirmation
delayed_readouts/            estimators, delayed protocol, endpoints, and analysis
analyses/delayed_benchmarks/ main deep, sensor, theory, bursty-delay, Woodbury, and Fig2--Fig6 and FigS1 scripts
analyses/shift_geometry/     development interaction-decay and Theorem 1 Pareto homotopy diagnostics
analyses/hapt_multimodal/    HAPT multi-view protocol and state transitions
analyses/wisdm_policy/       WISDM external phone-gyroscope policy evaluation
analyses/sensor_study/       DSADS development, regularization, and confirmation summaries
analyses/manuscript_figures/ TikZ vector renderer for Fig1
lean_proofs/                 Lean 4 + Mathlib machine-checked proofs (SketchedReadouts.lean, CheckAxioms.lean)
configs/                     domain-specific study configurations
data/dsads/                  DSADS sensor features and participant memberships
data/hapt/                   HAPT sensor features and participant memberships
data/wisdm_phone_gyroscope/  WISDM gyroscope features and participant memberships
data/historical_features/    frozen-backbone feature arrays, provenance, and source notices
data/source_audits/          deduplication and recording-group correspondence tables
reference_results/           recorded reference tables and measurements
docs/                        methods, reproduction commands, and coverage
tests/                       numerical, protocol, data-loading, and benchmark unit tests
```

## Data and license

Project code is licensed under [BSD-3-Clause](LICENSE). Derived feature arrays and pretrained models retain their upstream dataset and model terms. See [THIRD_PARTY.md](THIRD_PARTY.md) and [data/historical_features/SOURCES_AND_LICENSES.md](data/historical_features/SOURCES_AND_LICENSES.md). The data directory contains derived features. Raw images, audio, documents and backbone weights are distributed separately by their respective providers.
