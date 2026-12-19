# Running the Pipeline

## Environment and Software Check

```sh
python -m venv .venv
python -m pip install -e ".[test,plots]"
python -m pytest -q
python -m delayed_readouts smoke --output runs/synthetic_check
```

Activate the virtual environment using the convention for your shell before installing. The source directory must be the working directory for the relative paths shown here. `requirements-tested.txt` records the numerical test environment; it is not a claim that GPU encoder dependencies were tested end to end.

## Historical fixed-feature inputs

The published inputs are expanded files under `data/historical_features/`. Each domain contains `train/features.npy`, `train/labels.npy`, `validation/features.npy` and `validation/labels.npy`. The loader reads these four arrays with `allow_pickle=False` and validates dimensions, dtypes, finite values, class vocabulary and configured sample counts.

| Domain | Feature directory | Configuration prefix | Train / validation rows | Width |
| --- | --- | --- | --- | --- |
| Image | `data/historical_features/cifar100_dinov2` | `cifar100` | 40,000 / 10,000 | 384 |
| Audio | `data/historical_features/esc50_ast` | `esc50` | 1,200 / 400 | 768 |
| Text | `data/historical_features/twenty_newsgroups_minilm` | `newsgroups` | 9,051 / 2,263 | 384 |

Run the historical Text comparison, for example:

```sh
python -m delayed_readouts run --config configs/newsgroups_matched.json --features data/historical_features/twenty_newsgroups_minilm --output runs/text_matched
python -m delayed_readouts summarize --run runs/text_matched
```

For a different domain, change both the configuration prefix and feature directory using the table. The `*_matched.json` configurations run the original component controls; `*_ridge_search.json` uses five candidates and `*_ridge_sensitivity.json` uses the common six-value grid. The data release preserves the historically exposed populations and their recorded source correspondence; see its manifest and provenance notes. Additional protocol seeds vary the protocol realization on these same arrays.

## Raw Data to Features

```sh
python -m pip install -e ".[features]"
python -m delayed_readouts acquire --dataset twenty_newsgroups_minilm --raw-root data/raw
python -m delayed_readouts model --dataset twenty_newsgroups_minilm --revision YOUR_MODEL_VERSION --output models/minilm
python -m delayed_readouts features --dataset twenty_newsgroups_minilm --raw-root data/raw --model-dir models/minilm --output data/features/twenty_newsgroups_minilm.npz --device cpu
```

`YOUR_MODEL_VERSION` must be replaced by the actual intended upstream snapshot version. A pre-existing local snapshot may instead be used directly. The data guide defines all three domains and their split differences from the historical features.

## Learning and Evaluation

```sh
python -m delayed_readouts plan --config configs/newsgroups_matched.json
python -m delayed_readouts run --config configs/newsgroups_matched.json --features data/features/twenty_newsgroups_minilm.npz --output runs/text_matched
python -m delayed_readouts summarize --run runs/text_matched
python -m delayed_readouts plot --run runs/text_matched
```

Use `cifar100_*`, `esc50_*` or `newsgroups_*` configurations. `*_matched.json` runs the four correction/compression controls at base ridge 0.001. `*_ridge_search.json` runs exact and RFD readouts over five common candidates. `*_ridge_sensitivity.json` adds ridge 100. All seeds and both delays are retained.

No configuration executes by itself. `plan` only prints the cells and bounds. `run` is explicit and refuses an existing output directory. A failed run retains partial output and a failure description; it cannot be summarized as a complete experiment. Runs use one numerical-library thread, a time limit and a bounded cell count. They are not measurements of the historical Windows process-monitor protocol.

## Outputs

Every trajectory writes the episode sequence, predictions, exact class-age successes/denominators, eligible metrics, label deliveries, head computations and a final numeric model snapshot. The snapshot contains readout/scaler/density arrays; it is not a resumable complete learner checkpoint. No test labels enter fitting, threshold calibration or ridge selection.

`summary.csv` retains every configuration. `primary_by_class.csv` and `class_outcomes.csv` retain class-specific outcomes, including harms and rejected predictions. `paired_effects.csv` compares each matching cell with exact replay. `ridge_selection.json` selects per estimator using only the first two seeds and both delays, with smaller ridge winning exact ties; the remaining two seeds are evaluation-only. These seeds still share repeatedly exposed feature populations and are not independent datasets.

`comparison.png` is generated from the new run, not copied from a publication. Retained array bytes exclude Python overhead, serialized/restored state and process memory. They cannot replace historical whole-state charges or establish a physical-memory advantage.

`computation.json` retains instrumented operation counts, stage wall times, known work-byte counts and the known workspace bound for each cell. These are positive costs of the actual new execution. They do not measure physical I/O, energy or full process memory, and a zero-resolution timing sample does not make an operation free.


## Optional CSV-only method reproduction

The `opportunity-selection` and `score-information` commands use included
reference CSVs and a new output directory. No download, feature extraction or
model snapshot is required. These are explicit lightweight policy-fitting
runs. See [the CSV method protocol](CSV_METHODS.md) for denominators, seed
splits, tie rules, output meanings and the separate no-fitting offline check.

## Additional fixed-policy seeds

`cifar100_fixed_exact.json`, `cifar100_fixed_rfd.json` and the corresponding `esc50_*`/`newsgroups_*` files execute the recorded four additional seeds at their fixed ridge choices. They use the same feature directories and contain no ridge selection. For example:

```sh
python -m delayed_readouts run --config configs/newsgroups_fixed_rfd.json --features data/historical_features/twenty_newsgroups_minilm --output runs/text_fixed_rfd
python -m delayed_readouts summarize --run runs/text_fixed_rfd
```

The completed nine-trajectory historical-input check is documented in [REPLAY_VALIDATION.md](REPLAY_VALIDATION.md). It checks each reported endpoint at a bounded set of existing configurations; all 135 comparisons passed.
