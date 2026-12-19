# Using the historical features

Place this directory at `data/historical_features` inside the `delayed-readouts` source tree. The principal runner accepts a dataset directory containing the four independent NumPy files described in the README.

From the software source directory, a Text correction-matched replay can be launched with:

```sh
python -m delayed_readouts run --config data/historical_features/configs/newsgroups_matched.json --features data/historical_features/twenty_newsgroups_minilm --output runs/text_historical_matched
python -m delayed_readouts summarize --run runs/text_historical_matched
```

Use the `cifar100_*` or `esc50_*` configuration and matching feature directory for Image or Audio. The `*_ridge_search.json` and `*_ridge_sensitivity.json` configurations specify the five- and six-candidate ridge comparisons. These commands perform model fitting only when explicitly invoked. No fitting or feature extraction was performed to create this data directory.

The independent `.npy` files were copied from the required members of the retained historical feature bundles. For every file, the stored bytes, array values, shape and dtype were verified against that member, and the array identity matched the historical experiment input specification. Row order, label values and features are preserved.

## Execution coverage

| Component | Supplied material |
| --- | --- |
| Core correction/compression comparison | Historical features and principal-runner configurations |
| Five-/six-candidate ridge comparisons | Same historical features and corresponding configurations |
| Additional fixed-policy protocol draws | Same historical features and `protocols/fixed_policy_repetition.json`; this file describes the repetition rather than serving as a directly runnable configuration |
| Detailed class effects and published endpoint tables | Scientific reference CSVs in the software release |
| Historical whole-state accounting | Published reference records; the principal runner reports array storage rather than the historical logical/resident/restored/serialized charge |
| Storage switching and saved-snapshot interventions | Supporting reference CSVs; these auxiliary executions are not implemented by the principal runner |
| Raw-media-to-feature extraction | Acquisition/extraction helpers are in the software release; the historical feature files are the direct replay inputs |

The supplied feature files close the historical input-availability gap. Exact agreement of a newly executed trajectory with every published number remains an execution check: matching inputs and static protocol correspondence alone do not establish it. Original resource charges require the corresponding historical instrumentation and observation records.

The configurations preserve the fixed class arrivals, warm fitting/calibration examples, stream sampling rules, delayed feedback, ridge grids and selection/evaluation seed split. The later fixed-policy repetitions use the same feature assets and are separate from external-dataset validation.
