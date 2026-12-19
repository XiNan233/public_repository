# DSADS fixed feature data

These inputs use the [UCI Daily and Sports Activities dataset](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities), DOI [10.24432/C5C59F](https://doi.org/10.24432/C5C59F). It contains 19 activities recorded from eight people. Each activity/person recording is divided into sixty five-second segments, each with 125 samples of 45 sensor axes.

The supplied arrays are in `data/dsads`:

| Partition | People | Rows | Files |
| --- | --- | ---: | --- |
| `train` | p1–p4 | 4,560 | `features.npy`, `labels.npy`, `subject_ids.npy` |
| `development` | p5–p6 | 2,280 before input-contact exclusions | Same three files |
| `confirmation` | p7–p8 | 2,280 full rows | Same three files plus `eligible_mask.npy` |

Features are `float32[N,135]`; labels and original person numbers are `int64[N]`. Labels are activity number minus one. Row order is activity, person, segment, ascending within each partition. Load every file with `numpy.load(path, allow_pickle=False)`. Source member IDs and exported row indices are retained in the two membership CSVs. `manifest.json` records the supplied shapes, sizes and input-contact rules.

For each segment, the fixed feature consists of the 45 axis means, 45 population standard deviations (`ddof=0`) and 45 root mean squares, in that order. Calculations use float64, followed by one cast to float32. No data-dependent feature selection or normalization is applied by the extraction script.

Development rows are excluded when their raw tensor or fixed feature exactly equals any train row. The confirmation arrays retain their full order; `eligible_mask=True` identifies rows without a raw or feature contact with **any** of the 6,840 p1–p6 source segments, including excluded development rows. Signed zeros are normalized for equality checks. Near duplicates and within-person temporal dependence are not removed by this exact-contact rule.

The model workflow keeps p1–p4 as its training population. Masked primary and full sensitivity metrics use the same predictions and thresholds. The mask does not change fitting or calibration. Every required activity/person group remains represented in the support tables; zero eligible support requires a NULL metric rather than dropping the group.

## Re-extract from the official ZIP

Run these commands from the repository root. The extractor uses NumPy, tested with version 2.2.6 in [the tested dependency list](../requirements-tested.txt). Download the [official ZIP](https://archive.ics.uci.edu/static/public/256/daily%2Band%2Bsports%2Bactivities.zip) separately and pass its local path to the extractor.

```sh
python -m pip install "numpy==2.2.6"
python scripts/extract_dsads.py development --zip /path/to/daily-and-sports-activities.zip --output reproduced/data/dsads
python scripts/extract_dsads.py confirmation --zip /path/to/daily-and-sports-activities.zip --output reproduced/data/dsads
```

Use a fresh output directory for the first command. It opens only p1–p6 segments and writes `train` and `development`. The second command verifies those arrays against the same source and prepares p7–p8 arrays and the parallel eligibility mask. It recomputes all development reference features, including excluded rows; it needs no external execution records or digest cache. Each stage writes its positive processing time, source-byte and feature-count measurements to an extraction-cost JSON file. It trains no model and does not retry failed operations automatically.

The data and derived arrays retain the source CC BY 4.0 terms. See the [data license](../data/dsads/LICENSE), [attribution notice](../data/dsads/NOTICE.md), and [BSD 3-Clause code license](../LICENSE).
