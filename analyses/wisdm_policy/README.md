# External penalty selection on WISDM

This study compares the policies chosen by two preset penalty grids on six phone-gyroscope activities. Both grids choose an arm (ordinary FD or corrected RFD) and base using development participants only. A configuration is eligible when its mean closed accuracy on old classes reaches that of ordinary FD at 10 minus one percentage point. Among eligible configurations, ties in the arriving-class score favor the smaller penalty, then ordinary FD.

The [protocol](protocol.json) fixes the three participant groups, activity codes, seed schedules, preprocessing, candidate sets, tie rule and decision thresholds. [Source memberships and features](../../data/wisdm_phone_gyroscope/README.md) are included. A separate accelerometer study used the same WISDM source population on other activities (A–F).

## Recompute the selections and held effects from counts

Run the following from the root of the unpacked repository. Use new output directories.

```
python analyses/wisdm_policy/evaluate.py summarize --development-counts analyses/wisdm_policy/results/development/development_counts.csv --held-counts analyses/wisdm_policy/results/held/held_counts.csv --output runs/wisdm-counts
```

The command generates `selection.json`, `development_candidates.csv`, `held_participants.csv` and `held_summary.json`. It uses integer numerators and denominators for each participant, schedule, delay and policy. Each participant contributes all six conditions together to the paired percentile bootstrap. The structural exclusion is recorded separately. The fixed reference is ordinary FD at 10.

## Reproduce the learner on the distributed features

```
python analyses/wisdm_policy/evaluate.py develop --data data/wisdm_phone_gyroscope --output runs/wisdm-development
python analyses/wisdm_policy/evaluate.py confirm --data data/wisdm_phone_gyroscope --selection runs/wisdm-development/selection.json --output runs/wisdm-held
```

Development evaluates 16 arm–base configurations across three schedules and two delays. The held command checks the development choice against its neighboring count table and the original fitting schedules. It then runs each distinct chosen policy and the FD-at-10 reference once per condition. `conditions.csv` records solver work and gate checks. Elapsed times in the accompanying receipts are machine dependent.

## Regenerate the sensor windows

Download the archive from the [original UCI deposit](https://doi.org/10.24432/C5HK59). Both the downloaded archive and its embedded `wisdm-dataset.zip` are supported. Substitute the local archive filename in the commands below.

```
python analyses/wisdm_policy/prepare.py development --archive wisdm-dataset.zip --output runs/wisdm-features --index runs/wisdm-contact-index.json
python analyses/wisdm_policy/evaluate.py develop --data runs/wisdm-features --output runs/wisdm-raw-development
python analyses/wisdm_policy/prepare.py held --archive wisdm-dataset.zip --output runs/wisdm-features --index runs/wisdm-contact-index.json
python analyses/wisdm_policy/evaluate.py confirm --data runs/wisdm-features --selection runs/wisdm-raw-development/selection.json --output runs/wisdm-raw-held
```

The extraction index ensures that a raw window or feature vector retained in an earlier split cannot enter a later one. Keep the index until held preparation is complete. The score is averaged over six conditions per participant, then over participants. A practically useful gain requires the lower 95% bound on the new-class gain to exceed 0.5 percentage points and the lower bound on old accuracy relative to FD at 10 to reach −1 point.

On the 20 held participants, RFD 30 versus RFD 10 gained 0.67 points of arriving-class correct acceptance (0.46 to 0.89) and lost 0.62 points of old accuracy (−1.23 to −0.02). The eight-point policy's old accuracy relative to FD at 10 changed by −0.87 points (−1.89 to 0.06). These intervals fell short of the prespecified joint rule.
