# Common ridge grid and receipt-clock comparison

The eight-point grid uses the original HAPT development split. The accelerometer and gyroscope are two views of the same five development participants, evaluated with three fixed schedules and two delays. In each view, the two arms maximize arriving-class correct acceptance subject to a common old-class accuracy floor of one percentage point below FD at base 10. The endpoints are percentages. RFD-minus-FD contrasts are percentage points.

`development_counts.csv` contains the 960 development rows with participant numerators and denominators. The two candidates are 0.001 and 10. The eight-point grid adds 0.01, 0.1, 0.3, 1, 3 and 30. Each grid uses the same five held-person folds and three held-schedule folds. In each fold the reducer recalculates the retention floor, chooses each arm's ridge on the retained portion and scores both arms on the held portion. Ties in arriving-class correct acceptance go to the smaller ridge. Fold means give each held person or schedule equal weight.

```sh
python analyses/hapt_multimodal/ridge_selection/grid.py summarize
```

`development_summary.json` supplies each retained-set floor, both selected ridges, the two held endpoint differences (`same_held_folds_pp`) and the means used in the article (`unweighted_fold_means_pp`). For the gyroscope the mean arriving-class difference changes from +2.12 to −1.26 points across held people and from +3.23 to −0.73 across held schedules. For the accelerometer the corresponding changes are +2.19 to +1.24 and +2.19 to +2.54. The full-panel selections, grid endpoint checks, and separate delay results use all five development participants.

Each held fold reports its own FD-at-10 old accuracy minus one percentage point in `held_old_reference_percent`. Each grid reports the two signed distances in `old_minus_held_reference_pp` (selected arm’s old accuracy minus that reference, in percentage points). Selection uses only the retained-fold floor. On the gyroscope view, two of five held people and one of three held schedules switch sign in the RFD-minus-FD arriving-class difference. The change on schedule 81241 accounts for 93.8% of the signed change in the three-schedule mean.

To regenerate the full grid, enable the repository environment and run the commands below from the repository root. Each output contains 96 development trajectories with five participant rows per trajectory. The command reads only the `train` and `development` folders beneath `--data`.

```sh
python analyses/hapt_multimodal/ridge_selection/grid.py replay --view acc --data data/hapt --output acc_grid.csv
python analyses/hapt_multimodal/ridge_selection/grid.py replay --view gyro --data data/hapt --output gyro_grid.csv
python analyses/hapt_multimodal/ridge_selection/grid.py summarize acc_grid.csv gyro_grid.csv
```

`receipt_clock_summary.json` records an alignment check on the stored fixed-base confirmation replays from the [original protocol](../README.md). The check reads scalar histories and verifies the two distinct view receipts. It matches episode `e` at delay four with episode `e+4` at delay eight for `e=0,...,15`. It verifies the class supports, correction amounts, and rejection cutoffs, plus paired participant counts for old-class correctness and unknown acceptance. At the two aligned visits when all three arriving waves are in both age windows, it also compares arriving-class counts on the common panel.

```sh
python analyses/hapt_multimodal/ridge_selection/grid.py align-receipts outputs/hapt_acc_confirmation/conditions.jsonl outputs/hapt_gyro_confirmation/conditions.jsonl
```
