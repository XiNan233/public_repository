# HAPT gyroscope projection width

This development comparison uses the published 10 fitting participants, five development participants and nine gyroscope features. It evaluates the exact replay, correction-matched exact replay, FD and corrected FD readouts at width 1,024 and sketch rank four. The three published schedules, delays 4 and 8, bases 0.001 and 10, and all 20 episodes give 48 trajectories. The participant split, row order, standardizer, projection seed, class-arrival schedule, query and feedback order, RMD gate and scoring panels follow the original HAPT protocol. [HAPT protocol](../protocol.json)

From the source repository root with its numerical dependencies installed, choose a fresh output directory and run

```sh
python -B analyses/hapt_multimodal/width_sensitivity/replay.py --data data/hapt --output outputs/hapt_gyro_width1024
```

Only `features.npy`, `labels.npy` and `subject_ids.npy` from each of `train/` and `development/` are opened as input arrays. For each seed the Gaussian projection has the same first 128 rows as the width-128 draw. ReLU features are evaluated in 32-coordinate blocks and scaled by `sqrt(32/p)`. At width 1,024 the shared 128 coordinates therefore have `1/sqrt(8)` times their width-128 values. The retained rank fraction changes from 4/128 to 4/1,024. The two ridge bases and the class-balanced FP64 solve with its residual check stay fixed.

`conditions.csv` gives six schedule–delay rows for each arm and base. It pools opportunities across the five participants within a row. Q is correct acceptance on the three arriving activities at ages 0–11. Old closed accuracy counts correct old-activity predictions before rejection. Known acceptance uses currently admitted activities and FAR uses permanently withheld activities. The table gives percentages and their integer numerators and denominators. `participants.csv` gives the corresponding four integer count pairs for each participant and condition. To reproduce the study mean for one arm and base, average its six condition rates with equal weight.

Each trajectory has 62 scheduled state measurements, including initialization, three visits per episode and the final state. The charged bytes at each visit are the largest of the logical, resident, restored logical, restored resident and serialized sizes, plus 4,096 bytes. Each condition reports its peak, visit count, charge sum, arithmetic mean and number of visits above 2,359,296 bytes (2.25 MiB). Between conditions, take the largest of the six peaks, the average of the six means and the sum of the six violation counts. All measured cap exceedances remain in the results. The charge covers the persistent learner at scheduled visits. A dense 1,024-coordinate solve also uses temporary process memory.

The released width-128 comparison is in `../condition_endpoints.csv`. Filter to `phase=development`, `modality=gyroscope` and the four standing arms. Match rows by `seed`, `delay`, `base` and `arm`. The published six-condition summaries are in `../factorial_state.csv` and its rate columns are rounded to six decimal places. The width-1,024 command executes only the new width. [Width-128 condition endpoints](../condition_endpoints.csv) · [Width-128 grouped results](../factorial_state.csv)

`receipt.json` records completion, numerical work and gate comparisons. For every schedule and delay the runner compares each episode's scored panel, admitted classes, received fitting rows, acceptance decisions and cutoff across the eight arm–base combinations. A complete run has 840 matched episode comparisons, 48 condition rows, 240 participant rows and 2,976 state visits. The numerical libraries use one thread, with at most 1,080 solve attempts, 125,000 incremental and replay SVD attempts combined, and a 480-second cooperative wall limit. A failure leaves completed rows and the last receipt in the output directory. An interrupted run can have a `running` receipt. Compare results only for a `completed` receipt.

The reference outputs beside this document include the 48 condition rows, counts for each of the five participants in every condition, and the run receipt. To reconstruct both width summaries using those released tables, run the following command from the repository root.

~~~sh
python analyses/hapt_multimodal/width_sensitivity/summarize.py --reference analyses/hapt_multimodal/condition_endpoints.csv --wide analyses/hapt_multimodal/width_sensitivity/conditions.csv --output outputs/width_summary
~~~

The summary weights the six schedule–delay conditions equally. The peak is the largest charge across those conditions, and the mean gives all 62 scheduled observations per condition equal weight. At width 1,024 the interaction was +13.39 points at base 0.001 and −0.09 points at base 10. The corresponding width-128 values on the same participants were +11.78 and −0.25 points. These are development measurements on one sensor view. The width comparison changes both the number of features and the normalization of their shared directions.
