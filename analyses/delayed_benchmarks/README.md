# Comparisons under delayed supervision

## Read the exported scores

From the repository root, install the dependencies listed in the [main guide](../../README.md). The following commands use saved summaries and create new output directories. No feature arrays are opened.

```sh
python analyses/delayed_benchmarks/reported_comparisons.py --output comparisons
python analyses/delayed_benchmarks/render_benchmark_figs.py --output figures
python analyses/manuscript_figures/render.py --output figures
```

The first command combines the two JSON files in this directory with [HAPT development counts](../shift_geometry/exp2_conditions.csv) and [DSADS factorial means](../sensor_study/results/confirmation_summary/factorial_primary_means.csv).

| Output | Interpretation |
| --- | --- |
| `four_arm_q.csv` | Exact, matched exact, FD and RFD at the same base, with their shift, compression, interaction and net differences. Tables 2 and 4 use this decomposition. |
| `development_geometry.csv` | HAPT development interactions by width, rank and penalty, averaged across three schedules and two delays. |
| `selection.csv` | Each policy's two evaluation means, selected component and penalty, development floor, feasibility and policies that dominate its observed means. Tables 3, 5 and S10 use the evaluation columns. Tables S11 and S12 use development choices. The ER penalty is weight decay. Untuned penalties are blank. |
| `terminal_margins.csv` | Episode 39 on balanced CIFAR-100 at width 128. Sum query and disagreement counts, then report medians of the within-pair median score gaps. The contributing records are in the image summary under `ep39_flip_diags`. |
| `families.csv` | Recalculated Holm values from the exported, two-sided signed-rank probabilities. Stars and circles compare with RFD and Exact separately. |
| `paired.csv` | Mean difference, paired standard error, wins, losses and joint improvements. In Figure 4 each error bar is based on ten within-seed differences from Exact. |
| `participant_average.csv` | Average the HAPT view differences within each of 15 people, then draw 30,000 sets of people with replacement (NumPy seed 61213). These exploratory percentile intervals differ from the single-view BCa intervals in Figure 3. |
| `admission.csv` | The idealized fixed and geometric admission probabilities in Section S3.4. These use independent uniform requests before rejection. |
| `peaks.csv` | Paired differences in peak bytes (fixed RFD minus active replay) over episodes 0–19 and 0–39, plus the first instantaneous crossover (`cross_ep`) and its request episode (`request_ep`). Blank episodes indicate no crossover during observation. |

Each signed-rank family contains every named alternative to one reference within one condition and one endpoint. This gives 16 or 17 comparisons, even when two policies chose identical predictions. The two dictionaries `holm_vs_ref` and `selector_holm_vs_ref` share that correction. Only the Friedman omnibus excludes the two selectors. A fallback is a selected policy with no feasible development candidate. The 216 tuned choices include selectors. NCM and cosine NCM have no fitted penalty.

The `sgd_er` column identifies the experience replay baseline (ER). It uses a balanced reservoir and L-BFGS-B. For the delay summaries, `queue_ss_mean` and `queue_ss_peak_mean` denote the finite late window, episodes 8–19. A peak-to-mean ratio is the mean of peaks divided by the mean of time averages. Table 6 compares constant and geometric waits with batch release intervals. In the batch regime with mean interval eight, every release occurs in an even episode.

## Figures

The [protocol renderer](../manuscript_figures/README.md) produces Figure 1. The benchmark renderer reads the two JSON summaries plus the [development summaries](../shift_geometry/) for Figure 2 and [DSADS scores](../sensor_study/regularization/sensor_pareto.csv) for Figure S1. Figures 3–5 compare people, schedules and delays.

Figure 6(a) uses the FP64 records in `cifar100_p128_bal.storage_reversals`. The bars divide the mean differences by 1,024 to obtain KiB. The whiskers give the smallest and largest paired differences across ten schedules per delay. Each layout has its own maximum within each window. The circles count schedules by `cross_ep`, the first episode when active replay exceeds fixed RFD at the same instant. This comparison uses array sizes before new requests enter the queue. It includes pending input vectors and excludes runtime copies and interpreter overhead.

In the fixed-delay comparison each seed generates the same requests at both delays. The shared arrays cancel within an episode, so fitting rows and admitted classes determine the crossover. Subtracting the delay from `cross_ep` identifies the episode that supplied the requests. Pair schedules by seed to compare `request_ep` across delays. Figure 6(b) uses isolated synthetic linear solves.

## Recompute the underlying benchmarks

The commands below read features, evaluate the corresponding splits and write JSON files alongside the scripts. Use a separate copy to keep the distributed summaries available for comparison. The timing measurements depend on hardware.

```sh
python analyses/delayed_benchmarks/run_deep_and_baselines.py
python analyses/delayed_benchmarks/run_sensor_stats_and_realism.py
python analyses/delayed_benchmarks/summarize_all.py
```

The original HAPT comparison used accelerometer and gyroscope data from the same 15 participants. Fusion, equivalence sensitivity and tuned-policy comparisons reuse those people. The feature-stream evaluation schedules differ from the selection schedules and have appeared in earlier analyses of these feature pools. They quantify schedule variability conditional on the observed features. See [source documentation](../../data/historical_features/SOURCES_AND_LICENSES.md) for input terms.
