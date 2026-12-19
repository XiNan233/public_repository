# Resource windows from recorded scalar observations

The [Image initialization example](image_capture/README.md) measures a live fixed-capacity RFD object from training features. On the recorded runtime it matches four archived size readings and the 1,455,744-byte charge. The public and historical serializations differ by 12 bytes. The separate standard-library reducer rebuilds the paper's window summaries from the original per-visit observation table.

Run from this directory with Python 3.10 or later:

```sh
python reducer.py run --cases data/cases.csv --points data/points.csv --output runs/resource_windows
```

Choose a new output directory. No numerical or machine-learning package is required. `data/reference_windows.csv` contains the previously reported window summaries for comparison; the reducer does not read this reference table when rebuilding its results. The software licence is in `LICENSE`.

## Supplied tables

- `data/cases.csv`: 192 cases with scientific study, domain, protocol seed, delay, declared base ridge, estimator and layout, run horizon, last primary-quality opportunity, persistent-state cap and planned observation denominators.
- `data/points.csv`: 16,169 observation positions: 15,744 planned scheduled positions, including one explicitly missing initializer, plus 425 additional observations. Thus 15,743 scheduled values are measured. Each point has a generic case and point identifier, episode/phase and timing flags, the recorded size components and charge. These are observations of existing runs, not new fits.
- `data/reference_windows.csv`: 576 case/window summaries, including empty windows and strict missing values. Rational numerator and denominator columns preserve exact arithmetic means; display-value columns are conveniences.
- `data/image_peak_crossover.json`: cumulative scheduled peak differences for the 20 archived Image pairs. `peak_crossover.py` regenerates the file from `cases.csv` and `points.csv`. It uses the measured initializer, the three scheduled observations in every episode, and the real final account at the end of the full run.
- `data/image_peak_field_comparison.json`: the corresponding peak comparisons for each of the five measured size fields and the charge. Each record identifies the two cases and gives both absolute peaks and their percentage difference for each window. Run `python peak_crossover.py --components` from this folder to rebuild the table from the recorded observations. For each field and window the reducer first takes the maximum within each case and then calculates `100 * (RFD peak - replay peak) / replay peak`. The published range is across these 20 paired differences.
- `data/image_fixed_rfd_peak_components.csv`: array categories, restored census overhead and accounting allowance for the paired Image peaks at delays four and eight. Point IDs join each breakdown to its final scheduled account in `points.csv`. The scheduled initializer ties the peak in each case.
- `data/projected_head_layouts.csv`: numerical head allocation examples at width 128, above a common projection. Packed per-class Gram preserves the class-balanced target. The packed global Gram column uses sample weighting. The examples use one-byte replay labels through capacity 256 and two bytes for capacity 500.

`R001`-style identifiers link cases across the public tables. `P000001`-style identifiers identify observation positions, including the missing position. They do not encode a source file, a checkpoint or a raw-document identity.

Study labels distinguish the original correction controls, occupied-row layout comparison, previously selected ridge policies, fixed-policy protocol repetitions and state-triggered switching. The selected and fixed-policy cases retain their own base values; an exact/RFD pair at different base ridges is a policy comparison. Protocol seeds reuse the same feature populations and are not newly sampled datasets.

## Charge and measurement scope

At a recorded account, the persistent charge in bytes is

```
max(contract_bytes, resident_bytes, restored_contract_bytes,
    restored_resident_bytes, serialized_bytes) + 4096
```

The cap is 2,359,296 bytes (2.25 MiB). It is a declared persistent-state ceiling, not a measured size or a physical-process RAM limit. Margins are the cap minus the corresponding charge; negative margins must not be clamped to zero. The five components describe separate logical, resident, restored and learner-serialization measurements at that account. A component's maximum can occur at a different time from another component's maximum. The reducer never assembles independent component maxima into a joint state.

These measurements cover retained learner state. They do not measure continuous physical RAM, full transient workspace, wall-time-weighted occupancy, physical disk I/O, energy or deployment latency. Rebuilding these tables also has positive CPU, reading and writing costs, reported separately from the historical learner measurements.

## Windows, phases and denominators

The primary-quality window ends at zero-based episode 19. Image continues through episode 39; Audio and Text end at episode 19. Three windows are rebuilt:

| Window | Membership | Image scheduled denominator | Audio/Text denominator |
|---|---|---:|---:|
| `full` | Initial, all actual episodes, final | 122 | 62 |
| `quality` | Initial, episodes 0–19, and the real final if the run ends at 19 | 61 | 62 |
| `later` | Episodes 20 onward and the real final if it belongs there | 61 | 0, undefined |

Each episode has three scheduled accounts: `before_prediction` follows receipt/admission/head update; `after_query_enqueue` follows current offers being enqueued; `before_checkpoint` precedes publication of that episode's checkpoint. The initializer and final observation remain distinct. A final has no invented episode number: `anchor_episode` locates its actual end boundary. Initial timing is before episode zero. The quality window includes the complete episode 19, including its enqueue and checkpoint observations.

Planned denominators are retained. A required missing charged value makes that window's strict scheduled mean and complete-schedule peak undefined. An observed scheduled maximum remains a lower bound. The missing initializer appears in both the full and quality windows; its restoration observation does not fill it. An empty later window on Audio/Text is undefined, not zero.

The separate episode-only mean uses the three scheduled accounts per episode without initializer/final: Image denominators are 120/60/60 for full/quality/later; Audio/Text use 60/60/0. It is a distinct diagnostic and does not replace the historical scheduled mean. Neither mean is weighted by elapsed time.

Additional update probes, after-transition observations and restoration checks are excluded from scheduled means. They can contribute to a separately labelled observed timed peak when their timing is recorded. A genuinely untimed extra belongs only to the full observed collection, never to the quality or later window. Shape-only capacity profiles are not included in these trajectory data.

Image's original quality window ends before its recorded switching events, and Audio remains in exact mode. Their primary scores do not validate post-conversion quality. Text has overlapping conversion/quality observations but no later-than-19 window. A later window is not synonymous with an after-conversion window.

## Missing values and penalty metadata

An empty numeric CSV field or an explicit `NULL` means unavailable or undefined, not zero. `scheduled`, `timed` and `missing` use `0`/`1`; `missing=1` indicates unavailable charged size, while unavailable individual components remain blank in their own columns. Optional mode and penalty fields are also blank when not recorded; they must not be filled by assumptions about the estimator. A recorded `switch_episode=-1` means no conversion has occurred at that observation; a blank means it was not recorded.

`candidate_ridge`, `recorded_base_ridge`, `owned_base_ridge` and `update_base_ridge` preserve distinct recorded roles. Likewise `recorded_effective_ridge` and `update_effective_ridge` remain separate from the base penalty and `isotropic_shift`. A correction-matched target uses the recorded adaptive shift; nominal base equality alone does not make different estimator targets identical. Mode columns distinguish `exact_replay` and `occupied_rfd`; a recorded `switch_episode=-1` denotes no conversion yet, while a blank denotes no supplied value. A blank transition flag is not `0`.

## Rebuilt outputs

`windows.csv` reconstructs strict means, scheduled peaks, observed scheduled lower bounds, timed covered peaks, support counts and absolute cap margins. `peak_ties.csv` retains every observation tied for each reported maximum, separately for each size component and window. `missing_points.csv` identifies the required missing positions by public identifier. The output also records positive reducer CPU/wall time and logical input/output bytes; physical I/O and continuous memory are unmeasured.

Inspect same-case, same-seed, same-delay and same-target rows when making paired comparisons. Marginal minimum/maximum values from different seeds do not define an actual paired trajectory. A lower full-run peak need not be a lower quality-window peak, and a lower arithmetic mean need not be a lower peak.

The reducer refuses an existing output directory and checks finite work, time and output bounds. An incomplete run preserves its failure information and partial costs. It does not resume, retry or alter the scientific inputs automatically. Reproducing these scalar summaries establishes consistency of the supplied observation table and reduction; it does not reconstruct unrecorded history or add quality/generalization evidence.
