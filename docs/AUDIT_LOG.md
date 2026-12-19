# Evidence and measurement audit

The entries below describe the coverage that affects interpretation of the reported experiments. The [coverage guide](COVERAGE.md) identifies the commands and recorded artifacts for each study. The [table index](TABLE_INDEX.md) describes the released endpoints, classes, populations and resource measurements.

| Check | Recorded disposition |
| --- | --- |
| Historical downstream replay | Nine trajectories reproduce 135 reference endpoints, with exact primary fractions and secondary differences within 10⁻¹². This check starts from released historical features. Its operation counts and timing are in the [replay guide](REPLAY_VALIDATION.md). |
| Historical source audit | Exact-input contacts in Image and Text and 102 unassigned Audio rows remain part of the evidence record. The [provenance guide](PROVENANCE.md) traces the relevant scope and row maps. One waveform-comparison timing record contains an additional process of unresolved attribution. Use row assignments and computation records for their respective purposes. |
| Historical Text population controls | Evaluation masks preserve fitting and recorded predictions. The fitting intervention changes readout statistics. Both compare Exact and Matched at base 10, with Mean as a separate arm. See [input sensitivity](INPUT_SENSITIVITY.md) for support and the corrected union-filtered matched effect. |
| Aligned state windows | One historical Image switching trajectory lacks an initial state observation. Strict full-window and quality-window estimates for that schedule are undefined. Later scheduled observations and extra operations retain their separate definitions in the [resource reducer](../analyses/resource_windows/README.md). |
| Final-snapshot geometry | The common-ridge analysis reconstructs shifted systems from 24 exact/RFD snapshot pairs. Its numerical residuals concern those reconstructions. See the [geometry guide](GEOMETRY.md) for the scope of the stored operands. |
| Proposed saved-state comparison | One symmetric adaptive-shift/zero-shift comparison stopped before fitting or prediction. No result enters the scientific summaries. The [computation records](../reference_results/computation_context.csv) distinguish preparation and validation costs from completed fits. |
| Frozen sensor confirmation | The confirmation endpoints require complete activity/age support. The original participant-level results, eligibility indicators and paired events are indexed in the [sensor tables](SENSOR_TABLE_INDEX.md). Multiple seeds, delays and ages remain within participant. |

Endpoint values keep their original eligibility rules and denominators. An undefined metric lacks support or has a required undefined component. A missing history has no retained record. An unmeasured quantity was outside the observation scope. A recorded zero and a withheld label are distinct cases.

Measured resource peaks refer to covered retained-state observations. Scheduled means use the stated schedule; extra probes enter a separate peak. Timing records distinguish numerical work, launcher windows, preparation and monitoring. Logical I/O records program-level reads and writes. Continuous physical RAM peaks, opaque library I/O and energy are outside these measurements.
