# Paired HAPT modalities with standalone state accounting

This study uses the [HAPT features and source memberships](../../data/hapt/README.md). The fixed protocol is in `protocol.json`. Acceleration and gyroscope views use the same independent participants and schedules. Each arm independently owns its replay or sketch, projection, calibration, delay queue and gate.

Enable the environment in the repository root README. Use separate output directories for each phase and modality:

```sh
python analyses/hapt_multimodal/hapt_readouts.py --data data/hapt --phase development --modality acc --output outputs/hapt_acc_development
python analyses/hapt_multimodal/hapt_readouts.py --data data/hapt --phase development --modality gyro --output outputs/hapt_gyro_development
python analyses/hapt_multimodal/hapt_readouts.py --data data/hapt --phase confirmation --modality acc --output outputs/hapt_acc_confirmation
python analyses/hapt_multimodal/hapt_readouts.py --data data/hapt --phase confirmation --modality gyro --output outputs/hapt_gyro_confirmation
```

Development uses the five preassigned people listed in the protocol. Confirmation uses the 15 separately reserved people and was opened after both development views completed and the common bases, hybrid rule and metrics were locked. Conditions repeat observations within each participant. The bootstrap resamples participants, conditional on fixed fitting participants.

The [common ridge grid and receipt-clock check](ridge_selection/README.md) gives the development-only eight-point comparison, its participant counts, and the alignment check using the existing fixed-base replay histories.

The [projection-width comparison](width_sensitivity/README.md) uses the same gyroscope fitting and development participants at width 1,024 and rank four. It includes all four readouts at bases 0.001 and 10. The released condition and participant tables reconstruct the comparison with the published width-128 reference.

At base 10, the hybrid begins with correction-matched replay. It evaluates the first eligible payload crossover through episode 12, reconstructs occupied-row corrected FD from received rows in receipt order, and records the overlap before dropping replay. State is the largest logical, resident, logically restored, resident-restored or serialized charge plus the 4,096-byte allowance. Conversion overlap is included in the peak and excluded from the scheduled mean. The runner checks agreement with the applicable comparator before and after conversion.

The scalar results are in `development_summary.json`, `confirmation_summary.json` and the accompanying CSV tables. Each command writes `conditions.jsonl` and a `receipt.json` recording the phase, modality, completion status, elapsed time and work counts. Confirmation also writes `participant_summary.json`. To check a reproduction, verify a zero exit status and a receipt status of `completed`, then compare the indicated phase and modality with `condition_endpoints.csv`. Its 216 rows record arriving-class correct acceptance, old closed accuracy, known acceptance, permanently withheld-class false acceptance, and retained-state charges. The switch table provides paired post-switch contrasts. The [study work table](../study_work.csv) separates incremental SVDs from correction-matched replay SVDs.

After downloading the upstream ZIP from UCI, rebuild the distributed feature arrays with:

```sh
python analyses/hapt_multimodal/hapt_features.py --archive path/to/HAPT.zip --output outputs/hapt_features
```
