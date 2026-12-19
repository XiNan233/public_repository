# Source identity and input-contact evidence

These tables project existing source audits and saved protocol schedules. They contain public source identifiers and feature-row indices. They contain no original private file hashes or machine paths.

`duplicate_input_members_official_ids.csv` identifies the audited duplicate members at four distinct input stages: decoded Image RGB, cleaned Text bytes, full Text token IDs, and the actual truncated 256-token input. Stage counts overlap and must not be added. The Image and Text feature-to-source mapping is a source-consistent reconstruction from the declared original-training split procedure and matching complete label vectors; it is not a recovered contemporaneous feature-extraction receipt.

`duplicate_input_group_counts.csv` separates cross-partition pairs, same-label pairs, conflicting-label pairs and within-partition pairs. Exact input equality does not imply an annotation mistake. Different source documents may become identical after cleaning or truncation. Near-duplicate content was not audited by these tables.

`audio_source_correspondence_official_ids.csv` covers all 1,600 historical Audio rows. Its 1,498 populated official IDs are conditional operational correspondences. The 102 empty official IDs are unresolved records, not 102 demonstrated errors. The assigned subset does not establish source-group independence of the full historical mirror.

`official_audio_reextraction_source_rows.csv` separately describes the 1,600 source-identified rows of an already executed official-source Audio re-extraction. It is an exposed development/source-transport cohort and is not an untouched confirmation dataset. Its feature ordinal is the ordinal in that stored source-identified feature file; it does not identify the historical mirror row.

`audited_source_member_use_by_seed.csv` attaches the original four protocol seeds and both delays to the source-ID-known audited members. It records warm normalization, fitting, calibration, stream presentations and evaluation presentations separately. It does not provide a complete official-ID map for all Image/Text input rows. Training-pool labels used by the offline schedule/oracle are distinct from labels actually delivered to the learner. The selection-eligible-seed field describes the historical ridge-selection partition; it does not imply that the fixed-base mechanism control selected a policy.

`exact_input_contact_by_seed.csv` reports cross-partition input-group members actually selected into each saved evaluation panel. Counts distinguish matching fitting-label receipts, matching calibration-label receipts, prior unlabelled stream contact and warm-scaler contact. A calibration-label receipt does not by itself establish that the row was eligible for the current class-filtered calibration ring. Contact channels overlap. A contact count is not an accuracy-bias estimate.

`protocol_use_summary_by_seed.csv` gives the full protocol population counts and the narrower audited-contact counts. Evaluation presentations repeat fixed sample IDs over episodes and arrival ages; they are not additional independent observations. Seeds change protocol realizations on the same historical source data.

All input indices are zero based within the named dataset and split. No performance metric was recalculated, no feature was re-extracted, and no new model was fitted to create these tables.
