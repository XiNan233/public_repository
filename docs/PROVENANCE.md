# Source identity and evaluation lineage

This guide traces the released feature arrays to their source populations and explains the role of each row in the downstream studies. The historical Image, Audio and Text panels were used during development. New protocol draws vary assignments, streams and projections within the same source datasets. In the sensor study, fitting, policy selection and confirmation use separate participants.

| Study | Candidate fitting and evaluation populations | Source evidence |
| --- | --- | --- |
| Image | 40,000 and 10,000 rows from the CIFAR-100 training partition | The current mirror matches all 50,000 official RGB arrays and their fine/coarse labels. Fourteen exact RGB groups involve 28 rows. Six duplicate pairs cross the derived split. Four have conflicting labels already present in the source. |
| Audio | 1,200 fitting and 400 evaluation rows in the historical ESC-50 mirror | The fixed waveform comparison provisionally assigns 1,123 fitting and 375 evaluation rows. The remaining 77 fitting and 25 evaluation rows lack a supported assignment. |
| Text | 9,051 fitting and 2,263 evaluation rows from the original 20 Newsgroups training corpus | All 11,314 raw documents are nonempty. Cleaning produces 241 fitting and 59 evaluation empty/whitespace inputs. The final input census identifies 14 groups spanning the split, covering 254 fitting and 72 evaluation rows. |
| Sensor | 4,560 fitting rows (four participants), 2,280 development rows (two participants) and 2,280 confirmation rows (two participants) from Daily and Sports Activities | All 2,280 confirmation rows meet the frozen exact raw/feature eligibility rule against 6,840 fitting and development rows. Confirmation participants have no exact contacts with each other. The independent confirmation unit is the participant. |

## Interpret the row roles

[Source membership and protocol-use tables](../data/source_audits/README.md) separate original source membership, released feature row order, assigned fitting slots, delivered positive fitting labels, calibration receipts, and fixed evaluation positions. A duplicate-input record identifies equal audited input content. The protocol-use tables show whether and when its row supplied a fitting label, entered calibration, or recurred across evaluated ages. Near duplicates and contacts from encoder pretraining are outside the exact-input census. The public [data guide](DATA.md) describes the encoder route and its recorded upstream terms. Historical per-row device, library and batch-order metadata are unavailable.

Text cleaning, tokenization and truncation can collapse distinct raw documents. There are 45 duplicate groups involving 388 rows at full-token length and 51 groups involving 400 rows after truncation to 256 tokens. Readout fitting and evaluation-composition interventions address separate questions. The [input-sensitivity guide](INPUT_SENSITIVITY.md) identifies the corresponding policies and denominators.

## Historical Audio correspondences

Each of the 1,600 released mirror rows is compared with all 1,600 official fold-1–4 candidates. The declared transform uses SciPy polyphase resampling at ratio 160/441, a Kaiser window with parameter 5, constant zero padding and 80,000 canonical FP32 samples. The procedure applies no fitted gain or lag. The assignment requires correlation at least 0.995, relative L2 error at most 0.10 with the mirror norm in the denominator, a unique passing match in both directions and both global correlation gaps at least 0.005.

The 1,498 supported row assignments are grouped under 1,129 source IDs. The 853 fitting and 276 evaluation assigned groups have an empty intersection. The transform is noninvertible, and assigned waveforms differ in canonical content and native payload. The result concerns operational correspondences under this rule. The 102 unassigned rows and unchecked alternatives leave unconditional shared-source and affected-evaluation-row bounds at 0–400 across the full historical mirror. See the [correspondence tables](../reference_results/README.md) for assignments, their group members and bounds.

Official metadata separates the source IDs in fitting folds 1–3 from those in evaluation fold 4. This metadata statement and the historical waveform assignment have different scopes. The separate official-fold extraction uses source-identified inputs and its own feature lineage. At common base ridge 100, exact ridge and corrected RFD give equal primary scores in its eight evaluated seed–delay pairs, with mixed secondary changes and higher RFD state. That comparison has been used in development.

## Sensor membership

[Sensor feature extraction and membership](DSADS.md) documents the source identifier, 135-coordinate feature construction and frozen role split. The eligibility check compares exact raw arrays and exact released features. The check leaves possible near duplicates and within-participant dependence outside its scope. [Source-specific reuse terms](../THIRD_PARTY.md) apply to the respective data and weights.
