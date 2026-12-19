# Input-population sensitivity tables

These tables preserve previously completed Text input-sensitivity analyses. They distinguish changing the evaluation population while holding predictions fixed, excluding processed-blank rows from readout fitting, and their interaction. The two ridge readouts use base ridge 10; the class-mean readout is a separate reference.

- `input_sensitivity_evaluation_contrasts.csv`: all fifteen endpoint effects for each recorded readout contrast and evaluation mask; four original-seed effects, evaluation-seed effects and ordered descriptive resamples are retained.
- `input_sensitivity_training_contrasts.csv`: all fifteen effects for 63 recorded training, composition, readout and interaction contrasts. Signed terms specify the readout, fitting condition and evaluation population. Support/undefined counts and recorded class harms remain visible.
- `input_sensitivity_training_absolute.csv`: all fifteen absolute endpoints for each fitting condition, readout and evaluation population.

Processed-blank fitting exclusion changes readout statistics. Class admission, density and calibration retain their original rules. Evaluation masks remove processed-blank and/or cross-split input-contact rows; the underlying data remain the same. Seed resamples describe protocol realizations rather than inferential tests.

The original-evaluation primary changes after fitting exclusion are -0.499132, -0.542535 and +0.173611 percentage points for exact ridge, correction-matched exact ridge and the class-mean readout. On the union-filtered evaluation population they are -0.121941, **-0.221147** and +0.279018 points. An earlier manuscript transcribed the middle union-filtered value with a positive sign; the corrected negative sign agrees with the retained experiment results. No experiment was rerun to correct this transcription.

The original 148 scientific CSVs remain unchanged. These three additional exports make the cited input-population analyses directly inspectable. They are historical results exported from accepted numerical records, separate from the current public-runner replay-validation costs.
