# Readout-margin rejection on the DSADS development panel

This post hoc comparison applies each readout's own rejection rule to the original P5–6 development panel. It crosses the four readout arms at common base ridge 10 over the existing three seeds and two feedback delays. The fitting, query and class-admission histories stay fixed.

At each prefix, the learner projects the eligible warm and delivered calibration examples. An example is eligible when the original protocol has received its calibration label by the current prediction time and has admitted the class through fitting receipts. The margin gate accepts a prediction when its highest class score minus its second highest score is at least the tenth percentile of that readout's calibration margins. Quantiles use linear interpolation. The reference is the original shared relative Mahalanobis gate. The workflow verifies the fitting and calibration lineage, reproduced class scores and argmax decisions, and the original gate's exact correct-acceptance counts in each eight-position class-age cell.

Across the four arms, known acceptance increased from 73.41% to 83.52–85.39%, correct acceptance (Q) rose by 5.11–5.74 percentage points, and permanent-unknown false acceptance increased from 24.77% to 48.71–49.31%. Mean within-episode unknown AUROC fell from 0.860 to 0.748–0.763. The measured gates operate at different known acceptance rates. AUROC uses the full set of classes still unknown at each episode, while the false-acceptance rate uses the permanently withheld subset.

## Reproduce from the repository root

Use the environment in the repository's main README. If the original development command already produced an archive at `outputs/development`, run the second command directly. Use new output directories for reproduction. The analysis processes 120 archived prefixes with 480 readout solves and reads only the original training feature arrays and regenerated development archive.

```console
python -m factorial_readouts develop --data data/dsads --output outputs/development
python analyses/sensor_study/margin_gate/gate_development.py --source outputs/development --train data/dsads/train --output outputs/margin_gate
```

## Results

- `conditions.csv` contains pooled-panel and participant results for each seed, delay, arm and gate.
- `paired_deltas.csv` gives margin minus reference deltas at the same seed, delay, arm and panel or participant.
- `mean_participant.csv` summarizes the condition rows. The `pooled_panel` averages use the complete development evaluation panel. The separate participant rows average each person across the six conditions, and `mean_participant_rate` equally weights the two people.
- `margin_gate_arm_summary.csv` joins the four arms and both gates to old-class closed accuracy from the six archived development conditions. That last endpoint counts closed predictions without applying either gate.

`Q_paper` is defined for the pooled panel, where the 132 equally sized class-age cells contribute 1,056 positions in each condition. The individual `q_position_rate` pools a person's own eligible positions. AUROC is first computed separately for each episode, then averaged over the 20 episodes in a condition. Reported rates in the CSV files are fractions.
