# Estimators and Protocol

## Readouts

The code uses fixed random ReLU features in contiguous 32-output blocks, scaled by `sqrt(32 / p)`. Warm-training-only mean/scale normalization is frozen for the trajectory. The class-balanced cross statistic is the matrix of received class means. Exact covariance is the sum of each class second moment divided by that class's received count.

`exact_replay` retains the received projected training rows. `correction_matched_exact` uses the same exact covariance plus the correction obtained by rebuilding RFD on its own complete received prefix. `robust_frequent_directions` keeps four rows per admitted class, performs a five-row thin SVD on overflow, subtracts the fifth squared singular value and increments the isotropic accumulator by half that value. `trace_matched_ward` keeps four mass-weighted centers per class and adds the discarded within-class trace divided by projection width.

The correction-matched contrast and a selected-ridge contrast are different questions. A common candidate grid is not an equal-CPU budget: RFD SVDs, exact replay materializations and different solver work remain real costs. Solves have explicit symmetry/finite/residual checks and fail without silent jitter or fallback.

## Delayed Labels

One fifth of classes are initially known, three fifths arrive in groups at episodes 2, 5 and 8, and one fifth remain unknown to the downstream learner. Offers are prespecified by the schedule. One quarter use the calibration channel; remaining offers use the training channel. Feedback is delivered before the episode's prediction at its declared delay. Permanent-unknown responses abstain rather than disclose a class label.

Only received positive training labels update density moments and the readout. Calibration observations use a separate bounded ring and cannot train the readout. The novelty threshold is the 0.9 quantile of eligible past calibration scores. Relative Mahalanobis novelty uses received class moments and the original normalized feature space.

## Endpoints

The primary endpoint averages correct open-set acceptance over eight fixed validation observations per arriving class at each of twelve calendar arrival ages. Not-yet-admitted ages remain in the denominator. Exact rational aggregation is used for selection and comparisons.

The seven secondary metrics are retained separately for validation and stream positions, with their own eligible episode counts. Undefined values are not filled with zeros. Repeated positions, class-age cells and seed protocols do not become independent samples.
