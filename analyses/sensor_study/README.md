# Sensor study: factorial development and frozen confirmation

These tables report the source-separated Daily and Sports Activities study. The data and source memberships are in `data/dsads/`; the executable development/freeze/confirmation workflow is `factorial_readouts/`.

`development/` contains the complete eight-base grid, both paths and interaction, selected and simple baseline policies, subject-level endpoints and paired events. `confirmation/` contains all 15 frozen policies at bases .001/1/10 plus Mean and two dynamic rules, complete person/activity support, both population views, equal-person tradeoffs, event changes and age opportunity partitions. The two summary directories supply the manuscript reductions and prediction diagnostics.

Three seeds and two delays are six conditions of a fixed fitting population. Confirmation has **two participants**, not six independent participants; segments and ages are repeated positions. `full` and `eligible` are fixed-prediction views, equal here because exact-contact filtering removed no confirmation rows. Empty required cells would propagate undefined values. Primary differences use exact numerator/denominator fields; percentages are rendering values.

The selected comparison is corrected FD at base 1 versus Exact at base 10. Its equal-person changes are -0.331439 percentage points in arriving-class primary and +1.837963 points in old closed accuracy. Both participants have this tradeoff. The predeclared practical-gain marker is not met. Same-base interactions are +16.576178, +0.077862 and +0.037879 points at .001, 1 and 10. These values answer different comparison questions.

Prediction diagnostics separate positive and zero correction. Actual-score coverage evaluates computed perturbations after fitting; moment-bound coverage is zero in the positive-correction phase. These values are not formal floating-point certificates. All stored result counts describe their table grain, not independent data replicates.

The factorial implementation shares statistical histories across policies. Its timing and workspace describe the joint implementation. Historical time-aligned memory measurements are supplied separately in `analyses/resource_windows/`.

## Retained-array census

`results/development_summary/shared_state_array_bytes.csv` gives the peak and arithmetic mean at 20 episode-end observations per development trajectory. The shared implementation retains the full and sketched moments jointly and includes cached readouts. These figures do not provide a standalone persistent-state charge for any arm.
