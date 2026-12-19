# CSV methods

Both optional commands use scientific tables already included in the release.
They access no features, encoders, checkpoints or network. Selection and router
training are actual data-dependent policy fitting; ridge/encoder refits,
solves, SVDs and GPU work are zero.

## Opportunity selection

Inputs are `ridge_sensitivity_cells.csv`,
`ridge_sensitivity_primary_positions.csv` and
`ridge_sensitivity_endpoints.csv`. The six ridge candidates, separate original
selection/evaluation seeds, both delays, class identities and 96 fixed
opportunities per arriving class are validated. Evaluation outcomes never
select a policy.

For successes S and delay d, raw success is r=S/96 and reachable success is
q=S/[8(12-d)]. Thus r=alpha*q with alpha=(12-d)/12. Exposure alpha is exogenous
to the candidate; candidate-dependent admission never replaces the denominator.
Within a class/seed/delay cohort, raw regret equals alpha times normalized
regret. Delay-four raw weight is twice delay-eight raw weight.

The class oracle is the best outcome among the same family's six candidates.
It defines regret, rather than a deployable class-by-class oracle policy.

| Rule | Selection objective |
| --- | --- |
| `raw_mean_Q` | Maximize original fixed-window Q |
| `normalized_mean_q` | Maximize mean reachable-opportunity q |
| `raw_minimax_regret` | Minimize maximum raw class regret |
| `normalized_minimax_regret` | Minimize maximum normalized class regret |

Means weight classes equally within a cohort, then delays within seed, then
seeds. Minimax takes one global maximum over all selection class/seed/delay
units; it does not average cohort maxima. Objective ties prefer larger original
selection Q, then smaller ridge. Raw mean reduces to its smaller-ridge tie rule.

Evaluation freezes the chosen ridge. Its mean cohort-worst and global worst
regret have different output names. All fifteen endpoints retain their own
eligible populations and NULLs. Class effects retain every gain, harm and zero
against raw-mean selection. Missing histories are never imputed. State and
quality refer to selected existing models, not new ridge fits.

`opportunity_selection_*` contains the four-rule comparison and its factorial
contrasts. The `two_rule` files also preserve the earlier raw-mean versus
normalized-minimax comparison. Cost tables specify their measurement windows;
overlapping windows must not be summed as disjoint total computation.

## Score information

Inputs are `readout_geometry_nominal_rows.csv`,
`readout_geometry_margin_classes.csv` and
`readout_geometry_margin_pairs.csv`. The pair table confirms selection seeds
64511/64512 and evaluation seeds 64513/64514 for image; audio/text use the
corresponding 64611/64612 and 64613/64614 seeds. Both delays are averaged before
seeds, and each pair is class balanced.

For centered unit anchor directions, h=(1-theta)u_U+theta*u_R has
unrenormalized truth gap at least L=(1-theta)g_U+theta*g_R. Strict L>0 implies
unique correctness in exact real arithmetic. Convex fusion, normalization and
this minimum-of-linear-contrasts bound are established ingredients.

Written decimal margins are parsed as exact rationals. The sweep visits every
in-range zero of nonconstant L, endpoints zero/one and each open interval's
midpoint. Identically zero rows never certify; zero is not positive. Selection
maximizes the lower envelope, with ties favoring theta zero and then the smaller
tested representative. Evaluation uses the frozen theta. Full curves are kept.

The envelope is not measured interior-fusion accuracy or a floating-point
interval certificate. Both full score vectors are absent from the scalar
ledger. Stored/fresh assembly asymmetry remains. The frozen theta choices are
zero in all three domains; this negative result is retained.

A fixed router trains one sign table per pair from fitting-class mean g_R-g_U.
At inference it looks up **U's predicted class**, choosing R only for a positive
fitting effect. Other effects, unseen fitting classes, missing labels and
numerical NULLs default to U. Nominal truth and margins never choose the route.
Truth-headout status alone is not an anchor numerical NULL or a U fallback.

There are three domain theta selections and 24 fitting-class gate tables with
1050 rules: actual lightweight policy fits. The reference evaluation gate gains
over U are only one extra correct image row and one text row, with negative
selection directions. Class-balanced rates, unweighted counts, unique
correctness, five transitions (both correct, candidate-only, reference-only,
both wrong/same label, both wrong/different label), head-out, NULLs and ties
remain separate. No rejection, stream or fifteen-endpoint fusion evaluation is
inferred from terminal nominal observations.

## Winner information and sharp gaps

`score_information.nonwinner_gap_infimum(a)` and
`sharp_wrong_winner_gap(a,b,theta)` numerically evaluate exact-real formulas.
They require K>=4, centered unit directions, negative margins in [-sqrt(2),0),
unique wrong anchor winners and, for the pair formula, distinct wrong winners
with independent completions. Extra common-ridge/RFD constraints are outside
the formula.

For another competitor, the sharp contrast infimum is
f(a)=max(a,[a-sqrt(6-3a²)]/2). The two-head sharp unrenormalized gap is
min((1-theta)a+theta*f(b),(1-theta)f(a)+theta*b). At interior weights it uniformly
exceeds ordinary L and attains the infimum only when both margins are strictly
below -sqrt(3/2). Otherwise the infimum equals L without being attained, though
every compatible pair has a strictly larger gap. Float helpers are not interval
arithmetic or empirical certificates.

Saved margins, different winner labels and unique anchor tie counts can still
leave actual fusion correctness unidentified. A synthetic test supplies two
four-class centered-unit pairs with margins -1/2 and winners 2/3 but opposite
half-fusion correctness. The correct padded construction's gap is
(sqrt(21)-3)/12: an extra zero competitor matters. This information boundary is
distinct from the elementary convex lower bound.

## Commands and verification

From the source release directory:

```sh
python -B -S -m delayed_readouts opportunity-selection --input-dir reference_results --output runs/opportunity_selection
python -B -S -m delayed_readouts score-information --input-dir reference_results --output runs/score_information
python -B -S -m delayed_readouts check-references --input-dir reference_results
python -B -S -m unittest discover -s tests -p test_csv_methods.py -v
```

The first two commands explicitly perform policy fitting; tests/import do not
invoke them. They require a fresh output directory and use cooperative
`--max-seconds` checks (default 120). New cost tables capture a prefix before
writing any output table. The run returns the actual total output payload bytes,
but does not report complete end-to-end wall time, process RSS or physical I/O.
Logical payload I/O and traced allocations are not physical I/O, process memory
or energy. Reference windows are historical; future costs need not agree.

`check-references` uses archived selected ridges to verify Q and own-population
endpoint reductions. It selects no ridge, sweeps no theta, scans no full nominal
file and trains no gate. Tests use synthetic method fixtures and frozen outputs.

An additional end-to-end reproduction check executed each public CSV command
once on the included recorded inputs. All 17 scientific output tables matched
the references byte for byte: 10 opportunity-selection tables and seven
score-information tables. The check made 24 finite-grid policy selections,
three domain weight selections and 24 fitting-class router tables containing
1,050 rules. It performed zero ridge/encoder refits, solves, SVDs or GPU work.

[`csv_reproduction_validation.csv`](../reference_results/csv_reproduction_validation.csv)
records complete invocation wall time and process CPU, the command's pre-output
input-payload and traced-allocation measurements, and all output-table payload
bytes. Costs are measured for this check rather than required to match earlier
cost tables. Traced allocations are not RSS; payload bytes are not physical
disk traffic. This check reproduces recorded policy results and leaves the
historical feature-extraction and full-encoder verification scope unchanged.

## Observed theorem regime

The derived regime-support table counts finite represented rows with both
truth margins negative, both anchor tie counts one, and distinct predicted
labels that both differ from truth. For exact fractions `a` and `b` of the
written margins, the strict interior-improvement regime additionally requires
`a*a > 3/2` and `b*b > 3/2`. This is a descriptive predicate on the existing
records, not an inference-time router. The 1,344 eligible rows all occupy the
equality branch of the sharp envelope. Its count and cost tables are separate
from the two CSV commands and their 17 reproduced scientific tables.
