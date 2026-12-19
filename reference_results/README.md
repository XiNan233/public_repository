# Scientific Reference Tables

The [table index](../docs/TABLE_INDEX.md) lists every file, row count and column.

Previously computed derived outcomes are grouped by scientific comparison.
The scientific reference outcomes remain fixed.
`csv_reproduction_validation.csv` separately records the public commands'
end-to-end reproduction check and its measured computation.

The principal runner generates fresh episode records, summaries, class outcomes and paired comparisons in a separate run directory. Its supported scope and the auxiliary studies not wired into that runner are documented in [reproduction coverage](../docs/COVERAGE.md).

Rates marked `pp` are percentage points. Numerators and denominators retain exact fractions. Undefined metrics, unmeasured resources, abstentions and observed zeros remain distinct. Eligible episode sets and population membership must be read with each endpoint. Repeated protocols are not independent datasets.

`computation_context.csv` preserves additional reported CPU, I/O, memory, work and failure-cost observations, including execution support and verification overhead. These may overlap observations in other cost tables and must not be summed across rows. Unknown or unmeasured resources remain distinct from measured zeros. No new execution or numerical outcome was produced to create these tables.

I/O quantities are source-reported logical transfers or explicitly bounded prefixes unless stated otherwise. They do not establish complete physical disk traffic, process memory, energy or elapsed-time bounds. Cost units and observation scope must be retained when interpreting them.


`opportunity_selection_*` adds the completed raw/normalized by mean/minimax
selection comparisons, all fifteen own-population endpoints, class effects,
global versus cohort-worst regret, state and measured cost windows. The
`two_rule` files preserve the earlier two-policy comparison.

`score_information_*` retains completed exact-decimal margin-envelope selection
and the fixed fitting-class predicted-label router. All theta values are zero.
The router's two extra evaluation-correct rows coexist with opposite selection
directions. Pair/class counts, full selection curves, five-cell transitions,
head-out/NULL/tie populations and lightweight fitting costs are preserved.
These formatted reference outcomes describe recorded-anchor routing and the
ordinary margin bound; they contain no measured interior-fusion predictions.

Each optional [CSV command](../docs/CSV_METHODS.md) has been executed once on the
included recorded inputs. All 17 scientific output tables were byte-identical
to the corresponding references. The check performed actual policy fitting:
24 finite-grid selections, three domain weight selections and 24 fitting-class
router tables with 1,050 rules. Ridge/encoder refits, solves, SVDs and GPU work
were zero. Scientific input values and reference outcomes are preserved. `csv_reproduction_validation.csv` reports the new runtime costs
separately from earlier, potentially overlapping cost windows.

`score_information_regime_support.csv` gives the observed support of the
negative-margin, different-unique-wrong-winner theorem by domain and split.
There are 1,344 such rows and zero rows in the strict-improvement regime.
`score_information_regime_costs.csv` records the single descriptive pass.
These counts characterize the included records and do not add a prediction gain.

Analysis identifiers in the score-geometry tables use descriptive names: `stored_ridge_geometry`, `fitting_anchor_geometry`, `readout_geometry_randomization` and `nominal_anchor_geometry`. They identify comparisons, not class labels or independent replication units. Historical metadata dates describe the available records, not verified encoder-execution times.
