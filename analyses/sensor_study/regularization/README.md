# DSADS regularization and model selection

`sensor_pareto.csv` records the full four-arm grid for development and the three-base archived confirmation grid. `sensor_pareto.pdf` plots each arm in ascending base-ridge order. `sensor_pareto_focus.pdf` enlarges the region containing the best settings. Open circles mark settings that are nondominated within the plotted cohort and four-arm grid. Figure S1 combines the two views in a single figure using filled markers for nondominated points. The [figure script](../../delayed_benchmarks/render_benchmark_figs.py) uses the same source table. `sensor_constraint.json` applies a one-percentage-point old-class accuracy loss limit against Exact at base 10 in development. Each arm selects its best feasible development \(Q\), with smaller base ridge breaking exact ties. Results for a selected setting on the already observed confirmation panel are reported when available. The selected Exact plus correction setting at base 0.1 was outside the frozen confirmation grid.

`dynamic_development_summary.json`, `dynamic_development_endpoints.csv`, and `dynamic_development_ridges.csv` compare the original warm-prefix schedules with development-mean schedules. Each new exact schedule uses \(\lambda=10\) times the current fitting-prefix scale divided by a single development reference. The reference is the mean class count or mean trace over the 120 scheduled fitting prefixes. The original warm-prefix runs and Exact at base 10 serve as numerical controls. Those endpoints match the archived development endpoints exactly for all six seed–delay conditions. No new confirmation predictions enter this comparison.

From the root of the public code package, with this directory at `analyses/sensor_study/regularization/`, recreate the Pareto results using the supplied endpoint tables. This command requires Matplotlib 3.8 or later in addition to Python.

```console
python analyses/sensor_study/regularization/pareto_analysis.py --results analyses/sensor_study/results --output outputs/sensor_pareto
```

Recreate the dynamic comparison by first generating development fitting prefixes with the original development command. It uses fitting participants 1–4 and development participants 5–6. To reproduce just the scalar Pareto analysis, this step can be skipped.

```console
python -m factorial_readouts develop --data data/dsads --output outputs/development
python analyses/sensor_study/regularization/dynamic_reanchor.py --source . --prefix outputs/development --scales analyses/sensor_study/results/development_summary/scheduled_prefix_scales.csv --output outputs/dynamic_reanchor
```

The dynamic analysis uses retained exact moments, the projected development queries, and their original acceptance indicators. It makes two new schedule comparisons and recomputes the two original dynamic schedules as controls. The Fit/Development/Confirmation memberships, original shared acceptance rule, and fixed class-age window follow the sensor study protocol. The endpoints average the original six repeated seed–delay conditions. Participants remain the independent data units.
