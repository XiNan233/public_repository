# Shift-geometry and Pareto development experiments

Run directly from the repository root directory:

```sh
python analyses/shift_geometry/run_experiments.py
python analyses/shift_geometry/run_multidataset_pareto.py
```

These scripts access development/fitting splits only and never touch held-out HAPT confirmation ($n=15$), WISDM held ($n=20$), or DSADS confirmation ($n=2$) cohorts:

- `run_experiments.py` + `summary.json`: 8-base four-arm interaction decay and Theorem 2 spectral-norm bound verification on HAPT development ($p=128, r=4$, accelerometer and gyroscope), plus width/rank sensitivity on HAPT development.
- `run_multidataset_pareto.py` + `multidataset_pareto_summary.json`: Theorem 1 Pareto homotopy ($\alpha \in \{0, \alpha_F^*, 0.25\beta, 0.50\beta, \beta\}$) and spectral sign-change diagnostics on sensor development cohorts.

The [benchmark renderer](../delayed_benchmarks/README.md) combines these summaries with the interaction bounds for Figure 2. The comparison script in that guide reads `exp2_conditions.csv` to report changes with rank at fixed width, and the additional gyroscope projection at width 1,024.
