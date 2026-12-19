# Protocol diagram

From the root of the repository, run

```sh
python analyses/manuscript_figures/render.py --output figures
```

The script uses pdfLaTeX, TikZ and the [figure theme](../delayed_benchmarks/figure_theme.json) for Figure 1. The two branches share arriving labels. One branch establishes eligibility while the other produces class scores. The lower panel shows the earliest possible admission for a request at age zero. See [the figure guide](../delayed_benchmarks/README.md) for Figures 2–6 and S1.
