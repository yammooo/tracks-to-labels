# From Tracks to Labels

Companion code for *From Tracks to Labels: Automatic Pedestrian Behavior Annotation Across Datasets*.

The CPU replay regenerates the Euro-PVI fitting-budget figure, empirical cutoff table, and binary annotation timing table from saved evaluation inputs.

```bash
uv sync --locked
uv run --locked python scripts/reproduce.py all --inputs /path/to/replay-bundle --output outputs/replay
```

Choose an empty output directory. Use `budgets` or `timing` in place of `all` to run one part. The evaluation uses equal track weights, ranks predictions separately in each evaluation fold for the 60% comparison, and estimates empirical cutoffs on the corresponding validation folds.

The replay writes `figure-2.pdf`, `budget-metrics.csv`, `cutoff-metrics.csv`, `timing-observed.csv`, and `timing-projection.csv` alongside the fold metrics and unrounded JSON results.

[Data and input layout](DATA.md)
