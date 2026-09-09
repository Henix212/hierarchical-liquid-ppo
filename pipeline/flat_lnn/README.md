# Flat LNN baseline (no clustering)

One cost-aware LNN allocates daily across the full risk universe (~60 cryptos, stables excluded, no cash leg). No PPO meta-layer.

## Run

```bash
PYTHONPATH=. python -m pipeline.flat_lnn.run_walk_forward
PYTHONPATH=. python -m comparison.compare_models
```

Single-split (shared config train/val/test):

```bash
PYTHONPATH=. python -m pipeline.flat_lnn.train_lnn
PYTHONPATH=. python -m pipeline.flat_lnn.backtest.run_oos_backtest
```

## Outputs

| Path | Content |
|------|---------|
| `weights/0/` | Trained LNN checkpoint + meta |
| `walk_forward/fold_YYYY/` | Per-fold train + OOS backtest |
| `backtest/results/daily_history.csv` | Stitched walk-forward OOS history |
| `backtest/results/summary.json` | Stitched summary metrics |

Compared in `comparison/results/comparison_table.csv` as **`flat_lnn_B`**.
