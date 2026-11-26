# comparison/

Out-of-sample evaluation of Models **A–D** against classical benchmarks under the **same** test window and transaction-cost assumptions.

## Run

```bash
PYTHONPATH=. python -m comparison.compare_models
```

Additional scripts:

| Script | Purpose |
|--------|---------|
| `equal_weight_benchmark.py` | Weekly equal-weight baseline |
| `mvo_benchmarks.py` | Max-Sharpe / Min-Variance (Ledoit–Wolf covariance) |
| `hrp_benchmark.py` | Hierarchical Risk Parity portfolio |
| `momentum_benchmark.py` | Cross-sectional momentum |
| `regimes.py` | Bull / Bear / Sideways conditional metrics |
| `simple_portfolios.py` | Simple OOS portfolio baselines |
| `lnn_vs_ew_sleeves.py` | LNN sleeve vs equal-weight sleeve ablation |
| `export_model_b_lnn_weights.py` | Export Model B full intra-cluster LNN weights (CSV) |
| `metrics.py` | Sharpe / Sortino / Calmar / MDD / DSR + seed aggregation |

Orchestration: `scripts/04_run_baselines.py`, `scripts/05_fee_sensitivity.py`.

Flat LNN baseline (no clustering): run `pipeline.flat_lnn.run_walk_forward` first, then `compare_models` picks up **`flat_lnn_B`** automatically.

## Outputs

- `results/comparison_table.csv`
- `results/plots/equity_curves.png`
- `results/plots/drawdowns.png`
- `results/plots/turnover_cost.png`
- `results/ew_daily_history.csv`
- `results/model_b_lnn_weights/` — Model B intra-cluster LNN weights (`cluster_*_weekly.csv` matches notebook stackplots)
