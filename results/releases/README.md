# Model B (cost-aware) — seed 42 walk-forward package

Reference Hierarchical Liquid-PPO weights + stitched backtest used in the paper stack.

- **final_wealth**: 15573.51
- **Sharpe**: 0.787
- **Window**: 2022-01-01 → 2024-06-30

## Restore

```powershell
Expand-Archive results/releases/model_B_walk_forward_seed42.zip -DestinationPath . -Force
uv run python -m comparison.compare_models
```

Zip layout mirrors `pipeline/...` (and shared clustering fold assets if included).
