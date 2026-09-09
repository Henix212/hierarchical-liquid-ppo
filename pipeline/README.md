# pipeline/

Hierarchical capital allocation: **per-cluster daily LNN** + **weekly PPO** over risk-cluster sleeves and a dedicated **LNN-stables safe sleeve**.

Stablecoins are excluded from HRP clustering. Each cluster LNN still has a synthetic cash leg (`r = 0`). PPO’s meta safe leg is a separate mini-LNN on USDT/USDC/DAI (`common/lnn/stable_sleeve.py`), not an HRP cluster.

Shared implementations live in `common/` (model, loss, dataset, env, backtest). Variant folders hold configs, weights, and thin entrypoints.

## Variants

| Key | Path | LNN objective | PPO reward |
|:---:|------|---------------|------------|
| A | `no_transaction_costs/` | Gross Sortino | Gross weekly return |
| B | `with_transaction_costs/` | Sortino − fee×turnover | Net of costs |
| C | `no_turnover_penalty/` | Gross Sortino + turnover regularizer | Gross − turnover penalty |
| D | `with_turnover_penalty/` | Sortino − fee×turnover + regularizer | Net − turnover penalty |

All OOS backtests use the same cost model from `shared/costs.py` when costs are applied at execution.

## Walk-forward (recommended)

Expanding annual folds (`2022` / `2023` / `2024`): recluster → train LNNs → train PPO → year backtest → stitch histories.

```bash
PYTHONPATH=. python -m pipeline.run_walk_forward
```

Useful flags (see `python -m pipeline.run_walk_forward --help`):

- select variants / folds
- reuse existing cluster or weight artifacts when iterating

Outputs per variant:

- `pipeline/<variant>/walk_forward/fold_YYYY/` — fold artifacts
- `pipeline/<variant>/backtest/results/` — stitched daily / weekly histories + `summary.json`

## Single-stage entry points

When present under a variant:

```bash
PYTHONPATH=. python -m pipeline.<variant>.lnn.train_lnn
PYTHONPATH=. python -m pipeline.<variant>.ppo.train_ppo
PYTHONPATH=. python -m pipeline.<variant>.backtest.run_oos_backtest
```

Replace `<variant>` with e.g. `no_transaction_costs` or `with_transaction_costs`.

## Flat LNN baseline (no clustering)

Single cost-aware LNN over the full risk universe (~60 cryptos, no PPO). Compared as **`flat_lnn_B`** in `comparison/compare_models`.

```bash
PYTHONPATH=. python -m pipeline.flat_lnn.run_walk_forward
```

See [`flat_lnn/README.md`](flat_lnn/README.md).
