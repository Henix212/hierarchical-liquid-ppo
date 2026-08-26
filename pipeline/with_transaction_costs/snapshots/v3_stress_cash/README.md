# Snapshot v3 — Model B stress-cash (conditional reward)

Frozen **cost-aware Model B** before further improvement experiments.

## Headline OOS (aligned 2022-01-01 → 2024-06-30)
- final_wealth: **10034.49**
- sharpe: **0.5535**
- cagr: -0.0014
- max_drawdown: 0.5813
- avg_turnover: 0.6371

## Walk-forward folds (stitched summary)
- fold 2022: wealth=4248.16 ret=-57.52% avg_cash=32.69%
- fold 2023: wealth=19898.89 ret=+98.99% avg_cash=24.91%
- fold 2024: wealth=11870.39 ret=+18.70% avg_cash=34.75%

## Key PPO knobs (v3)
```yaml
seed: 42
learning_rate: 0.0003
n_steps: 512
batch_size: 64
gamma: 0.99
ent_coef: 0.03
total_timesteps: 80000
eval_freq: 2000
policy_net_arch: [128, 128]
include_meta_cash: true
cash_return: 0.0
drawdown_penalty: 0.25
stress_cash_bonus: 0.40
stress_dd_threshold: 0.10
stress_risk_penalty: 0.35
reward_type: sortino
regime_short: 7
regime_long: 30
```

## Contents
- `lnn/config.yaml`, `ppo/config.yaml`
- `walk_forward/` — per-fold LNN panels + PPO weights
- `backtest/results/` — stitched daily/weekly histories + summary
- `comparison_table.csv` — full A/B/C/D + benchmarks at freeze time
- `shared_config.yaml` — splits/costs used
- `code/env.py` — PPO env with path-DD conditional stress reward

## Restore
Copy configs/weights/backtest back into `pipeline/with_transaction_costs/` (and re-run compare if needed).
