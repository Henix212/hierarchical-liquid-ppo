# Snapshot v3 — Model C (stress cash, PPO turnover_penalty=0)

Frozen **Model C** after ablation: LNN turnover-only training, PPO without turnover penalty,
shared conditional stress reward (path DD).

## Headline OOS (aligned 2022-01-01 → 2024-06-30)
- final_wealth: **8903.75**
- sharpe: **0.2828**
- cagr: -0.0491
- max_drawdown: 0.5882
- avg_turnover: 0.2232

## Walk-forward folds
- fold 2022: wealth=4205.28 ret=-57.95% avg_cash=29.37%
- fold 2023: wealth=16551.29 ret=+65.51% avg_cash=29.10%
- fold 2024: wealth=12792.22 ret=+27.92% avg_cash=8.18%

## PPO config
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
turnover_penalty: 0.0
reward_type: sortino
regime_short: 7
regime_long: 30
```

## LNN config
```yaml
seed: 42
seq_len: 24
batch_size: 64
layer_sizes: [64, 64]
cell_type: cfc
pooling: mean
include_cash: false
cash_return: 0.0
lr: 0.001
epochs: 30
patience: 6
turnover_cost_weight: 0.10
turnover_exclude_cash: false
drawdown_weight: 0.15
cvar_weight: 0.0
cvar_alpha: 0.1
```

## Contents
- `lnn/`, `ppo/`, `walk_forward/`, `backtest/results/`
- `comparison_table.csv`, `shared_config.yaml`, `code/env.py`

## Note
Compared to earlier C (PPO `turnover_penalty=0.03`): this freeze has `turnover_penalty: 0.0`.
