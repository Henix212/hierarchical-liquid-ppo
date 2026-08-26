# Snapshot v4 — Model B weight caps (implementable)

Hard weekly weight constraints + EMA blend on PPO actions.

## OOS (aligned → 2024-06-30)
- final_wealth: **15146.57** (BTC ~13.1k)
- sharpe: **0.7519** (BTC ~0.48)
- avg_turnover: **0.0756**
- max_drawdown: 0.3164

## PPO knobs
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
# Implementability: smooth + hard weekly weight move caps (tutor constraint)
action_ema_alpha: 0.55
max_turnover_l1: 0.28
max_cash_delta: 0.25
```

## Notes
- Trains/backtests with same `action_ema_alpha`, `max_turnover_l1`, `max_cash_delta`.
- Daily cash weight can still drift between weekly rebalances; rebalance TO is the implementability metric.
- Previous best unconstrained stress-cash B kept at `v3_stress_cash`.
