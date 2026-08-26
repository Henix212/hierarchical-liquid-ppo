# Snapshot v1 — Model B cash-aware

Frozen cost-aware Model B before the beat-EW experiment.

OOS test (2024-02-01 → 2024-11-06), initial capital $10,000, costs applied:

- Final wealth: 13 801 $
- Sharpe: 1.67
- Max drawdown: 16.4 %
- Average meta-cash: ~29 %

This variant de-risks mainly via PPO meta-cash (`stress_cash_bonus=0.50`, `drawdown_penalty=0.30`). Keep as baseline; do not overwrite.
