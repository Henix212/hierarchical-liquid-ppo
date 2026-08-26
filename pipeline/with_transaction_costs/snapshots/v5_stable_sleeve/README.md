# Snapshot note v5 — EW stable sleeve (ablation)

Replaces synthetic PPO meta-cash (`cash_return=0`) with equal-weight **USDT/USDC/DAI** daily returns. Stress / weight caps unchanged (`safe_sleeve: ew_stables`).

## Headline OOS (aligned 2022-01-01 → 2024-06-30)

| Model | Wealth | Sharpe | TO | MDD | avg safe wt |
|-------|--------|--------|-----|-----|-------------|
| A | 6.8k | 0.01 | 0.16 | 0.54 | 0.19 |
| B | 6.6k | -0.01 | 0.15 | 0.66 | 0.30 |
| C | 7.8k | 0.10 | 0.10 | 0.62 | 0.26 |
| D | 6.3k | -0.04 | 0.14 | 0.62 | 0.30 |

## vs B v4 weight caps (synthetic cash)

- v4 B: wealth **15.1k**, Sharpe **0.75**, TO **0.08**, MDD **0.32**
- v5 B stables: clearly worse on wealth / Sharpe / MDD

**Keep v4 (`snapshots/v4_weight_caps`) as headline Model B.**  
v5 stays as tutor-facing ablation: on-chain safe sleeve is implementable, but EW stables (depeg noise + small negative drift) did not beat zero-yield cash in this setup.

## Toggle

```yaml
# pipeline/*/ppo/config.yaml
safe_sleeve: ew_stables   # this ablation
# safe_sleeve: cash       # v4 behaviour (cash_return fallback)
```

Code path: `pipeline/common/lnn/stable_sleeve.py` + `safe_sleeve_returns` in PPO env/train/backtest/WF.
