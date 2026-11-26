# Flat Liquid-PPO (hierarchy ablation)

Weekly PPO allocates across a liquidity-ranked risk universe (+ optional cash). No HRP clustering and no per-cluster LNN sleeves.

Uses the same `HierarchicalPortfolioEnv` over raw asset returns and the shared OOS cost model.

## Run

```bash
PYTHONPATH=. python -m pipeline.flat_ppo.run_walk_forward
# or
PYTHONPATH=. python scripts/03_run_ablations.py --which flat_ppo
```
