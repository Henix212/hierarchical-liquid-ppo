# Tests

```bash
PYTHONPATH=. python -m pytest tests/pipeline/ -q
```

| Module | Coverage |
|--------|----------|
| `test_shared.py` | Splits, costs, portfolio helpers |
| `test_clustering.py` | Clustering utilities |
| `test_flat_lnn.py` | Flat LNN universe + panel shape |
| `test_ppo_env.py` | PPO environment invariants |
| `test_crash_aware.py` | Stress / cash-aware behaviour |
| `test_param_count.py` | Encoder iso-parameter budgets |
| `test_transaction_costs.py` | Fee × turnover accounting |
| `test_no_lookahead.py` | Causal splits / regimes / momentum |
| `test_metrics_dsr.py` | Deflated Sharpe + seed aggregation |
