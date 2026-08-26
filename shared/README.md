# shared/

Cross-cutting utilities used by every stage.

| Module | Role |
|--------|------|
| `config.yaml` | Chronological splits (+ embargo), capital, cost / slippage assumptions |
| `data_loaders.py` | Prices, volumes, market caps, universe, clusters |
| `splits.py` | Train / val / test windows with embargo gap |
| `costs.py` | Fee + half-spread + sqrt-impact slippage |
| `portfolio.py` | Softmax simplex, cash leg, turnover, drift |
| `utils.py` | Seeding, YAML I/O, logging, project root |

```bash
PYTHONPATH=. python -m pytest tests/pipeline/test_shared.py -q
```
