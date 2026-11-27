# Hierarchical Liquid PPO

**Hierarchical cryptocurrency portfolio allocation** combining financially motivated clustering, Liquid Neural Networks (LNNs), and Proximal Policy Optimization (PPO).

Daily LNNs allocate *within* risk-asset clusters; a weekly PPO policy allocates *across* those cluster sleeves plus a dedicated **LNN-stables safe sleeve**. Evaluation uses an expanding annual walk-forward over 2022–2024 with a realistic transaction-cost model.

---

## Highlights

| | |
|---|---|
| **Hierarchy** | Cluster discovery → per-cluster LNN (daily) → meta PPO (weekly) |
| **Liquid nets** | CfC / LTC cells via [`ncps`](https://github.com/mlech26l/ncps) |
| **RL layer** | PPO (Stable-Baselines3) over cluster sleeves + LNN-stables safe sleeve |
| **Protocol** | Expanding walk-forward folds (`2022`, `2023`, `2024`) + embargo |
| **Costs** | Fee + impact slippage (`shared/costs.py`), applied consistently at OOS |
| **Baselines** | Equal-weight, BTC buy-and-hold, Max-Sharpe / Min-Variance (Ledoit–Wolf), **HRP**, **cross-sectional momentum**, flat LNN / flat PPO |
| **Ablations** | Encoder swap (CfC / LSTM / GRU / MLP), hierarchy (flat PPO), cost-aware vs frictionless train |

Four training variants isolate the effect of cost awareness and turnover penalties:

| Model | Path | LNN objective | PPO reward |
|:-----:|------|---------------|------------|
| **A** | `no_transaction_costs` | Gross Sortino | Gross return |
| **B** | `with_transaction_costs` | Sortino − fee×turnover | Net of costs |
| **C** | `no_turnover_penalty` | Gross Sortino + turnover regularizer | Gross − turnover penalty |
| **D** | `with_turnover_penalty` | Sortino − fee×turnover + regularizer | Net − turnover penalty |

---

## Architecture

```text
                    ┌─────────────────────────────────────────┐
                    │         Chronological splits            │
                    │   train → val ──embargo──→ test (OOS)   │
                    └──────────────────┬──────────────────────┘
                                       │
                                       ▼
              ┌────────────────────────────────────────────┐
              │  Clustering (train only; stables excluded) │
              │  corr-distance → HRP bisection → silhouette│
              └────────────────────┬───────────────────────┘
                                   │ risk clusters.json
                     ┌─────────────┴──────────────────────────────┐
                     ▼                                            ▼
            Per-cluster LNN (daily)              Dedicated LNN-stables sleeve
            Softmax: cluster assets + cash       (USDT/USDC/DAI + inner cash;
            (intra-cluster de-risking)            not an HRP cluster)
                     │                                            │
                     └──────────────────┬─────────────────────────┘
                                        ▼
                              Weekly PPO meta-allocator
                              (risk-cluster sleeves + safe sleeve)
                                        │
                                        ▼
                           Walk-forward OOS backtest
                           + comparison vs benchmarks
```

**Cash vs stables (two levels).** Stablecoins are kept out of HRP risk clusters. Each risk-cluster LNN still has a synthetic **cash** leg (`r = 0`) for intra-cluster de-risking. Separately, PPO’s meta safe leg is an **LNN-stables sleeve** (mini-LNN on USDT/USDC/DAI), not pure cash and not a clustering output — see `pipeline/common/lnn/stable_sleeve.py` (`safe_sleeve: lnn_stables`).

---

## Repository layout

```text
hierarchical-liquid-ppo/
├── configs/                # Experiment YAML (base env, walk-forward, models, baselines)
├── scripts/                # 01–05 reproduction CLIs
├── results/                # Aggregated tables / backtests / checkpoints
├── shared/                 # Config, splits, costs, loaders, portfolio utils
├── clustering/             # Correlation-distance HRP clustering
├── pipeline/
│   ├── common/             # Shared LNN / PPO / backtest (+ encoder factory)
│   ├── flat_lnn/           # Flat LNN baseline
│   ├── flat_ppo/           # Flat PPO hierarchy ablation
│   ├── ablations/          # Encoder ablation run outputs
│   ├── no_transaction_costs/      # Model A
│   ├── with_transaction_costs/    # Model B
│   ├── no_turnover_penalty/       # Model C
│   ├── with_turnover_penalty/     # Model D
│   └── run_walk_forward.py
├── comparison/             # Metrics (incl. DSR), regimes, benchmarks
├── tests/pipeline/
├── data/processed/
├── main.ipynb
├── pyproject.toml
├── uv.lock
├── .python-version
└── requirements.txt            # legacy / pip mirror (prefer uv)
```

---

## Quick start

### 1. Environment ([uv](https://docs.astral.sh/uv/))

```bash
# Install uv if needed: https://docs.astral.sh/uv/getting-started/installation/
uv sync --group dev

# Activate (optional; prefer `uv run …`)
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Examples
uv run pytest tests/pipeline/ -q
uv run python scripts/01_prepare_data.py
```

Requires Python **3.10+** (pinned to **3.12** via `.python-version`). Lockfile: `uv.lock`.  
Optional notebook stack: `uv sync --group dev --group notebook`.

### 2. Data

Place cleaned panels under `data/processed/` (see [`data/README.md`](data/README.md)):

- `df_price_cleaned.parquet`
- `df_vol_cleaned.parquet`
- `df_mkt_cap_cleaned.parquet`
- `filtered_cryptos.txt` (universe list; tracked in this repo)

### 3. Reproduce the pipeline

From the repository root (`PYTHONPATH=.`):

```bash
# 01 — validate panels
python scripts/01_prepare_data.py

# 02 — multi-seed walk-forward (default variant B)
python scripts/02_train_walk_forward.py --variants B
# optional: python scripts/02_train_walk_forward.py --seeds 42 0 1 2 3 --variants B

# 03 — ablations (encoders / A vs B costs / flat PPO)
python scripts/03_run_ablations.py --which encoders cost flat_ppo

# 04 — classical baselines → results/tables/baselines.csv
python scripts/04_run_baselines.py

# 05 — fee sensitivity grid → results/tables/fee_sensitivity.csv
python scripts/05_fee_sensitivity.py

# Regime-conditional metrics
python -m comparison.regimes

# Legacy full A–D walk-forward + comparison plots
python -m pipeline.run_walk_forward
python -m comparison.compare_models

# Tests
python -m pytest tests/pipeline/ -q
```

**Transaction costs.** One-way cost on turnover uses `CostModel` in [`shared/costs.py`](shared/costs.py):

\[
c_t = \underbrace{(\mathrm{fee\_bps} + \mathrm{half\_spread\_bps})/10^4}_{\text{base rate}} \cdot \mathrm{turnover}_t
\]

(+ optional √impact via `impact_coef`). OOS backtests always apply this model; training variants A–D control whether frictions enter the LNN/PPO objectives.

Optional single-variant entry points live under each `pipeline/<variant>/` folder (see [`pipeline/README.md`](pipeline/README.md)).

### 4. Explore results

Open `main.ipynb` — **publication results notebook** (read-only). Paper-style narrative: protocol → main table vs baselines → cost / hierarchy / encoder ablations → fee & regime robustness → DSR → supporting diagnostics. Missing artifacts print the exact `uv run …` command to regenerate them.

Key outputs:

| Artifact | Location |
|----------|----------|
| Clusters + diagnostics | `clustering/results/` |
| Stitched OOS histories | `pipeline/<variant>/backtest/results/` |
| Ablation runs | `pipeline/ablations/<name>/` |
| Aggregated tables | `results/tables/` (`baselines.csv`, `fee_sensitivity.csv`, `regime_metrics.csv`) |
| Comparison table | `comparison/results/comparison_table.csv` |
| Plots | `comparison/results/plots/` |

---

## Configuration

Global chronology, capital, and cost assumptions: [`shared/config.yaml`](shared/config.yaml).

| Setting | Default |
|---------|---------|
| Train | 2019-01-01 → 2021-06-30 |
| Validation | 2021-07-01 → 2021-12-31 |
| Embargo | 30 days |
| Test (full span) | 2022-01-01 → 2024-12-31 |
| Fee | 50 bps |
| Initial capital | 10,000 |
| PPO rebalance | 7 days |

Walk-forward folds expand the training window each year (see `pipeline/run_walk_forward.py`). Clustering / LNN / PPO training never peek into the held-out test year of a fold.

---

## Methods (short)

1. **Clustering** — López de Prado correlation distance \(d = \sqrt{\tfrac12(1-\rho)}\), hierarchical linkage, HRP-style recursive midpoint bisection; \(K\) by silhouette with a minimum cluster size. **Stablecoins are excluded** from this risk partition (they must not dilute crypto co-movement clusters).
2. **Per-cluster LNN** — One CfC per risk cluster; softmax over cluster assets **+ synthetic cash** (`r = 0`) for intra-cluster de-risking; differentiable Sortino on next-day returns (optionally cost-penalized).
3. **LNN-stables safe sleeve** — Separate mini-LNN on a fixed stables set (USDT/USDC/DAI, plus an inner cash leg). This is **not** an HRP cluster; it replaces synthetic meta-cash as PPO’s implementable safe allocation (`safe_sleeve: lnn_stables`, often with cash-proxy training and on-chain evaluation).
4. **PPO** — Weekly allocation across risk-cluster LNN sleeve returns and the stables safe sleeve.
5. **Costs** — Same fee / impact model for cost-aware training and for all OOS executions.
6. **Encoders** — Cluster allocators support `encoder_type ∈ {cfc,ltc,lstm,gru,mlp}` via `pipeline/common/lnn/model.py` (`build_allocator`), with iso-parameter defaults in `param_count.py`.

---

## Citation

If you use this code in academic work, please cite:

```bibtex
@software{hierarchical_liquid_ppo,
  title   = {Hierarchical Liquid PPO: Clustering, Liquid Neural Networks, and PPO for Crypto Allocation},
  year    = {2026},
  url     = {https://github.com/Henix212/hierarchical-liquid-ppo}
}
```

See also [`CITATION.cff`](CITATION.cff).

---

## License

This project is released under the [MIT License](LICENSE).

---

## Disclaimer

This repository is for **research and educational purposes only**. It is not investment advice. Past simulated performance does not guarantee future results. Cryptocurrency markets are highly volatile and risky.
