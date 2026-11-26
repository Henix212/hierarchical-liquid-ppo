"""
Annual expanding walk-forward for models A/B/C/D.

Per fold: recluster (train) → LNN → panel → PPO → OOS year backtest.
Stitches daily returns into pipeline/<variant>/backtest/results/.

Usage:
  python -m pipeline.run_walk_forward
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from clustering.src.clustering import run_clustering
from clustering.src.data_processing import (
    load_clustering_panel,
    training_log_returns,
)
from clustering.src.feature_engineering import correlation_distance, pairwise_complete_corr
from clustering.src.validation import (
    coherence_report,
    rolling_stability_ari,
    write_diagnostics,
)
from pipeline.common.backtest import run_oos_backtest
from pipeline.common.lnn.ew_sleeves import apply_ew_fallback_on_val
from pipeline.common.lnn.inference import build_lnn_returns_panel
from pipeline.common.lnn.stable_sleeve import resolve_safe_sleeve_returns
from pipeline.common.lnn.train import train_cluster_lnn
from pipeline.common.ppo.train import train_ppo
from shared.costs import CostModel
from shared.data_loaders import cluster_membership
from shared.splits import SplitSpec
from shared.utils import (
    PROJECT_ROOT,
    config_hash,
    dump_yaml,
    ensure_dir,
    load_yaml,
    set_seed,
    setup_logger,
)

FOLDS: list[dict[str, str]] = [
    {
        "name": "2022",
        "train_start": "2019-01-01",
        "train_end": "2021-06-30",
        "val_start": "2021-07-01",
        "val_end": "2021-12-31",
        "test_start": "2022-01-01",
        "test_end": "2022-12-31",
    },
    {
        "name": "2023",
        "train_start": "2019-01-01",
        "train_end": "2022-06-30",
        "val_start": "2022-07-01",
        "val_end": "2022-12-31",
        "test_start": "2023-01-01",
        "test_end": "2023-12-31",
    },
    {
        "name": "2024",
        "train_start": "2019-01-01",
        "train_end": "2023-06-30",
        "val_start": "2023-07-01",
        "val_end": "2023-12-31",
        "test_start": "2024-01-01",
        "test_end": "2024-12-31",
    },
]

VARIANTS: list[dict[str, Any]] = [
    {
        "key": "A",
        "path": "no_transaction_costs",
        "cost_aware": False,
        "turnover_penalty_only": False,
        "apply_costs": False,
        "lnn_fee_from_shared": True,
    },
    {
        "key": "B",
        "path": "with_transaction_costs",
        "cost_aware": True,
        "turnover_penalty_only": False,
        "apply_costs": True,
        "lnn_fee_from_shared": True,
    },
    {
        "key": "C",
        "path": "no_turnover_penalty",
        "cost_aware": False,
        "turnover_penalty_only": True,
        "apply_costs": False,
        "lnn_fee_from_shared": False,
    },
    {
        "key": "D",
        "path": "with_turnover_penalty",
        "cost_aware": True,
        "turnover_penalty_only": False,
        "apply_costs": True,
        "lnn_fee_from_shared": True,
    },
]


def _fold_split(fold: dict[str, str], embargo_days: int) -> SplitSpec:
    return SplitSpec.from_config(
        {
            "train_start": fold["train_start"],
            "train_end": fold["train_end"],
            "val_start": fold["val_start"],
            "val_end": fold["val_end"],
            "embargo_days": embargo_days,
            "test_start": fold["test_start"],
            "test_end": fold["test_end"],
        }
    )


def run_fold_clustering(
    split_spec: SplitSpec,
    shared: dict[str, Any],
    local: dict[str, Any],
    results_dir: Path,
) -> dict[int, list[str]]:
    results_dir = ensure_dir(results_dir)
    min_coverage = float(
        local.get("min_coverage", shared.get("universe", {}).get("min_coverage", 0.70))
    )
    assets, prices, _ = load_clustering_panel(
        min_coverage=min_coverage, split_spec=split_spec
    )
    log_rets = training_log_returns(prices, split_spec)
    assets = [a for a in assets if a in log_rets.columns]
    log_rets = log_rets[assets]
    corr = pairwise_complete_corr(log_rets)
    dist = correlation_distance(corr)
    valid = dist.columns[dist.notna().sum() > 1]
    dist = dist.loc[valid, valid]
    assets = list(valid)
    log_rets = log_rets[assets]

    method = str(local.get("linkage", "average"))
    result = run_clustering(
        dist,
        assets,
        k_min=int(local.get("k_min", 3)),
        k_max=int(local.get("k_max", 4)),
        method=method,
        tolerance=float(local.get("silhouette_tolerance", 0.03)),
        min_cluster_size=int(local.get("min_cluster_size", 5)),
    )
    clusters = {int(k): v for k, v in result["clusters"].items()}
    stability = rolling_stability_ari(
        log_rets,
        n_clusters=result["n_clusters"],
        window=int(local.get("stability_window", 365)),
        step=int(local.get("stability_step", 90)),
        method=method,
    )
    diag_dir = ensure_dir(results_dir / "diagnostics")
    write_diagnostics(
        diag_dir, result, stability, coherence_report(clusters), dist, assets
    )
    payload = {
        "method": "hierarchical_correlation_distance_hrp_bisection",
        "distance": result["distance"],
        "linkage": result["linkage_method"],
        "partition": result.get("partition"),
        "n_clusters": result["n_clusters"],
        "best_silhouette": result["best_silhouette"],
        "silhouette_scores": result["silhouette_scores"],
        "stability_mean_ari": stability.get("mean_ari"),
        "formation_window": {
            "start": str(split_spec.train_start.date()),
            "end": str(split_spec.train_end.date()),
        },
        "splits": split_spec.to_dict(),
        "seed": int(shared.get("seed", 42)),
        "config_hash": config_hash({**shared, **local}),
        "assets": assets,
        "clusters": {str(k): v for k, v in clusters.items()},
        "notes": (
            "Stables excluded (cash leg handles de-risking). "
            "Clusters formed via Lopez-de-Prado corr-distance + HRP recursive bisection; "
            "K chosen by silhouette with min cluster size constraint."
        ),
    }
    (results_dir / "clusters.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return clusters


def _train_lnns(
    clusters: dict[int, list[str]],
    split_spec: SplitSpec,
    lnn_config: dict[str, Any],
    weights_dir: Path,
    *,
    cost_aware: bool,
    turnover_penalty_only: bool,
) -> None:
    ensure_dir(weights_dir)
    dump_yaml(lnn_config, weights_dir / "config_used.yaml")
    metas = []
    for cid, assets in sorted(clusters.items()):
        meta = train_cluster_lnn(
            cid,
            assets,
            split_spec,
            weights_dir,
            lnn_config,
            cost_aware=cost_aware,
            turnover_penalty_only=turnover_penalty_only,
        )
        metas.append(meta)
    (weights_dir / "summary.json").write_text(
        json.dumps(metas, indent=2), encoding="utf-8"
    )


def _stitch_daily(
    fold_dailies: list[pd.DataFrame],
    initial_capital: float,
) -> pd.DataFrame:
    """Chain fold wealth paths so fold N starts where fold N-1 ended (costs kept)."""
    pieces: list[pd.DataFrame] = []
    capital = float(initial_capital)
    for hist in fold_dailies:
        h = hist.copy()
        r0 = float(h["return"].iloc[0]) if "return" in h.columns else 0.0
        start_cap = (
            float(h["wealth"].iloc[0]) / (1.0 + r0)
            if abs(1.0 + r0) > 1e-12
            else float(h["wealth"].iloc[0])
        )
        factor = capital / max(start_cap, 1e-12)
        out = h.copy()
        out["wealth"] = h["wealth"].astype(float) * factor
        capital = float(out["wealth"].iloc[-1])
        pieces.append(out)
    return pd.concat(pieces).sort_index()


def _stitch_weekly(fold_weeklies: list[pd.DataFrame]) -> pd.DataFrame:
    if not fold_weeklies:
        return pd.DataFrame()
    return pd.concat(fold_weeklies).sort_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shared-config", type=Path, default=PROJECT_ROOT / "shared" / "config.yaml"
    )
    parser.add_argument(
        "--clustering-config",
        type=Path,
        default=PROJECT_ROOT / "clustering" / "config.yaml",
    )
    parser.add_argument(
        "--ppo-only",
        action="store_true",
        help="Reuse existing fold clusters/LNN panels; only retrain PPO + backtest.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Optional subset of variants to run (e.g. C). Default: all A B C D.",
    )
    parser.add_argument(
        "--encoder-type",
        type=str,
        default=None,
        help="Override LNN encoder (cfc|ltc|lstm|gru|mlp). Writes under pipeline/ablations/<encoder>/ when set.",
    )
    parser.add_argument(
        "--layer-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Optional hidden sizes override for --encoder-type.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional output subdirectory name under pipeline/ablations/.",
    )
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    local = (
        load_yaml(args.clustering_config) if args.clustering_config.exists() else {}
    )
    seed = int(shared.get("seed", 42))
    set_seed(seed)
    cost_model = CostModel.from_config(shared["costs"])
    initial_capital = float(shared.get("initial_capital", 10_000))
    rebalance_days = int(shared.get("ppo_rebalance_days", 7))
    embargo = int(shared["splits"].get("embargo_days", 30))
    fee_bps_shared = float(shared.get("costs", {}).get("fee_bps", 50.0)) + float(
        shared.get("costs", {}).get("half_spread_bps", 0.0)
    )

    logger = setup_logger(
        "walk_forward", PROJECT_ROOT / "pipeline" / "walk_forward.log"
    )
    selected = VARIANTS
    if args.variants:
        want = {v.upper() for v in args.variants}
        selected = [v for v in VARIANTS if v["key"] in want]
        if not selected:
            raise SystemExit(f"No matching variants for {sorted(want)}; expected A/B/C/D")

    logger.info(
        "Starting walk-forward | folds=%s | ppo_only=%s | variants=%s",
        [f["name"] for f in FOLDS],
        args.ppo_only,
        [v["key"] for v in selected],
    )

    # Shared clustering per fold (same for all variants).
    fold_clusters: dict[str, dict[int, list[str]]] = {}
    fold_specs: dict[str, SplitSpec] = {}
    for fold in FOLDS:
        name = fold["name"]
        split_spec = _fold_split(fold, embargo)
        fold_specs[name] = split_spec
        clust_dir = (
            PROJECT_ROOT / "pipeline" / "walk_forward" / f"fold_{name}" / "clustering"
        )
        if args.ppo_only:
            payload = json.loads((clust_dir / "clusters.json").read_text(encoding="utf-8"))
            fold_clusters[name] = {int(k): v for k, v in payload["clusters"].items()}
            logger.info(
                "Reuse clustering fold %s | K=%d", name, len(fold_clusters[name])
            )
        else:
            logger.info("Clustering fold %s | %s", name, split_spec.to_dict())
            fold_clusters[name] = run_fold_clustering(
                split_spec, shared, local, clust_dir
            )
            logger.info("Fold %s | K=%d", name, len(fold_clusters[name]))

    for variant in selected:
        vpath = variant["path"]
        template_base = PROJECT_ROOT / "pipeline" / vpath
        if args.encoder_type or args.run_name:
            run_tag = args.run_name or str(args.encoder_type)
            base = (
                PROJECT_ROOT
                / "pipeline"
                / "ablations"
                / str(run_tag)
                / vpath
            )
            ensure_dir(base / "lnn")
            ensure_dir(base / "ppo")
        else:
            base = template_base
        lnn_cfg = load_yaml(template_base / "lnn" / "config.yaml")
        ppo_cfg = load_yaml(template_base / "ppo" / "config.yaml")
        lnn_cfg["seed"] = seed
        if args.encoder_type:
            lnn_cfg["encoder_type"] = str(args.encoder_type)
            lnn_cfg["cell_type"] = (
                str(args.encoder_type)
                if str(args.encoder_type).lower() in {"cfc", "ltc"}
                else lnn_cfg.get("cell_type", "cfc")
            )
        if args.layer_sizes:
            lnn_cfg["layer_sizes"] = list(args.layer_sizes)
        if variant["lnn_fee_from_shared"]:
            lnn_cfg["fee_bps"] = fee_bps_shared
        else:
            lnn_cfg["fee_bps"] = 0.0
        ppo_cfg["seed"] = seed
        ppo_cfg["initial_capital"] = initial_capital
        ppo_cfg["rebalance_days"] = rebalance_days

        fold_dailies: list[pd.DataFrame] = []
        fold_weeklies: list[pd.DataFrame] = []
        fold_summaries: list[dict[str, Any]] = []

        for fold in FOLDS:
            name = fold["name"]
            split_spec = fold_specs[name]
            clusters = fold_clusters[name]
            fold_root = ensure_dir(base / "walk_forward" / f"fold_{name}")
            lnn_dir = ensure_dir(fold_root / "lnn")
            ppo_dir = ensure_dir(fold_root / "ppo")
            bt_dir = ensure_dir(fold_root / "backtest")

            if args.ppo_only:
                logger.info("=== %s fold %s | reuse LNN panel ===", variant["key"], name)
                panel_path = ppo_dir / "lnn_returns_panel.csv"
                if not panel_path.exists():
                    raise FileNotFoundError(
                        f"Missing {panel_path}; run full walk-forward first"
                    )
                panel = pd.read_csv(panel_path, index_col=0, parse_dates=True)
                # Ensure BTC sleeve present for older panels.
                if "btc" in panel.columns:
                    panel = panel.drop(columns=["btc"])
                    panel.to_csv(panel_path)
            else:
                logger.info("=== %s fold %s | LNN ===", variant["key"], name)
                _train_lnns(
                    clusters,
                    split_spec,
                    lnn_cfg,
                    lnn_dir,
                    cost_aware=bool(variant["cost_aware"]),
                    turnover_penalty_only=bool(variant["turnover_penalty_only"]),
                )

                logger.info("=== %s fold %s | panel+PPO ===", variant["key"], name)
                panel_cost = cost_model if variant["apply_costs"] else None
                panel = build_lnn_returns_panel(
                    sorted(clusters.keys()),
                    lnn_dir,
                    split_spec=None,
                    split="all",
                    cost_model=panel_cost,
                    include_btc_sleeve=False,
                )
                panel.to_csv(ppo_dir / "lnn_returns_panel.csv")

            # Val-only decision: replace underperforming LNN sleeves with EW.
            panel, sleeve_source = apply_ew_fallback_on_val(
                panel,
                clusters,
                val_start=split_spec.val_start,
                val_end=split_spec.val_end,
                initial_capital=initial_capital,
            )
            (fold_root / "sleeve_source.json").write_text(
                json.dumps(sleeve_source, indent=2), encoding="utf-8"
            )
            panel.to_csv(ppo_dir / "lnn_returns_panel.csv")
            logger.info(
                "%s fold %s | sleeve sources=%s",
                variant["key"],
                name,
                sleeve_source,
            )

            logger.info("=== %s fold %s | PPO ===", variant["key"], name)
            dump_yaml(ppo_cfg, ppo_dir / "config_used.yaml")
            safe_sleeve_mode = str(ppo_cfg.get("safe_sleeve", "cash")).lower()
            stable_lnn_dir = ensure_dir(fold_root / "lnn_stable")
            safe_sleeve_returns = resolve_safe_sleeve_returns(
                safe_sleeve_mode,
                panel_index=panel.index,
                stable_lnn_dir=stable_lnn_dir,
                split_spec=split_spec,
                lnn_config=lnn_cfg,
                cost_aware=bool(variant["cost_aware"]),
                turnover_penalty_only=bool(variant["turnover_penalty_only"]),
                cost_model=cost_model if bool(variant["apply_costs"]) else None,
                force_retrain=(safe_sleeve_mode == "lnn_stables"),
                floor_at_cash=bool(ppo_cfg.get("safe_sleeve_floor_cash", False)),
            )
            if safe_sleeve_returns is not None:
                safe_sleeve_returns.to_frame("stable").to_csv(
                    ppo_dir / "stable_sleeve_returns.csv"
                )
                logger.info(
                    "%s fold %s | safe_sleeve=%s | mean_daily=%.6f | train_as_cash=%s",
                    variant["key"],
                    name,
                    safe_sleeve_mode,
                    float(safe_sleeve_returns.mean()),
                    bool(ppo_cfg.get("safe_sleeve_train_as_cash", False)),
                )
            # Optional: learn policy against cash_return=0, deploy/eval on LNN stables.
            train_safe = (
                None
                if bool(ppo_cfg.get("safe_sleeve_train_as_cash", False))
                else safe_sleeve_returns
            )
            train_ppo(
                panel,
                split_spec,
                ppo_dir,
                ppo_cfg,
                apply_costs=bool(variant["apply_costs"]),
                cost_model=cost_model,
                safe_sleeve_returns=train_safe,
            )

            meta = json.loads((ppo_dir / "meta.json").read_text(encoding="utf-8"))
            summary = run_oos_backtest(
                panel,
                Path(meta["policy_path"]),
                Path(meta["vecnormalize_path"]),
                split_spec,
                initial_capital=initial_capital,
                rebalance_days=rebalance_days,
                cost_model=cost_model,
                output_dir=bt_dir,
                split="test",
                include_meta_cash=bool(meta.get("include_meta_cash", False)),
                cash_return=float(meta.get("cash_return", 0.0)),
                safe_sleeve_returns=safe_sleeve_returns,
                regime_short=int(meta.get("regime_short", 7)),
                regime_long=int(meta.get("regime_long", 30)),
                reward_type=str(meta.get("reward_type", "sortino")),
                sortino_window=int(meta.get("sortino_window", 8)),
                action_ema_alpha=float(meta.get("action_ema_alpha", 1.0)),
                max_turnover_l1=float(meta.get("max_turnover_l1", 0.0)),
                max_cash_delta=float(meta.get("max_cash_delta", 0.0)),
            )
            summary["fold"] = name
            fold_summaries.append(summary)
            logger.info(
                "%s fold %s | final_wealth=%.2f avg_cash=%.3f",
                variant["key"],
                name,
                summary["final_wealth"],
                summary.get("avg_meta_cash", 0.0),
            )

            daily = pd.read_csv(bt_dir / "daily_history.csv", parse_dates=["date"]).set_index(
                "date"
            )
            weekly = pd.read_csv(
                bt_dir / "weekly_history.csv", parse_dates=["date"]
            ).set_index("date")
            fold_dailies.append(daily)
            fold_weeklies.append(weekly)

        stitched = _stitch_daily(fold_dailies, initial_capital)
        stitched_weekly = _stitch_weekly(fold_weeklies)
        out_bt = ensure_dir(base / "backtest" / "results")
        stitched.to_csv(out_bt / "daily_history.csv")
        stitched_weekly.to_csv(out_bt / "weekly_history.csv")
        stitched_summary = {
            "walk_forward": True,
            "folds": fold_summaries,
            "initial_capital": initial_capital,
            "final_wealth": float(stitched["wealth"].iloc[-1]),
            "total_return": float(stitched["wealth"].iloc[-1] / initial_capital - 1.0),
            "avg_weekly_turnover": float(stitched_weekly["turnover"].mean())
            if len(stitched_weekly) and "turnover" in stitched_weekly.columns
            else 0.0,
            "cumulative_rebalance_cost": float(stitched_weekly["rebalance_cost"].sum())
            if len(stitched_weekly) and "rebalance_cost" in stitched_weekly.columns
            else 0.0,
            "n_weeks": int(len(stitched_weekly)),
            "n_days": int(len(stitched)),
            "avg_meta_cash": float(stitched["w_cash"].mean())
            if "w_cash" in stitched.columns
            else 0.0,
        }
        (out_bt / "summary.json").write_text(
            json.dumps(stitched_summary, indent=2), encoding="utf-8"
        )
        (base / "walk_forward" / "fold_summaries.json").write_text(
            json.dumps(fold_summaries, indent=2), encoding="utf-8"
        )
        logger.info(
            "Stitched %s | final_wealth=%.2f over %d days",
            variant["key"],
            stitched_summary["final_wealth"],
            stitched_summary["n_days"],
        )

    if not args.ppo_only:
        # Also refresh global clustering (latest fold train for notebook diagnostics).
        logger.info("Refreshing global clusters.json on shared config splits")
        global_spec = SplitSpec.from_config(shared["splits"])
        run_fold_clustering(
            global_spec,
            shared,
            local,
            PROJECT_ROOT / "clustering" / "results",
        )
    logger.info("Walk-forward complete")


if __name__ == "__main__":
    main()
