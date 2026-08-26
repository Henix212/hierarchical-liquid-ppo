"""
Run financially-justified hierarchical clustering on the train window only.

Usage:
  python -m clustering.run_clustering
  python -m clustering.run_clustering --config shared/config.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as script without editable install.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clustering.src.clustering import run_clustering
from clustering.src.data_processing import (
    load_clustering_panel,
    persist_clustering_inputs,
    training_log_returns,
)
from clustering.src.feature_engineering import correlation_distance, pairwise_complete_corr
from clustering.src.validation import (
    coherence_report,
    rolling_stability_ari,
    write_diagnostics,
)
from shared.splits import SplitSpec
from shared.utils import (
    PROJECT_ROOT,
    config_hash,
    ensure_dir,
    load_yaml,
    set_seed,
    setup_logger,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "shared" / "config.yaml",
    )
    parser.add_argument(
        "--clustering-config",
        type=Path,
        default=PROJECT_ROOT / "clustering" / "config.yaml",
    )
    args = parser.parse_args()

    shared = load_yaml(args.config)
    local = load_yaml(args.clustering_config) if args.clustering_config.exists() else {}
    seed = int(shared.get("seed", 42))
    set_seed(seed)

    results_dir = ensure_dir(PROJECT_ROOT / "clustering" / "results")
    diag_dir = ensure_dir(results_dir / "diagnostics")
    logger = setup_logger("clustering", results_dir / "clustering.log")

    split_spec = SplitSpec.from_config(shared["splits"])
    min_coverage = float(
        local.get("min_coverage", shared.get("universe", {}).get("min_coverage", 0.70))
    )
    k_min = int(local.get("k_min", 2))
    k_max = int(local.get("k_max", 10))
    method = str(local.get("linkage", "average"))
    stability_window = int(local.get("stability_window", 365))
    stability_step = int(local.get("stability_step", 90))

    logger.info("Loading train-window panel | splits=%s", split_spec.to_dict())
    assets, prices, _volumes = load_clustering_panel(
        min_coverage=min_coverage,
        split_spec=split_spec,
    )
    log_rets = training_log_returns(prices, split_spec)
    # Align columns to assets still present after return computation.
    assets = [a for a in assets if a in log_rets.columns]
    log_rets = log_rets[assets]
    persist_clustering_inputs(prices[assets], log_rets, assets)

    corr = pairwise_complete_corr(log_rets)
    dist = correlation_distance(corr)
    # Drop assets that remain fully NaN in distance (no overlapping history).
    valid = dist.columns[dist.notna().sum() > 1]
    dist = dist.loc[valid, valid]
    assets = list(valid)
    log_rets = log_rets[assets]

    logger.info("Clustering %d assets | k in [%d, %d]", len(assets), k_min, k_max)
    result = run_clustering(
        dist,
        assets,
        k_min=k_min,
        k_max=k_max,
        method=method,
        tolerance=float(local.get("silhouette_tolerance", 0.03)),
        min_cluster_size=int(local.get("min_cluster_size", 5)),
    )
    clusters = {int(k): v for k, v in result["clusters"].items()}

    stability = rolling_stability_ari(
        log_rets,
        n_clusters=result["n_clusters"],
        window=stability_window,
        step=stability_step,
        method=method,
    )
    coherence = coherence_report(clusters)
    write_diagnostics(diag_dir, result, stability, coherence, dist, assets)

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
        "seed": seed,
        "config_hash": config_hash({**shared, **local}),
        "assets": assets,
        "clusters": {str(k): v for k, v in clusters.items()},
        "notes": (
            "Stables excluded (cash leg handles de-risking). "
            "Clusters formed via Lopez-de-Prado corr-distance + HRP recursive bisection; "
            "K chosen by silhouette with min cluster size constraint."
        ),
    }
    out_path = results_dir / "clusters.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(
        "Wrote %s | K=%d silhouette=%.4f mean_ARI=%.4f",
        out_path,
        result["n_clusters"],
        result["best_silhouette"],
        stability.get("mean_ari", float("nan")),
    )


if __name__ == "__main__":
    main()
