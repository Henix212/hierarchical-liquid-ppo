"""
Export Model B intra-cluster LNN weight histories (full asset breakdown).

Writes weekly OOS weights (same series as the notebook stackplots) plus summary stats.

Usage:
  PYTHONPATH=. python -m comparison.export_model_b_lnn_weights
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from pipeline.common.lnn.inference import allocate_cluster_history, load_frozen_cluster
from shared.splits import SplitSpec
from shared.utils import load_yaml, PROJECT_ROOT


DEFAULT_OUT = PROJECT_ROOT / "comparison" / "results" / "model_b_lnn_weights"
VARIANT = "with_transaction_costs"


def export_model_b_lnn_weights(
    output_dir: Path = DEFAULT_OUT,
    *,
    variant: str = VARIANT,
    weekly: bool = True,
) -> dict[str, Path]:
    """Export per-cluster weight panels for Model B (cost-aware)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_yaml(PROJECT_ROOT / "shared" / "config.yaml")
    split_spec = SplitSpec.from_config(config["splits"])
    start_test, end_test = split_spec.window("test")

    clusters_payload = json.loads(
        (PROJECT_ROOT / "clustering" / "results" / "clusters.json").read_text(encoding="utf-8")
    )
    cluster_ids = sorted(int(k) for k in clusters_payload["clusters"])

    lnn_dir = PROJECT_ROOT / "pipeline" / variant / "lnn" / "weights"
    written: dict[str, Path] = {}

    for cid in cluster_ids:
        frozen = load_frozen_cluster(cid, lnn_dir)
        w = allocate_cluster_history(frozen)
        w = w.loc[(w.index >= start_test) & (w.index <= end_test)]
        if "cash" in w.columns:
            w = w.drop(columns=["cash"])

        daily_path = output_dir / f"cluster_{cid}_daily.csv"
        w.to_csv(daily_path)
        written[f"cluster_{cid}_daily"] = daily_path

        summary = w.agg(["mean", "std", "min", "max"]).T.sort_values("mean", ascending=False)
        summary_path = output_dir / f"cluster_{cid}_summary.csv"
        summary.to_csv(summary_path)
        written[f"cluster_{cid}_summary"] = summary_path

        if weekly:
            w_week = w.resample("W-FRI").mean().dropna(how="all")
            weekly_path = output_dir / f"cluster_{cid}_weekly.csv"
            w_week.to_csv(weekly_path)
            written[f"cluster_{cid}_weekly"] = weekly_path

    meta = {
        "variant": variant,
        "oos_start": str(start_test.date()),
        "oos_end": str(end_test.date()),
        "cluster_ids": cluster_ids,
        "lnn_weights_dir": str(lnn_dir),
    }
    meta_path = output_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    written["meta"] = meta_path

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Model B LNN intra-cluster weights to CSV")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output directory (default: comparison/results/model_b_lnn_weights)",
    )
    parser.add_argument(
        "--variant",
        default=VARIANT,
        help="Pipeline variant folder (default: with_transaction_costs)",
    )
    parser.add_argument(
        "--no-weekly",
        action="store_true",
        help="Skip weekly resampled export",
    )
    args = parser.parse_args()

    paths = export_model_b_lnn_weights(
        args.out,
        variant=args.variant,
        weekly=not args.no_weekly,
    )
    for key, path in sorted(paths.items()):
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
