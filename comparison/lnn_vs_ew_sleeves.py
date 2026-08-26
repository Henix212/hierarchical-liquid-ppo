"""
Compare per-cluster LNN sleeves vs equal-weight of the same cluster assets (OOS folds).

Usage:
  python -m comparison.lnn_vs_ew_sleeves
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from comparison.metrics import cagr, sharpe
from pipeline.common.lnn.ew_sleeves import ew_cluster_returns
from pipeline.run_walk_forward import FOLDS
from shared.utils import PROJECT_ROOT, ensure_dir, setup_logger

BTC_ASSET = "bitcoin_1"
VARIANT = "no_transaction_costs"  # gross LNN panel is enough for the diagnostic
ANN = 365.0


def _wealth_path(returns: pd.Series, initial: float = 10_000.0) -> pd.Series:
    r = returns.fillna(0.0).astype(float)
    return initial * (1.0 + r).cumprod()


def _sleeve_metrics(returns: pd.Series, *, initial: float = 10_000.0) -> dict[str, float]:
    r = returns.dropna().astype(float)
    if len(r) < 2:
        return {"final_wealth": initial, "cagr": 0.0, "sharpe": 0.0, "n_days": 0}
    wealth = _wealth_path(r, initial)
    return {
        "final_wealth": float(wealth.iloc[-1]),
        "cagr": float(cagr(wealth, ANN)),
        "sharpe": float(sharpe(r, ANN)),
        "n_days": int(len(r)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        type=str,
        default=VARIANT,
        help="Pipeline variant whose fold LNN panels to read",
    )
    args = parser.parse_args()

    out_dir = ensure_dir(PROJECT_ROOT / "comparison" / "results")
    logger = setup_logger("lnn_vs_ew", out_dir / "lnn_vs_ew.log")

    rows: list[dict] = []
    for fold in FOLDS:
        name = fold["name"]
        clust_path = (
            PROJECT_ROOT
            / "pipeline"
            / "walk_forward"
            / f"fold_{name}"
            / "clustering"
            / "clusters.json"
        )
        panel_path = (
            PROJECT_ROOT
            / "pipeline"
            / args.variant
            / "walk_forward"
            / f"fold_{name}"
            / "ppo"
            / "lnn_returns_panel.csv"
        )
        if not clust_path.exists() or not panel_path.exists():
            logger.warning("Skip fold %s — missing clusters or panel", name)
            continue

        payload = json.loads(clust_path.read_text(encoding="utf-8"))
        clusters = {int(k): v for k, v in payload["clusters"].items()}
        panel = pd.read_csv(panel_path, index_col=0, parse_dates=True)
        # Drop optional legacy btc sleeve column if present.
        panel = panel[[c for c in panel.columns if str(c) != "btc"]].copy()
        panel.columns = [int(c) for c in panel.columns]

        test_start = pd.Timestamp(fold["test_start"])
        test_end = pd.Timestamp(fold["test_end"])
        oos = panel.loc[(panel.index >= test_start) & (panel.index <= test_end)]
        if oos.empty:
            logger.warning("Skip fold %s — empty OOS panel slice", name)
            continue

        for cid, assets in sorted(clusters.items()):
            if cid not in oos.columns:
                continue
            lnn_rets = oos[cid]
            ew_rets = ew_cluster_returns(assets, oos.index)
            # Align and drop days missing either sleeve.
            aligned = pd.DataFrame({"lnn": lnn_rets, "ew": ew_rets}).dropna()
            if aligned.empty:
                continue

            lnn_m = _sleeve_metrics(aligned["lnn"])
            ew_m = _sleeve_metrics(aligned["ew"])
            has_btc = BTC_ASSET in assets
            lnn_loses = lnn_m["final_wealth"] < ew_m["final_wealth"]
            rows.append(
                {
                    "fold": name,
                    "cluster": cid,
                    "n_assets": len(assets),
                    "has_bitcoin": has_btc,
                    "lnn_final_wealth": lnn_m["final_wealth"],
                    "ew_final_wealth": ew_m["final_wealth"],
                    "lnn_cagr": lnn_m["cagr"],
                    "ew_cagr": ew_m["cagr"],
                    "lnn_sharpe": lnn_m["sharpe"],
                    "ew_sharpe": ew_m["sharpe"],
                    "lnn_loses_vs_ew": lnn_loses,
                    "wealth_gap": lnn_m["final_wealth"] - ew_m["final_wealth"],
                    "n_days": lnn_m["n_days"],
                    "test_start": str(aligned.index.min().date()),
                    "test_end": str(aligned.index.max().date()),
                }
            )
            logger.info(
                "fold=%s cluster=%d btc=%s LNN=%.0f EW=%.0f loses=%s",
                name,
                cid,
                has_btc,
                lnn_m["final_wealth"],
                ew_m["final_wealth"],
                lnn_loses,
            )

    table = pd.DataFrame(rows)
    out_path = out_dir / "lnn_vs_ew_sleeves.csv"
    table.to_csv(out_path, index=False)
    logger.info("Wrote %s (%d rows)", out_path, len(table))

    if len(table):
        btc_rows = table[table["has_bitcoin"]]
        print("\n=== LNN vs EW sleeves (OOS folds) ===")
        print(table.to_string(index=False))
        if len(btc_rows):
            lose = int(btc_rows["lnn_loses_vs_ew"].sum())
            print(
                f"\nBTC clusters: {len(btc_rows)} fold-rows | "
                f"LNN loses vs EW on {lose}/{len(btc_rows)}"
            )
            print(btc_rows[["fold", "cluster", "lnn_final_wealth", "ew_final_wealth", "lnn_loses_vs_ew"]].to_string(index=False))
        else:
            print("\nNo cluster containing bitcoin_1 found in fold clusters.")


if __name__ == "__main__":
    main()
