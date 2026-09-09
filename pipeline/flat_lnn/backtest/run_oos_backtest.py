"""
OOS backtest for the flat LNN (single-split, shared config).

Usage:
  PYTHONPATH=. python -m pipeline.flat_lnn.backtest.run_oos_backtest
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common.flat_backtest import run_flat_lnn_oos_backtest
from shared.costs import CostModel
from shared.splits import SplitSpec
from shared.utils import PROJECT_ROOT, load_yaml, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shared-config",
        type=Path,
        default=PROJECT_ROOT / "shared" / "config.yaml",
    )
    args = parser.parse_args()

    shared = load_yaml(args.shared_config)
    split_spec = SplitSpec.from_config(shared["splits"])
    cost_model = CostModel.from_config(shared["costs"])

    base = PROJECT_ROOT / "pipeline" / "flat_lnn"
    weights_dir = base / "weights"
    out_dir = base / "backtest" / "results"
    logger = setup_logger("flat_lnn_backtest", out_dir / "run.log")

    summary = run_flat_lnn_oos_backtest(
        weights_dir,
        split_spec,
        initial_capital=float(shared["initial_capital"]),
        cost_model=cost_model,
        output_dir=out_dir,
        split="test",
    )
    logger.info("summary=%s", summary)


if __name__ == "__main__":
    main()
