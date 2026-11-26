#!/usr/bin/env python
"""Validate that cleaned market panels exist under data/processed/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.utils import PROJECT_ROOT, setup_logger

REQUIRED = [
    "data/processed/df_price_cleaned.parquet",
    "data/processed/df_vol_cleaned.parquet",
    "data/processed/df_mkt_cap_cleaned.parquet",
    "data/processed/filtered_cryptos.txt",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    logger = setup_logger("prepare_data", args.root / "results" / "prepare_data.log")

    missing = [p for p in REQUIRED if not (args.root / p).exists()]
    if missing:
        for p in missing:
            logger.error("missing: %s", p)
        logger.error("See data/README.md for expected panel layout.")
        sys.exit(1)

    universe = (args.root / "data/processed/filtered_cryptos.txt").read_text(encoding="utf-8")
    n = len([ln for ln in universe.splitlines() if ln.strip()])
    logger.info("data OK | universe_size=%d", n)
    print(f"OK — {n} assets in filtered_cryptos.txt")


if __name__ == "__main__":
    main()
