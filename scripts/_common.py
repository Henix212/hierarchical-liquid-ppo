"""Shared helpers for scripts/0X_*.py CLI entrypoints."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.utils import PROJECT_ROOT, ensure_dir, load_yaml


def load_base_env(path: Path | None = None) -> dict:
    p = path or (PROJECT_ROOT / "configs" / "base_env.yaml")
    if p.exists():
        return load_yaml(p)
    return load_yaml(PROJECT_ROOT / "shared" / "config.yaml")


def results_tables_dir() -> Path:
    return ensure_dir(PROJECT_ROOT / "results" / "tables")


def results_backtests_dir() -> Path:
    return ensure_dir(PROJECT_ROOT / "results" / "backtests")


def results_checkpoints_dir() -> Path:
    return ensure_dir(PROJECT_ROOT / "results" / "checkpoints")
