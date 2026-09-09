"""Risk-universe selection for flat (non-clustered) LNN training."""

from __future__ import annotations

from clustering.src.data_processing import DEFAULT_EXCLUDE
from shared.data_loaders import load_liquid_universe
from shared.splits import SplitSpec


def load_risk_universe(
    split_spec: SplitSpec,
    *,
    min_coverage: float = 0.70,
) -> list[str]:
    """Liquid universe on the train window, excluding stables/wrappers."""
    assets, _prices, _volumes = load_liquid_universe(
        min_coverage=min_coverage,
        start=split_spec.train_start,
        end=split_spec.train_end,
    )
    return [a for a in assets if a not in DEFAULT_EXCLUDE]
