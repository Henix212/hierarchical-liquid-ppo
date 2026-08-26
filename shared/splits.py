"""Chronological train / val / embargo / test split helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class SplitSpec:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    embargo_days: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SplitSpec":
        embargo = int(config.get("embargo_days", 30))
        train_end = pd.Timestamp(config["train_end"])
        val_start = pd.Timestamp(config.get("val_start", train_end + pd.Timedelta(days=1)))
        val_end = pd.Timestamp(config["val_end"])
        test_start = pd.Timestamp(
            config.get(
                "test_start",
                val_end + pd.Timedelta(days=embargo + 1),
            )
        )
        return cls(
            train_start=pd.Timestamp(config["train_start"]),
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            embargo_days=embargo,
            test_start=test_start,
            test_end=pd.Timestamp(config["test_end"]),
        )

    def window(self, split: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        if split == "train":
            return self.train_start, self.train_end
        if split == "val":
            return self.val_start, self.val_end
        if split == "test":
            return self.test_start, self.test_end
        if split == "train_val":
            return self.train_start, self.val_end
        if split == "all":
            return self.train_start, self.test_end
        raise ValueError(f"Unknown split: {split}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_start": str(self.train_start.date()),
            "train_end": str(self.train_end.date()),
            "val_start": str(self.val_start.date()),
            "val_end": str(self.val_end.date()),
            "embargo_days": self.embargo_days,
            "test_start": str(self.test_start.date()),
            "test_end": str(self.test_end.date()),
        }


def slice_by_split(
    frame: pd.DataFrame | pd.Series,
    spec: SplitSpec,
    split: str,
) -> pd.DataFrame | pd.Series:
    start, end = spec.window(split)
    return frame.loc[(frame.index >= start) & (frame.index <= end)]


def assert_no_lookahead(decision_index: pd.DatetimeIndex, return_index: pd.DatetimeIndex) -> None:
    """Forward returns must be aligned to the decision date (same index)."""
    if not decision_index.equals(return_index):
        raise AssertionError("Decision and forward-return indices must match (no look-ahead).")
