"""Parameter-count helpers for iso-budget encoder ablations."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from pipeline.common.lnn.model import build_allocator, normalize_encoder_type

# Default hidden sizes tuned so LSTM/GRU/MLP sit near CfC [64, 64] (±20%)
# at a representative (input_dim=40, output_dim=10) budget.
DEFAULT_LAYER_SIZES: dict[str, list[int]] = {
    "cfc": [64, 64],
    "ltc": [82, 82],
    "liquid": [64, 64],
    "lstm": [84, 84],
    "gru": [96, 96],
    "mlp": [200, 200, 200],
}


def count_parameters(model: nn.Module, *, trainable_only: bool = True) -> int:
    if trainable_only:
        return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return int(sum(p.numel() for p in model.parameters()))


def layer_sizes_for(encoder_type: str, override: list[int] | None = None) -> list[int]:
    if override:
        return list(override)
    et = normalize_encoder_type(encoder_type)
    key = "cfc" if et == "cfc" else et
    if key not in DEFAULT_LAYER_SIZES and et in DEFAULT_LAYER_SIZES:
        key = et
    return list(DEFAULT_LAYER_SIZES.get(et, DEFAULT_LAYER_SIZES["cfc"]))


def build_and_count(
    encoder_type: str,
    *,
    input_dim: int = 32,
    output_dim: int = 8,
    layer_sizes: list[int] | None = None,
    pooling: str = "mean",
) -> tuple[nn.Module, int]:
    sizes = layer_sizes_for(encoder_type, layer_sizes)
    model = build_allocator(
        encoder_type,
        input_dim=input_dim,
        layer_sizes=sizes,
        output_dim=output_dim,
        pooling=pooling,
    )
    return model, count_parameters(model)


def relative_param_gap(a: int, b: int) -> float:
    denom = max(a, b, 1)
    return abs(a - b) / float(denom)


def assert_iso_param(
    counts: dict[str, int],
    *,
    reference: str = "cfc",
    max_rel_gap: float = 0.20,
) -> dict[str, Any]:
    if reference not in counts:
        raise KeyError(f"reference encoder {reference!r} missing from counts")
    ref = counts[reference]
    report: dict[str, Any] = {"reference": reference, "ref_params": ref, "ok": True, "gaps": {}}
    for name, n in counts.items():
        gap = relative_param_gap(n, ref)
        report["gaps"][name] = {"params": n, "rel_gap": gap}
        if name != reference and gap > max_rel_gap:
            report["ok"] = False
    return report
