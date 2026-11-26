"""Iso-parameter budget checks for encoder ablations."""

from __future__ import annotations

from pipeline.common.lnn.param_count import (
    DEFAULT_LAYER_SIZES,
    assert_iso_param,
    build_and_count,
    relative_param_gap,
)


def test_default_encoders_within_budget():
    input_dim, output_dim = 40, 10
    counts = {}
    for enc, sizes in DEFAULT_LAYER_SIZES.items():
        if enc == "liquid":
            continue
        _, n = build_and_count(
            enc, input_dim=input_dim, output_dim=output_dim, layer_sizes=sizes
        )
        counts[enc if enc != "cfc" else "cfc"] = n
    # Ensure liquid/cfc present
    assert "cfc" in counts
    report = assert_iso_param(counts, reference="cfc", max_rel_gap=0.25)
    assert report["ok"], report


def test_relative_param_gap():
    assert relative_param_gap(100, 100) == 0.0
    assert relative_param_gap(80, 100) == 0.2
