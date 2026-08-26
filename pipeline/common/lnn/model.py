"""Liquid Neural Network (ncps CfC/LTC) for cluster-level allocation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ncps.torch import CfC, LTC

_LIQUID_CELLS = {"cfc": CfC, "ltc": LTC}


class LiquidNetwork(nn.Module):
    """Stacked liquid layers + linear readout producing allocation logits."""

    def __init__(
        self,
        input_dim: int,
        layer_sizes: list[int],
        output_dim: int,
        cell_type: str = "cfc",
        pooling: str = "mean",
        use_input_norm: bool = True,
        use_head_norm: bool = True,
    ) -> None:
        super().__init__()
        if not layer_sizes:
            raise ValueError("layer_sizes must contain at least one hidden layer size.")
        if cell_type not in _LIQUID_CELLS:
            raise ValueError(f"cell_type must be one of {set(_LIQUID_CELLS)}.")
        if pooling not in {"mean", "last"}:
            raise ValueError("pooling must be one of: {'mean', 'last'}.")

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.pooling = pooling

        liquid_cell = _LIQUID_CELLS[cell_type]
        self.liquid_layers = nn.ModuleList()
        for i, hidden_dim in enumerate(layer_sizes):
            in_dim = input_dim if i == 0 else layer_sizes[i - 1]
            self.liquid_layers.append(
                liquid_cell(in_dim, hidden_dim, return_sequences=True, batch_first=True)
            )

        self.input_norm = nn.LayerNorm(input_dim) if use_input_norm else None
        self.head_norm = nn.LayerNorm(layer_sizes[-1]) if use_head_norm else None
        self.fc = nn.Linear(layer_sizes[-1], output_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.ndim != 3 or x_seq.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected input shape (batch, seq, {self.input_dim}), got {tuple(x_seq.shape)}."
            )
        x = self.input_norm(x_seq) if self.input_norm is not None else x_seq
        for layer in self.liquid_layers:
            x, _ = layer(x)
        pooled = x.mean(dim=1) if self.pooling == "mean" else x[:, -1, :]
        if self.head_norm is not None:
            pooled = self.head_norm(pooled)
        return self.fc(pooled)

    @torch.no_grad()
    def allocate(self, x_seq: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x_seq), dim=-1)
