"""Temporal allocators: Liquid (CfC/LTC), LSTM, GRU, and MLP baselines."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from ncps.torch import CfC, LTC

_LIQUID_CELLS = {"cfc": CfC, "ltc": LTC}
EncoderType = Literal["cfc", "ltc", "liquid", "lstm", "gru", "mlp"]


def normalize_encoder_type(encoder_type: str) -> str:
    et = str(encoder_type).lower().strip()
    if et == "liquid":
        return "cfc"
    if et not in {"cfc", "ltc", "lstm", "gru", "mlp"}:
        raise ValueError(
            f"encoder_type must be one of cfc|ltc|liquid|lstm|gru|mlp, got {encoder_type!r}."
        )
    return et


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
        cell = normalize_encoder_type(cell_type)
        if cell not in _LIQUID_CELLS:
            raise ValueError(f"Liquid cell_type must be cfc|ltc|liquid, got {cell_type!r}.")
        if pooling not in {"mean", "last"}:
            raise ValueError("pooling must be one of: {'mean', 'last'}.")

        self.encoder_type = cell
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.pooling = pooling

        liquid_cell = _LIQUID_CELLS[cell]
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


class RecurrentAllocator(nn.Module):
    """Stacked LSTM/GRU + linear readout (same I/O contract as LiquidNetwork)."""

    def __init__(
        self,
        input_dim: int,
        layer_sizes: list[int],
        output_dim: int,
        cell_type: str = "lstm",
        pooling: str = "mean",
        use_input_norm: bool = True,
        use_head_norm: bool = True,
    ) -> None:
        super().__init__()
        if not layer_sizes:
            raise ValueError("layer_sizes must contain at least one hidden layer size.")
        cell = normalize_encoder_type(cell_type)
        if cell not in {"lstm", "gru"}:
            raise ValueError(f"Recurrent cell_type must be lstm|gru, got {cell_type!r}.")
        if pooling not in {"mean", "last"}:
            raise ValueError("pooling must be one of: {'mean', 'last'}.")

        self.encoder_type = cell
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.pooling = pooling
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU

        self.layers = nn.ModuleList()
        for i, hidden_dim in enumerate(layer_sizes):
            in_dim = input_dim if i == 0 else layer_sizes[i - 1]
            self.layers.append(
                rnn_cls(in_dim, hidden_dim, num_layers=1, batch_first=True)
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
        for layer in self.layers:
            x, _ = layer(x)
        pooled = x.mean(dim=1) if self.pooling == "mean" else x[:, -1, :]
        if self.head_norm is not None:
            pooled = self.head_norm(pooled)
        return self.fc(pooled)

    @torch.no_grad()
    def allocate(self, x_seq: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x_seq), dim=-1)


class MLPAllocator(nn.Module):
    """Feed-forward baseline: pool sequence then MLP (no recurrence)."""

    def __init__(
        self,
        input_dim: int,
        layer_sizes: list[int],
        output_dim: int,
        pooling: str = "mean",
        use_input_norm: bool = True,
        use_head_norm: bool = True,
    ) -> None:
        super().__init__()
        if not layer_sizes:
            raise ValueError("layer_sizes must contain at least one hidden layer size.")
        if pooling not in {"mean", "last"}:
            raise ValueError("pooling must be one of: {'mean', 'last'}.")

        self.encoder_type = "mlp"
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.pooling = pooling
        self.input_norm = nn.LayerNorm(input_dim) if use_input_norm else None

        dims = [input_dim, *layer_sizes]
        blocks: list[nn.Module] = []
        for i in range(len(dims) - 1):
            blocks.append(nn.Linear(dims[i], dims[i + 1]))
            blocks.append(nn.ReLU())
        self.mlp = nn.Sequential(*blocks)
        self.head_norm = nn.LayerNorm(layer_sizes[-1]) if use_head_norm else None
        self.fc = nn.Linear(layer_sizes[-1], output_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.ndim != 3 or x_seq.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected input shape (batch, seq, {self.input_dim}), got {tuple(x_seq.shape)}."
            )
        x = self.input_norm(x_seq) if self.input_norm is not None else x_seq
        pooled = x.mean(dim=1) if self.pooling == "mean" else x[:, -1, :]
        h = self.mlp(pooled)
        if self.head_norm is not None:
            h = self.head_norm(h)
        return self.fc(h)

    @torch.no_grad()
    def allocate(self, x_seq: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x_seq), dim=-1)


def build_allocator(
    encoder_type: str,
    input_dim: int,
    layer_sizes: list[int],
    output_dim: int,
    *,
    pooling: str = "mean",
    use_input_norm: bool = True,
    use_head_norm: bool = True,
) -> nn.Module:
    """Factory returning Liquid / LSTM / GRU / MLP allocators with a shared API."""
    et = normalize_encoder_type(encoder_type)
    if et in {"cfc", "ltc"}:
        return LiquidNetwork(
            input_dim=input_dim,
            layer_sizes=layer_sizes,
            output_dim=output_dim,
            cell_type=et,
            pooling=pooling,
            use_input_norm=use_input_norm,
            use_head_norm=use_head_norm,
        )
    if et in {"lstm", "gru"}:
        return RecurrentAllocator(
            input_dim=input_dim,
            layer_sizes=layer_sizes,
            output_dim=output_dim,
            cell_type=et,
            pooling=pooling,
            use_input_norm=use_input_norm,
            use_head_norm=use_head_norm,
        )
    return MLPAllocator(
        input_dim=input_dim,
        layer_sizes=layer_sizes,
        output_dim=output_dim,
        pooling=pooling,
        use_input_norm=use_input_norm,
        use_head_norm=use_head_norm,
    )
