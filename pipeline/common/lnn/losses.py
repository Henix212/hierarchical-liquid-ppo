"""Differentiable portfolio objectives for LNN training."""

from __future__ import annotations

import torch
import torch.nn as nn

from shared.portfolio import portfolio_return, split_weights


class PortfolioLoss(nn.Module):
    """Negative Sortino (+ optional drawdown, CVaR, turnover cost penalty)."""

    def __init__(
        self,
        *,
        include_cash: bool = True,
        cash_return: float = 0.0,
        turnover_cost_weight: float = 0.0,
        fee_rate: float = 0.0,
        turnover_exclude_cash: bool = False,
        drawdown_weight: float = 0.0,
        cvar_weight: float = 0.0,
        cvar_alpha: float = 0.1,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.include_cash = include_cash
        self.cash_return = cash_return
        self.turnover_cost_weight = turnover_cost_weight
        self.fee_rate = fee_rate
        self.turnover_exclude_cash = turnover_exclude_cash
        self.drawdown_weight = drawdown_weight
        self.cvar_weight = cvar_weight
        self.cvar_alpha = cvar_alpha
        self.eps = eps

    def _crypto_weights(self, weights: torch.Tensor) -> torch.Tensor:
        if self.include_cash and self.turnover_exclude_cash:
            crypto, _ = split_weights(weights, include_cash=True)
            return crypto
        return weights

    def _turnover(self, weights: torch.Tensor, prev_weights: torch.Tensor) -> torch.Tensor:
        cur = self._crypto_weights(weights)
        prev = self._crypto_weights(prev_weights)
        return (cur - prev).abs().sum(dim=-1)

    def _max_drawdown(self, port_ret: torch.Tensor) -> torch.Tensor:
        wealth = torch.cumprod(1.0 + port_ret, dim=0)
        peak = torch.cummax(wealth, dim=0).values
        drawdown = (peak - wealth) / peak.clamp(min=1e-8)
        return drawdown.max()

    def _cvar_loss(self, port_ret: torch.Tensor) -> torch.Tensor:
        alpha = float(max(self.eps, min(self.cvar_alpha, 1.0)))
        n_tail = max(1, int(round(alpha * port_ret.numel())))
        sorted_ret, _ = torch.sort(port_ret)
        return -sorted_ret[:n_tail].mean()

    def forward(
        self,
        weights: torch.Tensor,
        returns: torch.Tensor,
        prev_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        port_ret = portfolio_return(
            weights,
            returns,
            include_cash=self.include_cash,
            cash_return=self.cash_return,
        )
        if self.turnover_cost_weight > 0.0 and prev_weights is not None and self.fee_rate > 0.0:
            turnover = self._turnover(weights, prev_weights)
            port_ret = port_ret - self.fee_rate * turnover

        downside = torch.clamp(-port_ret, min=0.0)
        downside_dev = torch.sqrt((downside**2).mean() + self.eps)
        sortino = port_ret.mean() / downside_dev
        loss = -sortino

        if self.drawdown_weight > 0.0 and port_ret.numel() >= 2:
            loss = loss + self.drawdown_weight * self._max_drawdown(port_ret)

        if self.cvar_weight > 0.0:
            loss = loss + self.cvar_weight * self._cvar_loss(port_ret)

        if self.turnover_cost_weight > 0.0 and prev_weights is not None:
            turnover = self._turnover(weights, prev_weights).mean()
            loss = loss + self.turnover_cost_weight * turnover
        return loss
