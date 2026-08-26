"""Gymnasium env: weekly PPO capital allocation over frozen LNN cluster returns.

Implements nested dollar flow:
  - PPO action = simplex weights over K clusters (+ optional meta-cash)
  - Between rebalances, each cluster's dollar value compounds with daily LNN returns
  - Meta-cash sleeve earns cash_return each day
  - No daily renormalization across sleeves
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from shared.costs import CostModel
from shared.portfolio import numpy_softmax, turnover_l1
from shared.splits import SplitSpec, slice_by_split


def _rolling_stats(returns: np.ndarray, window: int) -> tuple[float, float, float]:
    if len(returns) < 2:
        return 0.0, 0.0, 0.0
    w = returns[-window:]
    cum = float(np.prod(1.0 + w) - 1.0)
    vol = float(np.std(w))
    wealth = np.cumprod(1.0 + w)
    peak = np.maximum.accumulate(wealth)
    dd = float(np.max((peak - wealth) / np.maximum(peak, 1e-8)))
    return cum, vol, dd


def _rolling_sortino(returns: np.ndarray, window: int, periods_per_year: float = 52.0) -> float:
    """Annualized Sortino on the last `window` period returns (weekly → √52)."""
    if len(returns) < 2:
        return 0.0
    w = np.asarray(returns[-window:], dtype=np.float64)
    downside = np.minimum(w, 0.0)
    ddev = float(np.sqrt(np.mean(downside**2)))
    if ddev < 1e-12:
        return 0.0
    return float(np.sqrt(periods_per_year) * np.mean(w) / ddev)


def _cum_return(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    return float(np.prod(1.0 + returns) - 1.0)


def _path_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    wealth = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(wealth)
    return float(np.max((peak - wealth) / np.maximum(peak, 1e-8)))


def _current_wealth_dd(wealth_hist: list[float]) -> float:
    """Current drawdown from the episode peak (keeps stress signal on in long bears)."""
    if not wealth_hist:
        return 0.0
    w = np.asarray(wealth_hist, dtype=np.float64)
    peak = float(np.max(w))
    if peak <= 1e-12:
        return 0.0
    return float((peak - w[-1]) / peak)


def _renorm_simplex(w: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
    s = float(w.sum())
    if s <= 1e-12:
        return np.full_like(w, 1.0 / len(w))
    return w / s


def _project_weights(
    prev: np.ndarray,
    target: np.ndarray,
    *,
    action_ema_alpha: float,
    max_turnover_l1: float,
    max_cash_delta: float,
    include_meta_cash: bool,
) -> np.ndarray:
    """Blend / clip target weights so weekly moves stay implementable."""
    prev = np.asarray(prev, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    alpha = float(np.clip(action_ema_alpha, 0.0, 1.0))
    w = _renorm_simplex((1.0 - alpha) * prev + alpha * target) if alpha < 1.0 else target.copy()

    if include_meta_cash and max_cash_delta > 0.0 and len(w) >= 2:
        cash_p = float(prev[-1])
        cash_t = float(w[-1])
        cash_new = cash_p + float(np.clip(cash_t - cash_p, -max_cash_delta, max_cash_delta))
        cash_new = float(np.clip(cash_new, 0.0, 1.0))
        risk = w[:-1]
        risk_sum = float(risk.sum())
        remain = 1.0 - cash_new
        if risk_sum > 1e-12:
            risk = risk / risk_sum * remain
        else:
            risk = np.full(len(risk), remain / max(len(risk), 1), dtype=np.float64)
        w = np.concatenate([risk, np.asarray([cash_new])])

    if max_turnover_l1 > 0.0:
        delta = w - prev
        l1 = float(np.abs(delta).sum())
        if l1 > max_turnover_l1 + 1e-12:
            w = prev + delta * (max_turnover_l1 / l1)
            w = _renorm_simplex(w)

    return w


def _sleeve_regime(
    col: np.ndarray, *, short: int, long: int
) -> tuple[float, float, float, float]:
    """Causal sleeve stats from past daily returns only."""
    if len(col) == 0:
        return 0.0, 0.0, 0.0, 0.0
    short_w = col[-min(short, len(col)) :]
    long_w = col[-min(long, len(col)) :]
    mom_short = _cum_return(short_w)
    mom_long = _cum_return(long_w)
    vol_long = float(np.std(long_w)) if len(long_w) else 0.0
    dd_long = _path_drawdown(long_w)
    return mom_short, mom_long, vol_long, dd_long


class HierarchicalPortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        cluster_returns: pd.DataFrame,
        *,
        split_spec: SplitSpec,
        split: str = "train",
        initial_capital: float = 10_000.0,
        rebalance_days: int = 7,
        lookback: int = 30,
        cost_model: CostModel | None = None,
        apply_costs: bool = False,
        reward_scale: float = 1.0,
        include_meta_cash: bool = False,
        cash_return: float = 0.0,
        safe_sleeve_returns: pd.Series | None = None,
        drawdown_penalty: float = 0.1,
        stress_cash_bonus: float = 0.0,
        stress_dd_threshold: float = 0.0,
        stress_risk_penalty: float = 0.0,
        turnover_penalty: float = 0.0,
        turnover_exclude_cash: bool = False,
        turnover_penalty_in_stress: bool = True,
        action_ema_alpha: float = 1.0,
        max_turnover_l1: float = 0.0,
        max_cash_delta: float = 0.0,
        reward_type: str = "sortino",
        sortino_window: int = 8,
        regime_short: int = 7,
        regime_long: int = 30,
    ) -> None:
        super().__init__()
        full = cluster_returns.sort_index()
        self.panel = slice_by_split(full, split_spec, split) if split != "all" else full
        if len(self.panel) < lookback + rebalance_days + 2:
            raise ValueError(f"Insufficient rows for split={split}: {len(self.panel)}")

        self.split = split
        self.initial_capital = float(initial_capital)
        self.rebalance_days = int(rebalance_days)
        self.lookback = int(lookback)
        self.cost_model = cost_model or CostModel()
        self.apply_costs = bool(apply_costs)
        self.reward_scale = float(reward_scale)
        self.include_meta_cash = bool(include_meta_cash)
        self.cash_return = float(cash_return)
        # Optional daily safe-sleeve returns (e.g. EW stables) aligned to panel dates.
        if safe_sleeve_returns is not None:
            safe = (
                pd.Series(safe_sleeve_returns, dtype=np.float64)
                .sort_index()
                .reindex(self.panel.index)
                .fillna(0.0)
            )
            self.safe_returns = safe.to_numpy(dtype=np.float64)
        else:
            self.safe_returns = None
        self.drawdown_penalty = float(drawdown_penalty)
        # Asymmetric stress: bonus for cash, penalty for staying invested when DD high.
        self.stress_cash_bonus = float(stress_cash_bonus)
        self.stress_dd_threshold = float(max(0.0, stress_dd_threshold))
        self.stress_risk_penalty = float(max(0.0, stress_risk_penalty))
        self.turnover_penalty = float(turnover_penalty)
        self.turnover_exclude_cash = bool(turnover_exclude_cash)
        # When False, turnover reward penalty is zeroed while in stress (path DD).
        self.turnover_penalty_in_stress = bool(turnover_penalty_in_stress)
        self.action_ema_alpha = float(action_ema_alpha)
        self.max_turnover_l1 = float(max(0.0, max_turnover_l1))
        self.max_cash_delta = float(max(0.0, max_cash_delta))
        self.reward_type = str(reward_type).lower()
        self.sortino_window = int(max(2, sortino_window))
        self.regime_short = int(max(1, regime_short))
        self.regime_long = int(max(self.regime_short, regime_long))

        self.cluster_ids = list(self.panel.columns)
        self.n_clusters = len(self.cluster_ids)
        self.n_actions = self.n_clusters + (1 if self.include_meta_cash else 0)
        self.returns = self.panel.to_numpy(dtype=np.float64)
        self.dates = self.panel.index

        # Obs: 6 regime feats/cluster + portfolio (+ path_dd) + optional cash.
        obs_dim = self.n_clusters * 6 + 5 + (1 if self.include_meta_cash else 0)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-5.0, high=5.0, shape=(self.n_actions,), dtype=np.float32
        )

        self._day = self.lookback
        self._sleeve_values = np.full(self.n_actions, self.initial_capital / self.n_actions)
        self._weights = np.full(self.n_actions, 1.0 / self.n_actions)
        self._wealth_hist: list[float] = []
        self._port_rets: list[float] = []

    @property
    def wealth(self) -> float:
        return float(self._sleeve_values.sum())

    def _obs(self) -> np.ndarray:
        # Strictly causal: only returns before current decision day.
        hist = self.returns[max(0, self._day - self.regime_long) : self._day]
        mom_s = np.zeros(self.n_clusters, dtype=np.float64)
        mom_l = np.zeros(self.n_clusters, dtype=np.float64)
        vol_l = np.zeros(self.n_clusters, dtype=np.float64)
        dd_l = np.zeros(self.n_clusters, dtype=np.float64)
        for j in range(self.n_clusters):
            col = hist[:, j] if len(hist) else np.asarray([], dtype=np.float64)
            mom_s[j], mom_l[j], vol_l[j], dd_l[j] = _sleeve_regime(
                col, short=self.regime_short, long=self.regime_long
            )
        mean_s = float(np.mean(mom_s)) if self.n_clusters else 0.0
        mean_l = float(np.mean(mom_l)) if self.n_clusters else 0.0

        feats: list[float] = []
        for j in range(self.n_clusters):
            feats.extend(
                [
                    float(mom_s[j]),
                    float(mom_l[j]),
                    float(vol_l[j]),
                    float(dd_l[j]),
                    float(mom_s[j] - mean_s),
                    float(mom_l[j] - mean_l),
                ]
            )
        rets = np.asarray(self._port_rets, dtype=np.float64)
        cum, vol, dd = _rolling_stats(rets, min(self.lookback, max(len(rets), 1)))
        path_dd = _current_wealth_dd(self._wealth_hist)
        feats.extend(
            [self.wealth / self.initial_capital - 1.0, cum, vol, dd, path_dd]
        )
        if self.include_meta_cash:
            feats.append(float(self._weights[-1]))
        return np.asarray(feats, dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._day = self.lookback
        self._sleeve_values = np.full(
            self.n_actions, self.initial_capital / self.n_actions, dtype=np.float64
        )
        self._weights = np.full(self.n_actions, 1.0 / self.n_actions, dtype=np.float64)
        self._wealth_hist = [self.initial_capital]
        self._port_rets = []
        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape[0] != self.n_actions:
            raise ValueError(f"Expected action dim {self.n_actions}, got {action.shape[0]}")
        target = numpy_softmax(action)
        target = _project_weights(
            self._weights,
            target,
            action_ema_alpha=self.action_ema_alpha,
            max_turnover_l1=self.max_turnover_l1,
            max_cash_delta=self.max_cash_delta,
            include_meta_cash=self.include_meta_cash,
        )
        total_before = self.wealth

        # Full turnover for monetary costs; optional cluster-only turnover for reward penalty.
        turnover = turnover_l1(target, self._weights)
        if (
            self.turnover_exclude_cash
            and self.include_meta_cash
            and self.n_clusters > 0
        ):
            penalty_turnover = turnover_l1(
                target[: self.n_clusters], self._weights[: self.n_clusters]
            )
        else:
            penalty_turnover = turnover

        rebalance_cost = 0.0
        if self.apply_costs:
            rebalance_cost = self.cost_model.base_rate * turnover

        total_after_cost = total_before * (1.0 - rebalance_cost)
        self._sleeve_values = target * total_after_cost
        self._weights = target.copy()

        week_start_wealth = total_after_cost
        days_advanced = 0
        for _ in range(self.rebalance_days):
            if self._day >= len(self.returns):
                break
            day_ret = self.returns[self._day]
            # Compound cluster sleeves with LNN returns; safe sleeve with stables or cash_return.
            cluster_vals = self._sleeve_values[: self.n_clusters] * (1.0 + day_ret)
            if self.include_meta_cash:
                if self.safe_returns is not None:
                    r_safe = float(self.safe_returns[self._day])
                else:
                    r_safe = self.cash_return
                cash_val = self._sleeve_values[-1] * (1.0 + r_safe)
                self._sleeve_values = np.concatenate([cluster_vals, np.array([cash_val])])
            else:
                self._sleeve_values = cluster_vals

            total = self.wealth
            if total > 0:
                self._weights = self._sleeve_values / total
            self._wealth_hist.append(total)
            self._day += 1
            days_advanced += 1

        week_end_wealth = self.wealth
        week_return = week_end_wealth / max(week_start_wealth, 1e-12) - 1.0
        self._port_rets.append(week_return)

        rets = np.asarray(self._port_rets, dtype=np.float64)
        _, _, rolling_dd = _rolling_stats(rets, min(len(rets), 8))
        path_dd = _current_wealth_dd(self._wealth_hist)
        # Stress uses episode path DD so the signal stays on through a long bear.
        stress_dd = path_dd
        in_stress = stress_dd >= self.stress_dd_threshold
        cash_w = float(self._weights[-1]) if self.include_meta_cash else 0.0
        cash_bonus = 0.0
        risk_penalty = 0.0
        if in_stress:
            if self.stress_cash_bonus > 0.0:
                cash_bonus = self.stress_cash_bonus * cash_w * stress_dd
            if self.stress_risk_penalty > 0.0:
                risk_penalty = self.stress_risk_penalty * (1.0 - cash_w) * stress_dd

        to_pen = self.turnover_penalty * penalty_turnover
        if in_stress and not self.turnover_penalty_in_stress:
            to_pen = 0.0

        if self.reward_type == "sortino":
            core = _rolling_sortino(rets, min(len(rets), self.sortino_window))
            core = core - self.drawdown_penalty * path_dd
        else:
            # Legacy: raw week return minus drawdown penalty.
            core = week_return - self.drawdown_penalty * path_dd
        reward = float(core + cash_bonus - risk_penalty - to_pen) * self.reward_scale

        terminated = self._day >= len(self.returns) - 1
        truncated = False
        info = {
            "wealth": week_end_wealth,
            "week_return": week_return,
            "turnover": turnover,
            "penalty_turnover": penalty_turnover,
            "rebalance_cost": rebalance_cost,
            "days_advanced": days_advanced,
            "weights": self._weights.copy(),
            "include_meta_cash": self.include_meta_cash,
            "reward_type": self.reward_type,
            "path_dd": path_dd,
            "rolling_dd": rolling_dd,
            "date": str(self.dates[min(self._day - 1, len(self.dates) - 1)].date()),
        }
        return self._obs(), reward, terminated, truncated, info
