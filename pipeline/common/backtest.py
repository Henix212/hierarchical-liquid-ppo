"""OOS hierarchical backtest with transaction costs + slippage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from pipeline.common.lnn.inference import BTC_COL
from pipeline.common.ppo.checkpoint_io import load_ppo
from pipeline.common.ppo.env import HierarchicalPortfolioEnv
from shared.costs import CostModel
from shared.splits import SplitSpec
from shared.utils import ensure_dir, setup_logger


def _weight_keys(panel_columns) -> list[str]:
    keys: list[str] = []
    for c in panel_columns:
        if str(c) == BTC_COL:
            keys.append("w_btc")
        else:
            keys.append(f"w_{c}")
    return keys


def run_oos_backtest(
    returns_panel: pd.DataFrame,
    policy_path: Path,
    vecnorm_path: Path | None,
    split_spec: SplitSpec,
    *,
    initial_capital: float,
    rebalance_days: int,
    cost_model: CostModel,
    output_dir: Path,
    split: str = "test",
    include_meta_cash: bool = False,
    cash_return: float = 0.0,
    safe_sleeve_returns: pd.Series | None = None,
    regime_short: int = 7,
    regime_long: int = 30,
    reward_type: str = "sortino",
    sortino_window: int = 8,
    action_ema_alpha: float = 1.0,
    max_turnover_l1: float = 0.0,
    max_cash_delta: float = 0.0,
) -> dict[str, Any]:
    output_dir = ensure_dir(output_dir)
    logger = setup_logger("oos_backtest", output_dir / "backtest.log")

    def _thunk():
        return HierarchicalPortfolioEnv(
            returns_panel,
            split_spec=split_spec,
            split=split,
            initial_capital=initial_capital,
            rebalance_days=rebalance_days,
            cost_model=cost_model,
            apply_costs=True,
            include_meta_cash=include_meta_cash,
            cash_return=cash_return,
            safe_sleeve_returns=safe_sleeve_returns,
            drawdown_penalty=0.25,
            regime_short=regime_short,
            regime_long=regime_long,
            reward_type=reward_type,
            sortino_window=sortino_window,
            action_ema_alpha=action_ema_alpha,
            max_turnover_l1=max_turnover_l1,
            max_cash_delta=max_cash_delta,
        )

    env = DummyVecEnv([_thunk])
    if vecnorm_path is not None and Path(vecnorm_path).exists():
        env = VecNormalize.load(str(vecnorm_path), env)
        env.training = False
        env.norm_reward = False

    model = load_ppo(policy_path, env=env)

    obs = env.reset()
    records: list[dict[str, Any]] = []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(action)
        info = infos[0]
        weights = info["weights"]
        wkeys = _weight_keys(returns_panel.columns)
        row = {
            "date": info.get("date"),
            "wealth": info.get("wealth"),
            "week_return": info.get("week_return"),
            "turnover": info.get("turnover"),
            "rebalance_cost": info.get("rebalance_cost"),
            "reward": float(rewards[0]),
        }
        for i, key in enumerate(wkeys):
            row[key] = float(weights[i])
        if include_meta_cash:
            row["w_cash"] = float(weights[-1])
        records.append(row)
        done = bool(dones[0])

    history = pd.DataFrame(records)
    if "date" in history.columns:
        history["date"] = pd.to_datetime(history["date"])
        history = history.set_index("date")
    history.to_csv(output_dir / "weekly_history.csv")

    daily_panel = returns_panel.copy()
    start, end = split_spec.window(split)
    daily_panel = daily_panel.loc[(daily_panel.index >= start) & (daily_panel.index <= end)]

    safe_aligned: pd.Series | None = None
    if include_meta_cash and safe_sleeve_returns is not None:
        safe_aligned = (
            pd.Series(safe_sleeve_returns, dtype=float)
            .sort_index()
            .reindex(daily_panel.index)
            .fillna(0.0)
        )

    wkeys = _weight_keys(daily_panel.columns)
    n_panel = len(daily_panel.columns)
    n_sleeves = n_panel + (1 if include_meta_cash else 0)
    weights = np.full(n_sleeves, 1.0 / n_sleeves)
    wealth = initial_capital
    hist_idx = 0
    week_dates = list(history.index) if len(history) else []
    daily_rows = []

    for dt, row in daily_panel.iterrows():
        if hist_idx < len(week_dates) and dt.date() >= week_dates[hist_idx].date():
            sleeve_w = history.iloc[hist_idx][wkeys].to_numpy(dtype=np.float64)
            if include_meta_cash:
                cash_w = float(history.iloc[hist_idx]["w_cash"])
                weights = np.concatenate([sleeve_w, np.array([cash_w])])
            else:
                weights = sleeve_w
            cost = float(history.iloc[hist_idx]["rebalance_cost"])
            wealth *= 1.0 - cost
            hist_idx += 1

        panel_ret = row.to_numpy(dtype=np.float64)
        if include_meta_cash:
            if safe_aligned is not None:
                r_safe = float(safe_aligned.loc[dt])
            else:
                r_safe = cash_return
            sleeve_rets = np.concatenate([panel_ret, np.array([r_safe])])
        else:
            sleeve_rets = panel_ret
        day_ret = float(np.dot(weights, sleeve_rets))
        wealth *= 1.0 + day_ret
        # Drift weights with sleeve returns.
        values = weights * (1.0 + sleeve_rets)
        total = float(values.sum())
        if total > 1e-12:
            weights = values / total
        rec = {"date": dt, "wealth": wealth, "return": day_ret}
        for i, key in enumerate(wkeys):
            rec[key] = float(weights[i])
        if include_meta_cash:
            rec["w_cash"] = float(weights[-1])
        daily_rows.append(rec)

    daily = pd.DataFrame(daily_rows).set_index("date")
    daily.to_csv(output_dir / "daily_history.csv")

    summary = {
        "split": split,
        "initial_capital": initial_capital,
        "final_wealth": float(daily["wealth"].iloc[-1]) if len(daily) else initial_capital,
        "total_return": float(daily["wealth"].iloc[-1] / initial_capital - 1.0) if len(daily) else 0.0,
        "avg_weekly_turnover": float(history["turnover"].mean()) if len(history) else 0.0,
        "cumulative_rebalance_cost": float(history["rebalance_cost"].sum()) if len(history) else 0.0,
        "n_weeks": int(len(history)),
        "n_days": int(len(daily)),
        "include_meta_cash": include_meta_cash,
        "avg_meta_cash": float(history["w_cash"].mean()) if include_meta_cash and "w_cash" in history else 0.0,
        "avg_btc": float(history["w_btc"].mean()) if "w_btc" in history.columns else 0.0,
        "safe_sleeve": "ew_stables" if safe_aligned is not None else "cash",
        "cost_model": {
            "fee_bps": cost_model.fee_bps,
            "half_spread_bps": cost_model.half_spread_bps,
            "impact_coef": cost_model.impact_coef,
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("OOS backtest done | final_wealth=%.2f", summary["final_wealth"])
    return summary
