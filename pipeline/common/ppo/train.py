"""Train PPO meta-allocator on frozen LNN cluster-return panels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from pipeline.common.ppo.env import HierarchicalPortfolioEnv
from shared.costs import CostModel
from shared.splits import SplitSpec
from shared.utils import ensure_dir, set_seed, setup_logger


def _make_env(
    panel,
    split_spec: SplitSpec,
    split: str,
    initial_capital: float,
    rebalance_days: int,
    cost_model: CostModel,
    apply_costs: bool,
    include_meta_cash: bool,
    cash_return: float,
    drawdown_penalty: float,
    stress_cash_bonus: float,
    stress_dd_threshold: float,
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
    safe_sleeve_returns=None,
):
    def _thunk():
        env = HierarchicalPortfolioEnv(
            panel,
            split_spec=split_spec,
            split=split,
            initial_capital=initial_capital,
            rebalance_days=rebalance_days,
            cost_model=cost_model,
            apply_costs=apply_costs,
            include_meta_cash=include_meta_cash,
            cash_return=cash_return,
            safe_sleeve_returns=safe_sleeve_returns,
            drawdown_penalty=drawdown_penalty,
            stress_cash_bonus=stress_cash_bonus,
            stress_dd_threshold=stress_dd_threshold,
            stress_risk_penalty=stress_risk_penalty,
            turnover_penalty=turnover_penalty,
            turnover_exclude_cash=turnover_exclude_cash,
            turnover_penalty_in_stress=turnover_penalty_in_stress,
            action_ema_alpha=action_ema_alpha,
            max_turnover_l1=max_turnover_l1,
            max_cash_delta=max_cash_delta,
            reward_type=reward_type,
            sortino_window=sortino_window,
            regime_short=regime_short,
            regime_long=regime_long,
        )
        return Monitor(env)

    return _thunk


def train_ppo(
    returns_panel,
    split_spec: SplitSpec,
    output_dir: Path,
    config: dict[str, Any],
    *,
    apply_costs: bool,
    cost_model: CostModel,
    safe_sleeve_returns=None,
) -> Path:
    set_seed(int(config.get("seed", 42)))
    output_dir = ensure_dir(output_dir)
    logger = setup_logger("ppo_train", output_dir / "train.log")

    initial_capital = float(config.get("initial_capital", 10_000.0))
    rebalance_days = int(config.get("rebalance_days", 7))
    include_meta_cash = bool(config.get("include_meta_cash", False))
    cash_return = float(config.get("cash_return", 0.0))
    drawdown_penalty = float(config.get("drawdown_penalty", 0.1))
    stress_cash_bonus = float(config.get("stress_cash_bonus", 0.0))
    stress_dd_threshold = float(config.get("stress_dd_threshold", 0.0))
    stress_risk_penalty = float(config.get("stress_risk_penalty", 0.0))
    turnover_penalty = float(config.get("turnover_penalty", 0.0))
    turnover_exclude_cash = bool(config.get("turnover_exclude_cash", False))
    turnover_penalty_in_stress = bool(config.get("turnover_penalty_in_stress", True))
    action_ema_alpha = float(config.get("action_ema_alpha", 1.0))
    max_turnover_l1 = float(config.get("max_turnover_l1", 0.0))
    max_cash_delta = float(config.get("max_cash_delta", 0.0))
    reward_type = str(config.get("reward_type", "sortino"))
    sortino_window = int(config.get("sortino_window", 8))
    regime_short = int(config.get("regime_short", 7))
    regime_long = int(config.get("regime_long", 30))
    safe_sleeve = str(config.get("safe_sleeve", "cash")).lower()

    env_kwargs = dict(
        initial_capital=initial_capital,
        rebalance_days=rebalance_days,
        cost_model=cost_model,
        apply_costs=apply_costs,
        include_meta_cash=include_meta_cash,
        cash_return=cash_return,
        drawdown_penalty=drawdown_penalty,
        stress_cash_bonus=stress_cash_bonus,
        stress_dd_threshold=stress_dd_threshold,
        stress_risk_penalty=stress_risk_penalty,
        turnover_penalty=turnover_penalty,
        turnover_exclude_cash=turnover_exclude_cash,
        turnover_penalty_in_stress=turnover_penalty_in_stress,
        action_ema_alpha=action_ema_alpha,
        max_turnover_l1=max_turnover_l1,
        max_cash_delta=max_cash_delta,
        reward_type=reward_type,
        sortino_window=sortino_window,
        regime_short=regime_short,
        regime_long=regime_long,
        safe_sleeve_returns=safe_sleeve_returns,
    )

    train_env = DummyVecEnv(
        [_make_env(returns_panel, split_spec, "train", **env_kwargs)]
    )
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = DummyVecEnv(
        [_make_env(returns_panel, split_spec, "val", **env_kwargs)]
    )
    eval_env = VecNormalize(eval_env, training=False, norm_obs=True, norm_reward=False)

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=float(config.get("learning_rate", 3e-4)),
        n_steps=int(config.get("n_steps", 512)),
        batch_size=int(config.get("batch_size", 64)),
        gamma=float(config.get("gamma", 0.99)),
        ent_coef=float(config.get("ent_coef", 0.01)),
        verbose=0,
        seed=int(config.get("seed", 42)),
        policy_kwargs={"net_arch": list(config.get("policy_net_arch", [128, 128]))},
    )

    best_dir = ensure_dir(output_dir / "best")
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(output_dir / "eval_logs"),
        eval_freq=int(config.get("eval_freq", 2000)),
        deterministic=True,
        render=False,
    )

    timesteps = int(config.get("total_timesteps", 50_000))
    logger.info(
        "Training PPO for %d timesteps | apply_costs=%s | meta_cash=%s | safe_sleeve=%s | reward=%s",
        timesteps,
        apply_costs,
        include_meta_cash,
        safe_sleeve,
        reward_type,
    )
    model.learn(total_timesteps=timesteps, callback=eval_cb)

    final_path = output_dir / "ppo_policy.zip"
    model.save(str(final_path))
    train_env.save(str(output_dir / "vecnormalize.pkl"))

    best_zip = best_dir / "best_model.zip"
    saved = best_zip if best_zip.exists() else final_path
    meta = {
        "policy_path": str(saved),
        "vecnormalize_path": str(output_dir / "vecnormalize.pkl"),
        "apply_costs": apply_costs,
        "total_timesteps": timesteps,
        "initial_capital": initial_capital,
        "rebalance_days": rebalance_days,
        "include_meta_cash": include_meta_cash,
        "cash_return": cash_return,
        "safe_sleeve": safe_sleeve,
        "drawdown_penalty": drawdown_penalty,
        "stress_cash_bonus": stress_cash_bonus,
        "stress_dd_threshold": stress_dd_threshold,
        "stress_risk_penalty": stress_risk_penalty,
        "turnover_penalty": turnover_penalty,
        "turnover_exclude_cash": turnover_exclude_cash,
        "turnover_penalty_in_stress": turnover_penalty_in_stress,
        "action_ema_alpha": action_ema_alpha,
        "max_turnover_l1": max_turnover_l1,
        "max_cash_delta": max_cash_delta,
        "reward_type": reward_type,
        "sortino_window": sortino_window,
        "regime_short": regime_short,
        "regime_long": regime_long,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Saved PPO policy to %s", saved)
    return Path(saved)
