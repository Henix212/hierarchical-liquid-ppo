"""Train a per-cluster Liquid Network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from pipeline.common.lnn.dataset import ClusterLoaders, build_cluster_dataloaders, save_scaler
from pipeline.common.lnn.losses import PortfolioLoss
from pipeline.common.lnn.model import build_allocator, normalize_encoder_type
from pipeline.common.lnn.param_count import layer_sizes_for
from shared.portfolio import portfolio_return, sequential_prev_weights, softmax_weights
from shared.splits import SplitSpec
from shared.utils import ensure_dir, set_seed, setup_logger


@torch.no_grad()
def _val_sortino(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    include_cash: bool,
    cash_return: float,
    eps: float = 1e-8,
) -> float:
    model.eval()
    rets: list[torch.Tensor] = []
    for batch in loader:
        x_seq, fwd = batch[0], batch[1]
        weights = softmax_weights(model(x_seq.to(device)))
        port = portfolio_return(
            weights, fwd.to(device), include_cash=include_cash, cash_return=cash_return
        )
        rets.append(port.detach().cpu())
    port_ret = torch.cat(rets)
    downside = torch.clamp(-port_ret, min=0.0)
    downside_dev = torch.sqrt((downside**2).mean() + eps)
    return float((port_ret.mean() / downside_dev).item())


def train_lnn_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    include_cash: bool,
    cash_return: float,
    turnover_cost_weight: float,
    fee_rate: float,
    lr: float,
    epochs: int,
    patience: int,
    checkpoint_path: Path,
    device: torch.device,
    logger=None,
    turnover_exclude_cash: bool = False,
    drawdown_weight: float = 0.0,
    cvar_weight: float = 0.0,
    cvar_alpha: float = 0.1,
) -> torch.nn.Module:
    criterion = PortfolioLoss(
        include_cash=include_cash,
        cash_return=cash_return,
        turnover_cost_weight=turnover_cost_weight,
        fee_rate=fee_rate,
        turnover_exclude_cash=turnover_exclude_cash,
        drawdown_weight=drawdown_weight,
        cvar_weight=cvar_weight,
        cvar_alpha=cvar_alpha,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best = float("-inf")
    bad = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        n = 0
        prev_carry: torch.Tensor | None = None
        for batch in train_loader:
            x_seq, fwd = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad()
            weights = softmax_weights(model(x_seq))
            prev, prev_carry = sequential_prev_weights(
                weights,
                fwd,
                prev_carry,
                include_cash=include_cash,
                cash_return=cash_return,
            )
            loss = criterion(weights, fwd, prev)
            loss.backward()
            optimizer.step()
            total += loss.item() * x_seq.size(0)
            n += x_seq.size(0)

        val_sortino = _val_sortino(
            model, val_loader, device, include_cash, cash_return
        )
        if logger:
            logger.info(
                "epoch %03d train_loss=%.4f val_sortino=%.4f",
                epoch,
                total / max(n, 1),
                val_sortino,
            )
        if val_sortino > best:
            best = val_sortino
            bad = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            bad += 1
            if bad >= patience:
                if logger:
                    logger.info("early stop")
                break

    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    return model


def train_cluster_lnn(
    cluster_id: int,
    assets: list[str],
    split_spec: SplitSpec,
    output_dir: Path,
    config: dict[str, Any],
    *,
    cost_aware: bool = False,
    turnover_penalty_only: bool = False,
) -> dict[str, Any]:
    set_seed(int(config.get("seed", 42)) + int(cluster_id))
    # One subdirectory per cluster so scalers/checkpoints never collide.
    output_dir = ensure_dir(Path(output_dir) / str(cluster_id))
    logger = setup_logger(f"lnn.cluster_{cluster_id}", output_dir / "train.log")

    seq_len = int(config.get("seq_len", 24))
    batch_size = int(config.get("batch_size", 64))
    include_cash = bool(config.get("include_cash", True))
    cash_return = float(config.get("cash_return", 0.0))
    device = torch.device(config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))

    loaders: ClusterLoaders = build_cluster_dataloaders(
        assets,
        split_spec,
        seq_len=seq_len,
        batch_size=batch_size,
        include_cash=include_cash,
    )
    save_scaler(loaders.scaler, output_dir / "scaler.pkl")

    encoder_type = normalize_encoder_type(
        str(config.get("encoder_type", config.get("cell_type", "cfc")))
    )
    layer_sizes = layer_sizes_for(
        encoder_type,
        list(config["layer_sizes"]) if config.get("layer_sizes") is not None else None,
    )
    model = build_allocator(
        encoder_type,
        input_dim=loaders.input_dim,
        layer_sizes=layer_sizes,
        output_dim=loaders.output_dim,
        pooling=str(config.get("pooling", "mean")),
    ).to(device)

    fee_bps = float(config.get("fee_bps", 15.0))
    fee_rate = fee_bps / 10_000.0 if cost_aware else 0.0
    # turnover_penalty_only: activate turnover regularization without monetary cost (Models C/D).
    use_turnover = cost_aware or turnover_penalty_only
    turnover_weight = float(config.get("turnover_cost_weight", 0.1)) if use_turnover else 0.0
    turnover_exclude_cash = bool(config.get("turnover_exclude_cash", False)) if use_turnover else False
    drawdown_weight = float(config.get("drawdown_weight", 0.0))
    cvar_weight = float(config.get("cvar_weight", 0.0)) if cost_aware else 0.0
    cvar_alpha = float(config.get("cvar_alpha", 0.1))

    ckpt = output_dir / f"{cluster_id}.pt"
    train_lnn_model(
        model,
        loaders.train_loader,
        loaders.val_loader,
        include_cash=include_cash,
        cash_return=cash_return,
        turnover_cost_weight=turnover_weight,
        fee_rate=fee_rate,
        lr=float(config.get("lr", 1e-3)),
        epochs=int(config.get("epochs", 40)),
        patience=int(config.get("patience", 8)),
        checkpoint_path=ckpt,
        device=device,
        logger=logger,
        turnover_exclude_cash=turnover_exclude_cash,
        drawdown_weight=drawdown_weight,
        cvar_weight=cvar_weight,
        cvar_alpha=cvar_alpha,
    )

    meta = {
        "cluster_id": cluster_id,
        "assets": assets,
        "feature_names": loaders.feature_names,
        "input_dim": loaders.input_dim,
        "output_dim": loaders.output_dim,
        "include_cash": include_cash,
        "cash_return": cash_return,
        "seq_len": seq_len,
        "layer_sizes": layer_sizes,
        "cell_type": encoder_type if encoder_type in {"cfc", "ltc"} else str(
            config.get("cell_type", "cfc")
        ),
        "encoder_type": encoder_type,
        "pooling": str(config.get("pooling", "mean")),
        "cost_aware": cost_aware,
        "checkpoint": str(ckpt),
        "n_train": len(loaders.dates_train),
        "n_val": len(loaders.dates_val),
    }
    import json

    (output_dir / f"{cluster_id}_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    logger.info("saved %s", ckpt)
    return meta
