"""Dataset construction for per-cluster LNN training with dated splits + embargo."""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from pipeline.common.lnn.features import build_cluster_feature_panel, flatten_features
from shared.data_loaders import compute_forward_returns, load_prices, load_volumes
from shared.portfolio import n_portfolio_positions
from shared.splits import SplitSpec


@dataclass
class ClusterPanel:
    features: pd.DataFrame
    forward_returns: pd.DataFrame
    assets: list[str]
    feature_names: list[str]


@dataclass
class ClusterLoaders:
    train_loader: DataLoader
    val_loader: DataLoader
    scaler: StandardScaler
    input_dim: int
    output_dim: int
    assets: list[str]
    feature_names: list[str]
    dates_train: pd.DatetimeIndex
    dates_val: pd.DatetimeIndex


class ClusterPortfolioDataset(Dataset):
    def __init__(
        self,
        x_seq: np.ndarray,
        forward_returns: np.ndarray,
        n_positions: int,
    ) -> None:
        self.x_seq = torch.tensor(x_seq, dtype=torch.float32)
        self.forward_returns = torch.tensor(forward_returns, dtype=torch.float32)
        uniform = torch.full((n_positions,), 1.0 / n_positions, dtype=torch.float32)
        self.prev_weights = uniform.unsqueeze(0).expand(len(x_seq), -1).clone()

    def __len__(self) -> int:
        return len(self.x_seq)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x_seq[index], self.forward_returns[index], self.prev_weights[index]


def prepare_cluster_panel(assets: list[str]) -> ClusterPanel:
    prices = load_prices(assets=assets)
    volumes = load_volumes(assets=assets)
    feature_panel, feature_names = build_cluster_feature_panel(prices, volumes, assets)
    flat = flatten_features(feature_panel, assets, feature_names)
    fwd = compute_forward_returns(prices[assets]).reindex(flat.index)
    panel = pd.concat([flat, fwd], axis=1).dropna()
    return ClusterPanel(
        features=panel[flat.columns],
        forward_returns=panel[assets],
        assets=assets,
        feature_names=feature_names,
    )


def build_sequences(
    features: pd.DataFrame,
    forward_returns: pd.DataFrame,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    x_values = features.to_numpy(dtype=np.float32)
    y_values = forward_returns.to_numpy(dtype=np.float32)
    xs, ys, dates = [], [], []
    for end in range(seq_len, len(features)):
        xs.append(x_values[end - seq_len : end])
        ys.append(y_values[end])
        dates.append(features.index[end])
    if not xs:
        raise ValueError(f"Not enough rows ({len(features)}) for seq_len={seq_len}.")
    return np.stack(xs), np.stack(ys), pd.DatetimeIndex(dates)


def fit_scaler(x_train_seq: np.ndarray) -> StandardScaler:
    n, seq, dim = x_train_seq.shape
    scaler = StandardScaler()
    scaler.fit(x_train_seq.reshape(n * seq, dim))
    return scaler


def transform_sequences(scaler: StandardScaler, x_seq: np.ndarray) -> np.ndarray:
    n, seq, dim = x_seq.shape
    scaled = scaler.transform(x_seq.reshape(n * seq, dim))
    return scaled.reshape(n, seq, dim).astype(np.float32)


def _mask_dates(dates: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    return (dates >= start) & (dates <= end)


def build_cluster_dataloaders(
    assets: list[str],
    split_spec: SplitSpec,
    *,
    seq_len: int = 24,
    batch_size: int = 64,
    include_cash: bool = True,
) -> ClusterLoaders:
    panel = prepare_cluster_panel(assets)
    x_seq, y_seq, dates = build_sequences(panel.features, panel.forward_returns, seq_len)

    train_mask = _mask_dates(dates, split_spec.train_start, split_spec.train_end)
    val_mask = _mask_dates(dates, split_spec.val_start, split_spec.val_end)
    if train_mask.sum() < 10 or val_mask.sum() < 5:
        raise ValueError(
            f"Insufficient sequences for assets={assets[:3]}... "
            f"train={train_mask.sum()} val={val_mask.sum()}"
        )

    x_train, y_train = x_seq[train_mask], y_seq[train_mask]
    x_val, y_val = x_seq[val_mask], y_seq[val_mask]
    scaler = fit_scaler(x_train)
    x_train = transform_sequences(scaler, x_train)
    x_val = transform_sequences(scaler, x_val)

    n_positions = n_portfolio_positions(len(assets), include_cash)
    train_loader = DataLoader(
        ClusterPortfolioDataset(x_train, y_train, n_positions),
        batch_size=batch_size,
        shuffle=False,
    )
    val_loader = DataLoader(
        ClusterPortfolioDataset(x_val, y_val, n_positions),
        batch_size=batch_size,
        shuffle=False,
    )
    return ClusterLoaders(
        train_loader=train_loader,
        val_loader=val_loader,
        scaler=scaler,
        input_dim=panel.features.shape[1],
        output_dim=n_positions,
        assets=assets,
        feature_names=panel.feature_names,
        dates_train=dates[train_mask],
        dates_val=dates[val_mask],
    )


def save_scaler(scaler: StandardScaler, path) -> None:
    joblib.dump(scaler, path)
