from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


def train_ridge(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 1.0):
    """Ridge regression baseline with standardization."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha, random_state=0)),
        ]
    )
    model.fit(X_train, y_train)
    return model


def train_sklearn_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hidden_layer_sizes: Tuple[int, ...] = (128, 64),
    max_iter: int = 200,
    seed: int = 0,
):
    """A slightly stronger (still lightweight) baseline."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPRegressor

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=hidden_layer_sizes,
                    activation="relu",
                    solver="adam",
                    max_iter=max_iter,
                    random_state=seed,
                    early_stopping=True,
                    n_iter_no_change=10,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return model


@dataclass
class TorchMLPConfig:
    hidden1: int = 128
    hidden2: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 100
    batch_size: int = 64
    seed: int = 0


class TorchMLPRegressor:
    """Tiny PyTorch MLP regressor (GPU-friendly)."""

    def __init__(self, input_dim: int, cfg: TorchMLPConfig):
        import torch
        import torch.nn as nn

        self.cfg = cfg
        torch.manual_seed(cfg.seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = nn.Sequential(
            nn.Linear(input_dim, cfg.hidden1),
            nn.ReLU(),
            nn.Linear(cfg.hidden1, cfg.hidden2),
            nn.ReLU(),
            nn.Linear(cfg.hidden2, 1),
        ).to(self.device)

        self._scaler_mean: Optional[np.ndarray] = None
        self._scaler_std: Optional[np.ndarray] = None

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        if self._scaler_mean is None or self._scaler_std is None:
            raise RuntimeError("Scaler not fitted")
        return (X - self._scaler_mean) / self._scaler_std

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        # Fit simple standardizer
        mean = X_train.mean(axis=0, keepdims=True)
        std = X_train.std(axis=0, keepdims=True) + 1e-8
        self._scaler_mean = mean
        self._scaler_std = std

        Xtr = self._standardize(X_train).astype(np.float32)
        ytr = y_train.astype(np.float32).reshape(-1, 1)

        ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
        dl = DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=True)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        loss_fn = torch.nn.MSELoss()

        self.net.train()
        for _epoch in range(self.cfg.epochs):
            for xb, yb in dl:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                pred = self.net(xb)
                loss = loss_fn(pred, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        Xs = self._standardize(X).astype(np.float32)
        with torch.no_grad():
            xb = torch.from_numpy(Xs).to(self.device)
            pred = self.net(xb).cpu().numpy().reshape(-1)
        return pred


def make_model(kind: str, X_train: np.ndarray, y_train: np.ndarray, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
    """Factory: kind in {ridge, mlp_sklearn, mlp_torch}."""
    kind = kind.lower()
    if kind == "ridge":
        return train_ridge(X_train, y_train)
    if kind == "mlp_sklearn":
        return train_sklearn_mlp(X_train, y_train)
    if kind == "mlp_torch":
        cfg = TorchMLPConfig()
        model = TorchMLPRegressor(input_dim=X_train.shape[1], cfg=cfg)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        return model

    raise ValueError(f"Unknown model kind: {kind}")
