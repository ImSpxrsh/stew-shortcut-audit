"""EEGNet-8,2 (Lawhern et al. 2018) with a scikit-learn style fit/predict."""

import logging

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn

logger = logging.getLogger(__name__)


class EEGNet(nn.Module):
    """Compact convolutional network for EEG windows (channels x samples)."""

    def __init__(self, n_channels: int, n_samples: int, n_classes: int,
                 f1: int = 8, depth: int = 2, f2: int = 16, kern: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(1, f1, (1, kern), padding=(0, kern // 2), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * depth, (n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * depth),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
            nn.Conv2d(f1 * depth, f1 * depth, (1, 16), padding=(0, 8), groups=f1 * depth, bias=False),
            nn.Conv2d(f1 * depth, f2, 1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.block(torch.zeros(1, 1, n_channels, n_samples)).shape[1]
        self.head = nn.Linear(n_flat, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.block(x))


class EEGNetClassifier(BaseEstimator, ClassifierMixin):
    """Fixed-schedule EEGNet training: Adam 1e-3, 30 epochs, batch 64, no tuning."""

    def __init__(self, seed: int = 42, epochs: int = 30, batch_size: int = 64, lr: float = 1e-3) -> None:
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr

    def _device(self) -> torch.device:
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    def _tensor(self, X: np.ndarray) -> torch.Tensor:
        x = (X - self.mu_) / self.sd_
        return torch.as_tensor(x[:, None], dtype=torch.float32)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EEGNetClassifier":
        """Train on windows X (n, channels, samples) with integer labels y."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.classes_ = np.unique(y)
        y_idx = np.searchsorted(self.classes_, y)
        self.mu_ = X.mean(axis=(0, 2), keepdims=True)[0]
        self.sd_ = X.std(axis=(0, 2), keepdims=True)[0] + 1e-8
        dev = self._device()
        self.net_ = EEGNet(X.shape[1], X.shape[2], len(self.classes_)).to(dev)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        xt, yt = self._tensor(X), torch.as_tensor(y_idx, dtype=torch.long)
        self.net_.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(yt))
            for start in range(0, len(order), self.batch_size):
                b = order[start:start + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net_(xt[b].to(dev)), yt[b].to(dev))
                loss.backward()
                opt.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for windows X."""
        self.net_.eval()
        out = []
        with torch.no_grad():
            xt = self._tensor(X)
            for start in range(0, len(xt), 512):
                out.append(self.net_(xt[start:start + 512].to(self._device())).argmax(1).cpu().numpy())
        return self.classes_[np.concatenate(out)]
