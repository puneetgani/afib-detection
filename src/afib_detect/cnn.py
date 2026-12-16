"""Model B: 1D ResNet on raw ECG windows (PyTorch, CPU)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride, k=7):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, stride, k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, 1, k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + (x if self.sc is None else self.sc(x)))


class ResNet1D(nn.Module):
    def __init__(self, widths=(16, 32, 64, 64), dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, widths[0], 15, 2, 7, bias=False), nn.BatchNorm1d(widths[0]),
                                  nn.ReLU(), nn.MaxPool1d(2))
        layers, cin = [], widths[0]
        for w in widths:
            layers += [ResBlock(cin, w, 2), ResBlock(w, w, 1)]
            cin = w
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(cin * 2, 1)

    def forward(self, x):
        h = self.body(self.stem(x))
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
        return self.fc(self.drop(h)).squeeze(-1)


def normalize(X: np.ndarray) -> np.ndarray:
    X = X - np.median(X, axis=1, keepdims=True)
    s = np.percentile(np.abs(X), 99, axis=1, keepdims=True) + 1e-6
    return np.clip(X / s, -5, 5).astype(np.float32)


def _augment(xb: np.ndarray, noise: dict | None, rng, p_noise: float, snrs) -> np.ndarray:
    xb = xb.copy()
    if noise:
        keys = list(noise)
        for i in range(len(xb)):
            if rng.random() < p_noise:
                nz = noise[keys[rng.integers(len(keys))]]
                off = rng.integers(0, len(nz) - xb.shape[1])
                seg = nz[off:off + xb.shape[1]] - nz[off:off + xb.shape[1]].mean()
                pp = np.percentile(xb[i], 99.5) - np.percentile(xb[i], 0.5)
                snr = snrs[rng.integers(len(snrs))]
                sc = np.sqrt((pp ** 2 / 8) / ((seg.var() + 1e-12) * 10 ** (snr / 10)))
                xb[i] = xb[i] + sc * seg
    # random amplitude scaling and polarity-preserving baseline offset
    xb *= rng.uniform(0.7, 1.3, size=(len(xb), 1))
    return xb


def train_cnn(X, y, Xval=None, yval=None, epochs=8, batch=128, lr=2e-3, noise=None, p_noise=0.5,
              snrs=(24, 12, 6, 0), seed=0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ResNet1D()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * int(np.ceil(len(X) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    pos_w = torch.tensor((len(y) - y.sum()) / max(1, y.sum()), dtype=torch.float32)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X))
        tot = 0.0
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            xb = normalize(_augment(X[idx], noise, rng, p_noise, snrs))
            xb = torch.from_numpy(xb[:, None, :])
            yb = torch.from_numpy(y[idx].astype(np.float32))
            loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=pos_w.sqrt())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        msg = f"  epoch {ep + 1}/{epochs} loss {tot / len(X):.4f}"
        if Xval is not None:
            pv = predict_cnn(model, Xval)
            msg += f" val_acc {np.mean((pv >= 0.5) == yval):.4f}"
        log(msg)
    return model


@torch.no_grad()
def predict_cnn(model, X, batch=512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(normalize(X[i:i + batch])[:, None, :])
        out.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(out) if out else np.array([])
