"""Stage 3 deep models (PyTorch, CPU friendly).

TabM-style model : k MLP members sharing weights via BatchEnsemble
                   (per-member rank-1 adapters), predictions averaged.
MTL network      : shared trunk -> CVD head + diabetes head, trained with a
                   masked loss because no public dataset has both labels for
                   the same patient (see build_union_frame).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)


# ---------------------------------------------------------------- TabM-style
class BELinear(nn.Module):
    """BatchEnsemble linear layer: shared W, per-member r (in) and s (out)."""
    def __init__(self, d_in, d_out, k):
        super().__init__()
        self.W = nn.Linear(d_in, d_out, bias=False)
        self.r = nn.Parameter(torch.empty(k, d_in).normal_(1.0, 0.1))
        self.s = nn.Parameter(torch.empty(k, d_out).normal_(1.0, 0.1))
        self.b = nn.Parameter(torch.zeros(k, d_out))

    def forward(self, x):                       # x: (B, k, d_in)
        return self.W(x * self.r) * self.s + self.b


class TabM(nn.Module):
    def __init__(self, d_in, k=8, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        dims = [d_in] + [hidden] * layers
        self.k = k
        self.layers = nn.ModuleList(BELinear(a, b, k) for a, b in zip(dims[:-1], dims[1:]))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Parameter(torch.randn(k, hidden) * 0.1)
        self.out_b = nn.Parameter(torch.zeros(k))

    def forward(self, x):                       # -> logits (B, k)
        x = x.unsqueeze(1).expand(-1, self.k, -1)
        for l in self.layers:
            x = self.drop(F.relu(l(x)))
        return (x * self.out).sum(-1) + self.out_b


def fit_predict_tabm(Xtr, ytr, Xte, epochs=120, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    Xtr, Xte = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
    ytr = torch.tensor(np.asarray(ytr), dtype=torch.float32)
    m = TabM(Xtr.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            logits = m(Xtr[idx])
            loss = F.binary_cross_entropy_with_logits(logits, ytr[idx, None].expand_as(logits))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(Xte)).mean(1).numpy()   # average over k members


# ------------------------------------------------------------------- MTL net
class MTLNet(nn.Module):
    def __init__(self, d_in, hidden=64, dropout=0.2):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head_cvd = nn.Linear(hidden, 1)
        self.head_dia = nn.Linear(hidden, 1)

    def forward(self, x):
        z = self.trunk(x)
        return self.head_cvd(z).squeeze(-1), self.head_dia(z).squeeze(-1)


def fit_mtl(Xtr, y_cvd, y_dia, epochs=150, lr=2e-3, seed=0):
    """y_cvd / y_dia contain NaN where that label is not observed (masked loss)."""
    torch.manual_seed(seed)
    X = torch.tensor(Xtr, dtype=torch.float32)
    yc, yd = (torch.tensor(np.asarray(v), dtype=torch.float32) for v in (y_cvd, y_dia))
    m = MTLNet(X.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            lc, ld = m(X[idx])
            loss = 0.0
            mc, md = ~torch.isnan(yc[idx]), ~torch.isnan(yd[idx])
            if mc.any():
                loss = loss + F.binary_cross_entropy_with_logits(lc[mc], yc[idx][mc])
            if md.any():
                loss = loss + F.binary_cross_entropy_with_logits(ld[md], yd[idx][md])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


def predict_mtl(m, X):
    with torch.no_grad():
        lc, ld = m(torch.tensor(X, dtype=torch.float32))
    return torch.sigmoid(lc).numpy(), torch.sigmoid(ld).numpy()


# ------------------------------------------------ union frame for partial labels
def build_union_frame(heart, diab):
    """Align both datasets into one feature space.
    Shared concepts are renamed to the same column (age, sex, bp, chol/glucose
    flags); dataset-specific columns stay separate. Missing -> NaN here; the
    caller scales and adds missing-indicators. Pima patients are all female.
    Returns (frame, y_cvd, y_dia) with NaN for unobserved labels."""
    h = heart.drop(columns="target").copy().rename(columns={"trestbps": "bp"})
    d = diab.drop(columns="Outcome").copy().rename(
        columns={"BloodPressure": "bp", "Age": "age"})
    d["sex"] = 0
    d["fbs"] = (d["Glucose"] > 120).astype(int)      # aligns to heart 'fbs' (>120 mg/dl)
    frame = pd.concat([h.assign(src="heart"), d.assign(src="pima")], ignore_index=True)
    y_cvd = np.r_[heart["target"].values, np.full(len(diab), np.nan)]
    y_dia = np.r_[np.full(len(heart), np.nan), diab["Outcome"].values]
    return frame.drop(columns="src").astype(float), y_cvd, y_dia


class UnionScaler:
    """Standardise with train stats ignoring NaN, then NaN->0 + missing flags."""
    def fit(self, df):
        self.cols = list(df.columns)
        self.mu, self.sd = df.mean(), df.std().replace(0, 1)
        self.flag_cols = [c for c in self.cols if df[c].isna().any()]
        return self

    def transform(self, df):
        z = ((df[self.cols] - self.mu) / self.sd)
        flags = df[self.flag_cols].isna().astype(float).add_suffix("_missing")
        return np.hstack([z.fillna(0).values, flags.values])
