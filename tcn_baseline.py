"""PyTorch TCN baseline under the SAME spatial-CV protocol as the paper
(identical partitions and 300 km buffer from cv_common.spatial_folds).

Windows of W consecutive profiles within each 10-deg tile (time-ordered).
Training: stride-4 windows, capped at MAX_WIN per partition.
Test: EVERY test profile is scored, using the window that ends at it
(left-padded by repeating the first profile of the tile), so metrics are
computed on the same profiles as the tabular models.
Run with the torch environment:  .venv_torch/bin/python tcn_baseline.py
"""
import os, sys, logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

import cv_common as cv

OUT = os.path.join(cv.BASE, "paper_outputs", "tcn_baseline")
os.makedirs(OUT, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(os.path.join(OUT, "run.log"), mode="w"),
                              logging.StreamHandler()])
torch.manual_seed(42); np.random.seed(42)
torch.set_num_threads(max(1, os.cpu_count() // 2))

F, T = cv.FEATURES, cv.TARGET
W = 12; STRIDE = 4; MAX_WIN = 60000; EPOCHS = 8; BS = 256; LR = 1e-3


class TCN(nn.Module):
    def __init__(self, nf):
        super().__init__()
        def blk(i, o, d):
            return nn.Sequential(nn.Conv1d(i, o, 3, padding=d, dilation=d), nn.ReLU(), nn.Dropout(0.1))
        self.net = nn.Sequential(blk(nf, 64, 1), blk(64, 64, 2), blk(64, 64, 4), blk(64, 64, 8))
        self.head = nn.Linear(64, 1)

    def forward(self, x):  # B,W,F
        return self.head(self.net(x.transpose(1, 2)).mean(dim=2)).squeeze(-1)


def train_windows(d, cap, seed=0):
    Xs, ys = [], []
    for _, g in d.groupby("region_bin", sort=False):
        X = g[F].values.astype(np.float32); y = g[T].values
        for s in range(0, len(g) - W + 1, STRIDE):
            Xs.append(X[s:s + W]); ys.append(y[s + W - 1])
    Xs, ys = np.asarray(Xs), np.asarray(ys)
    if len(Xs) > cap:
        idx = np.random.RandomState(seed).choice(len(Xs), cap, replace=False)
        Xs, ys = Xs[idx], ys[idx]
    return Xs, ys


def all_windows(d):
    """One window ending at every row of d; returns windows in d's row order."""
    out = np.empty((len(d), W, len(F)), np.float32)
    pos = pd.Series(np.arange(len(d)), index=d.index)
    for _, g in d.groupby("region_bin", sort=False):
        X = g[F].values.astype(np.float32)
        Xp = np.concatenate([np.repeat(X[:1], W - 1, axis=0), X])
        win = np.lib.stride_tricks.sliding_window_view(Xp, (W, X.shape[1]))[:, 0]
        out[pos[g.index].values] = win
    return out


def predict(model, X, bs=8192):
    model.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            ps.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(ps)


def run(dtr, dte, seed, tag):
    tr, va = train_test_split(np.arange(len(dtr)), test_size=0.2, random_state=seed,
                              stratify=dtr[T].values)
    dtrn = dtr.iloc[tr].copy(); dva = dtr.iloc[va].copy(); dte = dte.copy()
    meds = dtrn[F].median().fillna(0.0)
    for d in (dtrn, dva, dte):
        d[F] = d[F].fillna(meds)
    Xtr, ytr = train_windows(dtrn, MAX_WIN)
    Xva, yva = train_windows(dva, MAX_WIN)
    Xte = all_windows(dte); yte = dte[T].values
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0); sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    Xtr = (Xtr - mu) / sd; Xva = (Xva - mu) / sd; Xte = (Xte - mu) / sd
    logging.info("%s windows tr=%d va=%d te=%d", tag, len(Xtr), len(Xva), len(Xte))
    model = TCN(len(F)); opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(Xtr.astype(np.float32)); yt = torch.tensor(ytr, dtype=torch.float32)
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BS):
            j = perm[i:i + BS]
            opt.zero_grad(); loss = lossf(model(Xt[j]), yt[j]); loss.backward(); opt.step()
    pv = predict(model, Xva.astype(np.float32)); pt = predict(model, Xte.astype(np.float32))
    pc = IsotonicRegression(out_of_bounds="clip").fit(pv, yva).predict(pt)
    return pc, yte, len(Xtr)


def main():
    df = cv.load_data()
    rows, oof = [], []
    for seed, fid, dtr, dte in cv.spatial_folds(df):
        tag = f"s{seed}f{fid}"
        pc, y, nw = run(dtr, dte, seed, tag)
        r = dict(tag=tag, seed=seed, fold_id=fid, n_train=len(dtr), n_test=len(dte), n_win_tr=nw,
                 roc=roc_auc_score(y, pc), pra=average_precision_score(y, pc),
                 brier=brier_score_loss(y, pc), ll=log_loss(y, np.clip(pc, 1e-7, 1 - 1e-7)),
                 ece=cv.ece(y, pc))
        rows.append(r); logging.info("%s auc=%.4f", tag, r["roc"])
        oof.append(pd.DataFrame(dict(seed=seed, fold_id=fid, y_true=y, p_cal=pc)))
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "tcn_metrics.csv"), index=False)
    o = pd.concat(oof); o.to_csv(os.path.join(OUT, "tcn_oof.csv"), index=False)
    res = pd.DataFrame(rows)
    logging.info("DONE mean auc=%.4f pooled auc=%.4f\n%s", res.roc.mean(),
                 roc_auc_score(o.y_true, o.p_cal), res.to_string(index=False))


if __name__ == "__main__":
    main()
