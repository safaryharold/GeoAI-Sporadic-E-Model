"""Deep tabular baseline: sklearn MLP under the SAME spatial-CV protocol
as sporE_gbm_paper.py / collect_oof.py (identical partitions from
cv_common.spatial_folds: 10-deg tiles, 5 folds, seeds 42/123, 300 km
great-circle buffer, inner 80/20 for isotonic calibration).

Outputs: paper_outputs/deep_baseline/mlp_metrics.csv and mlp_oof.csv
(pooled out-of-fold predictions, same row order convention as oof/*.csv).
"""
import os, logging
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import cv_common as cv

OUT = os.path.join(cv.BASE, "paper_outputs", "deep_baseline")
os.makedirs(OUT, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(os.path.join(OUT, "run.log"), mode="w"),
                              logging.StreamHandler()])
F, T = cv.FEATURES, cv.TARGET
MAX_TRAIN = 400_000


def run(dtr, dte, seed):
    tr, va = train_test_split(np.arange(len(dtr)), test_size=0.2,
                              random_state=seed, stratify=dtr[T].values)
    dtrn = dtr.iloc[tr]; dva = dtr.iloc[va]
    if len(dtrn) > MAX_TRAIN:
        keep = train_test_split(np.arange(len(dtrn)), train_size=MAX_TRAIN,
                                random_state=42, stratify=dtrn[T].values)[0]
        dtrn = dtrn.iloc[keep]
    meds = dtrn[F].median().fillna(0.0)
    sc = StandardScaler().fit(dtrn[F].fillna(meds).values)
    X = lambda d: sc.transform(d[F].fillna(meds).values)
    m = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
                      batch_size=2048, learning_rate_init=2e-3, max_iter=30, tol=1e-3,
                      early_stopping=True, validation_fraction=0.1, n_iter_no_change=5,
                      random_state=42)
    m.fit(X(dtrn), dtrn[T].values)
    pv = m.predict_proba(X(dva))[:, 1]; pt = m.predict_proba(X(dte))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv, dva[T].values)
    return iso.predict(pt), int(m.n_iter_)


def main():
    df = cv.load_data()
    logging.info("rows=%d", len(df))
    rows, oof = [], []
    for seed, fid, dtr, dte in cv.spatial_folds(df):
        pc, nit = run(dtr, dte, seed)
        y = dte[T].values
        r = dict(tag=f"s{seed}f{fid}", seed=seed, fold_id=fid, n_train=len(dtr), n_test=len(dte),
                 roc=roc_auc_score(y, pc), pra=average_precision_score(y, pc),
                 brier=brier_score_loss(y, pc), ll=log_loss(y, np.clip(pc, 1e-7, 1 - 1e-7)),
                 ece=cv.ece(y, pc), n_iter=nit)
        rows.append(r)
        logging.info("seed %d fold %d train=%d test=%d auc=%.4f", seed, fid, len(dtr), len(dte), r["roc"])
        oof.append(pd.DataFrame(dict(seed=seed, fold_id=fid, y_true=y, p_cal=pc,
                                     lat=dte.lat.values, lon=dte.lon.values, month=dte.month.values,
                                     hour=dte.hour.values, doy=dte.doy.values, year=dte.year.values)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "mlp_metrics.csv"), index=False)
    pd.concat(oof).to_csv(os.path.join(OUT, "mlp_oof.csv"), index=False)
    o = pd.concat(oof)
    logging.info("DONE mean auc=%.4f pooled auc=%.4f\n%s", res.roc.mean(),
                 roc_auc_score(o.y_true, o.p_cal), res.to_string(index=False))


if __name__ == "__main__":
    main()
