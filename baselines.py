"""Reference baselines quoted in the paper (previously hard-coded).

1. cell_month_loo : leave-one-out Es rate of the profile's 5x5 deg cell and
                    calendar month, computed on all data (not spatial CV;
                    a generous climatology since it sees the same cell).
2. month_hour_cv  : Es rate by (calendar month, UTC hour) from the training
                    partition, applied to the test partition (spatial CV).
3. knn_cv         : distance-weighted k-NN (k=25) on standardized
                    lat, lon, sin/cos UTC time, sin/cos day-of-year, trained on
                    a 300k stratified subsample of each buffered training
                    partition (spatial CV).
4. constant       : overall training event rate (Brier reference).
All CV baselines use the identical partitions of cv_common.spatial_folds.
"""
import os, json, logging
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

import cv_common as cv

OUT = os.path.join(cv.BASE, "paper_outputs", "baselines")
os.makedirs(OUT, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(os.path.join(OUT, "run.log"), mode="w"),
                              logging.StreamHandler()])
T = cv.TARGET
KNN_FEATS = ["lat", "lon", "sin_lt", "cos_lt", "sin_doy", "cos_doy"]


def metr(y, p):
    return dict(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
                brier=float(brier_score_loss(y, p)), ece=cv.ece(y, p))


def main():
    df = cv.load_data()
    y = df[T].values
    out = {}
    # 1. cell x month leave-one-out climatology
    key = ((df.lat // 5).astype(int).astype(str) + "_" + (df.lon // 5).astype(int).astype(str)
           + "_" + df.month.astype(int).astype(str))
    s = df.groupby(key)[T].transform("sum"); n = df.groupby(key)[T].transform("size")
    prior = y.mean()
    p_loo = np.where(n > 1, (s - y) / (n - 1).clip(lower=1), prior)
    out["cell_month_loo"] = metr(y, p_loo)
    logging.info("cell_month_loo %s", out["cell_month_loo"])

    # 2-4. spatial-CV baselines
    pooled = {"month_hour_cv": ([], []), "knn_cv": ([], []), "constant": ([], [])}
    per = []
    for seed, fid, dtr, dte in cv.spatial_folds(df):
        yt = dte[T].values
        mh = dtr.groupby(["month", "hour"])[T].mean()
        p_mh = pd.MultiIndex.from_arrays([dte.month, dte.hour]).map(mh.to_dict().get)
        p_mh = np.array([v if v is not None else dtr[T].mean() for v in p_mh], float)
        sub = dtr
        if len(dtr) > 300_000:
            sub = dtr.iloc[train_test_split(np.arange(len(dtr)), train_size=300_000,
                                            random_state=seed, stratify=dtr[T].values)[0]]
        sc = StandardScaler().fit(sub[KNN_FEATS].values)
        knn = KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1)
        knn.fit(sc.transform(sub[KNN_FEATS].values), sub[T].values)
        p_knn = knn.predict_proba(sc.transform(dte[KNN_FEATS].values))[:, 1]
        p_c = np.full(len(yt), dtr[T].mean())
        for name, p in [("month_hour_cv", p_mh), ("knn_cv", p_knn), ("constant", p_c)]:
            pooled[name][0].append(yt); pooled[name][1].append(p)
        r = dict(seed=seed, fold_id=fid, month_hour=roc_auc_score(yt, p_mh), knn=roc_auc_score(yt, p_knn))
        per.append(r); logging.info("%s", r)
    for name, (ys, ps) in pooled.items():
        yy, pp = np.concatenate(ys), np.concatenate(ps)
        out[name] = metr(yy, pp) if name != "constant" else dict(brier=float(brier_score_loss(yy, pp)))
        logging.info("%s %s", name, out[name])
    pd.DataFrame(per).to_csv(os.path.join(OUT, "baselines_per_fold.csv"), index=False)
    json.dump(out, open(os.path.join(OUT, "baselines.json"), "w"), indent=2)
    logging.info("DONE %s", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
