"""Leave-one-year-out evaluation of the paper's XGBoost configuration.

Same 28 features, hyperparameters, median imputation and isotonic
calibration as sporE_gbm_paper.py. For each held-out year the model is
trained on all other years; calibration and imputation use an inner
stratified 80/20 split of the TRAINING years only (the test year is never
used for fitting). No spatial buffer (the separation is temporal).
Years with < MIN_N profiles are reported but excluded from the summary.
"""
import os, logging
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import cv_common as cv

OUT = os.path.join(cv.BASE, "paper_outputs")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
F, T = cv.FEATURES, cv.TARGET
MIN_N = 5000


def main():
    df = cv.load_data()
    res = []
    for yr in sorted(df.year.unique()):
        te = df[df.year == yr]; trall = df[df.year != yr]
        if te[T].nunique() < 2:
            res.append((int(yr), len(te), np.nan)); continue
        tri, vai = train_test_split(np.arange(len(trall)), test_size=0.2, random_state=42,
                                    stratify=trall[T].values)
        tr, va = trall.iloc[tri], trall.iloc[vai]
        meds = tr[F].median().fillna(0.0)
        m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, tree_method="hist", eval_metric="logloss",
                              random_state=0, n_jobs=-1)
        m.fit(tr[F].fillna(meds).values, tr[T].values)
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            m.predict_proba(va[F].fillna(meds).values)[:, 1], va[T].values)
        p = iso.predict(m.predict_proba(te[F].fillna(meds).values)[:, 1])
        res.append((int(yr), len(te), roc_auc_score(te[T].values, p)))
        logging.info("%d n=%d auc=%.4f", *res[-1])
    r = pd.DataFrame(res, columns=["year", "n", "roc"])
    r.to_csv(os.path.join(OUT, "loyo.csv"), index=False)
    s = r[r.n >= MIN_N].dropna()
    logging.info("LOYO (n>=%d): %d years, mean %.3f +/- %.3f, range %.3f-%.3f",
                 MIN_N, len(s), s.roc.mean(), s.roc.std(), s.roc.min(), s.roc.max())


if __name__ == "__main__":
    main()
