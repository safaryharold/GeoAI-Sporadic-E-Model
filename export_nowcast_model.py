"""Export the evaluated persistence nowcast (train < 2023, 1 h latency,
5-seed XGBoost average with isotonic calibration) for release, plus a
benchmark table of the 2023-2024 test inputs and targets.

Files (paper_outputs/release/, intended for the Zenodo deposit):
  nowcast_seed{k}.json      XGBoost boosters
  nowcast_isotonic.json     isotonic calibration knots per seed
  nowcast_features.json     ordered feature list
  benchmark_2023_2024.parquet  test-set features, target and model outputs
The script checks that the reloaded model reproduces final_test_predictions.csv.
"""
import os, json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split

import cv_common as cv
import persistence_experiment as pe
import robustness_persistence as rb

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "paper_outputs", "release")
os.makedirs(OUT, exist_ok=True)
T = cv.TARGET
SEEDS = (0, 1, 2, 3, 4)


def main():
    df = pd.read_parquet(os.path.join(pe.OUT, "features_refined.parquet"))
    tr, te = df[df.year < 2023], df[df.year >= 2023]
    F = rb.REFINED
    tri, vai = train_test_split(np.arange(len(tr)), test_size=0.2, random_state=0, stratify=tr[T].values)
    a, b = tr.iloc[tri], tr.iloc[vai]
    iso_out, preds = {}, []
    for s in SEEDS:
        m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, tree_method="hist", eval_metric="logloss",
                              random_state=s, n_jobs=-1)
        m.fit(a[F].values, a[T].values)
        iso = IsotonicRegression(out_of_bounds="clip").fit(m.predict_proba(b[F].values)[:, 1], b[T].values)
        m.get_booster().save_model(os.path.join(OUT, f"nowcast_seed{s}.json"))
        iso_out[str(s)] = dict(x=iso.X_thresholds_.tolist(), y=iso.y_thresholds_.tolist())
        # reload and predict, as a user would
        bst = xgb.Booster(); bst.load_model(os.path.join(OUT, f"nowcast_seed{s}.json"))
        raw = bst.predict(xgb.DMatrix(te[F].values))
        preds.append(np.interp(raw, iso.X_thresholds_, iso.y_thresholds_))
    p = np.mean(preds, axis=0)
    json.dump(iso_out, open(os.path.join(OUT, "nowcast_isotonic.json"), "w"))
    json.dump(F, open(os.path.join(OUT, "nowcast_features.json"), "w"), indent=1)
    ref = pd.read_csv(os.path.join(pe.OUT, "final_test_predictions.csv")).p_nowcast.values
    diff = float(np.max(np.abs(p - ref)))
    print("max |reloaded - paper| =", diff)
    bench = te[["year", "month", "doy", "hour", "minutes", "lat", "lon", T] + F].copy()
    bench["p_nowcast"] = p
    bench.loc[:, ~bench.columns.duplicated()].to_parquet(os.path.join(OUT, "benchmark_2023_2024.parquet"))
    json.dump(dict(max_abs_diff_vs_paper=diff, n_test=int(len(te)), n_features=len(F)),
              open(os.path.join(OUT, "export_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
