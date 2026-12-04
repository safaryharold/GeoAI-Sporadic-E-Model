"""Forward-in-time nowcast experiment: do recent past observations
(persistence) and better-engineered drivers add skill beyond the paper's
drivers-only model?

Design (fixed before looking at the test period):
  * Development: train on years < 2022, evaluate on 2022.
  * Final test:  train on years < 2023, evaluate ONCE on 2023-2024.
  * Persistence features use only RO profiles observed at least LATENCY_H
    hours before the target profile (no future information, realistic
    data-latency gap). The target profile's own S4/alt/label are never used.
  * Same XGBoost hyperparameters as the paper; isotonic calibration on a
    stratified 20% split of the TRAINING years only; NaN handled natively.
  * Day-block bootstrap (resampling test days) for confidence intervals.

Feature sets compared (all pre-specified):
  loc_time      location + UTC/seasonal harmonics (paper's 8-feature baseline)
  drivers       paper's drivers-only set (Table 2, "Drivers + geometry")
  drivers_plus  drivers + lagged driver averages, F10.7 81-d mean, true LT,
                solar zenith angle, geomagnetic latitude
  drivers_pers  drivers + persistence
  all_honest    drivers_plus + persistence
  pers_only     location + time + persistence
  full_upper    paper's 28 features incl. S4/alt (upper bound, not a nowcast)
  persistence_rule  no model: most recent nearby window fraction (baseline)

Outputs: paper_outputs/persistence/
"""
import os, json, logging, sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.neighbors import BallTree

import cv_common as cv

OUT = os.path.join(cv.BASE, "paper_outputs", "persistence")
os.makedirs(OUT, exist_ok=True)
T = cv.TARGET
RADIUS_KM = 500.0
WINDOWS_H = [1, 3, 6, 24]
LATENCIES_H = [1.0, 3.0]          # main = 1 h, sensitivity = 3 h
MAIN_LAT = 1.0
N_BOOT = 300

DRIVERS = ["bz", "speed", "proton_density", "electric_field", "symh", "sunspot", "f10",
           "sin_lt", "cos_lt", "sin_month", "cos_month", "sin_doy", "cos_doy", "lat", "lon",
           "bz_missing", "speed_missing", "proton_density_missing", "electric_field_missing",
           "symh_missing"]
LOC_TIME = ["lat", "lon", "sin_lt", "cos_lt", "sin_month", "cos_month", "sin_doy", "cos_doy"]
DRV_EXTRA = ["symh_m3", "symh_m12", "symh_m24", "symh_min24", "bz_m3", "speed_m12",
             "f10_81d", "sin_ltl", "cos_ltl", "cos_sza", "mlat"]


def pers_cols(L):
    tag = f"L{int(L)}"
    c = []
    for W in WINDOWS_H:
        c += [f"n{W}h_{tag}", f"frac{W}h_{tag}"]
    c += [f"nprev_{tag}", f"fracprev_{tag}", f"dtlast_{tag}", f"lastlab_{tag}"]
    return c


# ------------------------------------------------------------------ features
def add_time_geo(df):
    df["t_h"] = (df["time"] - pd.Timestamp("2000-01-01")).dt.total_seconds().values / 3600.0
    ltl = (df.hour + df.minutes / 60.0 + df.lon / 15.0) % 24.0
    df["sin_ltl"] = np.sin(2 * np.pi * ltl / 24); df["cos_ltl"] = np.cos(2 * np.pi * ltl / 24)
    dec = np.radians(-23.44) * np.cos(2 * np.pi * (df.doy + 10) / 365.25)
    ha = np.radians(15.0 * (ltl - 12.0)); la = np.radians(df.lat)
    df["cos_sza"] = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    latr, lonr = np.radians(df.lat), np.radians(df.lon)
    plat, plon = np.radians(80.65), np.radians(-72.68)
    cosd = np.sin(latr) * np.sin(plat) + np.cos(latr) * np.cos(plat) * np.cos(lonr - plon)
    df["mlat"] = 90.0 - np.degrees(np.arccos(np.clip(cosd, -1, 1)))
    return df


def add_lagged_drivers(df):
    """Trailing (strictly earlier-hour) driver averages from the hourly series
    reconstructed from the minute-resolution OMNI values attached to profiles."""
    hr = df["time"].dt.floor("h")
    s = df.groupby(hr)[["symh", "bz", "speed", "f10"]].mean()
    full = pd.date_range(s.index.min(), s.index.max(), freq="h")
    s = s.reindex(full)
    past = s.shift(1)  # exclude the current hour
    feats = pd.DataFrame(index=full)
    feats["symh_m3"] = past.symh.rolling(3, min_periods=1).mean()
    feats["symh_m12"] = past.symh.rolling(12, min_periods=1).mean()
    feats["symh_m24"] = past.symh.rolling(24, min_periods=1).mean()
    feats["symh_min24"] = past.symh.rolling(24, min_periods=1).min()
    feats["bz_m3"] = past.bz.rolling(3, min_periods=1).mean()
    feats["speed_m12"] = past.speed.rolling(12, min_periods=1).mean()
    feats["f10_81d"] = past.f10.rolling(81 * 24, min_periods=24).mean()
    m = feats.reindex(hr.values)
    for c in feats.columns:
        df[c] = m[c].values
    return df


def add_persistence(df):
    """Past RO detections within RADIUS_KM, for each latency in LATENCIES_H."""
    t = df["t_h"].values; y = df[T].values.astype(float)
    coords = np.radians(df[["lat", "lon"]].values)
    day = np.floor(t / 24.0).astype(np.int64)
    out = {c: np.full(len(df), np.nan) for L in LATENCIES_H for c in pers_cols(L)}
    order_days = np.unique(day)
    r = RADIUS_KM / cv.EARTH_KM
    for k, d in enumerate(order_days):
        q = np.where(day == d)[0]
        c = np.where((day >= d - 2) & (day <= d))[0]
        tree = BallTree(coords[c], metric="haversine")
        nb = tree.query_radius(coords[q], r=r)
        tc = t[c]; yc = y[c]
        for qi, idx in zip(q, nb):
            age = t[qi] - tc[idx]; lab = yc[idx]
            for L in LATENCIES_H:
                tag = f"L{int(L)}"
                ok = age >= L
                for W in WINDOWS_H:
                    m = ok & (age < L + W)
                    n = int(m.sum())
                    out[f"n{W}h_{tag}"][qi] = n
                    if n:
                        out[f"frac{W}h_{tag}"][qi] = lab[m].mean()
                mp = (age >= 23.0) & (age < 25.0)
                n = int(mp.sum()); out[f"nprev_{tag}"][qi] = n
                if n:
                    out[f"fracprev_{tag}"][qi] = lab[mp].mean()
                if ok.any():
                    j = np.argmin(np.where(ok, age, np.inf))
                    out[f"dtlast_{tag}"][qi] = age[j]; out[f"lastlab_{tag}"][qi] = lab[j]
        if k % 1000 == 0:
            logging.info("persistence: day %d/%d", k, len(order_days))
    for c_, v in out.items():
        df[c_] = v
    return df


# ------------------------------------------------------------------ modelling
def fit_predict(tr, te, feats, seed=0):
    tri, vai = train_test_split(np.arange(len(tr)), test_size=0.2, random_state=seed,
                                stratify=tr[T].values)
    a, b = tr.iloc[tri], tr.iloc[vai]
    m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", eval_metric="logloss",
                          random_state=seed, n_jobs=-1)
    m.fit(a[feats].values, a[T].values)
    iso = IsotonicRegression(out_of_bounds="clip").fit(m.predict_proba(b[feats].values)[:, 1], b[T].values)
    return iso.predict(m.predict_proba(te[feats].values)[:, 1]), m


def persistence_rule(tr, te, L=MAIN_LAT):
    """No-model baseline: fraction in the shortest non-empty past window,
    else previous-day window, else the training month x hour rate."""
    tag = f"L{int(L)}"
    clim = tr.groupby(["month", "hour"])[T].mean()
    def raw(d):
        p = pd.Series(np.nan, index=d.index)
        for W in WINDOWS_H:
            p = p.fillna(d[f"frac{W}h_{tag}"])
        p = p.fillna(d[f"fracprev_{tag}"])
        fb = pd.MultiIndex.from_arrays([d.month, d.hour]).map(clim.to_dict().get)
        return p.fillna(pd.Series(np.array(fb, float), index=d.index)).fillna(tr[T].mean()).values
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw(tr), tr[T].values)
    return iso.predict(raw(te))


def metrics(y, p, clim_brier):
    b = brier_score_loss(y, p)
    return dict(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
                brier=float(b), bss=float(1 - b / clim_brier), ece=cv.ece(y, p))


def day_bootstrap(y, days, preds, ref="drivers", n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    ud = np.unique(days); idx_by = {d: np.where(days == d)[0] for d in ud}
    res = {k: [] for k in preds}; diff = {k: [] for k in preds if k != ref}
    for _ in range(n):
        ii = np.concatenate([idx_by[d] for d in rng.choice(ud, len(ud))])
        a = {k: roc_auc_score(y[ii], p[ii]) for k, p in preds.items()}
        for k in preds:
            res[k].append(a[k])
        for k in diff:
            diff[k].append(a[k] - a[ref])
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {k: q(v) for k, v in res.items()}, {k: q(v) for k, v in diff.items()}


def run_split(df, train_mask, test_mask, name, feature_sets, boot=True):
    tr, te = df[train_mask], df[test_mask]
    y = te[T].values
    clim = tr.groupby(["month", "hour"])[T].mean()
    pc = np.array(pd.MultiIndex.from_arrays([te.month, te.hour]).map(clim.to_dict().get), float)
    clim_brier = brier_score_loss(y, np.nan_to_num(pc, nan=tr[T].mean()))
    preds, res, models = {}, {}, {}
    for fs, feats in feature_sets.items():
        preds[fs], models[fs] = fit_predict(tr, te, feats)
        res[fs] = metrics(y, preds[fs], clim_brier)
        logging.info("%s %-14s n_feat=%2d AUC=%.4f PR=%.4f BSS=%.3f", name, fs, len(feats),
                     res[fs]["roc_auc"], res[fs]["pr_auc"], res[fs]["bss"])
    preds["persistence_rule"] = persistence_rule(tr, te)
    res["persistence_rule"] = metrics(y, preds["persistence_rule"], clim_brier)
    logging.info("%s persistence_rule AUC=%.4f", name, res["persistence_rule"]["roc_auc"])
    out = dict(n_train=int(len(tr)), n_test=int(len(te)), test_rate=float(y.mean()),
               clim_brier=float(clim_brier), metrics=res)
    if boot:
        days = np.floor(te["t_h"].values / 24).astype(int)
        ci, dci = day_bootstrap(y, days, preds)
        out["auc_ci95"] = ci; out["auc_minus_drivers_ci95"] = dci
    return out, preds, models, te


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(OUT, "run.log"), mode="w"),
                                  logging.StreamHandler()])
    cache = os.path.join(OUT, "features.parquet")
    if os.path.exists(cache) and "--rebuild" not in sys.argv:
        df = pd.read_parquet(cache)
    else:
        df = cv.load_data()
        df = add_time_geo(df)
        df = add_lagged_drivers(df)
        logging.info("computing persistence features ...")
        df = add_persistence(df)
        keep = list(dict.fromkeys(cv.FEATURES + DRV_EXTRA + [T, "t_h", "time", "year", "month",
                                  "doy", "hour", "minutes"] +
                                  [c for L in LATENCIES_H for c in pers_cols(L)]))
        df = df[keep]; df.to_parquet(cache)
    P1, P3 = pers_cols(1.0), pers_cols(3.0)
    fsets = {"loc_time": LOC_TIME, "drivers": DRIVERS, "drivers_plus": DRIVERS + DRV_EXTRA,
             "drivers_pers": DRIVERS + P1, "all_honest": DRIVERS + DRV_EXTRA + P1,
             "pers_only": LOC_TIME + P1, "full_upper": cv.FEATURES}
    results = {}
    # development split
    results["dev_2022"], _, _, _ = run_split(df, df.year < 2022, df.year == 2022, "DEV", fsets, boot=False)
    # final held-out test (run once)
    results["test_2023_2024"], preds, models, te = run_split(
        df, df.year < 2023, df.year >= 2023, "TEST", fsets)
    # latency sensitivity on the test split (3 h gap)
    s3 = {"all_honest_L3": DRIVERS + DRV_EXTRA + P3, "drivers_pers_L3": DRIVERS + P3}
    r3, p3, _, _ = run_split(df, df.year < 2023, df.year >= 2023, "TEST-L3", s3, boot=False)
    results["test_2023_2024_latency3h"] = r3
    # coverage of persistence features in test
    results["test_coverage"] = {f"frac{W}h_L1_available": float(te[f"frac{W}h_L1"].notna().mean())
                                for W in WINDOWS_H}
    # feature importance (gain) for all_honest
    g = models["all_honest"].get_booster().get_score(importance_type="total_gain")
    feats = fsets["all_honest"]
    gi = pd.Series({feats[int(k[1:])]: v for k, v in g.items()}); gi = (gi / gi.sum()).sort_values(ascending=False)
    results["all_honest_gain_top"] = gi.head(15).round(4).to_dict()
    json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=2)
    tp = te[["lat", "lon", "year", "doy", "hour", T]].rename(columns={T: "y_true"}).copy()
    for k, p in preds.items():
        tp[f"p_{k}"] = p
    tp.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)
    logging.info("DONE\n%s", json.dumps(results["test_2023_2024"]["metrics"], indent=1))


if __name__ == "__main__":
    main()
