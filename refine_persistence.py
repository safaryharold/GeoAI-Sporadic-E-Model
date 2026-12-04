"""Refinement of the persistence nowcast, tuned ONLY on the development split
(train years < 2022, evaluate 2022). The selection rule is fixed in advance:
highest development ROC-AUC among non-ionosonde variants; ties (within
0.002) go to the variant with fewer features / default hyperparameters.
The chosen configuration is then evaluated ONCE on 2023-2024 (train < 2023).

Refined persistence features (all from RO profiles observed >= 1 h earlier):
  V1 multi-radius: counts/fractions within 250, 500, 1000 km for 1/3/6/24 h
  V2 kernel: sum_j w_j y_j / sum_j w_j with w = exp(-age/tau) exp(-d^2/2s^2),
     s = 300 km, tau in {2, 6, 24} h, over the past 7 days
  V3 multi-day: same local time (+/-1 h) on previous 1-3 and 1-7 days, and
     all-time rate over the past 3 and 7 days (500 km)
V6 (exploratory) adds recent ionosonde observations at the nearest station
within 1000 km; it makes the ionosonde comparison non-independent and is
never used for the ionosonde check.

Outputs: paper_outputs/persistence/refine_*.json, refine_test_predictions.csv
"""
import os, json, logging, sys
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from sklearn.metrics import roc_auc_score, brier_score_loss

import cv_common as cv
import persistence_experiment as pe

OUT = pe.OUT
T = cv.TARGET
L = 1.0
RADII = [250, 500, 1000]
WINS = [1, 3, 6, 24]
TAUS = [2, 6, 24]
SIG_KM = 300.0

V1 = [f"{p}{W}h_r{R}" for R in RADII for W in WINS for p in ("n", "frac")]
V2 = [f"{p}_tau{t}" for t in TAUS for p in ("wsum", "wfrac")]
V3 = ["n_lt3d", "frac_lt3d", "n_lt7d", "frac_lt7d", "n_all3d", "frac_all3d", "n_all7d", "frac_all7d"]
LAST = ["dtlast_r250", "lastlab_r250", "dtlast_r500", "lastlab_r500"]
IONO = ["io_dist", "io_last", "io_age", "io_frac24", "io_n24"]


def refined_features(df):
    t = df["t_h"].values; y = df[T].values.astype(float)
    coords = np.radians(df[["lat", "lon"]].values)
    day = np.floor(t / 24.0).astype(np.int64)
    cols = V1 + V2 + V3 + LAST
    out = {c: np.full(len(df), np.nan) for c in cols}
    rmax = 1000.0 / cv.EARTH_KM
    days = np.unique(day)
    for k, d in enumerate(days):
        q = np.where(day == d)[0]
        c = np.where((day >= d - 8) & (day <= d))[0]
        tree = BallTree(coords[c], metric="haversine")
        nb, dist = tree.query_radius(coords[q], r=rmax, return_distance=True)
        tc = t[c]; yc = y[c]
        for qi, idx, dd in zip(q, nb, dist):
            dkm = dd * cv.EARTH_KM
            age = t[qi] - tc[idx]; lab = yc[idx]
            ok = age >= L
            age, lab, dkm = age[ok], lab[ok], dkm[ok]
            for R in RADII:
                inr = dkm <= R
                for W in WINS:
                    m = inr & (age < L + W); n = int(m.sum())
                    out[f"n{W}h_r{R}"][qi] = n
                    if n:
                        out[f"frac{W}h_r{R}"][qi] = lab[m].mean()
            m7 = age < 168
            ws = np.exp(-0.5 * (dkm[m7] / SIG_KM) ** 2)
            for tau in TAUS:
                w = ws * np.exp(-age[m7] / tau); s = w.sum()
                out[f"wsum_tau{tau}"][qi] = s
                if s > 0:
                    out[f"wfrac_tau{tau}"][qi] = (w * lab[m7]).sum() / s
            r5 = dkm <= 500
            ph = np.abs(((age + 12) % 24) - 12) <= 1.0   # same local time (+/-1 h) on earlier days
            for nd, tag in [(3, "3d"), (7, "7d")]:
                m = r5 & ph & (age >= 23) & (age < 24 * nd + 1)
                n = int(m.sum()); out[f"n_lt{tag}"][qi] = n
                if n:
                    out[f"frac_lt{tag}"][qi] = lab[m].mean()
                m = r5 & (age < 24 * nd)
                n = int(m.sum()); out[f"n_all{tag}"][qi] = n
                if n:
                    out[f"frac_all{tag}"][qi] = lab[m].mean()
            for R in (250, 500):
                m = dkm <= R
                if m.any():
                    j = np.argmin(np.where(m, age, np.inf))
                    out[f"dtlast_r{R}"][qi] = age[j]; out[f"lastlab_r{R}"][qi] = lab[j]
        if k % 1000 == 0:
            logging.info("refined persistence: day %d/%d", k, len(days))
    for c_, v in out.items():
        df[c_] = v
    return df


def iono_features(df):
    import validate_ionosonde as vi
    io = pd.read_csv(vi.CACHE)
    io["t_h"] = (pd.to_datetime(io.year.astype(str), format="%Y") + pd.to_timedelta(io.doy - 1, unit="D")
                 + pd.to_timedelta(io.hour, unit="h") - pd.Timestamp("2000-01-01")).dt.total_seconds() / 3600
    st = np.array([[v[1], v[2]] for v in vi.STATIONS.values()]); names = list(vi.STATIONS)
    D = np.stack([cv.haversine_km(df.lat.values, df.lon.values, la, lo) for la, lo in st], 1)
    near = D.argmin(1); dmin = D.min(1)
    for c in IONO:
        df[c] = np.nan
    df["io_dist"] = np.where(dmin <= 1000, dmin, np.nan)
    t = df.t_h.values
    for si, s in enumerate(names):
        g = io[io.station == s].sort_values("t_h"); gt = g.t_h.values; gf = g.es_flag.values.astype(float)
        rows = np.where((near == si) & (dmin <= 1000))[0]
        if not len(rows):
            continue
        hi = np.searchsorted(gt, t[rows] - L, side="right")      # soundings at least L h old
        lo = np.searchsorted(gt, t[rows] - L - 24, side="left")
        has = hi > 0
        last = np.where(has, gf[np.clip(hi - 1, 0, None)], np.nan)
        age = np.where(has, t[rows] - gt[np.clip(hi - 1, 0, None)], np.nan)
        cs = np.concatenate([[0], np.cumsum(gf)]); n24 = hi - lo
        frac = np.where(n24 > 0, (cs[hi] - cs[lo]) / np.maximum(n24, 1), np.nan)
        recent = age <= 48
        df.loc[df.index[rows], "io_last"] = np.where(recent, last, np.nan)
        df.loc[df.index[rows], "io_age"] = np.where(recent, age, np.nan)
        df.loc[df.index[rows], "io_frac24"] = frac
        df.loc[df.index[rows], "io_n24"] = n24
    return df


def evaluate(tr, te, feats, params=None):
    p, m = fit(tr, te, feats, params)
    y = te[T].values
    return float(roc_auc_score(y, p)), p, m


def fit(tr, te, feats, params=None):
    import xgboost as xgb
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import train_test_split
    kw = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
              tree_method="hist", eval_metric="logloss", random_state=0, n_jobs=-1)
    kw.update(params or {})
    tri, vai = train_test_split(np.arange(len(tr)), test_size=0.2, random_state=0, stratify=tr[T].values)
    a, b = tr.iloc[tri], tr.iloc[vai]
    m = xgb.XGBClassifier(**kw); m.fit(a[feats].values, a[T].values)
    iso = IsotonicRegression(out_of_bounds="clip").fit(m.predict_proba(b[feats].values)[:, 1], b[T].values)
    return iso.predict(m.predict_proba(te[feats].values)[:, 1]), m


def main():
    logging.getLogger().handlers.clear()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(OUT, "refine.log"), mode="w"),
                                  logging.StreamHandler()])
    cache = os.path.join(OUT, "features_refined.parquet")
    if os.path.exists(cache) and "--rebuild" not in sys.argv:
        df = pd.read_parquet(cache)
    else:
        df = pd.read_parquet(os.path.join(OUT, "features.parquet"))
        logging.info("computing refined persistence features ...")
        df = refined_features(df)
        df = iono_features(df)
        df.to_parquet(cache)
    BASE = pe.DRIVERS + pe.DRV_EXTRA
    P1 = pe.pers_cols(1.0)
    variants = {
        "V0_previous": BASE + P1,
        "V1_multiradius": BASE + P1 + V1,
        "V2_kernel": BASE + P1 + V2,
        "V3_multiday": BASE + P1 + V3,
        "V4_all": BASE + P1 + V1 + V2 + V3 + LAST,
        "V6_all_plus_iono(exploratory)": BASE + P1 + V1 + V2 + V3 + LAST + IONO,
    }
    dtr, dte = df[df.year < 2022], df[df.year == 2022]
    dev = {}
    for name, f in variants.items():
        dev[name] = dict(n_feat=len(f), auc=evaluate(dtr, dte, f)[0])
        logging.info("DEV %-30s n=%2d AUC=%.4f", name, len(f), dev[name]["auc"])
    cand = {k: v for k, v in dev.items() if not k.startswith("V6")}
    best = max(cand, key=lambda k: cand[k]["auc"])
    # tie rule: prefer fewer features if within 0.002
    for k in sorted(cand, key=lambda k: cand[k]["n_feat"]):
        if cand[best]["auc"] - cand[k]["auc"] <= 0.002:
            best = k; break
    logging.info("best feature variant on DEV: %s", best)
    grid = [dict(), dict(max_depth=8), dict(n_estimators=800, learning_rate=0.03),
            dict(max_depth=8, n_estimators=800, learning_rate=0.03, min_child_weight=20)]
    hp = {}
    for g in grid:
        a = evaluate(dtr, dte, variants[best], g)[0]; hp[json.dumps(g)] = a
        logging.info("DEV %s %s AUC=%.4f", best, g, a)
    best_hp = max(hp, key=hp.get)
    if hp[best_hp] - hp[json.dumps({})] <= 0.002:
        best_hp = json.dumps({})
    params = json.loads(best_hp)
    logging.info("selected: %s with %s", best, params)
    json.dump(dict(dev_variants=dev, dev_hyperparams=hp, selected=dict(features=best, params=params)),
              open(os.path.join(OUT, "refine_dev.json"), "w"), indent=2)

    # ---- single final evaluation on 2023-2024 ----
    tr, te = df[df.year < 2023], df[df.year >= 2023]
    y = te[T].values
    clim = tr.groupby(["month", "hour"])[T].mean()
    pc = np.array(pd.MultiIndex.from_arrays([te.month, te.hour]).map(clim.to_dict().get), float)
    clim_brier = brier_score_loss(y, np.nan_to_num(pc, nan=tr[T].mean()))
    preds = {"drivers": fit(tr, te, pe.DRIVERS)[0],
             "previous_all_honest": fit(tr, te, BASE + P1)[0],
             "refined": fit(tr, te, variants[best], params)[0],
             "refined_plus_iono(exploratory)": fit(tr, te, variants["V6_all_plus_iono(exploratory)"], params)[0]}
    res = {k: pe.metrics(y, p, clim_brier) for k, p in preds.items()}
    days = np.floor(te["t_h"].values / 24).astype(int)
    ci, dci = pe.day_bootstrap(y, days, preds)
    _, dci2 = pe.day_bootstrap(y, days, preds, ref="previous_all_honest")
    test = dict(selected=dict(features=best, params=params), metrics=res, auc_ci95=ci,
                minus_drivers_ci95=dci, minus_previous_ci95=dci2)
    json.dump(test, open(os.path.join(OUT, "refine_test.json"), "w"), indent=2)
    tp = te[["lat", "lon", "year", "doy", "hour", T]].rename(columns={T: "y_true"}).copy()
    for k, p in preds.items():
        tp[f"p_{k}"] = p
    tp.to_csv(os.path.join(OUT, "refine_test_predictions.csv"), index=False)
    logging.info("TEST %s", json.dumps({k: round(v["roc_auc"], 4) for k, v in res.items()}))


if __name__ == "__main__":
    main()
