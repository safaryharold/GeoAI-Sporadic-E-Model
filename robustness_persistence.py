"""Robustness of the refined persistence nowcast.

A. Cheap checks on the DEVELOPMENT split only (train < 2022, eval 2022):
   (a) train on 2020+ only, (b) average of 5 XGBoost seeds.
   Pre-declared rule: adopt a change only if dev ROC-AUC improves > 0.002.
B. Rolling-origin evaluation with the chosen configuration: test on 2020,
   2021, 2022 and 2023-2024, each trained only on earlier years.
C. Latency curve (reporting, no tuning): persistence features rebuilt with
   data-latency gaps of 0.5, 1, 2, 3, 6 h; train < 2023, test 2023-2024;
   scored on RO labels and against the ionosondes.

Outputs: paper_outputs/persistence/robustness_*.json
"""
import os, json, logging, sys
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from sklearn.metrics import roc_auc_score, brier_score_loss

import cv_common as cv
import persistence_experiment as pe
import refine_persistence as rp

OUT = pe.OUT
T = cv.TARGET
BASE = pe.DRIVERS + pe.DRV_EXTRA
REFINED = BASE + pe.pers_cols(1.0) + rp.V1
LATS = [0.5, 1.0, 2.0, 3.0, 6.0]
N_BOOT = 200


def fit_multi(tr, te, feats, seeds=(0,)):
    ps = [rp.fit(tr, te, feats, dict(random_state=s))[0] for s in seeds]
    return np.mean(ps, axis=0)


def boot_diff(y, days, a, b, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed); ud = np.unique(days)
    idx = {d: np.where(days == d)[0] for d in ud}; out = []
    for _ in range(n):
        ii = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        out.append(roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


# ------------------------------------------------------------- latency features
def latency_features(df, lats=LATS):
    """For each latency L: the refined feature block (multi-radius windows,
    previous-day window and most-recent label), named with suffix _Lx."""
    t = df["t_h"].values; y = df[T].values.astype(float)
    coords = np.radians(df[["lat", "lon"]].values)
    day = np.floor(t / 24.0).astype(np.int64)
    names = {}
    for L in lats:
        s = f"_L{str(L).replace('.', 'p')}"
        c = [f"{p}{W}h_r{R}{s}" for R in rp.RADII for W in rp.WINS for p in ("n", "frac")]
        c += [f"nprev{s}", f"fracprev{s}", f"dtlast{s}", f"lastlab{s}"]
        names[L] = c
    out = {c: np.full(len(df), np.nan) for L in lats for c in names[L]}
    rmax = 1000.0 / cv.EARTH_KM
    days = np.unique(day)
    for k, d in enumerate(days):
        q = np.where(day == d)[0]; c = np.where((day >= d - 2) & (day <= d))[0]
        tree = BallTree(coords[c], metric="haversine")
        nb, dist = tree.query_radius(coords[q], r=rmax, return_distance=True)
        tc = t[c]; yc = y[c]
        for qi, idx, dd in zip(q, nb, dist):
            dkm = dd * cv.EARTH_KM; age = t[qi] - tc[idx]; lab = yc[idx]
            for L in lats:
                s = f"_L{str(L).replace('.', 'p')}"
                ok = age >= L
                for R in rp.RADII:
                    inr = ok & (dkm <= R)
                    for W in rp.WINS:
                        m = inr & (age < L + W); n = int(m.sum())
                        out[f"n{W}h_r{R}{s}"][qi] = n
                        if n:
                            out[f"frac{W}h_r{R}{s}"][qi] = lab[m].mean()
                r5 = dkm <= 500
                mp = r5 & (age >= 23) & (age < 25) & (age >= L)
                n = int(mp.sum()); out[f"nprev{s}"][qi] = n
                if n:
                    out[f"fracprev{s}"][qi] = lab[mp].mean()
                m = ok & r5
                if m.any():
                    j = np.argmin(np.where(m, age, np.inf))
                    out[f"dtlast{s}"][qi] = age[j]; out[f"lastlab{s}"][qi] = lab[j]
        if k % 1000 == 0:
            logging.info("latency features: day %d/%d", k, len(days))
    for c_, v in out.items():
        df[c_] = v
    return df, names


def iono_auc(te, p):
    import validate_ionosonde as vi
    iono = vi.load_iono(); iono = iono[iono.year >= 2023]
    b = te[["lat", "lon", "year", "doy", "hour"]].copy(); b["y_true"] = te[T].values
    b["n_prof"] = 1; b["t_abs"] = vi.abs_hour(b.year.values, b.doy.values, b.hour.values); b["p_cal"] = p
    v = vi.match(iono, b).dropna(subset=["p_mean"])
    return float(roc_auc_score(v.es_flag, v.p_mean)), float(roc_auc_score(v.es_flag, v.ro_frac)), len(v)


def main():
    logging.getLogger().handlers.clear()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(OUT, "robustness.log"), mode="w"),
                                  logging.StreamHandler()])
    df = pd.read_parquet(os.path.join(OUT, "features_refined.parquet"))
    res = {}
    # ---------------- A. cheap checks on DEV ----------------
    dte = df[df.year == 2022]; y = dte[T].values
    cfgs = {"base": (df.year < 2022, (0,)), "train2020plus": ((df.year >= 2020) & (df.year < 2022), (0,)),
            "seeds5": (df.year < 2022, (0, 1, 2, 3, 4)),
            "train2020plus_seeds5": ((df.year >= 2020) & (df.year < 2022), (0, 1, 2, 3, 4))}
    dev = {}
    for k, (m, seeds) in cfgs.items():
        dev[k] = float(roc_auc_score(y, fit_multi(df[m], dte, REFINED, seeds)))
        logging.info("DEV %-22s AUC=%.4f", k, dev[k])
    chosen = "base"
    for k in ["train2020plus", "seeds5", "train2020plus_seeds5"]:
        if dev[k] - dev["base"] > 0.002 and dev[k] > dev[chosen]:
            chosen = k
    logging.info("chosen configuration: %s", chosen)
    res["dev_checks"] = dict(auc=dev, chosen=chosen)
    use2020 = "2020plus" in chosen; seeds = (0, 1, 2, 3, 4) if "seeds5" in chosen else (0,)

    # ---------------- B. rolling-origin ----------------
    roll = {}
    for name, test_mask, train_end in [("2020", df.year == 2020, 2020), ("2021", df.year == 2021, 2021),
                                       ("2022", df.year == 2022, 2022), ("2023-2024", df.year >= 2023, 2023)]:
        trm = df.year < train_end
        if use2020 and train_end > 2020:
            trm &= df.year >= 2020
        tr, te = df[trm], df[test_mask]; yt = te[T].values
        days = np.floor(te.t_h.values / 24).astype(int)
        p = {"loc_time": fit_multi(tr, te, pe.LOC_TIME), "drivers": fit_multi(tr, te, pe.DRIVERS),
             "refined": fit_multi(tr, te, REFINED, seeds), "full_upper": fit_multi(tr, te, cv.FEATURES)}
        roll[name] = dict(n_train=int(len(tr)), n_test=int(len(te)),
                          auc={k: float(roc_auc_score(yt, v)) for k, v in p.items()},
                          refined_minus_drivers_ci95=boot_diff(yt, days, p["refined"], p["drivers"]),
                          drivers_minus_loctime_ci95=boot_diff(yt, days, p["drivers"], p["loc_time"]))
        logging.info("ROLL %s %s", name, json.dumps({k: round(v, 4) for k, v in roll[name]["auc"].items()}))
    res["rolling"] = roll
    json.dump(res, open(os.path.join(OUT, "robustness_results.json"), "w"), indent=2)

    # ---------------- C. latency curve ----------------
    cache = os.path.join(OUT, "features_latency.parquet")
    keep = list(dict.fromkeys(BASE + [T, "t_h", "year", "month", "doy", "hour", "lat", "lon"]))
    if os.path.exists(cache):
        dl = pd.read_parquet(cache); names = json.load(open(cache + ".names.json"))
        names = {float(k): v for k, v in names.items()}
    else:
        dl, names = latency_features(df[keep].copy())
        dl.to_parquet(cache); json.dump({str(k): v for k, v in names.items()}, open(cache + ".names.json", "w"))
    # consistency check: L=1 rebuild must equal the refined features
    s1 = "_L1p0"
    chk = float(np.nanmax(np.abs(dl[f"frac3h_r500{s1}"].values - df["frac3h_r500"].values)))
    logging.info("L=1 consistency max abs diff: %.2e", chk)
    trm = df.year < 2023
    if use2020:
        trm &= df.year >= 2020
    tr, te = dl[trm.values], dl[(df.year >= 2023).values]; yt = te[T].values
    lat = {}
    for L in LATS:
        f = BASE + names[L]
        p = fit_multi(tr, te, f, seeds)
        a_io, a_raw, n_io = iono_auc(te, p)
        lat[str(L)] = dict(auc=float(roc_auc_score(yt, p)), iono_auc=a_io, iono_raw_auc=a_raw, n_iono=n_io)
        logging.info("LATENCY %.1f h: AUC=%.4f iono=%.4f (raw %.4f)", L, lat[str(L)]["auc"], a_io, a_raw)
    res["latency"] = lat; res["latency_consistency_maxdiff"] = chk
    json.dump(res, open(os.path.join(OUT, "robustness_results.json"), "w"), indent=2)
    logging.info("DONE")


if __name__ == "__main__":
    main()
