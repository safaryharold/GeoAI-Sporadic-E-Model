"""Do physically motivated lower-atmosphere drivers add information?

Candidate blocks (all available in real time, no RO detector output):
  LUNAR  lunar semidiurnal tidal phase, sin/cos(2 * 2pi * LLT / 24) with
         lunar local time LLT = solar local time - lunar age * 24 / 29.53,
         plus the fortnightly phase sin/cos(2 * 2pi * age / 29.53).
         (Lunar tidal modulation of Es is documented, e.g. Haldoupis & Pancheva.)
  QBO    NOAA PSL 30 hPa equatorial zonal wind index, previous month's value
         (published with about one month delay) and its 3-month change.
  HWM    HWM14 quiet-time neutral wind at 110 km and vertical wind shears at
         105, 115 and 125 km (hwm_features.py), the wind-shear-theory inputs.
         Added to the protocol after the first three dev numbers had been
         logged (drivers, nowcast, drivers+lunar), before any other result.

Pre-declared protocol (written before any result was seen):
  1. DEV: train < 2022, evaluate 2022. Compare
       drivers vs drivers + block            (single seed)
       nowcast vs nowcast + block            (5-seed average, as in the paper)
     A block is ADOPTED into the nowcast only if nowcast + block improves dev
     ROC-AUC by more than 0.002; if several qualify, the best is taken.
  2. TEST: train < 2023, evaluate 2023-2024 once, for every variant (reported
     whatever the dev decision), with day-block bootstrap CIs of the
     difference versus the corresponding base model.
Outputs: paper_outputs/physics_drivers/results.json, run.log
"""
import os, json, logging
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import cv_common as cv
import persistence_experiment as pe
import robustness_persistence as rb

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "paper_outputs", "physics_drivers")
os.makedirs(OUT, exist_ok=True)
T = cv.TARGET
SYN = 29.530588853               # synodic month, days
NEW_MOON_2000 = 5.7597           # 2000-01-06 18:14 UT, days after 2000-01-01 00:00
SEEDS5 = (0, 1, 2, 3, 4)
THRESH = 0.002
LUNAR = ["lun_sd_sin", "lun_sd_cos", "lun_fn_sin", "lun_fn_cos"]
QBO = ["qbo_prev", "qbo_d3"]
from hwm_features import HWM


def load_qbo():
    rows = []
    for line in open(os.path.join(BASE, "ancillary", "qbo_psl.data")).read().splitlines()[1:]:
        p = line.split()
        if len(p) != 13:
            break
        y = int(p[0])
        for m, v in enumerate(p[1:], 1):
            v = float(v)
            rows.append((y, m, np.nan if v < -99 else v))
    q = pd.DataFrame(rows, columns=["year", "month", "u30"]).sort_values(["year", "month"])
    q["qbo_prev"] = q.u30.shift(1)                       # previous month (real-time available)
    q["qbo_d3"] = q.u30.shift(1) - q.u30.shift(4)        # 3-month change, also lagged
    return q[["year", "month", "qbo_prev", "qbo_d3"]]


def add_features(df):
    d = df.t_h.values / 24.0
    age = np.mod(d - NEW_MOON_2000, SYN)
    lt = np.mod(df.hour.values + df.minutes.values / 60.0 + df.lon.values / 15.0, 24.0)
    llt = np.mod(lt - age * 24.0 / SYN, 24.0)
    df["lun_sd_sin"] = np.sin(4 * np.pi * llt / 24); df["lun_sd_cos"] = np.cos(4 * np.pi * llt / 24)
    df["lun_fn_sin"] = np.sin(4 * np.pi * age / SYN); df["lun_fn_cos"] = np.cos(4 * np.pi * age / SYN)
    df = df.merge(load_qbo(), on=["year", "month"], how="left")
    h = pd.read_parquet(os.path.join(OUT, "hwm_features.parquet"))
    assert np.allclose(h.t_h.values, df.t_h.values) and np.allclose(h.lat.values, df.lat.values)
    for c in HWM:
        df[c] = h[c].values
    return df


def auc(y, p):
    return float(roc_auc_score(y, p))


def main():
    logging.getLogger().handlers.clear()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(OUT, "run.log"), mode="w"),
                                  logging.StreamHandler()])
    df = pd.read_parquet(os.path.join(pe.OUT, "features_refined.parquet"))
    n0 = len(df); df = add_features(df); assert len(df) == n0
    logging.info("QBO missing fraction: %.4f", df.qbo_prev.isna().mean())
    blocks = {"lunar": LUNAR, "qbo": QBO, "hwm": HWM, "all_physics": LUNAR + QBO + HWM}
    variants = {"drivers": (pe.DRIVERS, (0,)), "nowcast": (rb.REFINED, SEEDS5)}
    for b, cols in blocks.items():
        variants[f"drivers+{b}"] = (pe.DRIVERS + cols, (0,))
        variants[f"nowcast+{b}"] = (rb.REFINED + cols, SEEDS5)
    res = {"protocol": __doc__, "threshold": THRESH}

    # ---------------- 1. DEV ----------------
    tr, te = df[df.year < 2022], df[df.year == 2022]; y = te[T].values
    dev = {}
    for k, (f, s) in variants.items():
        dev[k] = auc(y, rb.fit_multi(tr, te, f, s)); logging.info("DEV %-20s %.4f", k, dev[k])
    gains = {b: dev[f"nowcast+{b}"] - dev["nowcast"] for b in blocks}
    ok = {b: g for b, g in gains.items() if g > THRESH}
    adopted = max(ok, key=ok.get) if ok else None
    res["dev"] = dict(auc=dev, nowcast_gain=gains,
                      drivers_gain={b: dev[f"drivers+{b}"] - dev["drivers"] for b in blocks},
                      adopted=adopted)
    logging.info("DEV decision: adopted block = %s (gains %s)", adopted, json.dumps(gains))
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)

    # ---------------- 2. TEST (once) ----------------
    tr, te = df[df.year < 2023], df[df.year >= 2023]; y = te[T].values
    days = np.floor(te.t_h.values / 24).astype(int)
    P = {k: rb.fit_multi(tr, te, f, s) for k, (f, s) in variants.items()}
    test = {"auc": {k: auc(y, p) for k, p in P.items()}, "diff_ci95": {}}
    for b in blocks:
        for base in ("drivers", "nowcast"):
            k = f"{base}+{b}"
            test["diff_ci95"][k] = dict(diff=test["auc"][k] - test["auc"][base],
                                        ci95=rb.boot_diff(y, days, P[k], P[base]))
    res["test"] = test
    for k, v in test["auc"].items():
        logging.info("TEST %-20s %.4f", k, v)
    logging.info("TEST diffs %s", json.dumps(test["diff_ci95"], indent=1))
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)
    out = te[["lat", "lon", "year", "doy", "hour"]].copy(); out["y_true"] = y
    for k, p in P.items():
        out[f"p_{k}"] = p
    out.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)
    logging.info("DONE")


if __name__ == "__main__":
    main()
