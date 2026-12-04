"""Final evaluation of the selected persistence nowcast on 2023-2024
(configuration fixed beforehand: multi-radius persistence, 1 h latency,
5-seed XGBoost average; train < 2023). Produces every statistic quoted in
the paper's persistence section from one place.
Outputs: paper_outputs/persistence/final_eval.json, final_test_predictions.csv
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

import cv_common as cv
import persistence_experiment as pe
import refine_persistence as rp
import robustness_persistence as rb
import validate_ionosonde as vi

OUT = pe.OUT
T = cv.TARGET
SEEDS = (0, 1, 2, 3, 4)


def main():
    df = pd.read_parquet(os.path.join(OUT, "features_refined.parquet"))
    tr, te = df[df.year < 2023], df[df.year >= 2023]
    y = te[T].values
    clim = tr.groupby(["month", "hour"])[T].mean()
    pc = np.array(pd.MultiIndex.from_arrays([te.month, te.hour]).map(clim.to_dict().get), float)
    clim_brier = brier_score_loss(y, np.nan_to_num(pc, nan=tr[T].mean()))
    preds = {"loc_time": rb.fit_multi(tr, te, pe.LOC_TIME), "drivers": rb.fit_multi(tr, te, pe.DRIVERS),
             "nowcast": rb.fit_multi(tr, te, rb.REFINED, SEEDS), "full_upper": rb.fit_multi(tr, te, cv.FEATURES)}
    res = {"n_test": int(len(te)), "test_rate": float(y.mean()), "clim_brier": float(clim_brier),
           "metrics": {k: pe.metrics(y, p, clim_brier) for k, p in preds.items()}}
    days = np.floor(te.t_h.values / 24).astype(int)
    ci, dci = pe.day_bootstrap(y, days, preds)
    res["auc_ci95"] = ci; res["auc_minus_drivers_ci95"] = dci
    # ionosonde (2023-2024)
    iono = vi.load_iono(); iono = iono[iono.year >= 2023]
    b = te[["lat", "lon", "year", "doy", "hour"]].copy(); b["y_true"] = y; b["n_prof"] = 1
    b["t_abs"] = vi.abs_hour(b.year.values, b.doy.values, b.hour.values)
    P = {}
    for k, p in preds.items():
        o = b.copy(); o["p_cal"] = p
        v = vi.match(iono, o).dropna(subset=["p_mean"]); P[k] = v.p_mean.values
    yi = v.es_flag.values; P["raw_ro_label"] = v.ro_frac.values
    io = {"n": int(len(yi)), "es_rate": float(yi.mean()), "auc": {k: float(roc_auc_score(yi, p)) for k, p in P.items()}}
    rng = np.random.default_rng(0); B = {k: [] for k in P}
    pairs = [("nowcast", "raw_ro_label"), ("nowcast", "drivers"), ("nowcast", "full_upper")]
    D = {f"{a}-{c}": [] for a, c in pairs}
    for _ in range(1000):
        i = rng.integers(0, len(yi), len(yi)); a = {k: roc_auc_score(yi[i], p[i]) for k, p in P.items()}
        for k in P:
            B[k].append(a[k])
        for x, c in pairs:
            D[f"{x}-{c}"].append(a[x] - a[c])
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    io["auc_ci95"] = {k: q(v) for k, v in B.items()}; io["diff_ci95"] = {k: q(v) for k, v in D.items()}
    res["ionosonde"] = io
    json.dump(res, open(os.path.join(OUT, "final_eval.json"), "w"), indent=2)
    out = te[["lat", "lon", "year", "doy", "hour"]].copy(); out["y_true"] = y
    for k, p in preds.items():
        out[f"p_{k}"] = p
    out.to_csv(os.path.join(OUT, "final_test_predictions.csv"), index=False)
    print(json.dumps({"metrics": res["metrics"], "auc_minus_drivers_ci95": dci, "ionosonde": io}, indent=1))


if __name__ == "__main__":
    main()
