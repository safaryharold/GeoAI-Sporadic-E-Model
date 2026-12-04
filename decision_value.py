"""Decision value of the 2023-2024 forecasts in the cost-loss framework
(Richardson 2000). A user pays C to protect against an Es event that would
otherwise cost L; alpha = C / L. For calibrated probabilities the optimal rule
is to protect when p >= alpha, so no threshold is tuned on the test data.
Relative value V = (E_clim - E_fcst) / (E_clim - E_perfect), with expenses per
unit loss E_clim = min(alpha, s), E_perfect = s * alpha,
E_fcst = alpha * P(protect) + P(miss), s = event base rate.
Uncertainty: day-block bootstrap of V(alpha) for each model.
Output: paper_outputs/decision_value/results.json
"""
import os, json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "paper_outputs", "decision_value")
os.makedirs(OUT, exist_ok=True)
ALPHAS = np.round(np.arange(0.02, 0.81, 0.02), 3)
MODELS = ["nowcast", "drivers", "loc_time"]
N_BOOT = 200


def value(y, p, alphas=ALPHAS):
    s = y.mean(); out = []
    for a in alphas:
        prot = p >= a
        e_f = a * prot.mean() + ((~prot) & (y == 1)).mean()
        e_c = min(a, s); e_p = s * a
        out.append((e_c - e_f) / (e_c - e_p) if e_c > e_p else np.nan)
    return np.array(out)


def main():
    d = pd.read_csv(os.path.join(BASE, "paper_outputs", "persistence", "final_test_predictions.csv"))
    y = d.y_true.values
    days = (pd.to_datetime(d.year.astype(str), format="%Y") + pd.to_timedelta(d.doy - 1, unit="D")).values
    ud, inv = np.unique(days, return_inverse=True)
    groups = pd.Series(np.arange(len(d))).groupby(inv).apply(np.array).values
    rng = np.random.default_rng(0)
    res = {"alpha": ALPHAS.tolist(), "base_rate": float(y.mean()), "V": {}, "V_ci95": {}}
    P = {m: d[f"p_{m}"].values for m in MODELS}
    for m in MODELS:
        res["V"][m] = value(y, P[m]).tolist()
    B = {m: [] for m in MODELS}; D = []
    for _ in range(N_BOOT):
        ii = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        v = {m: value(y[ii], P[m][ii]) for m in MODELS}
        for m in MODELS:
            B[m].append(v[m])
        D.append(v["nowcast"] - v["drivers"])
    for m in MODELS:
        res["V_ci95"][m] = [np.nanpercentile(B[m], 2.5, axis=0).tolist(), np.nanpercentile(B[m], 97.5, axis=0).tolist()]
    res["nowcast_minus_drivers_ci95"] = [np.nanpercentile(D, 2.5, axis=0).tolist(), np.nanpercentile(D, 97.5, axis=0).tolist()]
    V = {m: np.array(res["V"][m]) for m in MODELS}
    res["summary"] = {m: dict(max_V=float(np.nanmax(V[m])), alpha_at_max=float(ALPHAS[np.nanargmax(V[m])]),
                              alpha_range_V_pos=[float(ALPHAS[V[m] > 0].min()), float(ALPHAS[V[m] > 0].max())]
                              if (V[m] > 0).any() else None) for m in MODELS}
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)
    print(json.dumps(res["summary"], indent=1))
    for a in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]:
        k = int(np.argmin(np.abs(ALPHAS - a)))
        print(a, {m: round(V[m][k], 3) for m in MODELS},
              [round(res["nowcast_minus_drivers_ci95"][0][k], 3), round(res["nowcast_minus_drivers_ci95"][1][k], 3)])


if __name__ == "__main__":
    main()
