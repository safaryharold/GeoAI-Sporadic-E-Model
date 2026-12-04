"""Lifetime and spatial scale of sporadic-E occurrence from RO pairs.

For pairs of RO profiles (j earlier than i) separated by time lag dt and
great-circle distance d, we measure how strongly their Es labels co-vary:
  * raw:      Pearson (phi) correlation of the binary labels;
  * residual: correlation of label minus climatology, where climatology is
              the mean occurrence in the same 5 deg cell, month and 2 h local-time
              bin (2020-2024). This removes shared seasonal and diurnal
              structure and leaves the day-to-day "Es weather".
The residual correlation versus dt (d < 250 km) and versus d (dt < 1 h) is
fitted with A exp(-x / s) to give an e-folding lifetime (h) and length (km),
for all data and by magnetic-latitude band and season. Uncertainty: day-block
bootstrap over query days.

Uses 2020-2024 (COSMIC-2 and Spire era, dense sampling). Pairs with
dt < 1 min and d < 5 km are dropped (possible duplicate profiles).
Outputs: paper_outputs/es_scales/results.json, curves.csv
"""
import os, json
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.neighbors import BallTree

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "paper_outputs", "es_scales")
os.makedirs(OUT, exist_ok=True)
EARTH = 6371.0
DT_EDGES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 9, 12, 18, 24.0])
D_EDGES = np.array([0, 100, 200, 300, 400, 500, 650, 800, 1000.0])
N_QUERY = 80000
N_BOOT = 200
RNG = np.random.default_rng(0)


def load():
    d = pd.read_parquet(os.path.join(BASE, "paper_outputs", "persistence", "features_refined.parquet"),
                        columns=["lat", "lon", "t_h", "year", "month", "hour", "minutes", "mlat", "isSporE"])
    d = d[d.year >= 2020].reset_index(drop=True)
    lt = np.mod(d.hour + d.minutes / 60 + d.lon / 15, 24)
    key = [np.floor(d.lat / 5), np.floor(d.lon / 5), d.month, np.floor(lt / 2)]
    d["clim"] = d.groupby(key).isSporE.transform("mean")
    d["res"] = d.isSporE - d.clim
    d["band"] = pd.cut(d.mlat.abs(), [-1, 10, 20, 90], labels=["equatorial", "low", "mid"]).astype(str)
    d["season"] = d.month.map({12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                               6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})
    return d


def collect_pairs(d):
    """Return arrays of (query index, neighbour index, dt, dist) for sampled queries."""
    t = d.t_h.values; coords = np.radians(d[["lat", "lon"]].values)
    q_all = RNG.choice(len(d), size=min(N_QUERY, len(d)), replace=False)
    day = np.floor(t / 24).astype(int)
    out = []
    for dd in np.unique(day[q_all]):
        q = q_all[day[q_all] == dd]
        c = np.where((day >= dd - 1) & (day <= dd))[0]
        tree = BallTree(coords[c], metric="haversine")
        nb, dist = tree.query_radius(coords[q], r=D_EDGES[-1] / EARTH, return_distance=True)
        for qi, idx, ds in zip(q, nb, dist):
            j = c[idx]; dt = t[qi] - t[j]; km = ds * EARTH
            m = (dt > 0) & (dt < DT_EDGES[-1]) & ~((dt < 1 / 60) & (km < 5))
            if m.any():
                out.append(np.column_stack([np.full(m.sum(), qi), j[m], dt[m], km[m]]))
    a = np.vstack(out)
    return a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2], a[:, 3]


def corr(x, y):
    if len(x) < 30:
        return np.nan
    sx, sy = x.std(), y.std()
    return float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy)) if sx > 0 and sy > 0 else np.nan


def efold(x, r):
    ok = np.isfinite(r)
    try:
        (A, s), _ = curve_fit(lambda x, A, s: A * np.exp(-x / s), x[ok], r[ok], p0=[r[ok][0], x[ok].mean()],
                              bounds=([0, 1e-3], [1, 1e5]), maxfev=10000)
        return float(A), float(s)
    except Exception:
        return np.nan, np.nan


def curves(d, qi, nj, dt, km, sel=None):
    if sel is not None:
        m = sel[qi]; qi, nj, dt, km = qi[m], nj[m], dt[m], km[m]
    y = d.isSporE.values.astype(float); r = d.res.values
    near = km < 250; fast = dt < 1
    tb = np.digitize(dt, DT_EDGES) - 1; db = np.digitize(km, D_EDGES) - 1
    ct = {"raw": [], "res": [], "n": []}; cd = {"raw": [], "res": [], "n": []}
    for b in range(len(DT_EDGES) - 1):
        m = near & (tb == b)
        ct["raw"].append(corr(y[qi[m]], y[nj[m]])); ct["res"].append(corr(r[qi[m]], r[nj[m]])); ct["n"].append(int(m.sum()))
    for b in range(len(D_EDGES) - 1):
        m = fast & (db == b)
        cd["raw"].append(corr(y[qi[m]], y[nj[m]])); cd["res"].append(corr(r[qi[m]], r[nj[m]])); cd["n"].append(int(m.sum()))
    xt = (DT_EDGES[:-1] + DT_EDGES[1:]) / 2; xd = (D_EDGES[:-1] + D_EDGES[1:]) / 2
    At, tau = efold(xt, np.array(ct["res"])); Ad, L = efold(xd, np.array(cd["res"]))
    return dict(time=ct, dist=cd, tau_h=tau, A_t=At, L_km=L, A_d=Ad, n_pairs=int(len(qi)))


def bootstrap(d, qi, nj, dt, km, sel=None, n=N_BOOT):
    days = np.floor(d.t_h.values[qi] / 24).astype(int); ud = np.unique(days)
    idx = pd.Series(np.arange(len(qi))).groupby(days).apply(np.array).to_dict()
    taus, Ls = [], []
    for _ in range(n):
        ii = np.concatenate([idx[k] for k in RNG.choice(ud, len(ud))])
        c = curves(d, qi[ii], nj[ii], dt[ii], km[ii], sel)
        taus.append(c["tau_h"]); Ls.append(c["L_km"])
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return q(taus), q(Ls)


def main():
    d = load(); print("profiles", len(d), "rate", d.isSporE.mean())
    qi, nj, dt, km = collect_pairs(d); print("pairs", len(qi))
    res = {"x_time_h": ((DT_EDGES[:-1] + DT_EDGES[1:]) / 2).tolist(),
           "x_dist_km": ((D_EDGES[:-1] + D_EDGES[1:]) / 2).tolist(), "groups": {}}
    groups = {"all": None}
    for b in ["equatorial", "low", "mid"]:
        groups[f"band_{b}"] = (d.band.values == b)
    for s in ["DJF", "MAM", "JJA", "SON"]:
        groups[f"season_{s}"] = (d.season.values == s)
    for g, sel in groups.items():
        c = curves(d, qi, nj, dt, km, sel)
        c["tau_ci95"], c["L_ci95"] = bootstrap(d, qi, nj, dt, km, sel, n=N_BOOT if g == "all" else 100)
        res["groups"][g] = c
        print(f"{g:16s} pairs={c['n_pairs']:8d} tau={c['tau_h']:.2f} h {c['tau_ci95']}  L={c['L_km']:.0f} km {c['L_ci95']}", flush=True)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
