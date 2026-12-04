"""Shared data loading and spatial-CV protocol.

Reproduces exactly the data preparation and fold assignment of
collect_oof.py / sporE_gbm_paper.py (time-sorted rows, 10-deg tiles,
KFold over tiles with seeds 42/123, 300 km great-circle buffer), so every
model in the paper is evaluated on identical partitions.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "combined_data.csv")
TARGET = "isSporE"
SEEDS = [42, 123]
N_FOLDS = 5
REGION_BIN = 10.0
BUFFER_KM = 300.0
EARTH_KM = 6371.0
SENTINELS = [99999.9, 9999.99, 999.99]

CORE = ["lat", "lon", "alt", "S4", "bz", "speed", "proton_density", "electric_field", "symh"]
EXTRA = ["sunspot", "f10", "proton_flux_1_mev", "proton_flux_2_mev", "proton_flux_4_mev",
         "proton_flux_10_mev", "proton_flux_30_mev", "proton_flux_60_mev"]
CYCLIC = ["sin_lt", "cos_lt", "sin_month", "cos_month", "sin_doy", "cos_doy"]
MISS = [c + "_missing" for c in CORE[4:]]
FEATURES = CORE + EXTRA + CYCLIC + MISS

# Fold sizes produced by sporE_gbm_paper.py / collect_oof.py (used as a check).
EXPECTED_TEST_SIZES = {(42, 0): 299053, (42, 1): 268700, (42, 2): 236912, (42, 3): 194105,
                       (42, 4): 275473, (123, 0): 270025, (123, 1): 374764, (123, 2): 222903,
                       (123, 3): 235613, (123, 4): 170938}


def _standardize_columns(df):
    df.columns = [c.strip() for c in df.columns]
    rename = {}
    for c in df.columns:
        cl = c.strip().lower().replace("_", " ")
        if cl == "proton density": rename[c] = "proton_density"
        elif cl == "electric field": rename[c] = "electric_field"
        elif cl == "symh": rename[c] = "symh"
        elif cl == "bz": rename[c] = "bz"
        elif cl == "speed": rename[c] = "speed"
        elif cl == "time": rename[c] = "time"
        elif cl == "s4": rename[c] = "S4"
        elif cl == "isspore": rename[c] = "isSporE"
        else: rename[c] = c.strip().lower()
    return df.rename(columns=rename)


def load_data(path=DATA_PATH):
    df = pd.read_csv(path, na_values=SENTINELS, low_memory=False)
    df = _standardize_columns(df)
    df["time"] = pd.to_datetime(df["time"], errors="coerce") if "time" in df.columns else pd.NaT
    num_cols = ["lat", "lon", "alt", "S4", "year", "month", "hour", "minutes", "doy"] + CORE[4:] + EXTRA
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["lat", "lon", "alt", "S4", TARGET])
    df[TARGET] = df[TARGET].astype(int)
    if "doy" not in df.columns:
        df["doy"] = df["time"].dt.dayofyear
    lt = df["hour"].astype(float) * 60 + df["minutes"].astype(float)
    df["sin_lt"] = np.sin(2 * np.pi * lt / 1440); df["cos_lt"] = np.cos(2 * np.pi * lt / 1440)
    m = df["month"].astype(float)
    df["sin_month"] = np.sin(2 * np.pi * (m - 1) / 12); df["cos_month"] = np.cos(2 * np.pi * (m - 1) / 12)
    d = df["doy"].astype(float)
    df["sin_doy"] = np.sin(2 * np.pi * (d - 1) / 365.25); df["cos_doy"] = np.cos(2 * np.pi * (d - 1) / 365.25)
    df["region_bin"] = ((df["lat"] / REGION_BIN).round().astype(int).astype(str) + "_" +
                        (df["lon"] / REGION_BIN).round().astype(int).astype(str))
    df = df.sort_values("time").reset_index(drop=True)
    for c in CORE[4:]:
        df[c + "_missing"] = df[c].isna().astype(np.int8)
    return df


def apply_buffer(tr, te, km=BUFFER_KM):
    """Drop training rows within `km` great-circle distance of any test row."""
    if len(tr) == 0 or len(te) == 0:
        return tr
    cte = np.radians(te[["lat", "lon"]].values)
    ctr = np.radians(tr[["lat", "lon"]].values)
    tree = BallTree(cte, metric="haversine")
    near = tree.query_radius(ctr, r=km / EARTH_KM, count_only=True) > 0
    return tr.loc[~near]


def spatial_folds(df, seeds=SEEDS, buffer_km=BUFFER_KM, check=True):
    """Yield (seed, fold_id, train_df_buffered, test_df) exactly as the tree pipeline."""
    for seed in seeds:
        blocks = df["region_bin"].unique()
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold_id, (trb, teb) in enumerate(kf.split(blocks)):
            dte = df[df["region_bin"].isin(set(blocks[teb]))]
            dtr = apply_buffer(df[df["region_bin"].isin(set(blocks[trb]))], dte, buffer_km)
            if check and (seed, fold_id) in EXPECTED_TEST_SIZES:
                exp = EXPECTED_TEST_SIZES[(seed, fold_id)]
                assert len(dte) == exp, f"fold mismatch seed={seed} fold={fold_id}: {len(dte)} != {exp}"
            yield seed, fold_id, dtr, dte


def ece(y, p, nb=15):
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    bins = np.linspace(0, 1, nb + 1); e = 0.0
    for i in range(nb):
        m = (p >= bins[i]) & ((p < bins[i + 1]) if i < nb - 1 else (p <= bins[i + 1]))
        if m.sum():
            e += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return float(e)


def haversine_km(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))
