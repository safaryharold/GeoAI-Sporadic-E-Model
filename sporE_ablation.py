"""
Feature ablation for the paper: XGBoost under spatial block CV,
dropping the RO-observable features (S4, alt) to quantify how much
skill comes from independent drivers vs. the detection signature itself.
"""
import os, json, logging, sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import BallTree

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "combined_data.csv")
OUT_DIR = os.path.join(BASE, "paper_outputs", "ablation")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET = "isSporE"
SEEDS = [42, 123]
N_FOLDS = 5
REGION_LAT_BIN = REGION_LON_BIN = 10.0
BUFFER_KM = 300.0
SENTINELS = [99999.9, 9999.99, 999.99]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.FileHandler(os.path.join(OUT_DIR, "run.log"), mode="w"),
                              logging.StreamHandler(sys.stdout)])

def standardize_columns(df):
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

def add_features(df):
    df = df.copy()
    if "doy" not in df.columns and "time" in df.columns:
        df["doy"] = pd.to_datetime(df["time"], errors="coerce").dt.dayofyear
    lt = df["hour"].astype(float) * 60 + df["minutes"].astype(float)
    df["sin_lt"] = np.sin(2*np.pi*lt/1440); df["cos_lt"] = np.cos(2*np.pi*lt/1440)
    # geomagnetic latitude (centered dipole, IGRF2020 pole approx, fixed)
    latr=np.radians(df["lat"].astype(float)); lonr=np.radians(df["lon"].astype(float))
    plat,plon=np.radians(80.65),np.radians(-72.68)
    cosd=np.sin(latr)*np.sin(plat)+np.cos(latr)*np.cos(plat)*np.cos(lonr-plon)
    df["mlat"]=90.0-np.degrees(np.arccos(np.clip(cosd,-1,1)))
    # true local time from longitude
    ltl=(df["hour"].astype(float)+df["lon"].astype(float)/15.0)%24.0
    df["sin_ltl"]=np.sin(2*np.pi*ltl/24.0); df["cos_ltl"]=np.cos(2*np.pi*ltl/24.0)
    m = df["month"].astype(float)
    df["sin_month"] = np.sin(2*np.pi*(m-1)/12); df["cos_month"] = np.cos(2*np.pi*(m-1)/12)
    d = df["doy"].astype(float)
    df["sin_doy"] = np.sin(2*np.pi*(d-1)/365.25); df["cos_doy"] = np.cos(2*np.pi*(d-1)/365.25)
    df["region_bin"] = ((df["lat"]/REGION_LAT_BIN).round().astype(int).astype(str) + "_" +
                        (df["lon"]/REGION_LON_BIN).round().astype(int).astype(str))
    return df

def ece(y, p, n_bins=15):
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    bins = np.linspace(0,1,n_bins+1); e = 0.0
    for i in range(n_bins):
        lo,hi = bins[i],bins[i+1]
        mask = (p>=lo)&(p<hi) if i<n_bins-1 else (p>=lo)&(p<=hi)
        if mask.sum()==0: continue
        e += (mask.sum()/len(y))*abs(y[mask].mean()-p[mask].mean())
    return float(e)

def ev(y,p):
    p=np.clip(np.asarray(p,float),1e-7,1-1e-7); y=np.asarray(y).astype(int)
    return {"roc_auc":float(roc_auc_score(y,p)),"pr_auc":float(average_precision_score(y,p)),
            "brier":float(brier_score_loss(y,p)),"logloss":float(log_loss(y,p)),"ece":ece(y,p)}

def apply_buffer(tr, te, km):
    if len(tr)==0 or len(te)==0: return tr
    cte = np.vstack([np.radians(te["lat"].values), np.radians(te["lon"].values)]).T
    ctr = np.vstack([np.radians(tr["lat"].values), np.radians(tr["lon"].values)]).T
    tree = BallTree(cte, metric="haversine")
    ind = tree.query_radius(ctr, r=km/6371.0, count_only=False)
    near = np.array([len(x)>0 for x in ind])
    return tr.loc[~near].copy()

FULL = ["lat","lon","alt","S4","bz","speed","proton_density","electric_field","symh",
        "sunspot","f10","proton_flux_1_mev","proton_flux_2_mev","proton_flux_4_mev",
        "proton_flux_10_mev","proton_flux_30_mev","proton_flux_60_mev",
        "sin_lt","cos_lt","sin_month","cos_month","sin_doy","cos_doy",
        "bz_missing","speed_missing","proton_density_missing","electric_field_missing","symh_missing"]

ABLATIONS = {
    "no_ro_signature": [c for c in FULL if c not in ("S4","alt")],
    "drivers_only":    [c for c in FULL if c in
                        list(("bz","speed","proton_density","electric_field","symh",
                         "sunspot","f10","sin_lt","cos_lt","sin_month","cos_month",
                         "sin_doy","cos_doy","lat","lon")) +
                        [f"{c}_missing" for c in
                         ("bz","speed","proton_density","electric_field","symh")]],
    "geo_time_only":   ["lat","lon","sin_lt","cos_lt","sin_month","cos_month",
                        "sin_doy","cos_doy"],
    "full_geo":        FULL + ["mlat","sin_ltl","cos_ltl"],
}

logging.info("Loading data...")
df = pd.read_csv(DATA_PATH, na_values=SENTINELS, low_memory=False)
df = standardize_columns(df)
df["time"] = pd.to_datetime(df["time"], errors="coerce") if "time" in df.columns else pd.NaT
num_cols = ["lat","lon","alt","S4","year","month","hour","minutes","doy",
            "bz","speed","proton_density","electric_field","symh","sunspot","f10",
            "proton_flux_1_mev","proton_flux_2_mev","proton_flux_4_mev",
            "proton_flux_10_mev","proton_flux_30_mev","proton_flux_60_mev"]
for c in num_cols:
    if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=["lat","lon","alt","S4",TARGET]); df[TARGET]=df[TARGET].astype(int)
df = add_features(df).sort_values("time").reset_index(drop=True)
for c in ["bz","speed","proton_density","electric_field","symh"]:
    df[c+"_missing"] = df[c].isna().astype(np.int8)

only = sys.argv[1].split(",") if len(sys.argv)>1 else None
results=[]
for ab_name, feats in ABLATIONS.items():
    if only and ab_name not in only: continue
    for seed in SEEDS:
        blocks = df["region_bin"].unique()
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold_id,(trb,teb) in enumerate(kf.split(blocks)):
            dte = df[df["region_bin"].isin(set(blocks[teb]))]
            dtr = apply_buffer(df[df["region_bin"].isin(set(blocks[trb]))], dte, BUFFER_KM)
            if len(dtr)<500 or len(dte)<200: continue
            tri,vai = train_test_split(np.arange(len(dtr)), test_size=0.2,
                                       random_state=seed, stratify=dtr[TARGET].values)
            dtr_i=dtr.iloc[tri]; dva=dtr.iloc[vai]
            meds={}
            for c in feats:
                if df[c].dtype.kind in "fc":
                    med=dtr_i[c].median(); meds[c]=float(med) if pd.notna(med) else 0.0
                    dtr[c]=dtr[c].fillna(meds[c]); dte[c]=dte[c].fillna(meds[c])
            dtr_i=dtr.iloc[tri]; dva=dtr.iloc[vai]
            m = xgb.XGBClassifier(n_estimators=400,max_depth=6,learning_rate=0.05,
                                  subsample=0.8,colsample_bytree=0.8,tree_method="hist",
                                  eval_metric="logloss",random_state=0,n_jobs=-1)
            m.fit(dtr_i[feats].values, dtr_i[TARGET].values)
            pva=m.predict_proba(dva[feats].values)[:,1]; pte=m.predict_proba(dte[feats].values)[:,1]
            iso=IsotonicRegression(out_of_bounds="clip").fit(pva,dva[TARGET].values)
            results.append({"ablation":ab_name,"seed":seed,"fold_id":fold_id,
                            **{f"cal_{k}":v for k,v in ev(dte[TARGET].values,iso.predict(pte)).items()}})
            logging.info("%s seed=%d fold=%d auc=%.3f",ab_name,seed,fold_id,results[-1]["cal_roc_auc"])

rdf=pd.DataFrame(results)
outname="ablation_metrics"+("_"+sys.argv[1].replace(",","_") if len(sys.argv)>1 else "")+".csv"
rdf.to_csv(os.path.join(OUT_DIR,outname),index=False)
print(rdf.groupby("ablation")[["cal_roc_auc","cal_pr_auc","cal_brier","cal_ece"]].agg(["mean","std"]))
