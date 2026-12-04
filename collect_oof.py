"""
Re-run spatial CV storing pooled out-of-fold predictions for every model,
so publication figures can overlay ROC/PR/calibration across models.
Same protocol as sporE_gbm_paper.py.
"""
import os, json, logging, sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import BallTree

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "combined_data.csv")
OUT_DIR = os.path.join(BASE, "paper_outputs", "oof")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET = "isSporE"
SEEDS = [42, 123]; N_FOLDS = 5
REGION_LAT_BIN = REGION_LON_BIN = 10.0
BUFFER_KM = 300.0; VAL_FRAC = 0.20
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
    lt = df["hour"].astype(float)*60 + df["minutes"].astype(float)
    df["sin_lt"]=np.sin(2*np.pi*lt/1440); df["cos_lt"]=np.cos(2*np.pi*lt/1440)
    m = df["month"].astype(float)
    df["sin_month"]=np.sin(2*np.pi*(m-1)/12); df["cos_month"]=np.cos(2*np.pi*(m-1)/12)
    d = df["doy"].astype(float)
    df["sin_doy"]=np.sin(2*np.pi*(d-1)/365.25); df["cos_doy"]=np.cos(2*np.pi*(d-1)/365.25)
    df["region_bin"] = ((df["lat"]/REGION_LAT_BIN).round().astype(int).astype(str)+"_"+
                        (df["lon"]/REGION_LON_BIN).round().astype(int).astype(str))
    return df

def apply_buffer(tr, te, km):
    if len(tr)==0 or len(te)==0: return tr
    cte = np.vstack([np.radians(te["lat"].values), np.radians(te["lon"].values)]).T
    ctr = np.vstack([np.radians(tr["lat"].values), np.radians(tr["lon"].values)]).T
    tree = BallTree(cte, metric="haversine")
    ind = tree.query_radius(ctr, r=km/6371.0, count_only=False)
    near = np.array([len(x)>0 for x in ind])
    return tr.loc[~near].copy()

def make_models():
    return {
        "logreg": LogisticRegression(max_iter=2000),
        "rf": RandomForestClassifier(n_estimators=150, random_state=0, n_jobs=-1,
                                     max_depth=25, class_weight="balanced_subsample"),
        "hgb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                              max_leaf_nodes=31, random_state=0),
        "xgb": xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                 eval_metric="logloss", random_state=0, n_jobs=-1),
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

CORE = ["lat","lon","alt","S4","bz","speed","proton_density","electric_field","symh"]
EXTRA = ["sunspot","f10","proton_flux_1_mev","proton_flux_2_mev","proton_flux_4_mev",
         "proton_flux_10_mev","proton_flux_30_mev","proton_flux_60_mev"]
CYCLIC = ["sin_lt","cos_lt","sin_month","cos_month","sin_doy","cos_doy"]
MISS = [c+"_missing" for c in CORE[4:]]
FEATURES = CORE + EXTRA + CYCLIC + MISS

store = {m: [] for m in make_models()}
for seed in SEEDS:
    blocks = df["region_bin"].unique()
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fold_id,(trb,teb) in enumerate(kf.split(blocks)):
        dte = df[df["region_bin"].isin(set(blocks[teb]))]
        dtr = apply_buffer(df[df["region_bin"].isin(set(blocks[trb]))], dte, BUFFER_KM)
        if len(dtr)<500 or len(dte)<200: continue
        tri,vai = train_test_split(np.arange(len(dtr)), test_size=VAL_FRAC,
                                   random_state=seed, stratify=dtr[TARGET].values)
        dtr_i=dtr.iloc[tri]; dva=dtr.iloc[vai]
        meds={}
        for c in FEATURES:
            if df[c].dtype.kind in "fc":
                med=dtr_i[c].median(); meds[c]=float(med) if pd.notna(med) else 0.0
                dtr[c]=dtr[c].fillna(meds[c]); dte[c]=dte[c].fillna(meds[c])
        dtr_i=dtr.iloc[tri]; dva=dtr.iloc[vai]
        Xtr=dtr_i[FEATURES].values; ytr=dtr_i[TARGET].values
        Xva=dva[FEATURES].values; yva=dva[TARGET].values
        Xte=dte[FEATURES].values; yte=dte[TARGET].values
        for mname,model in make_models().items():
            if mname=="logreg":
                sc=StandardScaler().fit(Xtr); Xt,Xv,Xe=sc.transform(Xtr),sc.transform(Xva),sc.transform(Xte)
            else:
                Xt,Xv,Xe=Xtr,Xva,Xte
            model.fit(Xt,ytr)
            pva=model.predict_proba(Xv)[:,1]; pte=model.predict_proba(Xe)[:,1]
            try:
                iso=IsotonicRegression(out_of_bounds="clip").fit(pva,yva)
                pte_c=iso.predict(pte)
            except Exception:
                pte_c=pte
            store[mname].append(pd.DataFrame({
                "seed":seed,"fold_id":fold_id,"y_true":yte,"p_cal":pte_c,
                "lat":dte["lat"].values,"lon":dte["lon"].values,
                "month":dte["month"].values,"hour":dte["hour"].values,
                "doy":dte["doy"].values,"year":dte["year"].values}))
            logging.info("seed=%d fold=%d %s done",seed,fold_id,mname)

for mname,parts in store.items():
    allp = pd.concat(parts, ignore_index=True)
    allp.to_csv(os.path.join(OUT_DIR, f"{mname}_oof.csv"), index=False)
    logging.info("saved %s (%d rows)", mname, len(allp))
logging.info("DONE")
