"""Robustness CV: contiguous spatial holdouts + temporal holdouts for XGBoost.
Same features, hyperparameters, imputation, calibration and metrics as
sporE_gbm_paper.py; contiguous holdouts use the correct 300 km great-circle
buffer (cv_common.apply_buffer)."""
import os, json, logging
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, log_loss)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import BallTree
import xgboost as xgb

import cv_common as cv
ece = cv.ece

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "paper_outputs", "robustness")
os.makedirs(OUT, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(os.path.join(OUT,"run.log"),mode="w"),logging.StreamHandler()])

CORE = ["lat","lon","alt","S4","bz","speed","proton_density","electric_field","symh"]
EXTRA = ["sunspot","f10","proton_flux_1_mev","proton_flux_2_mev","proton_flux_4_mev",
         "proton_flux_10_mev","proton_flux_30_mev","proton_flux_60_mev"]
CYCLIC = ["sin_lt","cos_lt","sin_month","cos_month","sin_doy","cos_doy"]
MISS = [c+"_missing" for c in CORE[4:]]
FEATURES = CORE+EXTRA+CYCLIC+MISS
TARGET="isSporE"
EARTH=6371.0

def run_partition(dtr_raw,dte,tag,use_buffer=True):
    if use_buffer:
        dtr=cv.apply_buffer(dtr_raw,dte,cv.BUFFER_KM)
    else:
        dtr=dtr_raw
    tr,va=train_test_split(np.arange(len(dtr)),test_size=0.2,
                           random_state=42,stratify=dtr[TARGET].values)
    dtrn=dtr.iloc[tr]; dva=dtr.iloc[va]
    meds={c:float(dtrn[c].median()) for c in FEATURES}
    Xtr=dtrn[FEATURES].fillna(pd.Series(meds)).values
    Xva=dva[FEATURES].fillna(pd.Series(meds)).values
    Xte=dte[FEATURES].fillna(pd.Series(meds)).values
    m=xgb.XGBClassifier(n_estimators=400,max_depth=6,learning_rate=0.05,
        subsample=0.8,colsample_bytree=0.8,tree_method="hist",
        objective="binary:logistic",eval_metric="logloss",n_jobs=-1,
        random_state=42)  # identical to the main pipeline (no early stopping)
    m.fit(Xtr,dtrn[TARGET].values)
    pv=m.predict_proba(Xva)[:,1]; pt=m.predict_proba(Xte)[:,1]
    iso=IsotonicRegression(out_of_bounds="clip").fit(pv,dva[TARGET].values)
    pc=iso.predict(pt)
    y=dte[TARGET].values
    return dict(tag=tag,n_train=len(dtr),n_test=len(dte),
        roc=roc_auc_score(y,pc),pra=average_precision_score(y,pc),
        brier=brier_score_loss(y,pc),logloss=log_loss(y,pc),
        ece=ece(y,pc))

def main():
    df=cv.load_data()
    logging.info("rows=%d pos=%.3f",len(df),df[TARGET].mean())

    results=[]
    # --- contiguous spatial holdouts: 4 macro-quadrants ---
    lat_mid,lon_mid=-10.0,-57.5
    df["macro"]=np.select(
        [(df.lat>=lat_mid)&(df.lon>=lon_mid),(df.lat>=lat_mid)&(df.lon<lon_mid),
         (df.lat<lat_mid)&(df.lon>=lon_mid)],
        ["NE","NW","SE"],default="SW")
    for reg in ["NE","NW","SE","SW"]:
        dte=df[df.macro==reg]; dtr=df[df.macro!=reg]
        logging.info("contiguous holdout %s test=%d",reg,len(dte))
        results.append(run_partition(dtr,dte,f"spatial_{reg}"))
    # --- temporal holdouts ---
    # tag = training period: train_pre2013 -> train <2013, test >=2013, etc.
    for yr,tag in [(2013,"temp_trainpre2013"),(2013,"temp_trainpost2013"),(2011,"temp_trainpre2011")]:
        if "trainpre" in tag:
            dte=df[df.year>=yr]; dtr=df[df.year<yr]
        else:
            dte=df[df.year<yr]; dtr=df[df.year>=yr]
        logging.info("temporal holdout %s test=%d train=%d",tag,len(dte),len(dtr))
        results.append(run_partition(dtr,dte,tag,use_buffer=False))
    pd.DataFrame(results).to_csv(os.path.join(OUT,"robustness_metrics.csv"),index=False)
    logging.info("DONE\n%s",pd.DataFrame(results).to_string(index=False))

if __name__=="__main__":
    main()
