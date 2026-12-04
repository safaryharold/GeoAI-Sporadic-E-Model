"""
Sporadic-E nowcasting: gradient-boosted trees benchmark
=========================================================
Data : combined_data.csv (GNSS-RO detections + OMNI solar-wind drivers)
CV   : spatial block K-fold (10 deg bins) + 300 km buffer exclusion
Models: LogisticRegression, RandomForest, XGBoost, HistGradientBoosting
Eval : ROC-AUC, PR-AUC, Brier, log-loss, ECE; pooled out-of-fold preds
Calib: isotonic regression on inner validation split
Thresh: tuned on validation (min_recall=0.90 / min_cost), applied to test
Outputs: paper_outputs/
"""
import os, json, logging, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve,
                             confusion_matrix, classification_report,
                             brier_score_loss, log_loss)
from sklearn.calibration import calibration_curve
from sklearn.neighbors import BallTree
import xgboost as xgb
import shap

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "combined_data.csv")
OUT_DIR = os.path.join(BASE, "paper_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET = "isSporE"
SEEDS = [42, 123]
N_FOLDS = 5
REGION_LAT_BIN = 10.0
REGION_LON_BIN = 10.0
BUFFER_KM = 300.0
VAL_FRAC = 0.20
MIN_RECALL = 0.90
COST_FN = 5.0
COST_FP = 1.0
SENTINELS = [99999.9, 9999.99, 999.99]
PLOTS_DPI = 300

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.FileHandler(os.path.join(OUT_DIR, "run.log"), mode="w"),
                              logging.StreamHandler(sys.stdout)])

# ---------------------------------------------------------------- data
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
    # doy from Time if missing
    if "doy" not in df.columns and "time" in df.columns:
        dt = pd.to_datetime(df["time"], errors="coerce")
        df["doy"] = dt.dt.dayofyear
    lt = df["hour"].astype(float) * 60.0 + df["minutes"].astype(float)
    df["sin_lt"] = np.sin(2 * np.pi * lt / 1440.0)
    df["cos_lt"] = np.cos(2 * np.pi * lt / 1440.0)
    m = df["month"].astype(float)
    df["sin_month"] = np.sin(2 * np.pi * (m - 1) / 12.0)
    df["cos_month"] = np.cos(2 * np.pi * (m - 1) / 12.0)
    d = df["doy"].astype(float)
    df["sin_doy"] = np.sin(2 * np.pi * (d - 1) / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * (d - 1) / 365.25)
    df["region_bin"] = ((df["lat"] / REGION_LAT_BIN).round().astype(int).astype(str) + "_" +
                        (df["lon"] / REGION_LON_BIN).round().astype(int).astype(str))
    return df

# ---------------------------------------------------------------- metrics
def ece_score(y_true, y_prob, n_bins=15):
    y_true = np.asarray(y_true).astype(int); y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0, 1, n_bins + 1); ece = 0.0; n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if mask.sum() == 0: continue
        ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)

def evaluate(y_true, p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y_true).astype(int)
    return {"roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "logloss": float(log_loss(y, p)),
            "ece": ece_score(y, p)}

def haversine_balltree(lat_deg, lon_deg):
    coords = np.vstack([np.radians(lat_deg), np.radians(lon_deg)]).T
    return BallTree(coords, metric="haversine"), coords

def apply_spatial_buffer(train_df, test_df, buffer_km):
    if len(train_df) == 0 or len(test_df) == 0:
        return train_df
    tree_test, _ = haversine_balltree(test_df["lat"].values, test_df["lon"].values)
    coords_train = np.vstack([np.radians(train_df["lat"].values),
                              np.radians(train_df["lon"].values)]).T
    ind = tree_test.query_radius(coords_train, r=buffer_km / 6371.0, count_only=False)
    near = np.array([len(x) > 0 for x in ind])
    return train_df.loc[~near].copy()

def choose_threshold(y_true, y_prob, method="min_recall"):
    thresholds = np.linspace(0.0, 1.0, 1001)
    best = None
    for t in thresholds:
        yh = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, yh, labels=[0, 1]).ravel()
        prec = tp / (tp + fp + 1e-9); rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        if method == "min_recall":
            if rec < MIN_RECALL: continue
            score = prec
        elif method == "min_cost":
            score = -(COST_FN * fn + COST_FP * fp)
        else:
            score = f1
        if best is None or score > best["score"]:
            best = {"score": float(score), "threshold": float(t),
                    "precision": float(prec),
                    "recall": float(rec), "f1": float(f1),
                    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return best or choose_threshold(y_true, y_prob, "max_f1")

# ---------------------------------------------------------------- models
def make_models():
    return {
        "logreg": LogisticRegression(max_iter=2000),
        "rf": RandomForestClassifier(n_estimators=150, random_state=0, n_jobs=-1,
                                     max_depth=25, class_weight="balanced_subsample"),
        "hgb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                              max_leaf_nodes=31, random_state=0),
        "xgb": xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 tree_method="hist", eval_metric="logloss",
                                 random_state=0, n_jobs=-1),
    }

# ---------------------------------------------------------------- plots
def plot_roc_pr(y_true, p, prefix):
    fpr, tpr, _ = roc_curve(y_true, p); roc_auc = auc_(fpr, tpr)
    prec, rec, _ = precision_recall_curve(y_true, p); ap = average_precision_score(y_true, p)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
    ax[0].plot([0, 1], [0, 1], "--", color="gray")
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
    ax[0].set_title("ROC curve"); ax[0].legend()
    ax[1].plot(rec, prec, lw=2, label=f"AP = {ap:.3f}")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
    ax[1].set_title("Precision-recall curve"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{prefix}_roc_pr.png", dpi=PLOTS_DPI); plt.close(fig)
    return roc_auc, ap

def auc_(fpr, tpr):
    from sklearn.metrics import auc
    return auc(fpr, tpr)

def plot_calibration(y_true, p, out_png):
    pt, pp = calibration_curve(y_true, p, n_bins=15, strategy="uniform")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot(pp, pt, "o-", label="Model")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability diagram"); ax.legend()
    fig.tight_layout(); fig.savefig(out_png, dpi=PLOTS_DPI); plt.close(fig)

def plot_confusion(y_true, p, thr, out_png):
    yh = (p >= thr).astype(int)
    cm = confusion_matrix(y_true, yh, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No E$_s$", "E$_s$"], yticklabels=["No E$_s$", "E$_s$"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Observed")
    ax.set_title(f"Confusion matrix (threshold = {thr:.2f})")
    fig.tight_layout(); fig.savefig(out_png, dpi=PLOTS_DPI); plt.close(fig)

# ---------------------------------------------------------------- main
logging.info("Loading %s ...", DATA_PATH)
df = pd.read_csv(DATA_PATH, na_values=SENTINELS, low_memory=False)
df = standardize_columns(df)
df["time"] = pd.to_datetime(df["time"], errors="coerce") if "time" in df.columns else pd.NaT

num_cols = ["lat","lon","alt","S4","year","month","hour","minutes","doy",
            "bz","speed","proton_density","electric_field","symh",
            "sunspot","f10","proton_flux_1_mev","proton_flux_2_mev",
            "proton_flux_4_mev","proton_flux_10_mev","proton_flux_30_mev",
            "proton_flux_60_mev"]
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=["lat","lon","alt","S4",TARGET])
df[TARGET] = df[TARGET].astype(int)
df = add_features(df)
df = df.sort_values("time").reset_index(drop=True)

CORE = ["lat","lon","alt","S4","bz","speed","proton_density","electric_field","symh"]
EXTRA = ["sunspot","f10","proton_flux_1_mev","proton_flux_2_mev","proton_flux_4_mev",
         "proton_flux_10_mev","proton_flux_30_mev","proton_flux_60_mev"]
CYCLIC = ["sin_lt","cos_lt","sin_month","cos_month","sin_doy","cos_doy"]
MISS = [c + "_missing" for c in CORE[4:] if c in df.columns]

def with_missing_flags(d):
    d = d.copy()
    for c in CORE[4:]:
        if c in d.columns:
            d[c + "_missing"] = d[c].isna().astype(np.int8)
    return d

df = with_missing_flags(df)

FEATURES = CORE + EXTRA + CYCLIC + MISS
logging.info("Features (%d): %s", len(FEATURES), FEATURES)

missingness = {c: float(df[c].isna().mean()) for c in FEATURES if df[c].dtype.kind in "fc"}
data_quality = {"n_rows": int(len(df)), "pos_rate": float(df[TARGET].mean()),
                "lat_range": [float(df.lat.min()), float(df.lat.max())],
                "lon_range": [float(df.lon.min()), float(df.lon.max())],
                "year_range": [int(df.year.min()), int(df.year.max())],
                "missingness": missingness}
with open(os.path.join(OUT_DIR, "data_quality.json"), "w") as f:
    json.dump(data_quality, f, indent=2)

# ---------------------------------------------------------------- CV loop
results = []
oof_store = {}   # model -> list of (seed, fold, y_true, p_test, p_cal)

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    blocks = df["region_bin"].unique()
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fold_id, (trb, teb) in enumerate(kf.split(blocks)):
        train_blocks = set(blocks[trb]); test_blocks = set(blocks[teb])
        df_test = df[df["region_bin"].isin(test_blocks)]
        df_train_raw = df[df["region_bin"].isin(train_blocks)]
        df_train = apply_spatial_buffer(df_train_raw, df_test, BUFFER_KM)
        logging.info("seed=%d fold=%d train=%d (buffered from %d) test=%d",
                     seed, fold_id, len(df_train), len(df_train_raw), len(df_test))
        if len(df_train) < 500 or len(df_test) < 200:
            continue

        # inner validation split for calibration + threshold tuning
        tr_idx, va_idx = train_test_split(
            np.arange(len(df_train)), test_size=VAL_FRAC,
            random_state=seed, stratify=df_train[TARGET].values)
        dtr = df_train.iloc[tr_idx]; dva = df_train.iloc[va_idx]

        # impute medians from inner-train
        meds = {}
        for c in FEATURES:
            if df[c].dtype.kind in "fc":
                med = dtr[c].median()
                meds[c] = float(med) if pd.notna(med) else 0.0
                df_train[c] = df_train[c].fillna(meds[c])
                df_test[c]  = df_test[c].fillna(meds[c])
        dtr = df_train.iloc[tr_idx]; dva = df_train.iloc[va_idx]

        Xtr = dtr[FEATURES].values; ytr = dtr[TARGET].values
        Xva = dva[FEATURES].values; yva = dva[TARGET].values
        Xte = df_test[FEATURES].values; yte = df_test[TARGET].values

        for mname, model in make_models().items():
            if mname == "logreg":
                sc = StandardScaler().fit(Xtr)
                Xt = sc.transform(Xtr); Xv = sc.transform(Xva); Xe = sc.transform(Xte)
            else:
                Xt, Xv, Xe = Xtr, Xva, Xte
            try:
                model.fit(Xt, ytr)
            except Exception as e:
                logging.warning("%s failed: %s", mname, e); continue

            if mname == "logreg":
                pva = model.predict_proba(Xv)[:, 1]; pte = model.predict_proba(Xe)[:, 1]
            else:
                pva = model.predict_proba(Xv)[:, 1] if hasattr(model, "predict_proba") else model.predict(Xv)
                pte = model.predict_proba(Xe)[:, 1] if hasattr(model, "predict_proba") else model.predict(Xe)

            # isotonic calibration on inner validation
            try:
                iso = IsotonicRegression(out_of_bounds="clip").fit(pva, yva)
                pva_c = iso.predict(pva); pte_c = iso.predict(pte)
            except Exception:
                pva_c, pte_c = pva, pte

            # thresholds tuned on inner val, applied to test
            thr_recall = choose_threshold(yva, pva_c, "min_recall")
            thr_cost   = choose_threshold(yva, pva_c, "min_cost")
            thr_f1     = choose_threshold(yva, pva_c, "max_f1")

            res = {"seed": seed, "fold_id": fold_id, "model": mname,
                   "n_train": int(len(dtr)), "n_test": int(len(yte)),
                   "test_pos_rate": float(yte.mean()),
                   "uncal": evaluate(yte, pte), "cal": evaluate(yte, pte_c),
                   "thr_min_recall": thr_recall, "thr_min_cost": thr_cost,
                   "thr_max_f1": thr_f1}
            results.append(res)
            oof_store.setdefault(mname, []).append(
                {"seed": seed, "fold_id": fold_id, "y": yte, "p": pte_c})
            logging.info("  %s auc=%.3f (cal) brier=%.4f", mname,
                         res["cal"]["roc_auc"], res["cal"]["brier"])

            # stash one fitted model per name for later SHAP/final analysis
            if seed == SEEDS[0] and fold_id == 0:
                import joblib
                joblib.dump(model, os.path.join(OUT_DIR, f"model_{mname}_seed{seed}_fold0.pkl"),
                            compress=3)

# ---------------------------------------------------------------- aggregate
res_df = pd.DataFrame([{**{k: v for k, v in r.items() if k not in
                           ("uncal", "cal", "thr_min_recall", "thr_min_cost", "thr_max_f1")},
                        **{f"uncal_{k}": v for k, v in r["uncal"].items()},
                        **{f"cal_{k}": v for k, v in r["cal"].items()}}
                       for r in results])
res_df.to_csv(os.path.join(OUT_DIR, "fold_metrics.csv"), index=False)

summary = (res_df.groupby("model")
           [["cal_roc_auc","cal_pr_auc","cal_brier","cal_logloss","cal_ece",
             "uncal_roc_auc","uncal_brier"]]
           .agg(["mean","std"]).round(4))
summary.to_csv(os.path.join(OUT_DIR, "summary_metrics.csv"))
print(summary)

# pooled OOF predictions per model (concat all seeds/folds)
pooled = {}
for mname, entries in oof_store.items():
    y_all = np.concatenate([e["y"] for e in entries])
    p_all = np.concatenate([e["p"] for e in entries])
    pooled[mname] = (y_all, p_all)
    met = evaluate(y_all, p_all)
    logging.info("POOLED %s: %s", mname, {k: round(v, 4) for k, v in met.items()})

with open(os.path.join(OUT_DIR, "pooled_metrics.json"), "w") as f:
    json.dump({m: evaluate(*pooled[m]) for m in pooled}, f, indent=2)

# plots on pooled OOF
for mname, (y, p) in pooled.items():
    plot_roc_pr(y, p, os.path.join(OUT_DIR, f"{mname}_pooled"))
    plot_calibration(y, p, os.path.join(OUT_DIR, f"{mname}_calibration.png"))

# best model by pooled roc_auc
best = max(pooled, key=lambda m: evaluate(*pooled[m])["roc_auc"])
yb, pb = pooled[best]
logging.info("Best model: %s", best)

# threshold metrics on pooled preds using thresholds tuned per fold (approx: use median)
fold_thrs = [r["thr_min_recall"]["threshold"] for r in results if r["model"] == best]
fold_thrs_cost = [r["thr_min_cost"]["threshold"] for r in results if r["model"] == best]
for name, thr in [("min_recall", float(np.median(fold_thrs))),
                  ("min_cost", float(np.median(fold_thrs_cost)))]:
    yh = (pb >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yb, yh, labels=[0,1]).ravel()
    logging.info("%s thr=%.3f -> P=%.3f R=%.3f F1=%.3f (TN=%d FP=%d FN=%d TP=%d)",
                 name, thr, tp/(tp+fp+1e-9), tp/(tp+fn+1e-9),
                 2*(tp/(tp+fp+1e-9))*(tp/(tp+fn+1e-9))/((tp/(tp+fp+1e-9))+(tp/(tp+fn+1e-9))+1e-9),
                 tn, fp, fn, tp)

med_thr = float(np.median(fold_thrs))
plot_confusion(yb, pb, med_thr, os.path.join(OUT_DIR, f"{best}_confusion.png"))

# save pooled predictions for downstream plotting
pd.DataFrame({"y_true": yb, "p_cal": pb}).to_csv(
    os.path.join(OUT_DIR, f"{best}_oof_predictions.csv"), index=False)

# ---------------------------------------------------------------- SHAP (best model, fold-0 seed-42)
logging.info("Computing SHAP for %s ...", best)
import joblib
model = joblib.load(os.path.join(OUT_DIR, f"model_{best}_seed{SEEDS[0]}_fold0.pkl"))
blocks = df["region_bin"].unique()
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEEDS[0])
trb, teb = next(iter(kf.split(blocks)))
df_test0 = df[df["region_bin"].isin(set(blocks[teb]))]
df_train0 = apply_spatial_buffer(df[df["region_bin"].isin(set(blocks[trb]))], df_test0, BUFFER_KM)
for c in FEATURES:
    if df[c].dtype.kind in "fc":
        med = df_train0[c].median()
        df_train0[c] = df_train0[c].fillna(med if pd.notna(med) else 0.0)
        df_test0[c] = df_test0[c].fillna(med if pd.notna(med) else 0.0)
Xshap = df_test0[FEATURES].sample(n=min(20000, len(df_test0)), random_state=0).values
if best == "logreg":
    # refit scaler not stored; approximate by explaining on raw scale is wrong -> skip shap for logreg
    logging.warning("Skipping SHAP for logreg")
else:
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(Xshap)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    shap.summary_plot(shap_vals, Xshap, feature_names=FEATURES, show=False)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "shap_summary.png"), dpi=PLOTS_DPI); plt.close()
    imp = pd.DataFrame({"feature": FEATURES,
                        "mean_abs_shap": np.abs(shap_vals).mean(axis=0)})
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(os.path.join(OUT_DIR, "shap_importance.csv"), index=False)
    plt.figure(figsize=(7, 5))
    sns.barplot(data=imp.head(15), y="feature", x="mean_abs_shap", orient="h")
    plt.title("SHAP feature importance (top 15)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "shap_bar.png"), dpi=PLOTS_DPI); plt.close()

# ---------------------------------------------------------------- spatial / climatology figures (pooled OOF mapped back)
# Rebuild pooled frame with geo/time info: rerun predictions per fold is complex;
# instead use fold-0 seed-42 test predictions already implied — simpler: map pooled preds
# We saved only y,p. For maps, recompute predictions for seed42 fold loop quickly is heavy;
# use stored fold_metrics? Instead produce climatology from raw labels (not model) + a
# predicted-probability map using the fold-0 model.
pred_df = df_test0.copy()
if best == "logreg":
    proba = model.predict_proba(pred_df[FEATURES].values)[:,1]
else:
    proba = model.predict_proba(pred_df[FEATURES].values)[:,1]
pred_df["p"] = proba
pred_df["pbin"] = pd.cut(pred_df["p"], bins=np.linspace(0,1,11),
                        labels=[f"{i/10:.1f}-{(i+1)/10:.1f}" for i in range(10)])

g = pred_df.groupby("pbin", observed=True).agg(obs=(TARGET,"mean"), n=(TARGET,"size")).reset_index()
g["pbin_mid"] = [ (i+0.5)/10 for i in range(len(g)) ]
plt.figure(figsize=(5.5,5))
plt.plot(g["pbin_mid"], g["obs"], "o-")
plt.plot([0,1],[0,1],"--",color="gray")
plt.xlabel("Mean predicted probability"); plt.ylabel("Observed E$_s$ frequency")
plt.title("Reliability by probability decile (fold 0, seed 42)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "reliability_deciles.png"), dpi=PLOTS_DPI); plt.close()

# observed occurrence by month and local hour
mon = df.groupby("month")[TARGET].mean()
hr = df.groupby("hour")[TARGET].mean()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
mon.plot(kind="bar", ax=ax[0], color="steelblue"); ax[0].set_title("Observed E$_s$ rate by month")
ax[0].set_ylabel("Frequency"); ax[0].tick_params(axis="x", rotation=0)
hr.plot(kind="bar", ax=ax[1], color="darkorange"); ax[1].set_title("Observed E$_s$ rate by UTC hour")
ax[1].tick_params(axis="x", rotation=0)
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "climatology_month_hour.png"), dpi=PLOTS_DPI); plt.close()

# spatial occurrence map
plt.figure(figsize=(7, 5))
sc = plt.scatter(df["lon"], df["lat"], c=df[TARGET], s=3, alpha=0.3, cmap="viridis")
plt.colorbar(sc, label="E$_s$ (0/1)"); plt.xlabel("Longitude"); plt.ylabel("Latitude")
plt.title("Sporadic-E detections, South America sector (2001–2024)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "spatial_occurrence.png"), dpi=PLOTS_DPI); plt.close()

# predicted prob map on fold-0 test region
plt.figure(figsize=(7, 5))
sc = plt.scatter(pred_df["lon"], pred_df["lat"], c=pred_df["p"], s=3, alpha=0.4, cmap="magma")
plt.colorbar(sc, label="P(E$_s$)"); plt.xlabel("Longitude"); plt.ylabel("Latitude")
plt.title(f"Predicted E$_s$ probability — {best} (fold 0 test blocks)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "spatial_prediction.png"), dpi=PLOTS_DPI); plt.close()

# final model on ALL data for deployment
logging.info("Training final %s on all data ...", best)
meds_all = {c: float(df[c].median()) if pd.notna(df[c].median()) else 0.0
            for c in FEATURES if df[c].dtype.kind in "fc"}
df_f = df.copy()
for c, m in meds_all.items():
    df_f[c] = df_f[c].fillna(m)
Xall = df_f[FEATURES].values; yall = df_f[TARGET].values
final = make_models()[best]
if best == "logreg":
    sc = StandardScaler().fit(Xall); final.fit(sc.transform(Xall), yall)
else:
    final.fit(Xall, yall)
import joblib
joblib.dump({"model": final, "features": FEATURES, "medians": meds_all},
            os.path.join(OUT_DIR, "final_model.pkl"), compress=3)
logging.info("Saved final_model.pkl")

logging.info("DONE. Outputs in %s", OUT_DIR)
