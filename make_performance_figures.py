"""Additional verification figures: spatial skill map, performance
diagram, and seasonal skill stability — XGBoost pooled OOF predictions."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

OI = {"blue":"#0072B2","orange":"#E69F00","green":"#009E73","red":"#D55E00",
      "purple":"#CC79A7","gray":"#999999","black":"#222222"}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.linewidth": 0.7, "lines.linewidth": 1.5,
    "axes.edgecolor": "#444444", "axes.labelcolor": "#222222",
    "text.color": "#222222", "xtick.color": "#444444", "ytick.color": "#444444",
    "grid.color": "#DDDDDD", "grid.linewidth": 0.5,
    "font.family": "DejaVu Sans",
})
sns.set_style("whitegrid")
for s in ["top","right"]:
    plt.rcParams[f"axes.spines.{s}"] = False

def save(fig, name):
    fig.savefig(os.path.join(OUT, name+".png"))
    fig.savefig(os.path.join(OUT, name+".pdf"))
    plt.close(fig)

DOMAIN = [-86, -29, -36, 16]

def add_basemap(ax):
    ax.set_extent(DOMAIN, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor="#EAF1F7", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#F2EFE6", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#DCE9F5", edgecolor="none", zorder=2)
    ax.add_feature(cfeature.COASTLINE, lw=0.6, color="#5A5A5A", zorder=3)
    ax.add_feature(cfeature.BORDERS, lw=0.4, color="#8A8A8A", ls=":", zorder=3)
    gl = ax.gridlines(draw_labels=True, lw=0.3, color="#AAAAAA", alpha=0.6,
                      linestyle="--")
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {"size": 7}; gl.ylabel_style = {"size": 7}

df = pd.read_csv(os.path.join(BASE, "paper_outputs", "oof", "xgb_oof.csv"))
y = df["y_true"].to_numpy(); p = df["p_cal"].to_numpy()

# ============ fig16: spatial verification grid ============
def spatial_skill():
    cell = 2.0
    df["clat"] = (df["lat"] / cell).round() * cell
    df["clon"] = (df["lon"] / cell).round() * cell
    rows = []
    for (la, lo), g in df.groupby(["clat", "clon"]):
        if len(g) < 300 or g["y_true"].nunique() < 2:
            rows.append((la, lo, np.nan, np.nan, len(g)))
            continue
        try:
            auc = roc_auc_score(g["y_true"], g["p_cal"])
        except ValueError:
            auc = np.nan
        bs = brier_score_loss(g["y_true"], g["p_cal"])
        rows.append((la, lo, auc, bs, len(g)))
    sk = pd.DataFrame(rows, columns=["lat","lon","auc","brier","n"])

    fig = plt.figure(figsize=(11.5, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1,1], wspace=0.08)
    cmaps = [LinearSegmentedColormap.from_list(
                 "auc", ["#D73027","#FEE08B","#F7F7F7","#91BFDB","#2166AC"]),
             LinearSegmentedColormap.from_list(
                 "bri", ["#2166AC","#91BFDB","#F7F7F7","#FEE08B","#D73027"])]
    norms = [plt.Normalize(0.55, 0.95), plt.Normalize(0.02, 0.22)]
    titles = ["(a) Cell ROC-AUC (2$^\\circ$ grid, n $\\geq$ 300)",
              "(b) Cell Brier score"]
    for k, (panel, name, ttl) in enumerate(
            zip(["auc","brier"], ["roc","brier"], titles)):
        ax = fig.add_subplot(gs[0,k], projection=ccrs.PlateCarree())
        add_basemap(ax)
        sc = ax.scatter(sk["lon"], sk["lat"], c=sk[panel], cmap=cmaps[k],
                        norm=norms[k], s=55, marker="s", edgecolors="none",
                        transform=ccrs.PlateCarree(), zorder=4)
        ax.set_title(ttl, fontsize=9, pad=8)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal",
                          fraction=0.05, pad=0.12, aspect=40)
        cb.set_label("ROC-AUC" if panel=="auc" else "Brier score", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        ax.text(0.99, 0.02,
                "hatched: insufficient data" if panel=="auc" else "",
                transform=ax.transAxes, fontsize=7, ha="right",
                color="#555555")
    fig.savefig(os.path.join(OUT, "fig16_spatial_skill.png"))
    fig.savefig(os.path.join(OUT, "fig16_spatial_skill.pdf"))
    plt.close(fig)
    print("fig16 done; cells:", len(sk), "median auc:", np.nanmedian(sk['auc']))

# ============ fig17: performance diagram ============
def performance_diagram():
    # sweep thresholds
    ths = np.unique(np.quantile(p, np.linspace(0, 1, 400)))
    pod_l, sr_l, csi_l, thr_l = [], [], [], []
    P = y.sum(); N = len(y) - P
    for t in ths:
        pred = p >= t
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        if tp + fn == 0 or tp + fp == 0:
            continue
        pod_l.append(tp/(tp+fn)); sr_l.append(tp/(tp+fp))
        csi_l.append(tp/(tp+fp+fn)); thr_l.append(t)
    pod_l, sr_l, csi_l, thr_l = map(np.array, (pod_l, sr_l, csi_l, thr_l))

    # CSI contours
    srg = np.linspace(0.05, 1.0, 200); podg = np.linspace(0.05, 1.0, 200)
    SG, PG = np.meshgrid(srg, podg)
    csi_grid = PG*SG/(PG+SG-PG*SG)

    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    CS = ax.contour(SG, PG, csi_grid, levels=[0.2,0.3,0.4,0.5,0.6],
                    colors="#BBBBBB", linewidths=0.7)
    ax.clabel(CS, inline=True, fontsize=7, fmt="CSI = %.1f")
    sc = ax.scatter(sr_l, pod_l, c=thr_l, cmap="viridis", s=8,
                    edgecolors="none", zorder=3)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Probability threshold", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # operating points
    for t, mk, lab in [(0.113, "o", "min-recall (thr = 0.113)"),
                       (0.163, "s", "min-cost (thr = 0.163)")]:
        pred = p >= t
        tp = ((pred==1)&(y==1)).sum(); fp=((pred==1)&(y==0)).sum()
        fn = ((pred==0)&(y==1)).sum()
        ax.plot(tp/(tp+fp), tp/(tp+fn), marker=mk, ms=8, mfc="none",
                mec=OI["red"], mew=1.6, zorder=5)
        ax.annotate(lab, (tp/(tp+fp), tp/(tp+fn)), fontsize=7.5,
                    xytext=(8, -12), textcoords="offset points",
                    color=OI["red"])
    ax.set_xlim(0.1, 1.0); ax.set_ylim(0.1, 1.0)
    ax.set_xlabel("Success ratio  TP/(TP+FP)")
    ax.set_ylabel("Probability of detection  TP/(TP+FN)")
    ax.set_title("XGBoost performance diagram (pooled OOF)", fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    fig.savefig(os.path.join(OUT, "fig17_performance_diagram.png"))
    fig.savefig(os.path.join(OUT, "fig17_performance_diagram.pdf"))
    plt.close(fig)
    print("fig17 done")

# ============ fig18: seasonal skill ============
def seasonal_skill():
    months = list(range(1,13))
    ML = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    auc_l, pr_l, br_l, ev_l = [], [], [], []
    for m in months:
        g = df[df["month"]==m]
        auc_l.append(roc_auc_score(g["y_true"], g["p_cal"]))
        pr_l.append(average_precision_score(g["y_true"], g["p_cal"]))
        br_l.append(brier_score_loss(g["y_true"], g["p_cal"]))
        ev_l.append(g["y_true"].mean())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]
    ax.plot(ML, auc_l, "-o", color=OI["red"], ms=4, label="ROC-AUC")
    ax.plot(ML, pr_l, "-s", color=OI["blue"], ms=4, label="PR-AUC")
    ax.axhline(0.5, ls="--", color="#999999", lw=0.8)
    ax.axhline(df["y_true"].mean(), ls=":", color=OI["green"], lw=0.9,
               label=f"event rate ({df['y_true'].mean():.2f})")
    ax.set_ylabel("Score")
    ax.set_title("(a) Monthly discrimination skill", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5)
    ax = axes[1]
    ax.plot(ML, br_l, "-o", color=OI["purple"], ms=4)
    ax.fill_between(ML, br_l, alpha=0.15, color=OI["purple"])
    ax.set_ylabel("Brier score")
    ax.set_title("(b) Monthly probabilistic skill", fontsize=10)
    for a in axes:
        a.tick_params(labelsize=8); a.grid(axis="y"); a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig18_seasonal_skill.png"))
    fig.savefig(os.path.join(OUT, "fig18_seasonal_skill.pdf"))
    plt.close(fig)
    print("fig18 done")

# ============ fig19: confusion matrix + per-class metrics ============
def confusion_matrix():
    from sklearn.metrics import confusion_matrix as sk_cm
    THR = 0.163
    pred = (p >= THR).astype(int)
    cm = sk_cm(y, pred)  # rows: true, cols: pred -> [[TN,FP],[FN,TP]]
    tn, fp, fn, tp = cm.ravel()
    row_es = np.array([[fn, tp]], float) / (fn + tp)      # observed Es
    row_no = np.array([[tn, fp]], float) / (tn + fp)      # observed no Es
    M = np.vstack([row_no, row_es])  # rows: No Es, Es ; cols: pred No, Yes

    fig = plt.figure(figsize=(11.0, 4.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.3)

    # (a) normalized confusion matrix at min-cost threshold
    ax = fig.add_subplot(gs[0])
    cmap = LinearSegmentedColormap.from_list(
        "cm", ["#FFFFFF", "#9ECAE1", "#3182BD", "#08306B"])
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    counts = np.array([[tn, fp], [fn, tp]])
    pcts = M * 100
    labs = [f"{int(c):,}\n({pc:.1f}%)" for c, pc in zip(counts.ravel(),
                                                      pcts.ravel())]
    for i in range(2):
        for j in range(2):
            v = pcts[i, j]
            ax.text(j, i, labs[i*2+j], ha="center", va="center",
                    fontsize=10, color="white" if v > 55 else "#222222")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted no Es", "Predicted Es"], fontsize=9)
    ax.set_yticklabels(["Observed no Es", "Observed Es"], fontsize=9)
    ax.set_title("(a) Confusion matrix at min-cost threshold (0.163)\n"
                 "row-normalised, counts shown", fontsize=9.5)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#444444"); s.set_linewidth(0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Fraction of observed class", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # (b) per-class verification metrics at both operating points
    ax = fig.add_subplot(gs[1])
    mets, vals_r, vals_c = [], [], []
    for t, acc in [(0.113, vals_r), (0.163, vals_c)]:
        pr = p >= t
        tp_ = int(((pr==1)&(y==1)).sum()); fp_ = int(((pr==1)&(y==0)).sum())
        fn_ = int(((pr==0)&(y==1)).sum()); tn_ = int(((pr==0)&(y==0)).sum())
        acc.extend([tp_/(tp_+fn_), tn_/(tn_+fp_), tp_/(tp_+fp_),
                    2*tp_/(2*tp_+fp_+fn_)])
    metrics = ["POD\n(recall)", "Specificity\n(1 $-$ FAR)", "Precision", "F1"]
    x = np.arange(len(metrics)); w = 0.36
    b1 = ax.bar(x - w/2, vals_r, w, color=OI["blue"], label="min-recall (0.113)")
    b2 = ax.bar(x + w/2, vals_c, w, color=OI["red"], label="min-cost (0.163)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.012,
                    f"{b.get_height():.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("(b) Class-wise verification metrics", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(axis="y"); ax.set_axisbelow(True)

    fig.savefig(os.path.join(OUT, "fig19_confusion_matrix.png"))
    fig.savefig(os.path.join(OUT, "fig19_confusion_matrix.pdf"))
    plt.close(fig)
    print("fig19 done")

# ============ fig20: model internals (tree + split gains) ============
def model_internals():
    import joblib
    from sklearn.tree import DecisionTreeClassifier, plot_tree
    import xgboost as xgb

    feats = ['lat','lon','alt','S4','bz','speed','proton_density',
             'electric_field','symh','sunspot','f10','proton_flux_1_mev',
             'proton_flux_2_mev','proton_flux_4_mev','proton_flux_10_mev',
             'proton_flux_30_mev','proton_flux_60_mev','sin_lt','cos_lt',
             'sin_month','cos_month','sin_doy','cos_doy','bz_missing',
             'speed_missing','proton_density_missing','electric_field_missing',
             'symh_missing']
    rename = {"BZ":"bz","Speed":"speed","Proton_Density":"proton_density",
              "Electric_field":"electric_field","SYMH":"symh","Sunspot":"sunspot",
              "f10":"f10","Proton_flux_1_Mev":"proton_flux_1_mev",
              "Proton_flux_2_Mev":"proton_flux_2_mev","Proton_flux_4_Mev":"proton_flux_4_mev",
              "Proton_flux_10_Mev":"proton_flux_10_mev","Proton_flux_30_Mev":"proton_flux_30_mev",
              "Proton_flux_60_Mev":"proton_flux_60_mev","isSporE":"y"}
    dfc = pd.read_csv(os.path.join(BASE, "combined_data.csv"),
                      usecols=["lat","lon","alt","S4","year","month","hour",
                               "minutes","Time"] + list(rename.keys()))
    dfc = dfc.rename(columns=rename)
    dfc = dfc.sample(n=200_000, random_state=0)
    lt = dfc["hour"].astype(float)*60 + dfc["minutes"].astype(float)
    dfc["sin_lt"] = np.sin(2*np.pi*lt/1440.); dfc["cos_lt"] = np.cos(2*np.pi*lt/1440.)
    m_ = dfc["month"].astype(float)
    dfc["sin_month"] = np.sin(2*np.pi*(m_-1)/12.); dfc["cos_month"] = np.cos(2*np.pi*(m_-1)/12.)
    d_ = pd.to_datetime(dfc["Time"], errors="coerce").dt.dayofyear.fillna(182).astype(float)
    dfc["sin_doy"] = np.sin(2*np.pi*(d_-1)/365.25); dfc["cos_doy"] = np.cos(2*np.pi*(d_-1)/365.25)
    for c in ["bz","speed","proton_density","electric_field","symh"]:
        dfc[c+"_missing"] = dfc[c].isna().astype(float)
    X = dfc[feats].copy()
    for c in feats:
        if X[c].dtype.kind not in "fc":
            X[c] = X[c].astype(float)
        X[c] = X[c].fillna(X[c].median())
    yv = dfc["y"].values

    # (a) interpretable depth-3 tree on the same features
    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=500,
                                class_weight="balanced", random_state=0)
    dt.fit(X.values, yv)

    # (b) total split gain per feature across all 400 XGBoost trees
    m = joblib.load(os.path.join(BASE, "paper_outputs",
                                 "model_xgb_seed42_fold0.pkl"))
    booster = m.get_booster()
    tdf = booster.trees_to_dataframe()
    tdf = tdf[tdf["Feature"].str.match(r"^f\d+$")].copy()
    fmap = {i: f for i, f in enumerate(feats)}
    tdf["fname"] = tdf["Feature"].str[1:].astype(int).map(fmap)
    gain = tdf.groupby("fname")["Gain"].sum().sort_values()
    gain = gain.tail(12)[::-1]

    fig = plt.figure(figsize=(12.0, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    plot_tree(dt, ax=ax, feature_names=feats,
              class_names=["no Es", "Es"], filled=True, rounded=True,
              proportion=False, fontsize=7,
              impurity=False, label="none")
    ax.set_title("(a) Interpretable depth-3 decision tree\n"
                 "(same features, 200k-sample fit)", fontsize=9.5)

    ax = fig.add_subplot(gs[1])
    ypos = np.arange(len(gain))
    ax.barh(ypos, gain.values, color=OI["blue"], height=0.65)
    ax.set_yticks(ypos)
    ax.set_yticklabels([g.replace("_"," ") for g in gain.index], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Total split gain (all 400 XGBoost trees)")
    ax.set_title("(b) Where the boosted ensemble focuses", fontsize=9.5)
    ax.grid(axis="x"); ax.set_axisbelow(True)
    for i, v in enumerate(gain.values):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=7)

    fig.savefig(os.path.join(OUT, "fig20_model_internals.png"))
    fig.savefig(os.path.join(OUT, "fig20_model_internals.pdf"))
    plt.close(fig)
    print("fig20 done")

if __name__ == "__main__":
    spatial_skill(); performance_diagram(); seasonal_skill()
    confusion_matrix(); model_internals()
