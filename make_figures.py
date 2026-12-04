"""
Publication-quality figures v2 — modern, clean style.
Palette: Okabe-Ito (colorblind-safe). Minimal spines, light grid.
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.calibration import calibration_curve

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "paper_outputs", "figures")
os.makedirs(OUT, exist_ok=True)

# ---- modern clean style ----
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

MODELS = ["logreg","rf","hgb","xgb"]
LABELS = {"logreg":"Logistic regression","rf":"Random forest",
          "hgb":"Hist. gradient boosting","xgb":"XGBoost"}
COLORS = {"logreg":OI["gray"],"rf":OI["blue"],"hgb":OI["green"],"xgb":OI["red"]}
TARGET = "isSporE"

data = {}
for m in MODELS:
    p = os.path.join(BASE,"paper_outputs","oof",f"{m}_oof.csv")
    if os.path.exists(p):
        data[m] = pd.read_csv(p)

def save(fig, name):
    fig.savefig(os.path.join(OUT, name+".png"))
    fig.savefig(os.path.join(OUT, name+".pdf"))
    plt.close(fig)

# ================= fig1: dataset overview =================
DOMAIN = [-86, -29, -36, 16]  # lon/lat extent of study region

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

def fig_dataset():
    df = pd.read_csv(os.path.join(BASE,"combined_data.csv"),
                     usecols=["lat","lon","month","hour","isSporE"])
    df.columns=[c.strip() for c in df.columns]
    fig = plt.figure(figsize=(12.5,3.7))
    gs = fig.add_gridspec(1,3,width_ratios=[1.35,1,1],wspace=0.25)
    ax0 = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
    axes = [ax0, fig.add_subplot(gs[1]), fig.add_subplot(gs[2])]
    df["latb"]=(df["lat"]/2).round()*2; df["lonb"]=(df["lon"]/2).round()*2
    g=df.groupby(["latb","lonb"])["isSporE"].agg(["mean","size"]).reset_index()
    g=g[g["size"]>=50]
    add_basemap(ax0)
    sc=ax0.scatter(g["lonb"],g["latb"],c=g["mean"],s=g["size"]/9,
                   cmap="YlOrRd",alpha=0.85,edgecolors="none",
                   transform=ccrs.PlateCarree(), zorder=1)
    cb=fig.colorbar(sc,ax=ax0,label="E$_s$ frequency",shrink=0.75,pad=0.02)
    cb.outline.set_edgecolor("#888888"); cb.ax.tick_params(labelsize=7)
    ax0.set_title("(a) Observed E$_s$ occurrence",fontsize=10,pad=6)
    mon=df.groupby("month")["isSporE"].mean()
    axes[1].bar(mon.index,mon.values,color=OI["red"],alpha=0.85,width=0.75)
    axes[1].set_xlabel("Month"); axes[1].set_ylabel("E$_s$ frequency")
    axes[1].set_title("(b) Seasonal cycle")
    axes[1].set_xticks(range(1,13))
    axes[1].set_xticklabels(list("JFMAMJJASOND"),rotation=0)
    hr=df.groupby("hour")["isSporE"].mean()
    axes[2].plot(hr.index,hr.values,"o-",color=OI["purple"],ms=3,lw=1.4)
    axes[2].set_xlabel("UTC hour"); axes[2].set_ylabel("E$_s$ frequency")
    axes[2].set_title("(c) Diurnal cycle"); axes[2].set_xlim(-0.5,23.5)
    axes[2].set_xticks(range(0,24,3))
    fig.savefig(os.path.join(OUT,"fig1_dataset_overview.png"),dpi=300,bbox_inches="tight")
    fig.savefig(os.path.join(OUT,"fig1_dataset_overview.pdf"),bbox_inches="tight")
    plt.close(fig)

# ================= fig2: model comparison =================
def fig_model_comparison():
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.1))
    for m in MODELS:
        if m not in data: continue
        y,p=data[m]["y_true"].values,data[m]["p_cal"].values
        fpr,tpr,_=roc_curve(y,p); prec,rec,_=precision_recall_curve(y,p)
        axes[0].plot(fpr,tpr,color=COLORS[m],lw=1.7,label=f"{LABELS[m]} (AUC={auc(fpr,tpr):.3f})")
        axes[1].plot(rec,prec,color=COLORS[m],lw=1.7,label=f"{LABELS[m]} (AP={average_precision_score(y,p):.3f})")
    axes[0].plot([0,1],[0,1],"--",color="#555555",lw=1.8,zorder=0)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("(a) ROC curves"); axes[0].legend(frameon=False,fontsize=7.5,loc="lower right")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("(b) Precision–recall curves"); axes[1].legend(frameon=False,fontsize=7.5,loc="lower left")
    fig.tight_layout(); save(fig,"fig2_model_comparison")

# ================= fig3: fold stability =================
def fig_fold_stability():
    fm=pd.read_csv(os.path.join(BASE,"paper_outputs","fold_metrics.csv"))
    pooled=json.load(open(os.path.join(BASE,"paper_outputs","pooled_metrics.json")))
    fig,ax=plt.subplots(figsize=(7.6,4.1))
    order=["logreg","rf","hgb","xgb"]; pos=np.arange(len(order)); w=0.16
    cols=[OI["gray"],OI["blue"],OI["green"]]
    for i,seed in enumerate([42,123]):
        sub=fm[fm["seed"]==seed]
        means=[sub[sub["model"]==m]["cal_roc_auc"].mean() for m in order]
        stds=[sub[sub["model"]==m]["cal_roc_auc"].std() for m in order]
        ax.bar(pos+(i-0.5)*w,means,w,yerr=stds,capsize=3,label=f"Seed {seed}",
               color=cols[i],alpha=0.9,error_kw=dict(lw=1,ecolor="#444444"))
    ax.axhline(pooled["xgb"]["roc_auc"],ls="--",color=OI["red"],lw=1.2,
               label=f"XGBoost pooled ({pooled['xgb']['roc_auc']:.3f})")
    ax.set_xticks(pos); ax.set_xticklabels([LABELS[m] for m in order],rotation=12,ha="right")
    ax.set_ylabel("ROC-AUC (calibrated)"); ax.set_title("Spatial-block CV stability")
    ax.set_ylim(0.6,1.0); ax.legend(frameon=False,fontsize=8)
    fig.tight_layout(); save(fig,"fig3_fold_stability")

# ================= fig4: calibration overlay =================
def fig_calibration():
    fig,ax=plt.subplots(figsize=(5.6,5))
    ax.plot([0,1],[0,1],"--",color=OI["gray"],lw=0.9,label="Perfect")
    for m in MODELS:
        if m not in data: continue
        y,p=data[m]["y_true"].values,data[m]["p_cal"].values
        pt,pp=calibration_curve(y,p,n_bins=15,strategy="uniform")
        ax.plot(pp,pt,"o-",ms=4.5,lw=1.5,color=COLORS[m],label=LABELS[m])
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability diagram (pooled OOF)"); ax.legend(frameon=False,fontsize=8)
    fig.tight_layout(); save(fig,"fig4_calibration")

# ================= fig5: threshold trade-off =================
def fig_threshold():
    d=data["xgb"]; y=d["y_true"].values; p=d["p_cal"].values
    thrs=np.linspace(0.02,0.9,400); prec_l,rec_l,f1_l=[],[],[]
    for t in thrs:
        yh=(p>=t).astype(int)
        tp=((yh==1)&(y==1)).sum(); fp=((yh==1)&(y==0)).sum(); fn=((yh==0)&(y==1)).sum()
        pr=tp/(tp+fp+1e-9); rc=tp/(tp+fn+1e-9)
        prec_l.append(pr); rec_l.append(rc); f1_l.append(2*pr*rc/(pr+rc+1e-9))
    fig,ax=plt.subplots(figsize=(6.6,4))
    ax.plot(thrs,prec_l,color=OI["blue"],label="Precision")
    ax.plot(thrs,rec_l,color=OI["green"],label="Recall")
    ax.plot(thrs,f1_l,color=OI["red"],label="F1")
    for t,c,l in [(0.113,OI["purple"],"min-recall 0.90"),(0.163,OI["orange"],"min-cost")]:
        ax.axvline(t,color=c,ls="--",lw=1.1)
        ax.annotate(l,(t,0.97),rotation=90,fontsize=8,color=c,va="top")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score")
    ax.set_title("XGBoost threshold trade-off (pooled OOF)"); ax.legend(frameon=False)
    ax.set_ylim(0,1.02)
    fig.tight_layout(); save(fig,"fig5_threshold_tradeoff")

# ================= fig6: spatial maps =================
def fig_spatial():
    from scipy.ndimage import gaussian_filter
    d=data["xgb"].copy()
    d["latb"]=(d["lat"]/2).round()*2; d["lonb"]=(d["lon"]/2).round()*2
    lat_e=np.arange(-35,16,2); lon_e=np.arange(-85,-29,2)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),subplot_kw={"projection":ccrs.PlateCarree()})
    maps=[]
    for dcol,ttl in [("y_true","(a) Observed E$_s$ rate"),("p_cal","(b) Predicted P(E$_s$)")]:
        H,xe,ye=np.histogram2d(d.lonb,d.latb,bins=[lon_e,lat_e],weights=d[dcol])
        N,_,_=np.histogram2d(d.lonb,d.latb,bins=[lon_e,lat_e])
        R=np.where(N>=30,H/np.maximum(N,1),np.nan)
        Rs=gaussian_filter(np.nan_to_num(R),sigma=1.0); Rs[R!=R]=np.nan
        maps.append(Rs)
    for ax,Rs,ttl,lab in zip(axes,maps,["(a) Observed E$_s$ rate","(b) Predicted P(E$_s$)"],["E$_s$ frequency","P(E$_s$)"]):
        add_basemap(ax)
        cf=ax.pcolormesh(xe,ye,Rs.T,cmap="YlOrRd",vmin=0,vmax=0.35,
                         transform=ccrs.PlateCarree(),shading="auto",zorder=0)
        ax.set_title(ttl+" (2° cells, smoothed)",fontsize=10,pad=6)
    cb=fig.colorbar(cf,ax=axes,orientation="horizontal",
                    fraction=0.045,pad=0.10)
    cb.set_label("Occurrence / predicted probability (shared scale 0–0.35)")
    cb.ax.tick_params(labelsize=7)
    fig.savefig(os.path.join(OUT,"fig6_spatial_maps.png"),dpi=300,bbox_inches="tight")
    fig.savefig(os.path.join(OUT,"fig6_spatial_maps.pdf"),bbox_inches="tight")
    plt.close(fig)

# ================= fig7: ablation =================
def fig_ablation():
    ap=os.path.join(BASE,"paper_outputs","ablation","ablation_metrics.csv")
    if not os.path.exists(ap): print("ablation missing"); return
    ab=pd.read_csv(ap)
    summ=ab.groupby("ablation")[["cal_roc_auc","cal_pr_auc","cal_brier"]].mean().reset_index()
    names={"no_ro_signature":"No S4/alt","drivers_only":"Drivers + geometry only"}
    summ["label"]=summ["ablation"].map(names).fillna(summ["ablation"])
    full=pd.DataFrame({"ablation":["full"],"label":["Full feature set"],
                       "cal_roc_auc":[0.9010],"cal_pr_auc":[0.7365],"cal_brier":[0.0898]})
    summ=pd.concat([full,summ],ignore_index=True)
    fig,ax=plt.subplots(figsize=(6.8,4))
    x=np.arange(len(summ)); w=0.25
    ax.bar(x-w,summ["cal_roc_auc"],w,label="ROC-AUC",color=OI["red"],alpha=0.9)
    ax.bar(x,summ["cal_pr_auc"],w,label="PR-AUC",color=OI["blue"],alpha=0.9)
    ax.bar(x+w,1-summ["cal_brier"],w,label="1 − Brier",color=OI["green"],alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(summ["label"],rotation=12,ha="right")
    ax.set_ylabel("Score"); ax.set_title("Feature ablation — XGBoost (spatial CV)")
    ax.legend(frameon=False,fontsize=8); ax.set_ylim(0,1.05)
    fig.tight_layout(); save(fig,"fig7_ablation")

# ================= fig8: SHAP bar =================
def fig_shap_bar():
    imp=pd.read_csv(os.path.join(BASE,"paper_outputs","shap_importance.csv")).head(15)
    fig,ax=plt.subplots(figsize=(7.6,6.2))
    ax.barh(imp["feature"][::-1],imp["mean_abs_shap"][::-1],color=OI["purple"],alpha=0.9,height=0.7)
    ax.set_xlabel("Mean |SHAP value|"); ax.set_title("XGBoost feature importance (SHAP)")
    fig.tight_layout(); save(fig,"fig8_shap_bar")

# ================= NEW fig9: SHAP dependence (top 3) =================
def fig_shap_dependence():
    # reuse stored shap? we only saved summary+bar. Recompute quickly on small sample.
    import joblib, xgboost as xgb
    mpath=os.path.join(BASE,"paper_outputs","model_xgb_seed42_fold0.pkl")
    if not os.path.exists(mpath): print("xgb fold0 model missing"); return
    model=joblib.load(mpath)
    df=pd.read_csv(os.path.join(BASE,"combined_data.csv"),low_memory=False)
    # light preprocessing to match FEATURES
    df.columns=[c.strip() for c in df.columns]
    ren={}
    for c in df.columns:
        cl=c.strip().lower().replace("_"," ")
        if cl=="proton density": ren[c]="proton_density"
        elif cl=="electric field": ren[c]="electric_field"
        elif cl=="symh": ren[c]="symh"
        elif cl=="bz": ren[c]="bz"
        elif cl=="speed": ren[c]="speed"
        elif cl=="time": ren[c]="time"
        elif cl=="s4": ren[c]="S4"
        elif cl=="isspore": ren[c]="isSporE"
        else: ren[c]=c.strip().lower()
    df=df.rename(columns=ren)
    df["time"]=pd.to_datetime(df["time"],errors="coerce")
    for c in ["lat","lon","alt","S4","bz","speed","proton_density","electric_field","symh",
              "sunspot","f10","proton_flux_1_mev","proton_flux_2_mev","proton_flux_4_mev",
              "proton_flux_10_mev","proton_flux_30_mev","proton_flux_60_mev"]:
        if c in df.columns: df[c]=pd.to_numeric(df[c],errors="coerce")
    df=df.dropna(subset=["lat","lon","alt","S4","isSporE"]); df["isSporE"]=df["isSporE"].astype(int)
    if "doy" not in df.columns:
        df["doy"]=df["time"].dt.dayofyear
    lt=df["hour"].astype(float)*60+df["minutes"].astype(float)
    df["sin_lt"]=np.sin(2*np.pi*lt/1440); df["cos_lt"]=np.cos(2*np.pi*lt/1440)
    mo=df["month"].astype(float)
    df["sin_month"]=np.sin(2*np.pi*(mo-1)/12); df["cos_month"]=np.cos(2*np.pi*(mo-1)/12)
    dd=df["doy"].astype(float)
    df["sin_doy"]=np.sin(2*np.pi*(dd-1)/365.25); df["cos_doy"]=np.cos(2*np.pi*(dd-1)/365.25)
    for c in ["bz","speed","proton_density","electric_field","symh"]:
        df[c+"_missing"]=df[c].isna().astype(np.int8)
    FEATURES=["lat","lon","alt","S4","bz","speed","proton_density","electric_field","symh",
              "sunspot","f10","proton_flux_1_mev","proton_flux_2_mev","proton_flux_4_mev",
              "proton_flux_10_mev","proton_flux_30_mev","proton_flux_60_mev",
              "sin_lt","cos_lt","sin_month","cos_month","sin_doy","cos_doy",
              "bz_missing","speed_missing","proton_density_missing","electric_field_missing","symh_missing"]
    samp=df.sample(n=30000,random_state=0)
    for c in FEATURES:
        if samp[c].dtype.kind in "fc":
            samp[c]=samp[c].fillna(samp[c].median())
    X=samp[FEATURES].values
    explainer=__import__("shap").TreeExplainer(model)
    sv=explainer.shap_values(X)
    if isinstance(sv,list): sv=sv[1]
    sv=pd.DataFrame(sv,columns=FEATURES)
    top=["alt","S4","sin_lt"]
    fig,axes=plt.subplots(1,3,figsize=(11,3.4))
    for ax,f in zip(axes,top):
        sc=ax.scatter(samp[f],sv[f],c=samp["isSporE"],s=2,alpha=0.25,
                   cmap="coolwarm",vmin=0,vmax=1)
        ax.axhline(0,color=OI["gray"],lw=0.8)
        ax.set_xlabel(f"{f} (feature value)"); ax.set_ylabel("SHAP value (log-odds)")
        ax.set_title(f"{f}")
    cb=fig.colorbar(sc,ax=axes,ticks=[0,1],shrink=0.8,pad=0.02)
    cb.set_label("Observed isSporE")
    cb.ax.set_yticklabels(["no Es","Es"],fontsize=8)
    fig.suptitle("SHAP dependence — top predictors (color = observed label)",y=1.02)
    fig.tight_layout(); save(fig,"fig9_shap_dependence")

# ================= NEW fig10: predicted vs observed density =================
def fig_pred_vs_obs():
    d=data["xgb"]
    fig,ax=plt.subplots(figsize=(5.4,4.8))
    hb=ax.hexbin(d["p_cal"],d["y_true"],gridsize=60,cmap="viridis",
                 bins="log",mincnt=1)
    ax.plot([0,1],[0,1],"--",color=OI["gray"],lw=1)
    ax.set_xlabel("Predicted P(E$_s$)"); ax.set_ylabel("Observed label")
    ax.set_title("XGBoost OOF: predicted probability vs observed label")
    cb=fig.colorbar(hb,ax=ax,label="log$_{10}$ count",shrink=0.8)
    cb.outline.set_edgecolor("#888888")
    fig.tight_layout(); save(fig,"fig10_pred_vs_obs")

# ================= NEW fig11: S4-alt signature =================
def fig_s4alt():
    df=pd.read_csv(os.path.join(BASE,"combined_data.csv"),
                   usecols=["S4","alt","isSporE"])
    df.columns=[c.strip() for c in df.columns]
    fig,ax=plt.subplots(figsize=(5.6,4.2))
    pos=df[df["isSporE"]==1]; neg=df[df["isSporE"]==0]
    ax.scatter(neg["S4"],neg["alt"],s=1,alpha=0.05,color=OI["blue"],label="No E$_s$")
    ax.scatter(pos["S4"],pos["alt"],s=2,alpha=0.25,color=OI["red"],label="E$_s$")
    ax.axvline(0.2,color=OI["gray"],ls="--",lw=0.9)
    ax.annotate("S4 = 0.2",(0.21,148),fontsize=8,color=OI["gray"],rotation=90)
    ax.set_xlabel("S4 index"); ax.set_ylabel("Altitude of max SNR fluctuation (km)")
    ax.set_title("RO detection signature in feature space")
    ax.legend(frameon=False,markerscale=8,fontsize=8,loc="upper left")
    ax.set_xlim(0,1.2); ax.set_ylim(80,155)
    fig.tight_layout(); save(fig,"fig11_s4alt_signature")

# ================= NEW fig12: diurnal predicted vs observed =================
def fig_diurnal():
    d=data["xgb"].copy()
    hr=d.groupby("hour").agg(obs=("y_true","mean"),pred=("p_cal","mean"),
                             n=("y_true","size")).reset_index()
    fig,ax=plt.subplots(figsize=(6,3.9))
    ax.plot(hr["hour"],hr["obs"],"o-",color=OI["blue"],ms=4,label="Observed E$_s$ rate")
    ax.plot(hr["hour"],hr["pred"],"s--",color=OI["red"],ms=4,label="Mean predicted P(E$_s$)")
    ax.set_xlabel("UTC hour"); ax.set_ylabel("Frequency / probability")
    ax.set_title("Diurnal cycle — observed vs predicted (XGBoost OOF)")
    ax.set_xlim(-0.5,23.5); ax.set_xticks(range(0,24,3))
    ax.legend(frameon=False)
    fig.tight_layout(); save(fig,"fig12_diurnal_pred_obs")

if __name__=="__main__":
    print("models:",list(data.keys()))
    fig_dataset(); print("fig1")
    fig_model_comparison(); print("fig2")
    fig_fold_stability(); print("fig3")
    fig_calibration(); print("fig4")
    fig_threshold(); print("fig5")
    fig_spatial(); print("fig6")
    fig_ablation(); print("fig7")
    fig_shap_bar(); print("fig8")
    fig_s4alt(); print("fig11")
    fig_diurnal(); print("fig12")
    fig_pred_vs_obs(); print("fig10")
    try:
        fig_shap_dependence(); print("fig9")
    except Exception as e:
        print("fig9 skipped:",e)
    print("ALL DONE")
