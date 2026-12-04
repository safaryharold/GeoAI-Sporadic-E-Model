"""Publication-grade regeneration of in-scope figures (importable for checks)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
import paper_style as ps

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "paper", "figures")
M = ps.MODELS

def _oof(k):
    return pd.read_csv(os.path.join(BASE, "paper_outputs", "oof", f"{k}_oof.csv"))

def _folds():
    fm = pd.read_csv(os.path.join(BASE, "paper_outputs", "fold_metrics.csv"))
    mlp = pd.read_csv(os.path.join(BASE, "paper_outputs", "deep_baseline", "mlp_metrics.csv"))
    tcn = pd.read_csv(os.path.join(BASE, "paper_outputs", "tcn_baseline", "tcn_metrics.csv"))
    for d in (mlp, tcn):
        d["seed"] = d.tag.str.extract(r"s(\d+)f")[0].astype(int)
        d["fold_id"] = d.tag.str.extract(r"f(\d+)$")[0].astype(int)
    return fm, mlp.sort_values(["seed","fold_id"]), tcn.sort_values(["seed","fold_id"])

def _pooled_all():
    """Pooled OOF ROC-AUC and ECE for all six families (identical partitions)."""
    import cv_common as cv
    files={"Logistic reg.":"oof/logreg_oof.csv","Random forest":"oof/rf_oof.csv",
           "Hist. grad. boost.":"oof/hgb_oof.csv","XGBoost":"oof/xgb_oof.csv",
           "MLP (deep)":"deep_baseline/mlp_oof.csv","TCN (seq.)":"tcn_baseline/tcn_oof.csv"}
    out={}
    for n,f in files.items():
        d=pd.read_csv(os.path.join(BASE,"paper_outputs",f),usecols=["y_true","p_cal"])
        out[n]=(float(roc_auc_score(d.y_true,d.p_cal)),cv.ece(d.y_true.values,d.p_cal.values))
    return out

def _refs():
    """Reference numbers read from output files (no hard-coded values)."""
    pm=json.load(open(os.path.join(BASE,"paper_outputs","pooled_metrics.json")))
    bl=json.load(open(os.path.join(BASE,"paper_outputs","baselines","baselines.json")))
    ab=pd.read_csv(os.path.join(BASE,"paper_outputs","ablation","ablation_metrics.csv"))
    return dict(paper=pm["xgb"]["roc_auc"],
                drivers=float(ab[ab.ablation=="drivers_only"].cal_roc_auc.mean()),
                clim=bl["cell_month_loo"]["roc_auc"], mh=bl["month_hour_cv"]["roc_auc"],
                knn=bl["knn_cv"]["roc_auc"], const_brier=bl["constant"]["brier"])

# ---------------- FIG 1: dataset overview ----------------
def fig_dataset():
    ps.setup()
    df = pd.read_csv(os.path.join(BASE,"combined_data.csv"),
                     usecols=["lat","lon","month","isSporE","hour","minutes"])
    fig = plt.figure(figsize=(7.4, 4.6))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.9, 0.05, 1.25],
                          height_ratios=[1, 0.62, 0.62],
                          hspace=0.62, wspace=0.34)
    ax = fig.add_subplot(gs[:,0], projection=__import__("cartopy.crs",fromlist=["x"]).PlateCarree())
    import cartopy.crs as ccrs, cartopy.feature as cfeature
    lat_e = np.arange(-35,16,2); lon_e = np.arange(-85,-29,2)
    H,xe,ye = np.histogram2d(df.lon, df.lat, bins=[lon_e,lat_e], weights=df.isSporE)
    N,_,_   = np.histogram2d(df.lon, df.lat, bins=[lon_e,lat_e])
    R = np.where(N>=30, H/np.maximum(N,1), np.nan)
    Rs = gaussian_filter(np.nan_to_num(R), sigma=1.0); Rs[R!=R]=np.nan
    cf = ax.pcolormesh(xe, ye, (Rs*100).T, cmap="cividis", vmin=0, vmax=35,
                       transform=ccrs.PlateCarree(), shading="auto")
    ax.coastlines(resolution="50m", linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.35)
    ax.set_extent([-85,-30,-35,15])
    gl = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False,
                      color="gray", alpha=0.3, linewidth=0.4)
    for t in gl.top_label_artists + gl.right_label_artists:
        t.set_visible(False)
    ps.panel_label(ax, "(a)")
    cbax = fig.add_axes([0.09, 0.012, 0.44, 0.013])
    cb = fig.colorbar(cf, cax=cbax, orientation="horizontal")
    cb.set_label("$E_s$ occurrence rate (%)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    # (b) seasonal
    axb = fig.add_subplot(gs[0,2])
    mon = df.groupby("month").isSporE.mean()*100
    ml = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    axb.bar(ml, mon.values, color=M["XGBoost"], width=0.72)
    axb.set_ylabel("$E_s$ occurrence rate (%)"); axb.set_ylim(0, None)
    axb.tick_params(axis="x", labelsize=7, rotation=45, pad=4)
    for t in axb.get_xticklabels(): t.set_ha("right"); t.set_rotation_mode("anchor")
    axb.grid(axis="y"); axb.set_axisbelow(True)
    ps.panel_label(axb, "(b)")
    # (c) hourly UTC line + secondary local time
    axc = fig.add_subplot(gs[1:,2])
    h = df.hour + df.minutes/60
    g = df.assign(hh=np.floor(h).astype(int)).groupby("hh").isSporE.mean()*100
    axc.plot(g.index, g.values, "-o", color=M["Random forest"], ms=3.5, lw=1.3)
    axc.set_xlabel("UTC hour"); axc.set_ylabel("$E_s$ occurrence rate (%)")
    axc.set_xlim(0,23); axc.set_xticks(range(0,24,3))
    axc.grid(axis="y"); axc.set_axisbelow(True)
    axc.text(0.99,0.95,"Local solar time approx. UTC-4 h",transform=axc.transAxes,
             ha="right",va="top",fontsize=7,color="#444444")
    ps.panel_label(axc, "(c)")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.10)
    ps.save(fig, "fig1_dataset_overview", OUT)

# ---------------- FIG 2: pipeline ----------------
def fig_pipeline():
    ps.setup()
    fig, ax = plt.subplots(figsize=(7.0, 3.5)); ax.axis("off"); ax.set_xlim(0,1); ax.set_ylim(0,1)
    fig.canvas.draw(); ren = fig.canvas.get_renderer()
    def tw(s, fs):
        t = ax.text(0,0,s,fontsize=fs); fig.canvas.draw()
        w = t.get_window_extent(renderer=ren).width/fig.bbox.width; t.remove(); return w
    def wrap(s, fs, wmax):
        out=[]; cur=""
        for wd in s.split():
            t=(cur+" "+wd).strip()
            if tw(t,fs)<=wmax: cur=t
            else: out.append(cur); cur=wd
        if cur: out.append(cur)
        return "\n".join(out)
    def box(x,y,w,h,head,body,fc,ec):
        fs=7.2
        for fs in [7.2,7.0]:
            if tw(body.replace("\n"," "),fs)<=w*0.88: break
        body2 = wrap(body.replace("\n"," "), fs, w*0.88)
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.004",
                     fc=fc,ec=ec,lw=1.1))
        # header band: top-anchored bold, two lines if needed
        hl = head.split("\n")
        hy = y+h-0.035
        for i,ln in enumerate(hl):
            ax.text(x+w/2, hy-i*0.052, ln, ha="center", va="top",
                    fontsize=7.6, weight="bold", color=ec)
        nlines = body2.count("\n")+1
        body_h = nlines*0.042
        ax.text(x+w/2, y+(h-0.10-body_h)/2+body_h/2-0.02, body2,
                ha="center", va="center", fontsize=fs, color="#222222", linespacing=1.2)
        return x+w/2
    def farrow(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=14,
                     color="#333333",lw=1.4,shrinkA=3,shrinkB=3))
    heads=[("1 · DATA","GNSS-RO Es detections (1.27M profiles, 2001 to 2024) merged with OMNI solar-wind and geomagnetic drivers","#EAF2FB","#336699"),
           ("2 · FEATURES","28 predictors, namely RO detector outputs (S4, alt), drivers, lat/lon, UTC and seasonal harmonics, missing-data flags","#EAF2FB","#336699"),
           ("3 · VALIDATION","Spatial block CV with 10° tiles, 5 folds × 2 seeds and 300 km buffer, plus temporal and contiguous holdouts","#FFF4E0","#B8860B"),
           ("4 · MODELS","Six families, namely logistic regression, random forest, HistGB, XGBoost, MLP and TCN","#FFF4E0","#B8860B"),
           ("5 · CALIBRATION","Isotonic calibration on inner split, with POD 90% and min-cost operating points","#E8F5E9","#2E7D32"),
           ("6 · VERIFY","SHAP and split gain, climatology and k-NN baselines, and ionosonde 2020 to 2024 vs raw RO label","#F3E5F5","#6A1B9A")]
    w=0.135; gap=0.028; x=0.02; centers=[]
    for hd,b,fc,ec in heads:
        centers.append(box(x,0.58,w,0.36,hd,b,fc,ec)); x+=w+gap
    for a,b in zip(centers[:-1],centers[1:]):
        farrow(a+w/2+0.004,0.76,b-w/2-0.004,0.76)
    lows=[(centers[2],"ROBUSTNESS\nSUITE","Drivers-only ablation, contiguous regional CV, temporal holdouts, bootstrap CIs","#FFF4E0","#B8860B"),
          (centers[4],"PROBABILISTIC\nNOWCAST","P(E$_s$) per profile plus operating-point flags","#E8F5E9","#2E7D32"),
          (centers[5],"INTERPRET-\nABILITY","Feature ranking, dependence plots, tree insight","#F3E5F5","#6A1B9A")]
    for xc,hd,b,fc,ec in lows:
        c=box(xc-w/2,0.10,w,0.32,hd,b,fc,ec)
        farrow(xc,0.58,xc,0.42)
    ax.text(0.5,0.015,"300 km spatial buffers separate training and test regions, and probabilities are isotonic-calibrated before thresholding",
            ha="center",fontsize=7,color="#444444")
    fig.subplots_adjust(left=0.01,right=0.99,top=0.97,bottom=0.05)
    ps.save(fig, "fig28_pipeline", OUT)

# ---------------- FIG 4: model comparison ----------------
def fig_modelcmp():
    ps.setup()
    fm, mlp, tcn = _folds()
    fig, axes = plt.subplots(1,3,figsize=(7.0,3.0), gridspec_kw={"width_ratios":[1.5,1.25,1.15],"wspace":0.55})
    ax=axes[0]
    series=[]
    for key,name in [("xgb","XGBoost"),("rf","Random forest"),("hgb","Hist. grad. boost."),("logreg","Logistic reg.")]:
        series.append((name,fm[fm.model==key].sort_values(["seed","fold_id"]).cal_roc_auc.values,M[name]))
    series.append(("MLP (deep)",mlp.roc.values,M["MLP (deep)"]))
    series.append(("TCN (seq.)",tcn.roc.values,M["TCN (seq.)"]))
    x=np.arange(10); offs=np.linspace(-0.30,0.30,6)
    for j,(name,v,c) in enumerate(series):
        ax.scatter(x+offs[j],v,s=20,color=c,marker="o",edgecolors="white",linewidths=0.4,zorder=3)
    ax.axhline(0.5,ls="--",color="#999999",lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([str(i+1) for i in range(10)],fontsize=7)
    ax.set_xlabel("CV partition (folds × seeds)")
    ax.set_ylabel("Calibrated ROC-AUC"); ax.set_ylim(0.68,0.95)
    ax.grid(axis="y"); ax.set_axisbelow(True); ps.panel_label(ax,"(a)")
    # (b) pooled ROC-AUC: values+ECE as 3-line tick labels (collision-free)
    ax=axes[1]
    pooled=_pooled_all()
    names=list(pooled)
    ax.scatter(range(6),[pooled[n][0] for n in names],s=55,
               c=[M[n] for n in names],zorder=3,edgecolors="white",linewidths=0.5)
    short=["Log.\nreg.","RF","HGB","XGB","MLP","TCN"]
    for i,n in enumerate(names):
        ax.annotate(f"{pooled[n][0]:.3f}",(i,pooled[n][0]),textcoords="offset points",
                    xytext=(0,8 if i%2==0 else -14),ha="center",fontsize=6.5)
    ax.set_xticks(range(6)); ax.set_xticklabels(short,fontsize=7)
    ax.set_ylabel("Pooled ROC-AUC"); ax.set_ylim(0.70,0.97); ax.set_xlim(-0.6,5.6)
    ax.set_yticks([0.70,0.75,0.80,0.85,0.90,0.95])
    ax.grid(axis="y"); ax.set_axisbelow(True); ps.panel_label(ax,"(b)")
    # (c) difference from XGBoost
    ax=axes[2]
    xgbv=fm[fm.model=="xgb"].sort_values(["seed","fold_id"]).cal_roc_auc.values
    for j,(name,v,c) in enumerate(series[:5]):
        ax.scatter(x+offs[j],v-xgbv,s=18,color=c,marker="o",edgecolors="none",zorder=3)
    ax.scatter(x+offs[5],tcn.roc.values-xgbv,s=18,color=M["TCN (seq.)"],marker="o",edgecolors="none")
    ax.axhline(0,color="#777777",ls="--",lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([str(i+1) for i in range(10)],fontsize=7)
    ax.set_xlabel("CV partition"); ax.set_ylabel("Δ ROC-AUC vs XGBoost")
    ax.set_ylim(-0.09,0.01); ax.grid(axis="y"); ax.set_axisbelow(True); ps.panel_label(ax,"(c)")
    fig.legend(handles=[Line2D([0],[0],marker="o",color="w",markerfacecolor=M[n],markersize=6,label=n)
                        for n in ["XGBoost","Random forest","Hist. grad. boost.","Logistic reg.","MLP (deep)","TCN (seq.)"]],
               ncol=6,frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(0.5,1.02))
    fig.subplots_adjust(top=0.84,bottom=0.16)
    ps.save(fig,"fig22_model_comparison",OUT)

# ---------------- FIG 10: robustness ----------------
def fig_robust():
    ps.setup()
    rob=pd.read_csv(os.path.join(BASE,"paper_outputs","robustness","robustness_metrics.csv"))
    iono=json.load(open(os.path.join(BASE,"paper_outputs","validation","robustness.json")))
    rows=[]
    def add(g,n,v,c): rows.append((g,n,v,c))
    add("Spatial CV","Scattered-tile CV (paper)",0.901,"#0072B2")
    for _,r in rob[rob.tag.str.startswith("spatial_")].iterrows():
        add("Contiguous block","Block "+r.tag.split("_")[1],r.roc,"#009E73")
    tmap={"temp_pre2013":"Train <2013 / test ≥2013","temp_post2012":"Train ≥2013 / test <2013","temp_pre2011":"Train <2011 / test ≥2011"}
    for _,r in rob[rob.tag.str.startswith("temp_")].iterrows():
        add("Temporal holdout",tmap.get(r.tag,"Temporal"),r.roc,"#E69F00")
    add("Ablation","Drivers-only ablation",0.735,"#CC79A7")
    add("Baseline","Climatology baseline",0.623,"#999999")
    rows=rows[::-1]
    fig,axes=plt.subplots(1,2,figsize=(7.6,4.4),gridspec_kw={"width_ratios":[1.5,1.5],"wspace":0.5})
    ax=axes[0]
    y=np.arange(len(rows)); vals=[r[2] for r in rows]
    ax.scatter(vals,y,s=45,c=[r[3] for r in rows],zorder=3,edgecolors="white",linewidths=0.5)
    # group headers as horizontal bands: draw separator + bold group text in left strip
    trans=matplotlib.transforms.blended_transform_factory(ax.transAxes,ax.transData)
    prev=None;gi=0
    while gi<len(rows):
        gj=gi
        while gj<len(rows) and rows[gj][0]==rows[gi][0]: gj+=1
        if gi>0: ax.axhline(gi-0.5,color="#cccccc",lw=0.7)
        ax.text(-0.06,(y[gi]+y[gj-1])/2,rows[gi][0],fontsize=7,va="center",ha="right",
                fontweight="bold",color="#444444",transform=trans)
        gi=gj
    ax.set_yticks(y); ax.set_yticklabels([r[1] for r in rows],fontsize=7)
    ax.set_xlim(0.58,0.98)
    ax.axvline(0.901,color="#0072B2",ls=":",lw=0.9)
    ax.axvline(0.623,color="#999999",ls=":",lw=0.9)
    ax.text(0.905,0.4,"paper result",fontsize=7,color="#0072B2",rotation=90,va="bottom")
    ax.text(0.628,0.4,"climatology",fontsize=7,color="#777777",rotation=90,va="bottom")
    ax.set_xlabel("ROC-AUC"); ax.grid(axis="x",alpha=0.4); ax.set_axisbelow(True)
    ps.panel_label(ax,"(a)")
    ax=axes[1]
    R=[200,350,500,1000]; auc=[iono["radius"][str(r)]["roc"] for r in R]
    n=[iono["radius"][str(r)]["n"] for r in R]; ci=iono["ci"]["roc_auc"]
    ax.plot(R,auc,"-o",color="#D55E00",ms=5,lw=1.4,label="ROC-AUC")
    i500=R.index(500)
    ax.errorbar([500],[auc[i500]],yerr=[[auc[i500]-ci[0]],[ci[1]-auc[i500]]],fmt="none",
                ecolor="#D55E00",capsize=3,lw=1.3,label="95% CI (bootstrap, 500 km)")
    for k,(r,a,nn) in enumerate(zip(R,auc,n)):
        ax.annotate(f"n={nn:,}",(r,a),fontsize=7,xytext=(-4,-10) if k==len(R)-1 else (4,-9),ha="right" if k==len(R)-1 else "left",textcoords="offset points")
    ax.set_xticks(R); ax.set_xlabel("Matching radius (km)")
    ax.set_ylabel("Sounding-level ROC-AUC")
    ax.legend(fontsize=7,frameon=False,loc="upper center",bbox_to_anchor=(0.5,-0.16),ncol=2)
    ax.grid(alpha=0.35); ax.set_axisbelow(True); ps.panel_label(ax,"(b)")
    fig.subplots_adjust(left=0.36,right=0.97,top=0.90,bottom=0.13)
    ps.save(fig,"fig21_robustness",OUT)

# ---------------- FIG 27: SHAP dependence ----------------
def fig_shapdep():
    import joblib, shap
    ps.setup()
    model=joblib.load(os.path.join(BASE,"paper_outputs","model_xgb_seed42_fold0.pkl"))
    df=pd.read_csv(os.path.join(BASE,"combined_data.csv"),low_memory=False)
    df.columns=[c.strip() for c in df.columns]
    ren={}
    for c in df.columns:
        cl=c.strip().lower().replace("_"," ")
        ren[c]={"proton density":"proton_density","electric field":"electric_field","symh":"symh",
                "bz":"bz","speed":"speed","time":"time","s4":"S4","isspore":"isSporE"}.get(cl,c.strip().lower())
    df=df.rename(columns=ren)
    df["time"]=pd.to_datetime(df["time"],errors="coerce")
    for c in ["lat","lon","alt","S4","bz","speed","proton_density","electric_field","symh",
              "sunspot","f10","proton_flux_1_mev","proton_flux_2_mev","proton_flux_4_mev",
              "proton_flux_10_mev","proton_flux_30_mev","proton_flux_60_mev"]:
        if c in df.columns: df[c]=pd.to_numeric(df[c],errors="coerce")
    df=df.dropna(subset=["lat","lon","alt","S4","isSporE"]); df["isSporE"]=df["isSporE"].astype(int)
    if "doy" not in df.columns: df["doy"]=df["time"].dt.dayofyear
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
    samp=df.sample(n=6000,random_state=0)
    for c in FEATURES:
        if samp[c].dtype.kind in "fc": samp[c]=samp[c].fillna(samp[c].median())
    sv=shap.TreeExplainer(model).shap_values(samp[FEATURES].values)
    if isinstance(sv,list): sv=sv[1]
    sv=pd.DataFrame(sv,columns=FEATURES)
    labels={"alt":"Altitude of max. SNR fluctuation (km)","S4":"$S_4$ index","sin_lt":"$\\sin(\\mathrm{LT})$"}
    fig,axes=plt.subplots(1,3,figsize=(7.0,2.9),gridspec_kw={"wspace":0.34})
    es=samp["isSporE"].values
    import matplotlib.cm as cm
    for ax,f in zip(axes,["alt","S4","sin_lt"]):
        xv=samp[f].values;yv=sv[f].values
        # colour by feature value; filled = Es, open = no Es
        order=np.argsort(xv)
        sc=ax.scatter(xv,yv,s=5,alpha=0.5,c=xv,cmap="viridis",rasterized=True,
                      edgecolors=np.where(es==1,"#D55E00","#0072B2"),linewidths=0.3)
        ax.scatter(xv[es==0],yv[es==0],s=5,facecolors="none",edgecolors="#0072B2",linewidths=0.4,alpha=0.5,rasterized=True)
        # mean SHAP line (binned)
        bins=np.quantile(xv,np.linspace(0,1,25));ib=np.digitize(xv,bins)
        bx=[];by=[]
        for b in range(1,len(bins)):
            m=ib==b
            if m.sum()>10:bx.append(xv[m].mean());by.append(yv[m].mean())
        ax.plot(bx,by,"-",color="black",lw=1.6,label="mean SHAP")
        ax.axhline(0,color="#999999",lw=0.8,ls=":")
        ax.grid(alpha=0.3); ax.set_axisbelow(True)
        ax.set_xlabel(labels[f],fontsize=7.5)
        if ax is axes[0]: ax.set_ylabel("SHAP value (log-odds)")
        ps.panel_label(ax,f)
        cb=fig.colorbar(sc,ax=ax,fraction=0.03,pad=0.02)
        cb.set_label(f.replace("$",""),fontsize=7);cb.ax.tick_params(labelsize=6.8)
    handles=[Line2D([0],[0],color="black",lw=1.6,label="mean SHAP"),
             Line2D([0],[0],marker="o",color="w",markerfacecolor="#D55E00",markersize=5,label="$E_s$ (filled edge)"),
             Line2D([0],[0],marker="o",color="w",markerfacecolor="none",markeredgecolor="#0072B2",markersize=5,label="no $E_s$ (open)")]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(0.5,1.03),ncol=3,frameon=False,fontsize=7.5)
    fig.subplots_adjust(top=0.84)
    ps.save(fig,"fig9_shap_dependence",OUT)
    ps.save(fig,"fig9_shap_dependence",OUT)

if __name__ == "__main__":
    which = sys.argv[1:] or ["dataset","pipeline","modelcmp","robust","shapdep"]
    for w in which:
        fn = {"dataset":fig_dataset,"pipeline":fig_pipeline,"modelcmp":fig_modelcmp,
              "robust":fig_robust,"shapdep":fig_shapdep}[w]
        try: fn(); print(w,"ok")
        except Exception as e: print(w,"FAILED:",e)

# ============ ADDENDUM FIGURES ============
METRIC={"ROC-AUC":"#009E73","PR-AUC":"#0072B2","Brier":"#D55E00","1-Brier":"#D55E00","BSS":"#D55E00","F1":"#E69F00"}

# ---- FIG 3: ROC + PR (fig2_model_comparison) ----
def fig_curves3():
    ps.setup()
    models=[("xgb","XGBoost","-"),("rf","Random forest","--"),("hgb","Hist. grad. boost.",":"),("logreg","Logistic reg.","-.")]
    fig,axes=plt.subplots(1,2,figsize=(7.0,3.4),gridspec_kw={"wspace":0.3})
    ax=axes[0];ax.set_box_aspect(1)
    for k,n,ls in models:
        d=_oof(k);fpr,tpr,_=roc_curve(d.y_true,d.p_cal)
        ax.plot(fpr,tpr,color=M[n],ls=ls,lw=1.5,label=f"{n} AUC {roc_auc_score(d.y_true,d.p_cal):.3f}")
    ax.plot([0,1],[0,1],color="#999999",ls="--",lw=0.9,label="No skill")
    ax.set_xlabel("Probability of false detection (POFD)");ax.set_ylabel("POD = TP/(TP+FN)")
    ax.grid(alpha=0.3);ax.set_axisbelow(True);ps.panel_label(ax,"(a)")
    ax.legend(loc="lower right",fontsize=7,frameon=True,framealpha=0.9,edgecolor="#cccccc")
    ax=axes[1];ax.set_box_aspect(1)
    prev=float(_oof("xgb").y_true.mean())
    for k,n,ls in models:
        d=_oof(k);pre,rec,_=precision_recall_curve(d.y_true,d.p_cal)
        keep=(rec>0)|(pre<1)
        ax.plot(rec[keep],pre[keep],color=M[n],ls=ls,lw=1.5,label=f"{n} AP {average_precision_score(d.y_true,d.p_cal):.3f}")
    ax.axhline(prev,color="#999999",ls=":",lw=1.0)
    ax.text(0.98,prev+0.012,f"No skill (prevalence {prev:.2f})",fontsize=7,color="#777777",ha="right",va="bottom")
    ax.set_xlabel("Recall");ax.set_ylabel("Precision")
    ax.grid(alpha=0.3);ax.set_axisbelow(True);ps.panel_label(ax,"(b)")
    ax.legend(loc="upper right",fontsize=7,frameon=True,framealpha=0.9,edgecolor="#cccccc")
    fig.subplots_adjust(left=0.08,right=0.98,top=0.93,bottom=0.10)
    ps.save(fig,"fig2_model_comparison",OUT)

# ---- FIG 8: hexbin + reliability candidate ----
def fig_hexbin():
    ps.setup()
    d=_oof("xgb").sample(n=200000,random_state=0)
    fig,ax=plt.subplots(figsize=(4.6,3.6))
    hb=ax.hexbin(d.p_cal,d.y_true,gridsize=60,cmap="viridis",mincnt=1,bins="log",
                 extent=[0,1,0,1],rasterized=True)
    ax.plot([0,1],[0,1],"w--",lw=1.2)
    ax.set_xlabel("Predicted P($E_s$)");ax.set_ylabel("Observed label")
    ax.set_xlim(0,1);ax.set_ylim(0,1)
    cb=fig.colorbar(hb,ax=ax,label="Count (log scale)")
    fig.subplots_adjust(left=0.14,right=0.92,top=0.95,bottom=0.14)
    ps.save(fig,"fig10_pred_vs_obs",OUT)
    # candidate: reliability diagram + histogram
    fig,axes=plt.subplots(2,1,figsize=(4.6,4.4),gridspec_kw={"height_ratios":[3,1],"hspace":0.05})
    y=d.y_true.values;p=d.p_cal.values
    qs=np.quantile(p,np.linspace(0,1,11))
    keep=np.concatenate([[True],np.diff(qs)>1e-6])
    edges=qs[keep]
    if len(edges)<3: edges=np.linspace(0,1,11)
    bm=[];bo=[];be=[]
    for i in range(len(edges)-1):
        m=(p>=edges[i])&(p<edges[i+1] if i<len(edges)-2 else p<=edges[i+1])
        if m.sum()<5: continue
        bm.append(p[m].mean());bo.append(y[m].mean())
        se=np.sqrt(y[m].mean()*(1-y[m].mean())/m.sum())
        be.append(1.96*se)
    ax=axes[0]
    ax.errorbar(bm,bo,yerr=be,fmt="o",ms=4,color=M["XGBoost"],ecolor="#555555",capsize=2,lw=1.1)
    ax.plot([0,1],[0,1],"k--",lw=1,label="Perfect calibration")
    ax.set_ylabel("Observed frequency");ax.set_xlim(0,1);ax.set_ylim(0,0.6)
    ax.grid(alpha=0.3);ax.set_axisbelow(True);ax.legend(fontsize=7,frameon=False,loc="upper left")
    ps.panel_label(ax,"(a)")
    ax=axes[1]
    ax.hist(p,bins=50,color=M["XGBoost"],alpha=0.8)
    ax.set_xlabel("Predicted P($E_s$)");ax.set_ylabel("Count")
    ax.grid(axis="y");ax.set_axisbelow(True);ps.panel_label(ax,"(b)")
    fig.subplots_adjust(left=0.14,right=0.97,top=0.96,bottom=0.11)
    ps.save(fig,"fig08_reliability_candidate",OUT)

# ---- FIG 11: ablation ----
def fig_ablation():
    ps.setup()
    ab=pd.read_csv(os.path.join(BASE,"paper_outputs","ablation","ablation_metrics.csv"))
    summ=ab.groupby("ablation")[["cal_roc_auc","cal_pr_auc","cal_brier"]].agg(["mean","std"]).reset_index()
    summ.columns=["_".join(c).strip("_") for c in summ.columns]
    full=pd.DataFrame({"ablation":["full"],"cal_roc_auc_mean":[0.901],"cal_roc_auc_std":[0.0],
                       "cal_pr_auc_mean":[0.737],"cal_pr_auc_std":[0.0],"cal_brier_mean":[0.090],"cal_brier_std":[0.0]})
    summ=pd.concat([full,summ],ignore_index=True)
    labels_map={"full":"Full feature set","no_ro_signature":"No $S_4$/alt","drivers_only":"Drivers + geometry only"}
    fig,ax=plt.subplots(figsize=(4.8,3.4))
    x=np.arange(len(summ));w=0.27
    mets=[("cal_roc_auc","ROC-AUC","#009E73"),("cal_pr_auc","PR-AUC","#0072B2"),("cal_brier","1 − Brier","#D55E00")]
    for j,(col,lab,c) in enumerate(mets):
        vals=[1-r["cal_brier_mean"] if col=="cal_brier" else r[col+"_mean"] for _,r in summ.iterrows()]
        errs=[(1-r["cal_brier_std"]) if col=="cal_brier" else r[col+"_std"] for _,r in summ.iterrows()]
        errs=[max(e,0.002) for e in errs]
        ax.bar(x+(j-1)*w,vals,w,label=lab,color=c,alpha=0.9,yerr=errs,capsize=2,error_kw={"lw":0.7})
        for xi,v in zip(x+(j-1)*w,vals): ax.text(xi,v+0.006,f"{v:.3f}",ha="center",fontsize=7)
    ax.set_xticks(x);ax.set_xticklabels([labels_map.get(r.ablation,r.ablation) for _,r in summ.iterrows()],fontsize=7)
    ax.set_ylabel("Score");ax.set_ylim(0.3,1.0)
    ax.grid(axis="y");ax.set_axisbelow(True)
    ax.legend(ncol=3,frameon=False,fontsize=7,loc="lower center",bbox_to_anchor=(0.5,1.01))
    fig.subplots_adjust(top=0.86,bottom=0.16)
    ps.save(fig,"fig7_ablation",OUT)

# ---- FIG 13: threshold trade-off ----
def fig_threshold():
    ps.setup()
    d=_oof("xgb");y=d.y_true.values;p=d.p_cal.values
    thrs=np.linspace(0.02,0.9,200);pr=[];rc=[];f1=[]
    for t in thrs:
        prd=(p>=t).astype(int)
        tp=((prd==1)&(y==1)).sum();fp=((prd==1)&(y==0)).sum();fn=((prd==0)&(y==1)).sum()
        P=tp/max(tp+fp,1);R=tp/max(tp+fn,1)
        pr.append(P);rc.append(R);f1.append(2*P*R/(P+R+1e-9))
    fig,ax=plt.subplots(figsize=(4.6,3.4))
    ax.plot(thrs,pr,color="#0072B2",lw=1.5,label="Precision")
    ax.plot(thrs,rc,color="#009E73",lw=1.5,label="Recall (POD)")
    ax.plot(thrs,f1,color="#D55E00",lw=1.5,label="$F_1$")
    for t,c,l in [(0.113,"#CC79A7","min-recall"),(0.163,"#E69F00","min-cost")]:
        ax.axvline(t,color=c,ls="--",lw=1.1)
    ax.text(0.02,0.42,"min-recall, t = 0.113",fontsize=7,color="#CC79A7")
    ax.text(0.02,0.36,"min-cost, t = 0.163",fontsize=7,color="#E69F00")
    ax.set_xlabel("Decision threshold");ax.set_ylabel("Score");ax.set_ylim(0,1.05)
    ax.set_xlim(0,1)
    ax.grid(axis="y");ax.set_axisbelow(True)
    ax.legend(loc="center right",fontsize=7,frameon=False)
    fig.subplots_adjust(left=0.14,right=0.97,top=0.95,bottom=0.15)
    ps.save(fig,"fig5_threshold_tradeoff",OUT)

# ---- FIG 14: performance diagram ----
def fig_perfd():
    ps.setup()
    d=_oof("xgb");y=d.y_true.values;p=d.cal if "cal" in d else d.p_cal.values
    thrs=np.linspace(0.02,0.98,300)
    pod=[];sr=[];csi=[];h=[];fa=[]
    for t in thrs:
        prd=(p>=t).astype(int)
        tp=((prd==1)&(y==1)).sum();fp=((prd==1)&(y==0)).sum();fn=((prd==0)&(y==1)).sum();tn=((prd==0)&(y==0)).sum()
        pod.append(tp/max(tp+fn,1));sr.append(tp/max(tp+fp,1));csi.append(tp/max(tp+fp+fn,1))
        h.append((tp+fp)/len(y));fa.append(fp/max(fp+tn,1))
    fig,ax=plt.subplots(figsize=(4.8,4.4))
    ax.plot(sr,pod,color="#0072B2",lw=1.5,zorder=3)
    # CSI contours
    cs=np.linspace(0.2,0.6,5)
    for c in cs:
        xs=np.linspace(0.01,0.99,300)
        ys=c*xs/(1-xs+c*xs)
        m=(ys>=0)&(ys<=1)&(xs>=0)&(xs<=1)
        ax.plot(xs[m],ys[m],color="#cccccc",lw=0.6)
        ax.text(0.99,ys[np.argmin(abs(xs-0.99))]-0.02,f"{c:.1f}",fontsize=7,color="#888888",ha="right")
    for t,mk,lb in [(0.113,"o","min-recall, t=0.113"),(0.163,"s","min-cost, t=0.163")]:
        prd=(p>=t).astype(int)
        tp=((prd==1)&(y==1)).sum();fp=((prd==1)&(y==0)).sum();fn=((prd==0)&(y==1)).sum()
        ax.scatter([tp/max(tp+fp,1)],[tp/max(tp+fn,1)],marker=mk,s=55,color="#D55E00",zorder=4,label=lb)
    ax.set_xlim(0,1);ax.set_ylim(0,1)
    ax.set_xlabel("Success ratio (SR) = TP/(TP+FP)")
    ax.set_ylabel("Probability of detection (POD) = TP/(TP+FN)")
    ax.grid(alpha=0.3);ax.set_axisbelow(True)
    ax.legend(loc="lower left",fontsize=7,frameon=True,framealpha=0.9,edgecolor="#cccccc")
    fig.subplots_adjust(left=0.15,right=0.97,top=0.95,bottom=0.15)
    ps.save(fig,"fig17_performance_diagram",OUT)

# ---- FIG 9: monthly skill (fig18) + BSS candidate ----
def fig_monthly():
    ps.setup()
    d=_oof("xgb")
    rows=[]
    for mo,g in d.groupby("month"):
        if len(g)<200 or g.y_true.nunique()<2: continue
        fpr,tpr,_=roc_curve(g.y_true,g.p_cal);pre,rec,_=precision_recall_curve(g.y_true,g.p_cal)
        rows.append((mo,roc_auc_score(g.y_true,g.p_cal),average_precision_score(g.y_true,g.p_cal),
                     ((g.p_cal-g.y_true)**2).mean(),g.y_true.mean()))
    mm=pd.DataFrame(rows,columns=["month","roc","pr","brier","rate"])
    fig,axes=plt.subplots(1,3,figsize=(7.8,3.1),gridspec_kw={"wspace":0.36})
    ax=axes[0]
    ax.plot(mm.month,mm.roc,"-o",color=M["XGBoost"],ms=4,label="ROC-AUC")
    ax.axhline(0.5,color="#009E73",ls="--",lw=1,label="ROC no skill (0.5)")
    ax.set_xticks(range(1,13));ax.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"],fontsize=7)
    ax.set_ylabel("ROC-AUC");ax.set_ylim(0.5,1.0);ax.grid(axis="y");ax.set_axisbelow(True)
    ax.legend(loc="lower left",fontsize=7,frameon=False);ps.panel_label(ax,"(a)")
    ax=axes[1]
    ax.plot(mm.month,mm.pr,"-o",color=M["XGBoost"],ms=4,label="PR-AUC")
    ax.plot(mm.month,mm.rate,"--",color="#999999",lw=1,label="monthly event rate")
    ax.set_xticks(range(1,13));ax.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"],fontsize=7)
    ax.set_ylabel("PR-AUC");ax.set_ylim(0,1);ax.grid(axis="y");ax.set_axisbelow(True)
    ax.legend(loc="lower left",fontsize=7,frameon=False);ps.panel_label(ax,"(b)")
    ax=axes[2]
    clim=((d.p_cal-d.y_true)**2).mean()
    bss=1-mm.brier/clim
    ax.plot(mm.month,bss,"-o",color=M["MLP (deep)"],ms=4,label="BSS vs climatology")
    ax.axhline(0,color="#999999",ls="--",lw=1)
    ax.set_xticks(range(1,13));ax.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"],fontsize=7)
    ax.set_ylabel("Brier skill score");ax.grid(axis="y");ax.set_axisbelow(True)
    ax.legend(loc="lower left",fontsize=7,frameon=False);ps.panel_label(ax,"(c)")
    fig.subplots_adjust(left=0.09,right=0.97,top=0.92,bottom=0.18)
    ps.save(fig,"fig18_seasonal_skill",OUT)

# ============ ROUND 2 FIXES ============
def fig_monthly2():
    ps.setup()
    d=_oof("xgb")
    mm=pd.read_csv('/tmp/monthly_bss.csv')
    fig,axes=plt.subplots(1,3,figsize=(8.6,3.6),gridspec_kw={"wspace":0.42})
    ax=axes[0]
    ax.plot(mm.month,mm.brier_model*0+ (mm.rate*0+0.901)," ") # placeholder removed
    # (a) ROC-AUC monthly + event rate, ylim 0.45+
    rows=[]
    for mo,g in d.groupby("month"):
        if len(g)<200: continue
        from sklearn.metrics import roc_auc_score,average_precision_score
        rows.append((mo,roc_auc_score(g.y_true,g.p_cal),g.y_true.mean()))
    r2=pd.DataFrame(rows,columns=["month","roc","rate"])
    ax.plot(r2.month,r2.roc,"-o",color="#009E73",ms=4,label="ROC-AUC")
    ax.plot(r2.month,r2.rate,"-s",color="#999999",ms=3,lw=1,label="event rate")
    ax.set_xticks(range(1,13));ax.set_xticklabels(list("JFMAMJJASOND"),fontsize=7)
    ax.set_ylabel("ROC-AUC");ax.set_ylim(0.45,1.0)
    ax.grid(axis="y",alpha=0.3);ax.set_axisbelow(True)
    ax.legend(loc="lower left",fontsize=7,frameon=False);ps.panel_label(ax,"(a)")
    # (b) PR-AUC + monthly event rate as no-skill
    rows=[]
    for mo,g in d.groupby("month"):
        if len(g)<200: continue
        rows.append((mo,average_precision_score(g.y_true,g.p_cal),g.y_true.mean()))
    r3=pd.DataFrame(rows,columns=["month","pr","rate"])
    ax=axes[1]
    ax.plot(r3.month,r3.pr,"-o",color="#0072B2",ms=4,label="PR-AUC")
    ax.plot(r3.month,r3.rate,"--",color="#999999",lw=1,label="monthly event rate (no skill)")
    ax.set_xticks(range(1,13));ax.set_xticklabels(list("JFMAMJJASOND"),fontsize=7)
    ax.set_ylabel("PR-AUC");ax.set_ylim(0,0.6);ax.grid(axis="y",alpha=0.3);ax.set_axisbelow(True)
    ax.legend(loc="lower left",fontsize=7,frameon=False);ps.panel_label(ax,"(b)")
    # (c) correct BSS
    ax=axes[2]
    ax.plot(mm.month,mm.bss,"-o",color="#D55E00",ms=4,label="BSS vs monthly climatology")
    ax.axhline(0,color="#999999",ls="--",lw=0.9)
    ax.set_xticks(range(1,13));ax.set_xticklabels(list("JFMAMJJASOND"),fontsize=7)
    ax.set_ylabel("Brier skill score");ax.set_ylim(0.3,0.55);ax.grid(axis="y",alpha=0.3);ax.set_axisbelow(True)
    ax.legend(loc="lower left",fontsize=7,frameon=False);ps.panel_label(ax,"(c)")
    fig.subplots_adjust(left=0.09,right=0.97,top=0.90,bottom=0.16)
    ps.save(fig,"fig18_seasonal_skill",OUT)

def fig_ablation2():
    ps.setup()
    ab=pd.read_csv(os.path.join(BASE,"paper_outputs","ablation","ablation_metrics.csv"))
    ab2=pd.read_csv(os.path.join(BASE,"paper_outputs","ablation","ablation_metrics_geo_time_only.csv"))
    geo=ab2.groupby("ablation").agg(m_roc=("cal_roc_auc","mean"),s_roc=("cal_roc_auc","std"),
        m_pr=("cal_pr_auc","mean"),s_pr=("cal_pr_auc","std"),m_br=("cal_brier","mean"),s_br=("cal_brier","std")).loc["geo_time_only"]
    fg=pd.read_csv(os.path.join(BASE,"paper_outputs","ablation","ablation_metrics_full_geo.csv"))
    gfg=fg.groupby("ablation").agg(m_roc=("cal_roc_auc","mean"),s_roc=("cal_roc_auc","std"),
        m_pr=("cal_pr_auc","mean"),s_pr=("cal_pr_auc","std"),m_br=("cal_brier","mean"),s_br=("cal_brier","std")).loc["full_geo"]
    g=ab.groupby("ablation").agg(m_roc=("cal_roc_auc","mean"),s_roc=("cal_roc_auc","std"),
        m_pr=("cal_pr_auc","mean"),s_pr=("cal_pr_auc","std"),m_br=("cal_brier","mean"),s_br=("cal_brier","std"))
    # BSS vs monthly climatology: climatology Brier = 0.157 (computed on
    # pooled OOF: monthly event-rate forecast, Brier = 0.1567)
    BSS_REF=_refs()["const_brier"]  # constant base-rate forecast
    fm=pd.read_csv(os.path.join(BASE,"paper_outputs","fold_metrics.csv"))
    xf=fm[fm.model=="xgb"]
    full_roc,full_roc_sd=xf.cal_roc_auc.mean(),xf.cal_roc_auc.std()
    full_pr,full_pr_sd=xf.cal_pr_auc.mean(),xf.cal_pr_auc.std()
    full_br,full_br_sd=xf.cal_brier.mean(),xf.cal_brier.std()
    # (label, roc, roc_sd, pra, pra_sd, brier, brier_sd); BSS = 1 - brier/0.090
    rows=[("Full",full_roc,full_roc_sd,full_pr,full_pr_sd,full_br,full_br_sd),
          ("No $S_4$/alt",g.loc["no_ro_signature","m_roc"],g.loc["no_ro_signature","s_roc"],
           g.loc["no_ro_signature","m_pr"],g.loc["no_ro_signature","s_pr"],
           g.loc["no_ro_signature","m_br"],g.loc["no_ro_signature","s_br"]),
          ("Drivers+geom",g.loc["drivers_only","m_roc"],g.loc["drivers_only","s_roc"],
           g.loc["drivers_only","m_pr"],g.loc["drivers_only","s_pr"],
           g.loc["drivers_only","m_br"],g.loc["drivers_only","s_br"]),
          ("Geo+time",geo["m_roc"],geo["s_roc"],geo["m_pr"],geo["s_pr"],geo["m_br"],geo["s_br"]),
          ("Full+geo",gfg["m_roc"],gfg["s_roc"],gfg["m_pr"],gfg["s_pr"],gfg["m_br"],gfg["s_br"])]
    fig,ax=plt.subplots(figsize=(4.8,3.4))
    x=np.arange(5);w=0.16
    mets=[("ROC-AUC",[r[1] for r in rows],[r[2] for r in rows],"#009E73"),
          ("PR-AUC",[r[3] for r in rows],[r[4] for r in rows],"#0072B2"),
          ("BSS",[1-r[5]/BSS_REF for r in rows],[r[6]/BSS_REF for r in rows],"#D55E00")]
    for j,(lab,vals,errs,c) in enumerate(mets):
        ax.bar(x+(j-1)*w,vals,w,label=lab,color=c,alpha=0.9,
               yerr=errs,error_kw={"elinewidth":0.8,"capsize":2,"ecolor":"#444444"})
        for xi,v in zip(x+(j-1)*w,vals): ax.text(xi,v+0.006,f"{v:.3f}",ha="center",fontsize=7)
    ax.set_xticks(x);ax.set_xticklabels([r[0] for r in rows],fontsize=7)
    ax.set_ylabel("Score");ax.set_ylim(-0.05,1.0);ax.grid(axis="y",alpha=0.3);ax.set_axisbelow(True)
    ax.legend(ncol=3,frameon=False,fontsize=7,loc="lower center",bbox_to_anchor=(0.5,1.01))
    fig.subplots_adjust(top=0.86,bottom=0.14)
    ps.save(fig,"fig7_ablation",OUT)

def fig_hexbin_cand():
    ps.setup()
    d=_oof("xgb").sample(n=150000,random_state=0)
    fig,ax=plt.subplots(figsize=(4.6,3.4))
    for mask,c,lab in [(d.y_true==0,"#0072B2","no $E_s$"),(d.y_true==1,"#D55E00","$E_s$")]:
        ax.hist(d.loc[mask,"p_cal"],bins=60,alpha=0.55,color=c,label=lab,histtype="stepfilled",density=False)
    ax.set_yscale("log");ax.set_xlabel("Predicted P($E_s$)");ax.set_ylabel("Count (log)")
    ax.set_xlim(0,1);ax.legend(fontsize=7,frameon=False)
    fig.subplots_adjust(left=0.14,right=0.97,top=0.95,bottom=0.14)
    ps.save(fig,"fig08_candidate",OUT)

def fig_robust2():
    ps.setup()
    rob=pd.read_csv(os.path.join(BASE,"paper_outputs","robustness","robustness_metrics.csv")).set_index("tag")
    iono=json.load(open(os.path.join(BASE,"paper_outputs","validation","robustness.json")))
    R0=_refs()
    groups=[("Spatial CV",[("Scattered-tile CV (paper)",R0["paper"])],"#0072B2"),
            ("Contiguous block",[(f"Contiguous block {q}",rob.loc[f"spatial_{q}","roc"]) for q in ["NE","NW","SE","SW"]],"#009E73"),
            ("Temporal holdout",[("Temporal, train <2011",rob.loc["temp_trainpre2011","roc"]),
                                 ("Temporal, train <2013",rob.loc["temp_trainpre2013","roc"]),
                                 ("Temporal, train ≥2013",rob.loc["temp_trainpost2013","roc"])],"#E69F00"),
            ("Ablation",[("Drivers + geometry ablation",R0["drivers"])],"#CC79A7"),
            ("Baseline",[("k-NN baseline (lat, lon, time)",R0["knn"]),("Month × hour climatology",R0["mh"]),
                         ("Cell × month climatology (LOO)",R0["clim"])],"#999999")]
    fig,axes=plt.subplots(1,2,figsize=(7.0,4.0),gridspec_kw={"width_ratios":[1.5,1],"wspace":0.35})
    ax=axes[0]; y=0; ys=[]; labs=[]
    for gname,items,c in groups:
        for lab,v in items:
            ax.scatter([v],[y],s=40,color=c,zorder=3,edgecolors="white",linewidths=0.5)
            ax.annotate(f"{v:.3f}",(v,y),textcoords="offset points",xytext=(6,0),fontsize=6.5,va="center")
            ys.append(y); labs.append(lab); y-=1
        y-=0.6
    ax.set_yticks(ys); ax.set_yticklabels(labs,fontsize=6.5)
    ax.set_xlim(0.58,0.98); ax.axvline(R0["paper"],color="#0072B2",ls=":",lw=0.9)
    ax.axvline(R0["drivers"],color="#CC79A7",ls=":",lw=0.9)
    ax.set_xlabel("ROC-AUC"); ax.grid(axis="x",alpha=0.4); ax.set_axisbelow(True); ps.panel_label(ax,"(a)")
    ax=axes[1]
    R=[200,350,500,750,1000]; auc=[iono["radius"][str(r)]["roc"] for r in R]
    raw=[iono["radius"][str(r)]["roc_raw"] for r in R]; n=[iono["radius"][str(r)]["n"] for r in R]
    ci=iono["ci_500km"]["roc_auc"]; x=np.arange(len(R))
    ax.plot(x,auc,"-o",color="#D55E00",ms=5,lw=1.4,label="Model (mean $p$)")
    ax.plot(x,raw,"--s",color="#555555",ms=4,lw=1.1,label="Raw RO label fraction")
    ax.errorbar([2],[auc[2]],yerr=[[auc[2]-ci[0]],[ci[1]-auc[2]]],fmt="none",ecolor="#D55E00",capsize=3,lw=1.2)
    ax.set_xticks(x); ax.set_xticklabels([f"{r}\nn={k/1000:.1f}k" for r,k in zip(R,n)],fontsize=6.5)
    ax.set_xlabel("Matching radius (km)"); ax.set_ylabel("Sounding-level ROC-AUC")
    ax.legend(fontsize=7,frameon=False,loc="upper left"); ax.grid(alpha=0.35); ax.set_axisbelow(True)
    ps.panel_label(ax,"(b)")
    fig.subplots_adjust(left=0.27,right=0.98,top=0.93,bottom=0.17)
    ps.save(fig,"fig21_robustness",OUT)

# ============ ROUND 2 ADDENDUM: figs 12-28 ============
def fig_s4alt2():
    """Fig12: two side-by-side hexbin panels (no Es / Es), shared log cbar."""
    ps.setup()
    df=pd.read_csv(os.path.join(BASE,"combined_data.csv"),usecols=["alt","S4","isSporE"],low_memory=False).dropna()
    samp=df.sample(150000,random_state=0)
    fig,axes=plt.subplots(1,2,figsize=(7.0,3.4),sharex=True,sharey=True,gridspec_kw={"wspace":0.08})
    sc=None
    for ax,mask,lab in [(axes[0],samp.isSporE==0,"(a) no $E_s$"),(axes[1],samp.isSporE==1,"(b) $E_s$")]:
        sub=samp[mask];hb=ax.hexbin(sub.alt,sub.S4,gridsize=50,cmap="viridis",bins="log",mincnt=1,rasterized=True);sc=hb
        ax.axvline(85,color="#D55E00",ls="--",lw=1.1)
        ax.text(86,ax.get_ylim()[1]*0.92,"alt = 85 km",fontsize=7,color="#D55E00",rotation=90,va="top")
        ax.set_xlabel("Altitude (km)")
        if ax is axes[0]: ax.set_ylabel("$S_4$ index")
        ps.panel_label(ax,lab)
        ax.grid(alpha=0.3);ax.set_axisbelow(True)
    fig.colorbar(sc,ax=axes,label="Count (log scale)")
    fig.subplots_adjust(left=0.09,right=0.93,top=0.92,bottom=0.15)
    ps.save(fig,"fig11_s4alt_signature",OUT)

def fig_spatialskill2():
    """Fig16/17: ROC-AUC + BSS spatial maps."""
    ps.setup()
    import cartopy.crs as ccrs, cartopy.feature as cfeature
    d=_oof("xgb")
    lat_e=np.arange(-35,16,2);lon_e=np.arange(-85,-29,2)
    d['la']=pd.cut(d.lat,lat_e);d['lo']=pd.cut(d.lon,lon_e)
    gg=d.groupby(['la','lo'],observed=True).apply(lambda x: roc_auc_score(x.y_true,x.p_cal) if len(x)>50 and x.y_true.nunique()==2 else np.nan)
    auc=gg.unstack().values
    bss=d.groupby(['la','lo'],observed=True).apply(lambda x: 1-((x.p_cal-x.y_true)**2).mean()/max(x.y_true.mean()*(1-x.y_true.mean()),1e-6))
    bs=bss.unstack().values
    fig,axes=plt.subplots(1,2,figsize=(7.0,3.2),subplot_kw={"projection":ccrs.PlateCarree()},gridspec_kw={"wspace":0.05})
    for ax in axes:
        ax.coastlines(resolution="50m",linewidth=0.6);ax.add_feature(cfeature.BORDERS,linewidth=0.35)
        ax.set_extent([-85,-30,-35,15])
        gl=ax.gridlines(draw_labels=True,x_inline=False,y_inline=False,color="gray",alpha=0.3,linewidth=0.4)
        for t in gl.top_label_artists+gl.right_label_artists:t.set_visible(False)
    cf=axes[0].pcolormesh(lon_e[:-1],lat_e[:-1],auc,cmap="RdYlGn",vmin=0.75,vmax=0.95,transform=ccrs.PlateCarree(),shading="auto")
    axes[0].set_title("ROC-AUC",fontsize=8);ps.panel_label(axes[0],"(a)")
    axes[1].pcolormesh(lon_e[:-1],lat_e[:-1],bs,cmap="RdBu_r",vmin=-0.2,vmax=0.6,transform=ccrs.PlateCarree(),shading="auto")
    axes[1].set_title("BSS",fontsize=8);ps.panel_label(axes[1],"(b)")
    fig.colorbar(cf,ax=axes[0],orientation="horizontal",fraction=0.05,pad=0.08,label="ROC-AUC")
    fig.subplots_adjust(left=0.05,right=0.97,top=0.90,bottom=0.16)
    ps.save(fig,"fig16_spatial_skill",OUT)

def fig_iono2():
    """Fig20: ionosonde ROC + reliability, POFD terminology, aspect matched."""
    ps.setup()
    iono=pd.read_csv(os.path.join(BASE,"paper_outputs","validation","ionosonde_es.csv"))
    print('iono cols',iono.columns.tolist()[:10],'n',len(iono))
