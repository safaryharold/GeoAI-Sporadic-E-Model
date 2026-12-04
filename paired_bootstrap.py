"""Paired spatial-block bootstrap of ROC-AUC differences vs XGBoost.

All OOF arrays come from identical spatial-CV partitions and row order
(collect_oof.py, deep_baseline.py, tcn_baseline.py via cv_common). The
resampling unit is the 10-deg tile: tiles are drawn with replacement
(seed-42 and seed-123 rows of a tile move together), which respects
spatial dependence and the fact that each profile is scored once per seed.
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(BASE, "paper_outputs")
FILES = {"xgb": "oof/xgb_oof.csv", "rf": "oof/rf_oof.csv", "hgb": "oof/hgb_oof.csv",
         "logreg": "oof/logreg_oof.csv", "mlp": "deep_baseline/mlp_oof.csv",
         "tcn": "tcn_baseline/tcn_oof.csv"}
N_BOOT = 300


def main():
    ref = pd.read_csv(os.path.join(P, FILES["xgb"]))
    y = ref.y_true.values
    preds = {}
    for k, f in FILES.items():
        d = ref if k == "xgb" else pd.read_csv(os.path.join(P, f), usecols=["seed", "fold_id", "y_true", "p_cal"])
        assert len(d) == len(ref) and (d.y_true.values == y).all() and (d.seed.values == ref.seed.values).all(), k
        preds[k] = d.p_cal.values
    tile = ((ref.lat / 10).round().astype(int).astype(str) + "_" + (ref.lon / 10).round().astype(int).astype(str)).values
    codes, uniq = pd.factorize(tile)
    idx_by_tile = [np.where(codes == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(0)
    point = {k: roc_auc_score(y, p) for k, p in preds.items()}
    diffs = {k: [] for k in preds if k != "xgb"}
    for b in range(N_BOOT):
        pick = rng.integers(0, len(uniq), len(uniq))
        ii = np.concatenate([idx_by_tile[t] for t in pick])
        a_x = roc_auc_score(y[ii], preds["xgb"][ii])
        for k in diffs:
            diffs[k].append(a_x - roc_auc_score(y[ii], preds[k][ii]))
    out = {"pooled_auc": point, "n_tiles": int(len(uniq)), "n_boot": N_BOOT, "xgb_minus": {}}
    for k, v in diffs.items():
        v = np.array(v)
        out["xgb_minus"][k] = dict(point=point["xgb"] - point[k], ci95=[float(np.percentile(v, 2.5)),
                                   float(np.percentile(v, 97.5))])
    json.dump(out, open(os.path.join(P, "paired_bootstrap.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
