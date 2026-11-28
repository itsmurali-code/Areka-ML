"""Explanations: SHAP (LightGBM), permutation importance (any tabular winner), Grad-CAM (CNN)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import fit_candidate


def shap_tree(cand, X: pd.DataFrame, y, cfg, log):
    try:
        import shap
    except Exception as e:
        return {"error": f"shap not installed ({type(e).__name__})"}
    try:
        est, _ = fit_candidate(cand, X, y, cfg, cfg["seed"])
        ex = shap.TreeExplainer(est)
        sv = ex.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
        return {"table": imp.to_frame("mean_abs_shap"), "values": sv, "X": X, "columns": list(X.columns)}
    except Exception as e:
        return {"error": f"SHAP failed: {type(e).__name__}: {str(e)[:150]}"}


def permutation_cv(cand, X: pd.DataFrame, y, folds, cfg, n_repeats=5, max_folds=5):
    """Drop in ROC AUC on held-out folds when one feature is shuffled (first CV repeat)."""
    from sklearn.inspection import permutation_importance
    rows = []
    for fd in [f for f in folds if f["repeat"] == 0][:max_folds]:
        est, _ = fit_candidate(cand, X.iloc[fd["train"]], y[fd["train"]], cfg, cfg["seed"])
        Xv, yv = X.iloc[fd["val"]], y[fd["val"]]
        if len(np.unique(yv)) < 2:
            continue
        r = permutation_importance(est, Xv, yv, scoring="roc_auc", n_repeats=n_repeats, random_state=cfg["seed"], n_jobs=1)
        rows.append(r.importances_mean)
    if not rows:
        return None
    A = np.vstack(rows)
    df = pd.DataFrame({"feature": X.columns, "drop_in_auc_mean": A.mean(0),
                       "drop_in_auc_sd": A.std(0, ddof=1) if len(A) > 1 else np.zeros(A.shape[1])})
    return df.sort_values("drop_in_auc_mean", ascending=False).reset_index(drop=True)


def gradcam_panel(est, recs: dict, test_ids: list[str], y_test, n_per_class=4):
    panel = []
    for cls in (1, 0):
        ids = [i for i, yy in zip(test_ids, y_test) if yy == cls][:n_per_class]
        for nid in ids:
            cam, pred = est.gradcam(recs[nid]["crop"], target=cls)
            panel.append({"nut_id": nid, "true": cls, "pred": pred, "crop": recs[nid]["crop"], "cam": cam})
    return panel
