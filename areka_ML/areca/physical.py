"""Physical drivers (husk moisture, husk thickness), estimating them from the photo, and a grower's threshold rule.

Moisture and husk thickness are measured destructively after the machine run, so they are NEVER inputs to the
image models. They are analysed here only to explain why a nut is Clean (machine suitable) or Hard.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .stats import chi2_cramers_v, mannwhitney_auc

NICE = {"moisture": ("Husk moisture", "% w.b."), "thickness": ("Husk thickness", "mm")}


def _describe(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0, "mean": np.nan, "sd": np.nan, "median": np.nan, "q1": np.nan, "q3": np.nan}
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "median": float(np.median(v)), "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75))}


def pclean_curve(x, y, threshold=0.5, boots=500, seed=0):
    """Quadratic logistic fit of P(Clean) on x, with a bootstrap CI for the optimum and the P >= threshold window."""
    x, y = np.asarray(x, float), np.asarray(y, int)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    if len(x) < 20 or len(np.unique(y)) < 2:
        return None
    mu, sd = x.mean(), x.std() or 1.0
    grid = np.linspace(np.percentile(x, 2), np.percentile(x, 98), 200)

    def fit(xx, yy):
        z = (xx - mu) / sd
        m = LogisticRegression(C=100.0, max_iter=5000).fit(np.c_[z, z ** 2], yy)
        zg = (grid - mu) / sd
        return m.predict_proba(np.c_[zg, zg ** 2])[:, 1]
    p = fit(x, y)
    j = int(np.argmax(p))
    interior = 3 < j < len(grid) - 4
    above = grid[p >= threshold]
    window = (float(above.min()), float(above.max())) if len(above) else (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    opts = []
    for _ in range(boots):
        idx = rng.integers(0, len(x), len(x))
        if len(np.unique(y[idx])) < 2:
            continue
        opts.append(grid[int(np.argmax(fit(x[idx], y[idx])))])
    lin = LogisticRegression(C=100.0, max_iter=5000).fit(((x - mu) / sd)[:, None], y)
    return {"n": int(len(x)), "grid": grid.tolist(), "p_clean": p.tolist(), "optimum": float(grid[j]),
            "optimum_interior": bool(interior),
            "optimum_ci": (float(np.percentile(opts, 2.5)), float(np.percentile(opts, 97.5))) if opts else (np.nan, np.nan),
            "peak_p_clean": float(p[j]), "window": window, "threshold": float(threshold),
            "or_per_unit_linear": float(np.exp(lin.coef_[0, 0] / sd)), "auc_univariate": float(roc_auc_score(y, x))}


def run_physical(used: pd.DataFrame, cfg: dict, log) -> dict:
    pc = cfg["physical"]
    pos, neg = cfg["data"]["pos_name"], cfg["data"]["neg_name"]
    out = {"available": {}}
    for nm, col in (("moisture", pc["moisture_column"]), ("thickness", pc["thickness_column"])):
        ok = col in used.columns and used[col].notna().sum() >= 20 and used.loc[used[col].notna(), "y"].nunique() == 2
        out["available"][nm] = bool(ok)
        if not ok:
            continue
        d = used[used[col].notna()]
        out[f"{nm}_summary"] = [{"group": pos, **_describe(d.loc[d.y == 1, col])}, {"group": neg, **_describe(d.loc[d.y == 0, col])}]
        out[f"{nm}_mw"] = mannwhitney_auc(d.loc[d.y == 1, col], d.loc[d.y == 0, col])
        out[f"{nm}_by_tree"] = [{"tree": t, **_describe(g[col])} for t, g in d.groupby("tree")]
        out[f"{nm}_by_colour"] = [{"colour": c, **_describe(g[col])} for c, g in d.groupby("colour")]
        out[f"{nm}_pclean"] = pclean_curve(d[col].to_numpy(), d["y"].to_numpy(), pc["clean_window_threshold"],
                                            pc["bootstrap"], cfg["seed"])
        tr = d.groupby("tree")[col].apply(list)
        if len(tr) >= 2 and all(len(v) >= 3 for v in tr):
            H, p = sps.kruskal(*tr.tolist())
            out[f"{nm}_kw_tree"] = {"H": float(H), "p": float(p), "n": int(len(d))}
    for by in ("colour", "tree"):
        ct = pd.crosstab(used[by], used["label"]).reindex(columns=[pos, neg]).fillna(0)
        out[f"crosstab_{by}"] = ct.reset_index().to_dict("records")
        out[f"chi2_{by}"] = chi2_cramers_v(ct.to_numpy())
    clean_by_tree = used.groupby("tree")["y"].agg(["mean", "size"]).reset_index()
    out["clean_share_by_tree"] = clean_by_tree.rename(columns={"mean": "share_clean", "size": "n"}).to_dict("records")
    log.info("Physical analyses: " + ", ".join(k for k, v in out["available"].items() if v) or "none (no moisture/thickness data)")
    return out


def image_regression(Xsets, used, dev_idx, test_idx, cfg, log, repeats=3):
    """How well can husk moisture / thickness be estimated from the before-photo? Ridge on descriptors
    (+ embeddings when present). Repeated 5-fold CV on dev, then scored once on test."""
    pc = cfg["physical"]
    res = {}
    X = Xsets["handcrafted"]
    if Xsets.get("fusion") is not None:
        X = Xsets["fusion"]
    for nm, col in (("moisture", pc["moisture_column"]), ("thickness", pc["thickness_column"])):
        if col not in used.columns:
            continue
        t = used[col].to_numpy(float)
        dv = np.array([i for i in dev_idx if np.isfinite(t[i])])
        te = np.array([i for i in test_idx if np.isfinite(t[i])])
        if len(dv) < 30:
            continue
        mk = lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                               ("m", RidgeCV(alphas=np.logspace(-1, 4, 12)))])
        r2s, maes, oof_true, oof_pred = [], [], [], []
        for r in range(repeats):
            for tr_, va_ in KFold(5, shuffle=True, random_state=cfg["seed"] + r).split(dv):
                m = mk().fit(X.iloc[dv[tr_]], t[dv[tr_]])
                p = m.predict(X.iloc[dv[va_]])
                r2s.append(r2_score(t[dv[va_]], p))
                maes.append(mean_absolute_error(t[dv[va_]], p))
                if r == 0:
                    oof_true += t[dv[va_]].tolist()
                    oof_pred += p.tolist()
        entry = {"n_dev": int(len(dv)), "cv_r2_mean": float(np.mean(r2s)), "cv_r2_sd": float(np.std(r2s, ddof=1)),
                 "cv_mae_mean": float(np.mean(maes)), "oof_true": oof_true, "oof_pred": oof_pred, "test": {}}
        if len(te) >= 5:
            m = mk().fit(X.iloc[dv], t[dv])
            p = m.predict(X.iloc[te])
            entry["test"] = {"n": int(len(te)), "r2": float(r2_score(t[te], p)), "mae": float(mean_absolute_error(t[te], p))}
        res[nm] = entry
    return res


def threshold_rule(Xhand, used, dev_idx, test_idx, cfg, log):
    """Single-feature rules a grower could apply: 'send to machine if feature >= (or <=) threshold'.
    Youden-optimal threshold learned on dev (mean +- SD over CV folds shown), scored once on test."""
    y = used["y"].to_numpy()
    out = {}
    from .models import Candidate  # noqa: F401  (kept local to avoid a cycle at import time)
    for col, pretty in (("rgb_ExG", "Excess green (ExG)"), ("rgb_G_mean", "Mean green (G)"), ("lab_a_mean", "CIELAB a*"),
                        ("lab_b_mean", "CIELAB b*"), ("hsv_H_circmean_deg", "Hue (deg)"), ("lab_L_mean", "Lightness L*")):
        if col not in Xhand.columns:
            continue
        x = Xhand[col].to_numpy(float)
        dv = np.array([i for i in dev_idx if np.isfinite(x[i])])
        te = np.array([i for i in test_idx if np.isfinite(x[i])])

        def best_thr(ix):
            auc = roc_auc_score(y[ix], x[ix])
            sign = 1 if auc >= 0.5 else -1
            fpr, tpr, th = roc_curve(y[ix], sign * x[ix])
            k = int(np.argmax(tpr - fpr))
            return sign, sign * th[k]
        sign, thr = best_thr(dv)
        cvt = []
        for tr_, _ in KFold(5, shuffle=True, random_state=cfg["seed"]).split(dv):
            if len(np.unique(y[dv[tr_]])) == 2:
                cvt.append(best_thr(dv[tr_])[1])
        pred = (x[te] >= thr).astype(int) if sign == 1 else (x[te] <= thr).astype(int)
        from .stats import compute_metrics
        m = compute_metrics(y[te], pred.astype(float), 0.5)
        out[col] = {"pretty": pretty, "direction": f"Clean if feature {'>=' if sign == 1 else '<='} threshold",
                    "final_threshold": float(thr), "cv_threshold_mean": float(np.mean(cvt)) if cvt else np.nan,
                    "cv_threshold_sd": float(np.std(cvt, ddof=1)) if len(cvt) > 1 else np.nan,
                    "dev_auc": float(roc_auc_score(y[dv], x[dv])),
                    "test": {k: m[k] for k in ("balanced_accuracy", "sensitivity", "specificity", "accuracy")}}
    return out
