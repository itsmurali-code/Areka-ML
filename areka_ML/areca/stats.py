"""Binary metrics and the statistical tests used across the benchmark.

Convention: y = 1 is Clean (machine suitable), y = 0 is Hard (sun drying).
Every model returns p1 = P(Clean). A "positive" decision means "send to the machine".
  false positive (FP): a HARD nut sent to the machine  -> breakage / jam
  false negative (FN): a CLEAN nut sent to sun drying   -> lost throughput
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, cohen_kappa_score,
                             matthews_corrcoef, roc_auc_score)

METRIC_LABELS = {
    "roc_auc": "ROC AUC", "pr_auc": "PR AUC (Clean)", "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced acc.", "f1": "F1 (Clean)", "macro_f1": "Macro-F1", "mcc": "MCC",
    "kappa": "Cohen's kappa", "sensitivity": "Sensitivity (Clean)", "specificity": "Specificity (Hard)",
    "precision": "Precision (Clean)", "npv": "NPV (Hard)", "brier": "Brier score", "log_loss": "Log loss",
    "ece": "ECE", "cost": "Expected cost",
}
LOWER_IS_BETTER = {"log_loss", "brier", "ece", "cost"}
SCALAR_METRICS = ["roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "f1", "macro_f1", "mcc", "kappa",
                  "sensitivity", "specificity", "precision", "npv", "brier", "log_loss", "ece", "cost"]


def _div(a, b):
    return float(a) / float(b) if b else np.nan


def ece_score(y, p1, n_bins: int = 10) -> float:
    y, p1 = np.asarray(y), np.asarray(p1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p1 > lo) & (p1 <= hi) if lo > 0 else (p1 >= lo) & (p1 <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p1[m].mean())
    return float(e)


def confusion(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return tn, fp, fn, tp


def compute_metrics(y, p1, threshold: float = 0.5, cost_fp: float = 1.0, cost_fn: float = 1.0) -> dict:
    """All binary metrics at one decision threshold. Threshold-free: roc_auc, pr_auc, brier, log_loss, ece."""
    y = np.asarray(y).astype(int)
    p1 = np.clip(np.asarray(p1, float), 1e-6, 1 - 1e-6)
    pred = (p1 >= threshold).astype(int)
    tn, fp, fn, tp = confusion(y, pred)
    n = len(y)
    sens, spec = _div(tp, tp + fn), _div(tn, tn + fp)
    prec, npv = _div(tp, tp + fp), _div(tn, tn + fn)
    f1 = _div(2 * tp, 2 * tp + fp + fn)
    f1_neg = _div(2 * tn, 2 * tn + fn + fp)
    out = {
        "accuracy": _div(tp + tn, n),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if len(np.unique(y)) > 1 else np.nan,
        "f1": f1, "macro_f1": float(np.nanmean([f1, f1_neg])),
        "mcc": matthews_corrcoef(y, pred) if len(np.unique(y)) > 1 else np.nan,
        "kappa": cohen_kappa_score(y, pred) if len(np.unique(y)) > 1 else np.nan,
        "sensitivity": sens, "specificity": spec, "precision": prec, "npv": npv,
        "brier": float(np.mean((p1 - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p1) + (1 - y) * np.log(1 - p1))),
        "ece": ece_score(y, p1),
        "cost": (cost_fp * fp + cost_fn * fn) / n,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "threshold": float(threshold),
    }
    if len(np.unique(y)) > 1:
        out["roc_auc"] = float(roc_auc_score(y, p1))
        out["pr_auc"] = float(average_precision_score(y, p1))
    else:
        out["roc_auc"], out["pr_auc"] = np.nan, np.nan
    return out


def choose_threshold(y, p1, policy: str = "min_cost", cost_fp: float = 2.0, cost_fn: float = 1.0,
                     fixed: float = 0.5) -> float:
    """Decision threshold learned on out-of-fold dev predictions only (never on test)."""
    if policy == "fixed":
        return float(fixed)
    y, p1 = np.asarray(y).astype(int), np.asarray(p1, float)
    cands = np.unique(np.concatenate([[0.0, 1.0], np.round(p1, 4)]))
    best_t, best_v = 0.5, np.inf
    for t in cands:
        pred = (p1 >= t).astype(int)
        tn, fp, fn, tp = confusion(y, pred)
        if policy == "youden":
            v = -(_div(tp, tp + fn) + _div(tn, tn + fp) - 1.0)
        else:
            v = (cost_fp * fp + cost_fn * fn) / len(y)
        v = np.inf if not np.isfinite(v) else v
        if v < best_v - 1e-12 or (abs(v - best_v) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_v = float(t), v
    return float(np.clip(best_t, 0.02, 0.98))


def corrected_ttest(a, b, n_train: int, n_test: int):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold.
    a, b: paired per-fold scores. Returns (mean_diff, t, p, ci_lo, ci_hi)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    J = len(d)
    if J < 2:
        return float(d.mean()) if J else np.nan, np.nan, np.nan, np.nan, np.nan
    var = d.var(ddof=1)
    se = np.sqrt((1.0 / J + n_test / n_train) * var)
    if se == 0:
        m = float(d.mean())
        return m, (np.inf if m else 0.0), (0.0 if m else 1.0), m, m
    t = d.mean() / se
    p = 2 * sps.t.sf(abs(t), df=J - 1)
    h = sps.t.ppf(0.975, df=J - 1) * se
    return float(d.mean()), float(t), float(p), float(d.mean() - h), float(d.mean() + h)


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(np.where(ok, p, np.inf))
    m = int(ok.sum())
    running = 0.0
    for rank, i in enumerate(idx[:m]):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def mcnemar_exact(correct_a, correct_b):
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())     # A right, B wrong
    n10 = int((~a & b).sum())     # A wrong, B right
    n = n01 + n10
    p = 1.0 if n == 0 else float(min(1.0, 2 * sps.binom.cdf(min(n01, n10), n, 0.5)))
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_exact": p}


def bootstrap_metrics(y, p1, threshold: float, n_boot: int, seed: int, cost_fp=1.0, cost_fn=1.0,
                      keys=("roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "f1", "mcc",
                            "sensitivity", "specificity", "precision", "cost")):
    """Percentile 95 % CIs, resampling nuts with replacement, stratified by class."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    p1 = np.asarray(p1, float)
    idx_by_c = [np.flatnonzero(y == c) for c in (0, 1)]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_c if len(ix)])
        m = compute_metrics(y[idx], p1[idx], threshold, cost_fp, cost_fn)
        for k in keys:
            vals[k].append(m[k])
    out = {}
    for k, v in vals.items():
        v = np.asarray(v, float)
        out[k] = (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) if np.isfinite(v).any() else (np.nan, np.nan)
    return out


def paired_bootstrap_auc_diff(y, pa, pb, n_boot: int, seed: int):
    """95 % CI of AUC(a) - AUC(b) on the same nuts (stratified paired bootstrap)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    idx_by_c = [np.flatnonzero(y == c) for c in (0, 1)]
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_c])
        d.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
    d = np.asarray(d)
    return {"diff": float(roc_auc_score(y, pa) - roc_auc_score(y, pb)),
            "ci": (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def mannwhitney_auc(x_pos, x_neg):
    """Mann-Whitney U with the common-language effect size (AUC of x as a score for class 1)."""
    x_pos, x_neg = np.asarray(x_pos, float), np.asarray(x_neg, float)
    x_pos, x_neg = x_pos[np.isfinite(x_pos)], x_neg[np.isfinite(x_neg)]
    if len(x_pos) < 2 or len(x_neg) < 2:
        return {"U": np.nan, "p": np.nan, "auc": np.nan, "n_pos": len(x_pos), "n_neg": len(x_neg)}
    U, p = sps.mannwhitneyu(x_pos, x_neg, alternative="two-sided")
    return {"U": float(U), "p": float(p), "auc": float(U / (len(x_pos) * len(x_neg))),
            "n_pos": len(x_pos), "n_neg": len(x_neg)}


def chi2_cramers_v(table):
    t = np.asarray(table, float)
    t = t[t.sum(1) > 0][:, t.sum(0) > 0]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return {"chi2": np.nan, "p": np.nan, "dof": 0, "cramers_v": np.nan, "min_expected": np.nan}
    chi2, p, dof, exp = sps.chi2_contingency(t)
    n = t.sum()
    v = np.sqrt(chi2 / (n * (min(t.shape) - 1)))
    return {"chi2": float(chi2), "p": float(p), "dof": int(dof), "cramers_v": float(v),
            "min_expected": float(exp.min())}
