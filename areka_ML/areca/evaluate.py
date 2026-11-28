"""Evaluation protocol (binary: Clean = 1 / Hard = 0).

1. Lock a stratified 20 % of nuts as the test set (stratified by outcome x tree) and save the list next to the
   manifest. Later runs reuse the same list, so the test set cannot drift while code or models change.
2. On the remaining 80 % (dev set): repeated stratified K-fold, the same folds for every model.
   Hyper-parameters are tuned by an inner CV inside each training fold (nested CV).
3. The winner is chosen on dev-set CV only (mean of the primary metric, ROC AUC by default).
4. The decision threshold ("send to machine" when P(Clean) >= t) is learned on the winner's out-of-fold dev
   predictions with a cost rule (a Hard nut in the machine costs cost_fp, a Clean nut sent to sun drying costs
   cost_fn). It is never tuned on the test set.
5. The winner and the pre-specified baseline are refitted on the whole dev set and scored once on the test set.
"""
from __future__ import annotations

import copy
import datetime as dt
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit

from .data import strata_labels
from .stats import (LOWER_IS_BETTER, SCALAR_METRICS, bootstrap_metrics, choose_threshold, compute_metrics,
                    corrected_ttest, holm, mcnemar_exact, paired_bootstrap_auc_diff)
from .utils import resolve_path


# ---------------------------------------------------------------- splits
def lock_test_split(used: pd.DataFrame, cfg: dict, log, force_new: bool = False):
    ev = cfg["evaluation"]
    path = ev.get("locked_split_file")
    path = resolve_path(cfg, path) if path else resolve_path(cfg, cfg["data"]["manifest"]).parent / "locked_test_split.csv"
    info = {"path": str(path)}
    ids = used["nut_id"].tolist()
    if path.exists() and not force_new:
        lk = pd.read_csv(path, dtype={"nut_id": str})
        test = set(lk.loc[lk["split"] == "test", "nut_id"])
        known = set(lk["nut_id"])
        new = [i for i in ids if i not in known]
        info.update({"status": "reused", "created": str(lk["created"].iloc[0]) if "created" in lk else "?",
                     "new_nuts_assigned_to_dev": len(new), "locked_test_nuts_missing_now": len(test - set(ids))})
        if new:
            log.info(f"WARNING: {len(new)} nuts are not in the locked split file; they join the dev set.")
        test_mask = used["nut_id"].isin(test).to_numpy()
        log.info(f"Locked test split reused from {path.name}: {int(test_mask.sum())} test nuts")
    else:
        frac = float(ev["test_fraction"])
        strata = strata_labels(used, cfg["data"]["strata_columns"], min_count=max(2, int(np.ceil(1 / frac))))
        sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=cfg["seed"])
        _, te = next(sss.split(np.zeros(len(ids)), strata))
        test_mask = np.zeros(len(ids), bool)
        test_mask[te] = True
        now = dt.datetime.now().isoformat(timespec="seconds")
        pd.DataFrame({"nut_id": ids, "split": np.where(test_mask, "test", "dev"), "stratum": strata,
                      "created": now, "seed": cfg["seed"]}).to_csv(path, index=False)
        info.update({"status": "created", "created": now})
        log.info(f"Locked test split CREATED: {int(test_mask.sum())} test nuts -> {path}")
    dev_idx, test_idx = np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
    assert not set(dev_idx) & set(test_idx), "dev/test overlap"
    info.update({"n_dev": int(len(dev_idx)), "n_test": int(len(test_idx))})
    return dev_idx, test_idx, info


def make_folds(strata: np.ndarray, k: int, repeats: int, seed: int):
    folds = []
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed + 1000 * r)
        for f, (tr, va) in enumerate(skf.split(np.zeros(len(strata)), strata)):
            assert not set(tr) & set(va)
            folds.append({"repeat": r, "fold": f, "train": tr, "val": va})
    return folds


# ---------------------------------------------------------------- fitting
def p1_of(est, X) -> np.ndarray:
    p = est.predict_proba(X)
    cl = np.asarray(getattr(est, "classes_", np.arange(p.shape[1])), int)
    if 1 not in cl:                      # a training fold with only one class (should not happen when stratified)
        return np.zeros(len(p))
    return p[:, list(cl).index(1)]


def fit_candidate(cand, X, y, cfg, seed):
    est = cand.make(seed)
    ev = cfg["evaluation"]
    k = ev.get("inner_folds", 3)
    if cand.grid and ev.get("tune", True) and np.bincount(np.asarray(y).astype(int), minlength=2).min() >= k:
        inner = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        gs = GridSearchCV(est, cand.grid, cv=inner, scoring="roc_auc", n_jobs=1, refit=True)
        gs.fit(X, y)
        return gs.best_estimator_, {kk: (v.item() if isinstance(v, np.generic) else v) for kk, v in gs.best_params_.items()}
    est.fit(X, y)
    return est, {}


def _one_fold(cand, X, y, fd, cfg):
    t0 = time.time()
    est, bp = fit_candidate(cand, X.iloc[fd["train"]], y[fd["train"]], cfg, cfg["seed"] + 17 * fd["repeat"] + fd["fold"])
    p = p1_of(est, X.iloc[fd["val"]])
    ev = cfg["evaluation"]
    m = compute_metrics(y[fd["val"]], p, 0.5, ev["cost_fp"], ev["cost_fn"])
    return {"repeat": fd["repeat"], "fold": fd["fold"], **m, "best_params": bp, "fit_seconds": time.time() - t0}, p


def run_cv(cand, X, y, folds, cfg, max_repeats: int | None = None, parallel=True):
    reps = max_repeats
    if reps is None and cand.inputs == "image":
        reps = cand.meta.get("repeats", 1)
    fl = [f for f in folds if reps is None or f["repeat"] < reps]
    n_rep = max(f["repeat"] for f in fl) + 1
    use_par = parallel and cand.inputs != "image" and cand.name != "tabpfn_handcrafted" and cfg["n_jobs"] > 1
    if use_par:
        res = Parallel(n_jobs=cfg["n_jobs"], backend="loky")(delayed(_one_fold)(cand, X, y, fd, cfg) for fd in fl)
    else:
        res = [_one_fold(cand, X, y, fd, cfg) for fd in fl]
    oof = np.full((n_rep, len(y)), np.nan)
    rows = []
    for fd, (row, p) in zip(fl, res):
        oof[fd["repeat"], fd["val"]] = p
        rows.append(row)
    return {"folds": rows, "oof": oof}


def summarise_folds(rows, keys=SCALAR_METRICS):
    df = pd.DataFrame(rows)
    out = {}
    for k in keys:
        v = df[k].to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            out[k] = {"mean": np.nan, "sd": np.nan, "se": np.nan, "n": 0}
            continue
        out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                  "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, "n": int(len(v))}
    return out


def mean_oof(oof: np.ndarray) -> np.ndarray:
    """Average the out-of-fold probabilities over CV repeats (each nut was held out once per repeat)."""
    with np.errstate(all="ignore"):
        return np.nanmean(oof, axis=0)


# ---------------------------------------------------------------- selection
def select_winner(cv_results: dict, cands: dict, cfg: dict):
    ev = cfg["evaluation"]
    pm = ev["primary_metric"]
    sign = -1 if pm in LOWER_IS_BETTER else 1
    elig = [n for n in cv_results if n not in ev.get("exclude_from_selection", [])]
    summ = {n: summarise_folds(cv_results[n]["folds"])[pm] for n in elig}
    best = max(elig, key=lambda n: sign * summ[n]["mean"])
    rule = ev.get("selection", "best_mean")
    chosen = best
    if rule == "one_se":
        thr = summ[best]["mean"] - sign * summ[best]["se"]
        ok = [n for n in elig if sign * summ[n]["mean"] >= sign * thr]
        chosen = min(ok, key=lambda n: (cands[n].complexity, -sign * summ[n]["mean"]))
    return chosen, {"rule": rule, "best_by_mean": best, "chosen": chosen, "metric": pm,
                    "scores": {n: summ[n] for n in elig}}


def significance_vs(winner: str, cv_results: dict, n_dev: int, k: int, metric: str):
    key = lambda r: (r["repeat"], r["fold"])
    wf = {key(r): r[metric] for r in cv_results[winner]["folds"]}
    rows = []
    for n, res in cv_results.items():
        if n == winner:
            continue
        of = {key(r): r[metric] for r in res["folds"]}
        common = sorted(set(wf) & set(of))
        a, b = [wf[c] for c in common], [of[c] for c in common]
        d, t, p, lo, hi = corrected_ttest(a, b, n_train=int(n_dev * (k - 1) / k), n_test=int(n_dev / k))
        rows.append({"model": n, "n_paired_folds": len(common), "mean_diff": d, "t": t, "p": p, "ci_lo": lo, "ci_hi": hi})
    adj = holm([r["p"] for r in rows])
    for r, pa in zip(rows, adj):
        r["p_holm"] = pa
    return rows


def learn_threshold(y_dev, oof, cfg):
    ev = cfg["evaluation"]
    p = mean_oof(oof)
    ok = np.isfinite(p)
    return choose_threshold(y_dev[ok], p[ok], ev["threshold_policy"], ev["cost_fp"], ev["cost_fn"], ev["fixed_threshold"])


# ---------------------------------------------------------------- final test
def final_test(names, thresholds, cands, Xsets, y, dev_idx, test_idx, cfg, log):
    ev = cfg["evaluation"]
    out = {}
    for n in names:
        c = cands[n]
        X = Xsets[c.inputs]
        est, bp = fit_candidate(c, X.iloc[dev_idx], y[dev_idx], cfg, cfg["seed"])
        p = p1_of(est, X.iloc[test_idx])
        thr = thresholds.get(n, 0.5)
        m = compute_metrics(y[test_idx], p, thr, ev["cost_fp"], ev["cost_fn"])
        m05 = compute_metrics(y[test_idx], p, 0.5, ev["cost_fp"], ev["cost_fn"])
        ci = bootstrap_metrics(y[test_idx], p, thr, ev["bootstrap"], cfg["seed"], ev["cost_fp"], ev["cost_fn"])
        out[n] = {"p1": p, "threshold": thr, "metrics": m, "metrics_at_0.5": m05, "ci": ci, "best_params": bp, "estimator": est}
        log.info(f"TEST  {n:<20s} AUC {m['roc_auc']:.3f} [{ci['roc_auc'][0]:.3f}, {ci['roc_auc'][1]:.3f}]  "
                 f"bal.acc {m['balanced_accuracy']:.3f}  sens {m['sensitivity']:.2f}  spec {m['specificity']:.2f}  (thr {thr:.2f})")
    return out


def compare_on_test(y_test, ta, tb, cfg):
    """McNemar (at each model's own threshold) and a paired bootstrap of the AUC difference."""
    pa, pb = ta["p1"], tb["p1"]
    mc = mcnemar_exact((pa >= ta["threshold"]).astype(int) == y_test, (pb >= tb["threshold"]).astype(int) == y_test)
    auc = paired_bootstrap_auc_diff(y_test, pa, pb, cfg["evaluation"]["bootstrap"], cfg["seed"])
    return {"mcnemar": mc, "auc_diff": auc}


# ---------------------------------------------------------------- extra analyses
def learning_curve(cand, X, y, folds, sizes, cfg, max_repeats=3):
    rng = np.random.default_rng(cfg["seed"])
    fl = [f for f in folds if f["repeat"] < max_repeats]
    full = min(len(f["train"]) for f in fl)
    sizes = sorted({s for s in sizes if s < full} | {full})
    jobs = []
    for s in sizes:
        for fd in fl:
            tr = fd["train"]
            if s < len(tr):
                parts = []
                for c in (0, 1):
                    ix = tr[y[tr] == c]
                    take = max(2, int(round(s * len(ix) / len(tr))))
                    parts.append(rng.choice(ix, size=min(take, len(ix)), replace=False))
                tr = np.concatenate(parts)
            jobs.append((s, {"repeat": fd["repeat"], "fold": fd["fold"], "train": tr, "val": fd["val"]}))
    res = Parallel(n_jobs=cfg["n_jobs"], backend="loky")(delayed(_one_fold)(cand, X, y, fd, cfg) for _, fd in jobs)
    rows = [{"n_train": s, "roc_auc": r["roc_auc"], "balanced_accuracy": r["balanced_accuracy"]} for (s, _), (r, _) in zip(jobs, res)]
    return pd.DataFrame(rows).groupby("n_train").agg(
        auc_mean=("roc_auc", "mean"), auc_sd=("roc_auc", "std"), bal_acc_mean=("balanced_accuracy", "mean"),
        n_fits=("roc_auc", "size")).reset_index()


def permutation_test(cand, X, y, folds, cfg, n_perm=100, metric="roc_auc"):
    """Label-permutation test (Ojala and Garriga, 2010) on the first CV repeat. Shuffling the labels must
    drop the score to chance; if it does not, there is leakage. Tuning is switched off for speed, for the
    real and the permuted runs alike."""
    c2 = copy.deepcopy(cfg)
    c2["evaluation"]["tune"] = False
    fl = [f for f in folds if f["repeat"] == 0]

    def score(yy):
        res = Parallel(n_jobs=cfg["n_jobs"], backend="loky")(delayed(_one_fold)(cand, X, yy, fd, c2) for fd in fl)
        return float(np.nanmean([r[metric] for r, _ in res]))
    real = score(y)
    rng = np.random.default_rng(cfg["seed"])
    perm = [score(rng.permutation(y)) for _ in range(n_perm)]
    p = (1 + sum(s >= real for s in perm)) / (n_perm + 1)
    return {"model": cand.name, "metric": metric, "real_score": real, "perm_mean": float(np.mean(perm)),
            "perm_sd": float(np.std(perm, ddof=1)) if len(perm) > 1 else 0.0, "perm_max": float(np.max(perm)),
            "p": p, "n_perm": n_perm, "perm_scores": perm}


def leave_one_group_out(cand, X, y, groups, cfg, thr: float = 0.5):
    """Train on all nuts of the other trees, test on the held-out tree."""
    ev = cfg["evaluation"]
    rows = []
    for g in sorted(set(groups)):
        te, tr = np.flatnonzero(groups == g), np.flatnonzero(groups != g)
        if len(te) < 5 or len(np.unique(y[tr])) < 2:
            continue
        est, _ = fit_candidate(cand, X.iloc[tr], y[tr], cfg, cfg["seed"])
        p = p1_of(est, X.iloc[te])
        m = compute_metrics(y[te], p, thr, ev["cost_fp"], ev["cost_fn"])
        rows.append({"held_out": g, "n_train": len(tr), "n_test": len(te), "n_clean": int((y[te] == 1).sum()),
                     "n_hard": int((y[te] == 0).sum()), "roc_auc": m["roc_auc"], "balanced_accuracy": m["balanced_accuracy"],
                     "sensitivity": m["sensitivity"], "specificity": m["specificity"], "accuracy": m["accuracy"]})
    return pd.DataFrame(rows)


def tree_shortcut_check(Xhand, Xemb, tree, y, cfg, folds=5):
    """Can the image features tell WHICH TREE a nut came from? If yes, a model could 'cheat' by recognising the
    tree (and its Clean/Hard base rate) instead of the nut. Reports cross-validated tree accuracy against
    chance, for the descriptors and (if available) the embeddings, and the same restricted to Clean nuts only."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    trees = np.asarray(tree)
    out = {"n_trees": int(len(set(trees))), "chance": float(1.0 / max(len(set(trees)), 1)), "rows": []}
    if out["n_trees"] < 2:
        return out
    sets = [("descriptors", Xhand)] + ([("embeddings", Xemb)] if Xemb is not None else [])
    for name, X in sets:
        for subset, mask in (("all nuts", np.ones(len(y), bool)), ("Clean only", y == 1), ("Hard only", y == 0)):
            t = trees[mask]
            _, counts = np.unique(t, return_counts=True)
            if len(counts) < 2 or counts.min() < folds:
                continue
            pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                             ("clf", LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))])
            pred = cross_val_predict(pipe, X.iloc[np.flatnonzero(mask)], t,
                                     cv=StratifiedKFold(folds, shuffle=True, random_state=cfg["seed"]))
            out["rows"].append({"features": name, "subset": subset, "n": int(mask.sum()),
                                "balanced_accuracy_predicting_tree": float(balanced_accuracy_score(t, pred))})
    return out
