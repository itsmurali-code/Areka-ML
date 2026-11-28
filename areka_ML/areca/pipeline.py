"""End-to-end run: data -> features -> benchmark -> analyses -> figures/tables -> report."""
from __future__ import annotations

import datetime as dt
import shutil

import numpy as np
import pandas as pd

from . import figures as F
from .cnn import register_crops
from .data import load_manifest, strata_labels
from .embed import compute_embeddings
from .evaluate import (compare_on_test, final_test, fit_candidate, learn_threshold, learning_curve, leave_one_group_out,
                       lock_test_split, make_folds, mean_oof, permutation_test, run_cv, select_winner, significance_vs,
                       summarise_folds, tree_shortcut_check)
from .explain import gradcam_panel, permutation_cv, shap_tree
from .features import build_feature_table, select_groups
from .fieldwork import (cost_table, days_to_window, drying_kinetics, farmer_agreement, load_drying, machine_table)
from .imaging import preprocess_all
from .models import build_candidates
from .physical import image_regression, run_physical, threshold_rule
from .report import Tables, ci_str, ms, write_environment, write_report
from .stats import METRIC_LABELS, compute_metrics, choose_threshold
from .utils import Timer, dump_json, ensure_dir, fmt, fmt_p, get_logger, resolve_path, set_seed, sha256_file, sha256_text


def _trivial(n):
    return n in ("majority", "tree_only", "colour_rule")


def run(cfg: dict, force_new_split: bool = False):
    t_start = dt.datetime.now().isoformat(timespec="seconds")
    out = ensure_dir(resolve_path(cfg, cfg["output_dir"]) / cfg["run_name"])
    for sub in ("tables", "figures", "predictions", "splits", "qa", "conference_pack"):
        ensure_dir(out / sub)
    log = get_logger(out)
    set_seed(cfg["seed"])
    T = Timer()
    R: dict = {"run_name": cfg["run_name"], "started": t_start, "warnings": []}
    F.setup_style()
    save = F.FigSaver(out / "figures", cfg["report"]["formats"], cfg["report"]["dpi"])
    tabs = Tables(out / "tables")
    dc, ev, an = cfg["data"], cfg["evaluation"], cfg["analyses"]
    pos, neg = dc["pos_name"], dc["neg_name"]
    pm = ev["primary_metric"]

    # ------------------------------------------------------------ 1. data
    df, qa_issues = load_manifest(cfg, log)
    cache_dir = resolve_path(cfg, cfg["embeddings"]["cache_dir"])
    recs, qdf = preprocess_all(df, cfg, cache_dir, out / "qa", log)
    seg_failed = df["usable"] & ~df["nut_id"].isin(recs)
    df.loc[seg_failed, "exclusion_reason"] = "segmentation failed (see qa/seg_*_FAILED.jpg)"
    df["usable"] = df["exclusion_reason"].isna()
    qdf.to_csv(out / "qa" / "segmentation_qa.csv", index=False)
    pd.DataFrame(qa_issues).to_csv(out / "qa" / "manifest_issues.csv", index=False)
    excl = df.loc[~df["usable"], ["nut_id", "label_raw", "exclusion_reason"]]
    excl.to_csv(out / "qa" / "excluded_nuts.csv", index=False)
    used = df[df["usable"]].reset_index(drop=True)
    ids = used["nut_id"].tolist()
    y = used["y"].to_numpy().astype(int)
    if len(used) < 30 or min((y == 0).sum(), (y == 1).sum()) < 2 * ev["folds"]:
        raise ValueError(f"too few usable nuts ({len(used)}; {(y == 1).sum()} {pos}, {(y == 0).sum()} {neg}) for "
                         f"{ev['folds']}-fold CV. Check qa/excluded_nuts.csv and qa/seg_*_FAILED.jpg.")
    feat = build_feature_table(recs, ids, cfg, used)
    trees = used["tree"].to_numpy()
    R["data"] = {
        "n_rows_manifest": int(len(df)), "n_used": int(len(used)), "n_excluded": int(len(excl)),
        "exclusion_reasons": excl["exclusion_reason"].value_counts().to_dict(),
        "class_counts": {pos: int((y == 1).sum()), neg: int((y == 0).sum())}, "share_clean": float((y == 1).mean()),
        "class_by_tree": {t: {pos: int(((trees == t) & (y == 1)).sum()), neg: int(((trees == t) & (y == 0)).sum())}
                          for t in sorted(set(trees))},
        "n_features": int(feat.shape[1]),
        "segmentation": qdf["seg_method_used"].value_counts().to_dict() if "seg_method_used" in qdf else {}}
    if len(set(trees)) < 2:
        R["warnings"].append("Only one tree found: leave-one-tree-out and tree diagnostics are skipped.")
    log.info(f"[{T.lap():.0f}s] data ready: {len(used)} nuts, {feat.shape[1]} descriptors")

    # ------------------------------------------------------------ 2. embeddings
    emb_models = {"dino_linear", "dino_fusion"} & set(cfg["models"])
    E, emb_info, bb_fn = None, {"name": None}, None
    if emb_models:
        E, emb_info, bb_fn = compute_embeddings(recs, ids, cfg["embeddings"], cache_dir, log)
        if emb_info.get("name") and not emb_info.get("is_real_model"):
            R["warnings"].append("Embeddings came from the RANDOM smoke-test projection, not a real model. Never report the embedding rows.")
        if not emb_info.get("name"):
            R["warnings"].append("No embedding backbone could be loaded (DINOv3 needs a Hugging Face login with the licence accepted). "
                                 "DINO rows are missing from the benchmark.")
    R["embeddings"] = {k: v for k, v in emb_info.items()}
    Xsets = {"handcrafted": feat, "image": pd.DataFrame(index=ids),
             "meta": pd.get_dummies(used["tree"].astype(str), prefix="tree").astype(float).set_index(pd.Index(ids))}
    if E is not None:
        Xsets["embedding"], Xsets["fusion"] = E, pd.concat([E, feat], axis=1)
    register_crops(recs)
    cands = build_candidates(cfg, list(feat.columns), emb_info, log)
    cmap = {c.name: c for c in cands}
    labels = {c.name: c.label for c in cands}
    log.info(f"[{T.lap():.0f}s] candidates: {[c.name for c in cands if c.available]}")

    # ------------------------------------------------------------ 3. splits
    dev_idx, test_idx, split_info = lock_test_split(used, cfg, log, force_new_split)
    R["split"] = split_info
    strata_dev = strata_labels(used.iloc[dev_idx], dc["strata_columns"], min_count=ev["folds"])
    folds = make_folds(strata_dev, ev["folds"], ev["repeats"], cfg["seed"])
    ydev, yt = y[dev_idx], y[test_idx]
    if min((ydev == 0).sum(), (ydev == 1).sum()) < ev["folds"] or min((yt == 0).sum(), (yt == 1).sum()) < 1:
        raise ValueError("a class is too small in the dev or test set; collect more nuts of the rare class")
    Xdev = {k: v.iloc[dev_idx] for k, v in Xsets.items()}
    pd.DataFrame({"nut_id": ids, "split": np.where(np.isin(np.arange(len(used)), test_idx), "test", "dev")}
                 ).to_csv(out / "splits" / "dev_test_split.csv", index=False)
    pd.DataFrame([{"repeat": f["repeat"], "fold": f["fold"], "nut_id": ids[dev_idx[i]]} for f in folds for i in f["val"]]
                 ).to_csv(out / "splits" / "cv_fold_assignment.csv", index=False)
    assert set(np.asarray(ids)[dev_idx]).isdisjoint(set(np.asarray(ids)[test_idx]))

    # ------------------------------------------------------------ 4. benchmark
    cv = {}
    for c in cands:
        if not c.available:
            continue
        try:
            cv[c.name] = run_cv(c, Xdev[c.inputs], ydev, folds, cfg)
            s = summarise_folds(cv[c.name]["folds"])[pm]
            log.info(f"CV  {c.name:<22s} {METRIC_LABELS[pm]} {s['mean']:.3f} ± {s['sd']:.3f}  (n={s['n']} folds)")
        except Exception as e:
            c.available, c.unavailable_reason = False, f"failed during CV: {type(e).__name__}: {str(e)[:200]}"
            log.info(f"CV  {c.name}: FAILED - {c.unavailable_reason}")
    if not [n for n in cv if n not in ev["exclude_from_selection"]]:
        raise RuntimeError("no model could be evaluated; see run.log")
    winner, sel = select_winner(cv, cmap, cfg)
    baseline = ev["baseline_model"] if ev["baseline_model"] in cv else None
    log.info(f"SELECTED (CV only): {winner}   rule={sel['rule']}")
    sig = significance_vs(winner, cv, len(dev_idx), ev["folds"], pm)
    thresholds = {n: learn_threshold(ydev, cv[n]["oof"], cfg) for n in cv}
    R["thresholds"] = thresholds
    R["benchmark"] = {"selection": sel, "winner": winner, "baseline": baseline,
                      "cv": {n: summarise_folds(r["folds"]) for n, r in cv.items()}, "significance_vs_winner": sig,
                      "skipped": {c.name: c.unavailable_reason for c in cands if not c.available}}
    R["tree_only_auc"] = R["benchmark"]["cv"]["tree_only"]["roc_auc"]["mean"] if "tree_only" in cv else None
    for n, r in cv.items():
        o = pd.DataFrame({"nut_id": np.asarray(ids)[dev_idx], "y_true": ydev, "p1_mean": mean_oof(r["oof"])})
        for k in range(r["oof"].shape[0]):
            o[f"p1_repeat{k}"] = r["oof"][k]
        o.to_csv(out / "predictions" / f"oof_{n}.csv", index=False)
        pd.DataFrame(r["folds"]).to_csv(out / "predictions" / f"cvfolds_{n}.csv", index=False)
    log.info(f"[{T.lap():.0f}s] benchmark done")

    # ------------------------------------------------------------ 5. locked test
    ranked = sorted((n for n in cv if n not in ev["exclude_from_selection"]), key=lambda n: -summarise_folds(cv[n]["folds"])[pm]["mean"])
    runner_up = next((n for n in ranked if n != winner), None)
    comparator = baseline if baseline and baseline != winner else runner_up
    names = list(cv) if ev["test_report"] == "all" else list(dict.fromkeys([winner] + ([comparator] if comparator else [])))
    test = final_test(names, thresholds, cmap, Xsets, y, dev_idx, test_idx, cfg, log)
    for n, t in test.items():
        pd.DataFrame({"nut_id": np.asarray(ids)[test_idx], "y_true": yt, "p1": t["p1"],
                      "decision": np.where(t["p1"] >= t["threshold"], "machine", "sun_dry")}
                     ).to_csv(out / "predictions" / f"test_{n}.csv", index=False)
    R["test_comparator"] = comparator
    R["test_compare"] = compare_on_test(yt, test[winner], test[comparator], cfg) if comparator in test else None
    R["test"] = {n: {"metrics": t["metrics"], "metrics_at_0.5": t["metrics_at_0.5"], "ci": t["ci"], "threshold": t["threshold"],
                     "best_params": t["best_params"]} for n, t in test.items()}
    by_tree = []
    for g in sorted(set(trees[test_idx])):
        m = trees[test_idx] == g
        if m.sum() >= 5 and len(np.unique(yt[m])) == 2:
            mm = compute_metrics(yt[m], test[winner]["p1"][m], test[winner]["threshold"], ev["cost_fp"], ev["cost_fn"])
            by_tree.append({"tree": g, "n": int(m.sum()), "roc_auc": mm["roc_auc"], "balanced_accuracy": mm["balanced_accuracy"]})
    R["test_by_tree"] = by_tree
    log.info(f"[{T.lap():.0f}s] test done")

    # ------------------------------------------------------------ 6. ablations and diagnostics
    reps_ab = min(ev["repeats"], 3)
    ab_name = winner if (cmap[winner].inputs == "handcrafted" and not _trivial(winner)) else (
        "lgbm_handcrafted" if "lgbm_handcrafted" in cv else "rf_handcrafted" if "rf_handcrafted" in cv else winner)
    group_rows = []
    if an["feature_group_ablation"] and ab_name in cv and cmap[ab_name].inputs == "handcrafted":
        all_groups = cfg["features"]["groups"]
        sets = [("RGB", ["rgb"]), ("HSV", ["hsv"]), ("CIELAB", ["lab"]), ("Colour (RGB+HSV+Lab)", ["rgb", "hsv", "lab"]),
                ("Texture", ["texture"]), ("Shape", ["shape"]), ("Texture + shape (no colour)", ["texture", "shape"])]
        for lab, groups in sets:
            cols = select_groups(feat.columns, groups)
            if not cols or (lab.startswith("Texture + shape") and not an["colour_free_ablation"]):
                continue
            s = summarise_folds(run_cv(cmap[ab_name], Xdev["handcrafted"][cols], ydev, folds, cfg, max_repeats=reps_ab)["folds"])
            group_rows.append({"features": lab, "n_features": len(cols), "auc_mean": s["roc_auc"]["mean"], "auc_sd": s["roc_auc"]["sd"],
                               "bal_acc": s["balanced_accuracy"]["mean"]})
        s = summarise_folds(run_cv(cmap[ab_name], Xdev["handcrafted"], ydev, folds, cfg, max_repeats=reps_ab)["folds"])
        group_rows.append({"features": "All", "n_features": feat.shape[1], "auc_mean": s["roc_auc"]["mean"], "auc_sd": s["roc_auc"]["sd"],
                           "bal_acc": s["balanced_accuracy"]["mean"]})
    R["feature_group_ablation"] = {"model": ab_name, "groups": group_rows}

    res_rows = []
    if an["resolution_ablation"] and "dino_linear" in cv and bb_fn is not None:
        for size in an["resolution_ablation"]:
            try:
                Es, _, _ = compute_embeddings(recs, ids, cfg["embeddings"], cache_dir, log, size=size, backbone_fn=bb_fn, info=emb_info)
                s = summarise_folds(run_cv(cmap["dino_linear"], Es.iloc[dev_idx], ydev, folds, cfg, max_repeats=reps_ab)["folds"])
                res_rows.append({"size": int(size), "auc_mean": s["roc_auc"]["mean"], "auc_sd": s["roc_auc"]["sd"],
                                 "bal_acc": s["balanced_accuracy"]["mean"]})
            except Exception as e:
                R["warnings"].append(f"resolution ablation at {size}px failed: {type(e).__name__}: {str(e)[:100]}")
    R["resolution_ablation"] = res_rows

    lc = {}
    if an["learning_curve"]:
        for n in dict.fromkeys([winner, baseline]):
            if n and n in cv and cmap[n].inputs != "image":
                lc[n] = learning_curve(cmap[n], Xdev[cmap[n].inputs], ydev, folds, an["learning_curve"], cfg, reps_ab)
    R["learning_curve"] = {n: d.to_dict("records") for n, d in lc.items()}

    loto = {}
    if an["leave_one_tree_out"] and len(set(trees)) > 1:
        for n in dict.fromkeys([winner, baseline, "logreg_handcrafted", "dino_linear"]):
            if n and n in cv and cmap[n].inputs != "image" and not _trivial(n):
                d = leave_one_group_out(cmap[n], Xsets[cmap[n].inputs], y, trees, cfg, thresholds.get(n, 0.5))
                if len(d):
                    loto[n] = d
    R["leave_one_tree_out"] = {n: d.to_dict("records") for n, d in loto.items()}
    if loto:
        d0 = loto[winner] if winner in loto else next(iter(loto.values()))
        if d0["roc_auc"].notna().any() and d0["roc_auc"].min() < 0.6:
            R["warnings"].append("Leave-one-tree-out AUC is near chance for at least one tree: the model may be recognising "
                                 "the tree rather than the nut. Report the leave-one-tree-out result as the honest estimate.")
    R["tree_shortcut"] = tree_shortcut_check(feat, E, trees, y, cfg) if an["tree_shortcut_check"] and len(set(trees)) > 1 else None

    perm_t = None
    n_perm = int(an.get("permutation_test", 0) or 0)
    if n_perm:
        pn = next((n for n in [winner] + ranked if n in cv and cmap[n].inputs != "image" and n != "tabpfn_handcrafted"), None)
        if pn:
            perm_t = permutation_test(cmap[pn], Xdev[cmap[pn].inputs], ydev, folds, cfg, n_perm, pm)
            log.info(f"Permutation test ({pn}): real {perm_t['real_score']:.3f} vs shuffled {perm_t['perm_mean']:.3f} ± "
                     f"{perm_t['perm_sd']:.3f} (max {perm_t['perm_max']:.3f}), p = {perm_t['p']:.3f}")
    R["permutation_test"] = perm_t
    log.info(f"[{T.lap():.0f}s] ablations done")

    # ------------------------------------------------------------ 7. physical + field
    phys = run_physical(used, cfg, log) if an["physical"] else {}
    reg = image_regression(Xsets, used, dev_idx, test_idx, cfg, log) if an["regression"] else {}
    thr_rules = threshold_rule(feat, used, dev_idx, test_idx, cfg, log)
    mdir = resolve_path(cfg, dc["manifest"]).parent
    farm = farmer_agreement(used, test_idx, test[winner]["p1"], test[winner]["threshold"], labels[winner], cfg["seed"]) if an["farmers"] else None
    dry_log = load_drying(mdir / dc["drying_log"], used) if dc.get("drying_log") else None
    dry = drying_kinetics(dry_log, used, "colour", dc["colours"]) if dry_log is not None else None
    pcm = (phys or {}).get("moisture_pclean")
    dtw = days_to_window(dry["fits"], pcm["window"][1]) if dry is not None and pcm and np.isfinite(pcm["window"][1]) else None
    mach = machine_table(mdir / dc["machine_settings"]) if dc.get("machine_settings") else None
    costs = cost_table(mdir / dc["processing_costs"]) if dc.get("processing_costs") else None
    R["field"] = {"farmers": farm, "drying_fits": dry["fits"].to_dict("records") if dry is not None else None,
                  "days_to_window": dtw.to_dict("records") if dtw is not None and len(dtw) else None,
                  "machine": mach.to_dict("records") if mach is not None else None,
                  "costs": costs.to_dict("records") if costs is not None else None}
    log.info(f"[{T.lap():.0f}s] physical + field analyses done")

    # ------------------------------------------------------------ 8. explain
    shap_res, perm = None, None
    if an["explain"]:
        if "lgbm_handcrafted" in cv:
            shap_res = shap_tree(cmap["lgbm_handcrafted"], Xdev["handcrafted"], ydev, cfg, log)
            if "error" in shap_res:
                R["warnings"].append(shap_res["error"])
                shap_res = None
        perm_name = winner if (cmap[winner].inputs == "handcrafted" and not _trivial(winner)) else ab_name
        if perm_name in cv and cmap[perm_name].inputs == "handcrafted" and not _trivial(perm_name):
            perm = permutation_cv(cmap[perm_name], Xdev["handcrafted"], ydev, folds, cfg)
            R["permutation_importance_model"] = perm_name
    gc_panel = []
    if "cnn_finetune" in test:
        try:
            gc_panel = gradcam_panel(test["cnn_finetune"]["estimator"], recs, np.asarray(ids)[test_idx].tolist(), yt, cfg["cnn"]["gradcam_examples"])
        except Exception as e:
            R["warnings"].append(f"Grad-CAM failed: {e}")
    log.info(f"[{T.lap():.0f}s] explanations done")

    # ------------------------------------------------------------ 9. figures
    F.fig_examples(save, recs, used, cfg)
    F.fig_class_by_tree(save, used, cfg)
    F.fig_benchmark(save, cv, labels, winner, baseline, pm, METRIC_LABELS[pm])
    tw = test[winner]
    names2 = (neg, pos)
    F.fig_confusion(save, yt, tw["p1"], tw["threshold"], names2, "fig_confusion_test",
                    f"Confusion matrix of the selected model ({labels[winner]}) on the locked test set (n = {len(yt)}); counts and row percentages.")
    curves = {labels[winner]: tw["p1"]}
    if comparator in test:
        curves[labels[comparator]] = test[comparator]["p1"]
        F.fig_confusion(save, yt, test[comparator]["p1"], test[comparator]["threshold"], names2, "fig_confusion_test_comparator",
                        f"Confusion matrix of {labels[comparator]} on the locked test set, for comparison.")
    rp = F.fig_roc_pr(save, yt, curves, "fig_roc_pr_test", "ROC and precision-recall curves on the locked test set.")
    oof_w = mean_oof(cv[winner]["oof"])
    F.fig_roc_pr(save, ydev, {labels[winner]: oof_w}, "fig_roc_pr_cv", "ROC and precision-recall curves, out-of-fold on the development set.")
    F.fig_calibration(save, ydev, oof_w, "fig_calibration_cv", "Reliability diagram of the selected model (out-of-fold, dev set).")
    F.fig_cost_curve(save, ydev, oof_w, thresholds[winner], cfg)
    pgf = ensure_dir(out / "figures" / "pgfplots")
    tex = []
    for k, (lab, (roc, pr, av)) in enumerate(rp.items()):
        tag = "Winner" if k == 0 else "Comparator"
        roc.to_csv(pgf / f"roc_{tag.lower()}.csv", index=False)
        pr.to_csv(pgf / f"pr_{tag.lower()}.csv", index=False)
        tex += [f"\\newcommand{{\\auc{tag}}}{{{av['roc_auc']:.2f}}}", f"\\newcommand{{\\ap{tag}}}{{{av['pr_auc']:.2f}}}"]
    (pgf / "auc_values.tex").write_text("\n".join(tex) + "\n")
    if group_rows:
        g = pd.DataFrame(group_rows)
        F.fig_bar(save, [s.replace(" (RGB+HSV+Lab)", "").replace(" (no colour)", "\n(no colour)") for s in g["features"]], g["auc_mean"].to_numpy(),
                  g["auc_sd"].to_numpy(), "ROC AUC", "fig_feature_groups",
                  f"Feature-group ablation ({labels[ab_name]}, dev-set CV, mean ± SD).", highlight=len(g) - 1)
    if res_rows:
        F.fig_resolution(save, res_rows)
    if lc:
        F.fig_learning_curve(save, lc, labels, winner, baseline)
    if loto:
        F.fig_loto(save, loto, labels)
    if phys:
        F.fig_physical(save, used, cfg, phys)
        for nm, (lab, unit) in {"moisture": ("Husk moisture (% w.b.)", ""), "thickness": ("Husk thickness (mm)", "")}.items():
            if phys.get(f"{nm}_pclean"):
                F.fig_pclean(save, phys[f"{nm}_pclean"], lab, f"fig_pclean_{nm}", nm)
    if reg:
        F.fig_regression(save, reg)
    if shap_res:
        st = shap_res["table"]
        F.fig_importance(save, st.index, st["mean_abs_shap"].to_numpy(), None, "Mean |SHAP|", "fig_shap_bar",
                         "Most influential descriptors in the LightGBM model (mean absolute SHAP value).")
        try:
            F.fig_shap_beeswarm(save, shap_res)
        except Exception as e:
            R["warnings"].append(f"SHAP beeswarm failed: {e}")
    if perm is not None:
        F.fig_importance(save, perm["feature"], perm["drop_in_auc_mean"].to_numpy(), perm["drop_in_auc_sd"].to_numpy(),
                         "Drop in ROC AUC when permuted", "fig_permutation_importance",
                         f"Permutation importance of {labels[perm_name]} on held-out folds (descriptor-based model).")
    F.fig_gradcam(save, gc_panel)
    if dry is not None and len(dry["curves"]):
        F.fig_drying(save, dry["curves"], dry["by"], dc["colours"], pcm["window"] if pcm else None)
    if farm and farm.get("test_vs_model"):
        F.fig_farmers(save, farm["test_vs_model"])
    log.info(f"[{T.lap():.0f}s] figures done ({len(save.saved)})")

    # ------------------------------------------------------------ 10. tables
    _tables(tabs, R, used, cv, cmap, labels, winner, sig, test, by_tree, group_rows, res_rows, lc, loto, perm_t, phys, reg, thr_rules,
            shap_res, dry, dtw, mach, costs, farm, cfg, dev_idx, test_idx)
    prev = tabs.preview(f"areca_binary tables - {cfg['run_name']}")
    if prev is None:
        R["warnings"].append("tables_preview.pdf was not made (pdflatex missing or the .tex did not compile); the .tex/.csv tables are fine.")

    # ------------------------------------------------------------ 11. results
    R["physical"] = _jsonable(phys)
    R["image_regression"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("oof_true", "oof_pred")} for k, v in reg.items()}
    R["threshold_rule"] = thr_rules
    R["explain"] = {"shap_top": shap_res["table"].head(15).to_dict() if shap_res else None,
                    "permutation_top": perm.head(15).to_dict("records") if perm is not None else None,
                    "gradcam_examples": len(gc_panel)}
    R["candidates"] = {c.name: {"label": c.label, "inputs": c.inputs, "available": c.available, "reason": c.unavailable_reason,
                                "grid": c.grid, "description": c.description, "meta": c.meta} for c in cands}
    R["figures"], R["tables"] = save.saved, tabs.index
    R["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    mpath = resolve_path(cfg, dc["manifest"])
    R["environment"] = write_environment(out / "environment.txt", cfg, sha256_file(mpath),
                                         sha256_text("\n".join(used["image_path"].astype(str))), t_start, R["finished"])
    if cfg.get("_config_path"):
        shutil.copy(cfg["_config_path"], out / "config_used.yaml")
    dump_json(R, out / "results.json")
    write_report(out, R, cfg, labels, winner, baseline, save, tabs)
    _conference_pack(out)
    log.info(f"DONE -> {out}")
    return out


def _jsonable(phys):
    return {k: (v.to_dict("records") if isinstance(v, pd.DataFrame) else v) for k, v in phys.items()}


def _conference_pack(out):
    cp = out / "conference_pack"
    for f in ("fig_benchmark_cv", "fig_confusion_test", "fig_roc_pr_test", "fig_leave_one_tree_out", "fig_pclean_moisture"):
        for ext in ("pdf", "png"):
            s = out / "figures" / f"{f}.{ext}"
            if s.exists():
                shutil.copy(s, cp / s.name)
    for t in ("t02_benchmark_cv", "t04_test", "t08_leave_one_tree_out", "t13_clean_window"):
        s = out / "tables" / f"{t}.tex"
        if s.exists():
            shutil.copy(s, cp / s.name)
    (cp / "README.txt").write_text("Conference pack: benchmark (CV), confusion matrix (test), ROC/PR (test), leave-one-tree-out, "
                                   "P(Clean) vs moisture; tables: CV benchmark, test with CIs, leave-one-tree-out, clean window.\n")


# ====================================================================== tables
def _tables(tabs, R, used, cv, cmap, labels, winner, sig, test, by_tree, group_rows, res_rows, lc, loto, perm_t, phys, reg,
            thr_rules, shap_res, dry, dtw, mach, costs, farm, cfg, dev_idx, test_idx):
    ev, dc = cfg["evaluation"], cfg["data"]
    pm = ev["primary_metric"]
    pos, neg = dc["pos_name"], dc["neg_name"]
    # t01 dataset
    rows = []
    for t in sorted(set(used["tree"])):
        d = used[used["tree"] == t]
        rows.append({"Tree (age group)": t, "n": len(d), pos: int((d.y == 1).sum()), neg: int((d.y == 0).sum()),
                     f"% {pos}": f"{100 * (d.y == 1).mean():.0f}", "Dev": int(np.isin(d.index, dev_idx).sum()), "Test": int(np.isin(d.index, test_idx).sum())})
    rows.append({"Tree (age group)": "Total", "n": len(used), pos: int((used.y == 1).sum()), neg: int((used.y == 0).sum()),
                 f"% {pos}": f"{100 * (used.y == 1).mean():.0f}", "Dev": len(dev_idx), "Test": len(test_idx)})
    ex = R["data"]["exclusion_reasons"]
    tabs.write(pd.DataFrame(rows), "t01_dataset", "Dataset: nuts per tree (age group) by machine outcome, with the dev/test split.",
               notes=f"{R['data']['n_excluded']} of {R['data']['n_rows_manifest']} rows excluded" + (": " + "; ".join(f"{k} ({v})" for k, v in ex.items()) if ex else "") + ".",
               bold_rows=[len(rows) - 1])
    # t02 benchmark
    order = sorted(cv, key=lambda n: -summarise_folds(cv[n]["folds"])[pm]["mean"])
    rows = []
    for n in order:
        s = summarise_folds(cv[n]["folds"])
        rows.append({"Model": labels[n] + (" *" if n == winner else ""), "Input": cmap[n].inputs, "ROC AUC": ms(s["roc_auc"]),
                     "PR AUC": ms(s["pr_auc"]), "Bal. acc.": ms(s["balanced_accuracy"]), "Sens.": ms(s["sensitivity"], 2),
                     "Spec.": ms(s["specificity"], 2), "MCC": ms(s["mcc"], 2), "Brier": ms(s["brier"]), "Folds": s[pm]["n"]})
    sk = R["benchmark"]["skipped"]
    tabs.write(pd.DataFrame(rows), "t02_benchmark_cv", f"Benchmark on the development set ({len(dev_idx)} nuts): {ev['repeats']} × {ev['folds']}-fold CV, "
               "mean ± SD over folds, decision threshold 0.5. * = selected model.", wide=True, bold_rows=[order.index(winner)],
               notes=f"Selection rule: {R['benchmark']['selection']['rule']} of {METRIC_LABELS[pm]}." + (" Not run: " + "; ".join(f"{labels.get(k, k)} - {v}" for k, v in sk.items()) if sk else ""))
    # t03 significance
    tabs.write(pd.DataFrame([{"Model": labels[r["model"]], f"Δ {METRIC_LABELS[pm]} (winner − model)": fmt(r["mean_diff"]),
                              "95 % CI": f"[{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}]", "t": fmt(r["t"], 2), "p": fmt_p(r["p"]),
                              "p (Holm)": fmt_p(r["p_holm"]), "Paired folds": r["n_paired_folds"]} for r in sig]),
               "t03_significance", f"Selected model ({labels[winner]}) against every other model: corrected resampled t-test (Nadeau and Bengio, 2003), Holm-adjusted.")
    # t04 test
    rows = []
    for n, t in test.items():
        m, ci = t["metrics"], t["ci"]
        rows.append({"Model": labels[n] + (" *" if n == winner else ""), "Thr.": f"{t['threshold']:.2f}", "ROC AUC": ci_str(m["roc_auc"], ci["roc_auc"]),
                     "Bal. acc.": ci_str(m["balanced_accuracy"], ci["balanced_accuracy"]), "Sens.": ci_str(m["sensitivity"], ci["sensitivity"], 2),
                     "Spec.": ci_str(m["specificity"], ci["specificity"], 2), "MCC": fmt(m["mcc"], 2), "FP": m["fp"], "FN": m["fn"]})
    note = (f"Locked test set, n = {len(test_idx)} nuts, scored once. FP = Hard nut sent to the machine, FN = Clean nut sent to sun drying. "
            f"95 % CIs: {ev['bootstrap']} stratified bootstrap resamples.")
    c = R.get("test_compare")
    if c:
        note += (f" McNemar exact: {c['mcnemar']['a_right_b_wrong']} nuts right only by the selected model, {c['mcnemar']['a_wrong_b_right']} only by the other "
                 f"(p = {fmt_p(c['mcnemar']['p_exact'])}); AUC difference {c['auc_diff']['diff']:+.3f} [{c['auc_diff']['ci'][0]:+.3f}, {c['auc_diff']['ci'][1]:+.3f}].")
    tabs.write(pd.DataFrame(rows), "t04_test", "Locked test-set performance.", notes=note, wide=True)
    if by_tree:
        tabs.write(pd.DataFrame([{"Tree": r["tree"], "n": r["n"], "ROC AUC": fmt(r["roc_auc"], 2), "Bal. acc.": fmt(r["balanced_accuracy"], 2)} for r in by_tree]),
                   "t05_test_by_tree", f"Test-set results of {labels[winner]} by tree (small n: descriptive only).")
    if group_rows:
        tabs.write(pd.DataFrame([{"Features": g["features"], "n": g["n_features"], "ROC AUC": f"{fmt(g['auc_mean'])} ± {fmt(g['auc_sd'])}",
                                  "Bal. acc.": fmt(g["bal_acc"])} for g in group_rows]), "t06_feature_groups",
                   f"Feature-group ablation with {labels[R['feature_group_ablation']['model']]} (dev-set CV).")
    if lc:
        rows = [{"Model": labels[n], "Training nuts": int(r.n_train), "ROC AUC": f"{r.auc_mean:.3f} ± {0 if pd.isna(r.auc_sd) else r.auc_sd:.3f}", "Fits": int(r.n_fits)}
                for n, d in lc.items() for r in d.itertuples(index=False)]
        tabs.write(pd.DataFrame(rows), "t07_learning_curve", "Learning curve on fixed validation folds.")
    if loto:
        rows = [{"Model": labels[n], "Held-out tree": r.held_out, "Train n": r.n_train, "Test n": r.n_test, "Clean/Hard": f"{r.n_clean}/{r.n_hard}",
                 "ROC AUC": fmt(r.roc_auc, 2), "Bal. acc.": fmt(r.balanced_accuracy, 2), "Sens.": fmt(r.sensitivity, 2), "Spec.": fmt(r.specificity, 2)}
                for n, d in loto.items() for r in d.itertuples(index=False)]
        tabs.write(pd.DataFrame(rows), "t08_leave_one_tree_out", "Leave-one-tree-out validation: train on two trees, test on the third.", wide=True)
    tsc = R.get("tree_shortcut")
    if tsc and tsc.get("rows"):
        tabs.write(pd.DataFrame([{"Features": r["features"], "Subset": r["subset"], "n": r["n"],
                                  "Bal. acc. predicting tree": fmt(r["balanced_accuracy_predicting_tree"], 2)} for r in tsc["rows"]]),
                   "t09_tree_shortcut", "Can the image features tell which tree a nut came from? (cross-validated)", notes=f"Chance = {tsc['chance']:.2f}.")
    if perm_t:
        tabs.write(pd.DataFrame([{"Model": labels[perm_t["model"]], "Real labels": fmt(perm_t["real_score"]),
                                  "Shuffled (mean ± SD)": f"{perm_t['perm_mean']:.3f} ± {perm_t['perm_sd']:.3f}", "Shuffled max": fmt(perm_t["perm_max"]),
                                  "Permutations": perm_t["n_perm"], "p": fmt_p(perm_t["p"])}]),
                   "t10_permutation_test", "Label-permutation test (first CV repeat, untuned): shuffled labels give the chance level and rule out leakage.")
    rows = []
    for n in cv:
        bps = [str(sorted(r["best_params"].items())) for r in cv[n]["folds"] if r["best_params"]]
        common = pd.Series(bps).value_counts().index[0] if bps else "--"
        rows.append({"Model": labels[n], "Search grid": str(cmap[n].grid) if cmap[n].grid else "fixed", "Most chosen in CV": common,
                     "Final (dev refit)": str(test[n]["best_params"]) if n in test else "--"})
    tabs.write(pd.DataFrame(rows), "t11_hyperparameters", "Hyper-parameter grids (inner 3-fold CV inside each training fold).", wide=True, align="p{3cm}p{5cm}p{4cm}p{3.5cm}")
    if phys:
        rows = []
        for nm, (lab, unit) in {"moisture": ("Husk moisture", "% w.b."), "thickness": ("Husk thickness", "mm")}.items():
            if not phys["available"].get(nm):
                continue
            for r in phys[f"{nm}_summary"]:
                rows.append({"Variable": f"{lab} ({unit})", "Group": r["group"], "n": r["n"], "Mean ± SD": f"{r['mean']:.2f} ± {r['sd']:.2f}",
                             "Median [IQR]": f"{r['median']:.2f} [{r['q1']:.2f}, {r['q3']:.2f}]"})
            mw = phys[f"{nm}_mw"]
            rows.append({"Variable": "", "Group": "Mann-Whitney", "n": "", "Mean ± SD": f"U = {mw['U']:.0f}, p = {fmt_p(mw['p'])}", "Median [IQR]": f"AUC = {mw['auc']:.2f}"})
        if rows:
            tabs.write(pd.DataFrame(rows), "t12_physical_by_class", "Husk moisture and thickness of Clean and Hard nuts.", wide=True)
        rows = []
        for nm, (lab, unit) in {"moisture": ("Husk moisture", "% w.b."), "thickness": ("Husk thickness", "mm")}.items():
            pc = phys.get(f"{nm}_pclean")
            if pc:
                rows.append({"Variable": f"{lab} ({unit})", "n": pc["n"],
                             "Optimum [95 % CI]": (f"{pc['optimum']:.2f} [{pc['optimum_ci'][0]:.2f}, {pc['optimum_ci'][1]:.2f}]" if pc["optimum_interior"] else "none (monotonic)"),
                             "Peak P(Clean)": fmt(pc["peak_p_clean"], 2),
                             f"Window P ≥ {pc['threshold']:.1f}": (f"{pc['window'][0]:.2f} – {pc['window'][1]:.2f}" if np.isfinite(pc["window"][0]) else "none"),
                             "OR per unit": fmt(pc["or_per_unit_linear"], 2), "AUC alone": fmt(pc["auc_univariate"], 2)})
        if rows:
            tabs.write(pd.DataFrame(rows), "t13_clean_window", "Where clean machine dehusking is most likely: quadratic logistic fit of P(Clean) with bootstrap 95 % CIs.", wide=True)
        rows = []
        for by, lab in (("colour", "Husk colour"), ("tree", "Tree / age group")):
            c = phys.get(f"chi2_{by}", {})
            rows.append({"Outcome vs": lab, "χ²": fmt(c.get("chi2"), 2), "df": c.get("dof"), "p": fmt_p(c.get("p")), "Cramér's V": fmt(c.get("cramers_v"), 3)})
        tabs.write(pd.DataFrame(rows), "t14_chi2", "Association of outcome with husk colour and with tree (χ² test).")
    if reg:
        tabs.write(pd.DataFrame([{"Target": nm, "n (dev)": v["n_dev"], "CV R²": f"{v['cv_r2_mean']:.3f} ± {v['cv_r2_sd']:.3f}", "CV MAE": fmt(v["cv_mae_mean"]),
                                  "Test R²": fmt(v["test"].get("r2")) if v.get("test") else "--", "Test MAE": fmt(v["test"].get("mae")) if v.get("test") else "--"}
                                 for nm, v in reg.items() for nm in [nm]]), "t15_image_regression", "Estimating husk moisture and thickness from the before-photo (ridge regression).")
    if thr_rules:
        tabs.write(pd.DataFrame([{"Feature": r["pretty"], "Rule": r["direction"].replace("threshold", f"{r['final_threshold']:.2f}"),
                                  "CV threshold": f"{r['cv_threshold_mean']:.2f} ± {r['cv_threshold_sd']:.2f}", "Dev AUC": fmt(r["dev_auc"], 2),
                                  "Test bal. acc.": fmt(r["test"]["balanced_accuracy"], 2), "Test sens.": fmt(r["test"]["sensitivity"], 2),
                                  "Test spec.": fmt(r["test"]["specificity"], 2)} for r in thr_rules.values()]), "t16_threshold_rules",
                   "Single-feature rules a grower could apply (Youden-optimal threshold learned on the dev set).", wide=True)
    if shap_res:
        st = shap_res["table"].head(12)
        from .figures import pretty_feature
        tabs.write(pd.DataFrame({"Feature": [pretty_feature(i) for i in st.index], "Mean |SHAP|": st["mean_abs_shap"].map(lambda v: f"{v:.3f}")}),
                   "t17_shap", "Mean absolute SHAP value (LightGBM, dev set).")
    if res_rows:
        tabs.write(pd.DataFrame([{"Input size (px)": r["size"], "ROC AUC": f"{r['auc_mean']:.3f} ± {r['auc_sd']:.3f}", "Bal. acc.": fmt(r["bal_acc"])} for r in res_rows]),
                   "t18_resolution", "Embedding linear probe at different input sizes (same folds).")
    if farm:
        rows = [{"Grader": g["grader"].replace("_grade", "").replace("farmer", "Farmer "), "n": g["n"], "Accuracy": fmt(g["accuracy"], 2),
                 "Bal. acc.": fmt(g["balanced_accuracy"], 2), "Sens.": fmt(g["sensitivity"], 2), "Spec.": fmt(g["specificity"], 2),
                 "κ vs machine": fmt(g["kappa_vs_machine"], 2)} for g in farm["graders"]]
        tabs.write(pd.DataFrame(rows), "t20_farmer_agreement", "Farmers' Yes/No decisions (Yes = graded Clean) against the machine outcome.",
                   notes=f"Fleiss' kappa among {farm['n_raters']} farmers: {fmt(farm['fleiss_kappa_3grade'])} (Clean/Soft/Hard), {fmt(farm['fleiss_kappa_yes_no'])} (Yes/No).")
        t = farm.get("test_vs_model")
        if t:
            rows = []
            for who, mt, ci in (("Farmers (majority)", t["farmers"], t["farmers_ci"]), (t["model"], t["model_metrics"], t["model_ci"])):
                rows.append({"Decision maker": who, "Bal. acc.": ci_str(mt["balanced_accuracy"], ci["balanced_accuracy"], 2),
                             "Sens.": ci_str(mt["sensitivity"], ci["sensitivity"], 2), "Spec.": ci_str(mt["specificity"], ci["specificity"], 2)})
            tabs.write(pd.DataFrame(rows), "t21_farmers_vs_model", f"Farmers against the selected model on the same {t['n']} locked test nuts.", wide=True,
                       notes=f"McNemar exact: {t['mcnemar_model_vs_farmers']['a_right_b_wrong']} nuts right only by the model, {t['mcnemar_model_vs_farmers']['a_wrong_b_right']} only by the farmers (p = {fmt_p(t['mcnemar_model_vs_farmers']['p_exact'])}).")
    if dry is not None and len(dry["fits"]):
        f = dry["fits"]
        tabs.write(pd.DataFrame({"Part": f["part"], "Husk colour": f[dry["by"]], "Points": f["n_points"], "Start moisture (% w.b.)": f["median_m0_wb_pct"].map(lambda v: fmt(v, 1)),
                                 "k (1/day)": f["k_per_day"].map(lambda v: fmt(v, 3)), "Half-life (days)": f["half_life_days"].map(lambda v: fmt(v, 1)),
                                 "R² (log MR)": f["r2_log"].map(lambda v: fmt(v, 3))}), "t22_drying_kinetics", "Sun-drying kinetics: Lewis model MR = exp(−kt) fitted per part and husk colour.")
    if dtw is not None and len(dtw):
        tabs.write(pd.DataFrame({"Husk colour": dtw["colour"], "Start (% w.b.)": dtw["start_moisture_wb_pct"].map(lambda v: fmt(v, 1)),
                                 "Target (% w.b.)": dtw["target_moisture_wb_pct"].map(lambda v: fmt(v, 1)), "Days needed": dtw["days_needed"].map(lambda v: fmt(v, 1))}),
                   "t23_days_to_window", "Estimated sun drying needed to reach the upper edge of the clean-dehusking moisture window (Lewis model).",
                   notes="An estimate from the drying constant; check it on a small batch before advising growers.")
    if mach is not None and len(mach):
        tabs.write(mach.fillna("--").astype(str), "t24_machine_settings", "Dehusking machine settings used in the study.", wide=True)
    if costs is not None and len(costs):
        tabs.write(pd.DataFrame({"Route": costs["route"].str.replace("_", " "), "Labour": costs["labour_inr_per_100kg"].map(lambda v: f"{v:.0f}"),
                                 "Electricity": costs["electricity_inr_per_100kg"].map(lambda v: f"{v:.0f}"), "Other": costs["other_inr_per_100kg"].map(lambda v: f"{v:.0f}"),
                                 "Total cost": costs["cost_inr_per_100kg"].map(lambda v: f"{v:.0f}"), "Dry yield (%)": costs["dry_yield_pct"].map(lambda v: f"{v:.1f}"),
                                 "Price (INR/kg)": costs["market_price_inr_per_kg"].map(lambda v: f"{v:.0f}"), "Revenue": costs["revenue_inr_per_100kg"].map(lambda v: f"{v:.0f}"),
                                 "Net": costs["net_inr_per_100kg"].map(lambda v: f"{v:.0f}")}), "t25_processing_costs",
                   "Cost and return of each processing route, INR per 100 kg of fresh nuts.", wide=True)
