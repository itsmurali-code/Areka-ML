"""Paper figures (matplotlib, vector PDF + 300-dpi PNG).

Colour rules (validated categorical palette, slots 1-2, colour-blind safe as an adjacent pair):
  Clean = machine suitable (blue)   Hard = sun drying (orange)
One y-axis per panel, thin marks, recessive grid, text in neutral ink (never in the series colour),
and every two-class figure also carries a legend or direct labels so colour is never the only cue.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

CLEAN, HARD = "#257de0", "#f47230"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def setup_style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.dpi": 110, "savefig.bbox": "tight", "legend.frameon": False, "pdf.fonttype": 42,
    })


class FigSaver:
    def __init__(self, folder, formats, dpi):
        self.folder, self.formats, self.dpi, self.saved = folder, formats, dpi, []
        folder.mkdir(parents=True, exist_ok=True)

    def __call__(self, fig, name, caption):
        for ext in self.formats:
            fig.savefig(self.folder / f"{name}.{ext}", dpi=self.dpi if ext == "png" else None)
        plt.close(fig)
        self.saved.append({"file": name, "caption": caption})


def pretty_feature(c: str) -> str:
    s = c.replace("__mean", "")
    for a, b in (("rgb_", "RGB "), ("hsv_", "HSV "), ("lab_", "Lab "), ("tex_", "Texture "), ("shape_", "Shape "), ("cal_", "Caliper ")):
        if s.startswith(a):
            s = b + s[len(a):]
    return s.replace("_", " ")


# ------------------------------------------------------------------ data
def fig_examples(save, recs, used, cfg, n=6):
    pos, neg = cfg["data"]["pos_name"], cfg["data"]["neg_name"]
    fig, axes = plt.subplots(2, n, figsize=(1.45 * n, 3.4))
    for r, (cls, nm, col) in enumerate(((1, pos, CLEAN), (0, neg, HARD))):
        ids = [i for i in used.loc[used["y"] == cls, "nut_id"] if i in recs][:n]
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(ids):
                ax.imshow(recs[ids[c]]["crop"][:, :, ::-1])
                ax.set_title(ids[c], fontsize=7, color=INK2)
        axes[r, 0].text(-0.08, 0.5, f"{nm}\n({'machine' if cls else 'sun drying'})", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=8, color=INK)
        axes[r, 0].plot([-0.02, -0.02], [0.1, 0.9], transform=axes[r, 0].transAxes, color=col, lw=3, clip_on=False)
    fig.suptitle("Before-photo crops (512 px, background neutralised)", fontsize=9, color=INK2, y=0.98)
    save(fig, "fig_examples", f"Example before-photo crops of {pos} (machine suitable) and {neg} (sun drying) nuts.")


def fig_class_by_tree(save, used, cfg):
    pos, neg = cfg["data"]["pos_name"], cfg["data"]["neg_name"]
    order = [a for a in cfg["data"]["age_groups"] if a in set(used["tree"])] + sorted(set(used["tree"]) - set(cfg["data"]["age_groups"]))
    ct = pd.crosstab(used["tree"], used["y"]).reindex(order).fillna(0)
    ct = ct.reindex(columns=[1, 0]).fillna(0)
    tot = ct.sum(axis=1)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    x = np.arange(len(order))
    ax.bar(x, ct[1] / tot * 100, color=CLEAN, width=0.55, label=f"{pos} (machine)", edgecolor="white", linewidth=1)
    ax.bar(x, ct[0] / tot * 100, bottom=ct[1] / tot * 100, color=HARD, width=0.55, label=f"{neg} (sun drying)",
           edgecolor="white", linewidth=1)
    for i, t in enumerate(order):
        ax.text(i, 101.5, f"n = {int(tot.iloc[i])}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of nuts (%)")
    ax.set_xlabel("Tree (age group, years)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_class_by_tree", "Machine-suitable (Clean) and sun-drying (Hard) share of nuts in each tree / age group.")


# ------------------------------------------------------------------ benchmark
def fig_benchmark(save, cv, labels, winner, baseline, metric, metric_label):
    from .evaluate import summarise_folds
    rows = sorted(((n, summarise_folds(r["folds"])[metric]) for n, r in cv.items()), key=lambda t: t[1]["mean"])
    fig, ax = plt.subplots(figsize=(5.4, 0.42 * len(rows) + 1.0))
    y = np.arange(len(rows))
    for i, (n, s) in enumerate(rows):
        col = CLEAN if n == winner else NEUTRAL
        ax.barh(i, s["mean"], xerr=s["sd"], color=col, height=0.55, error_kw={"lw": 0.9, "capsize": 2, "ecolor": INK2})
        ax.text(max(s["mean"] + s["sd"], 0) + 0.012, i, f"{s['mean']:.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[n] + ("  (selected)" if n == winner else "") for n, _ in rows])
    ax.set_xlabel(f"{metric_label}, mean ± SD over CV folds (dev set)")
    if metric == "roc_auc":
        ax.axvline(0.5, color=GRID, lw=1)
        ax.set_xlim(0.4, 1.08)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_benchmark_cv", f"Cross-validated {metric_label} of every model on the development set (selected model in blue).")


def fig_confusion(save, y, p1, thr, names, name, caption):
    from .stats import confusion
    tn, fp, fn, tp = confusion(y, (np.asarray(p1) >= thr).astype(int))
    M = np.array([[tp, fn], [fp, tn]])          # rows: true Clean, true Hard ; cols: pred Clean(machine), pred Hard(sun)
    rows = M.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(M / np.maximum(rows, 1), cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    lab = [[f"{M[i, j]}\n{100 * M[i, j] / max(rows[i, 0], 1):.0f}%" for j in range(2)] for i in range(2)]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, lab[i][j], ha="center", va="center", fontsize=10,
                    color="white" if M[i, j] / max(rows[i, 0], 1) > 0.55 else INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"→ machine", f"→ sun drying"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"{names[1]}\n(machine)", f"{names[0]}\n(sun drying)"])
    ax.set_xlabel("Model decision")
    ax.set_ylabel("True outcome")
    ax.set_title(f"threshold = {thr:.2f}", fontsize=8, color=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, name, caption)


def fig_roc_pr(save, y, curves: dict, name, caption):
    """curves: {label: p1}. Returns {label: (roc_df, pr_df)} for pgfplots."""
    y = np.asarray(y).astype(int)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    out = {}
    for k, (lab, p) in enumerate(curves.items()):
        col = SERIES[k % len(SERIES)] if len(curves) > 1 else CLEAN
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        from sklearn.metrics import average_precision_score, roc_auc_score
        auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
        a1.plot(fpr, tpr, color=col, lw=1.6, label=f"{lab} (AUC {auc:.2f})")
        a2.plot(rc, pr, color=col, lw=1.6, label=f"{lab} (AP {ap:.2f})")
        out[lab] = (pd.DataFrame({"fpr": fpr, "tpr": tpr}), pd.DataFrame({"recall": rc, "precision": pr}),
                    {"roc_auc": auc, "pr_auc": ap})
    a1.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.8, ls="--")
    a2.axhline(y.mean(), color=NEUTRAL, lw=0.8, ls="--")
    a1.set(xlabel="False-positive rate (Hard sent to machine)", ylabel="True-positive rate (Clean)",
           xlim=(0, 1), ylim=(0, 1.02))
    a2.set(xlabel="Recall (Clean)", ylabel="Precision (Clean)", xlim=(0, 1), ylim=(0, 1.02))
    a1.legend(loc="lower right", fontsize=7)
    if len(curves) > 1:
        a2.legend(loc="lower left", fontsize=7)
    a1.set_title("ROC", fontsize=9)
    a2.set_title("Precision-recall", fontsize=9)
    save(fig, name, caption)
    return out


def fig_calibration(save, y, p1, name, caption):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    fr, mp = calibration_curve(y, p1, n_bins=8, strategy="quantile")
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.8, ls="--")
    ax.plot(mp, fr, color=CLEAN, lw=1.6, marker="o", ms=5, markeredgecolor="white")
    ax.set(xlabel="Predicted P(Clean)", ylabel="Observed share Clean", xlim=(0, 1), ylim=(0, 1.02))
    save(fig, name, caption)


def fig_cost_curve(save, y, p1, thr, cfg, name="fig_threshold_cost"):
    from .stats import confusion
    ev = cfg["evaluation"]
    ts = np.linspace(0.02, 0.98, 97)
    cost = []
    for t in ts:
        tn, fp, fn, tp = confusion(y, (p1 >= t).astype(int))
        cost.append((ev["cost_fp"] * fp + ev["cost_fn"] * fn) / len(y))
    fig, ax = plt.subplots(figsize=(4.0, 2.9))
    ax.plot(ts, cost, color=INK2, lw=1.6)
    ax.axvline(thr, color=CLEAN, lw=1.4)
    ax.text(thr + 0.02, max(cost) * 0.95, f"chosen {thr:.2f}", color=INK, fontsize=8)
    ax.set(xlabel="Decision threshold on P(Clean)", ylabel=f"Expected cost per nut (FP {ev['cost_fp']:g} : FN {ev['cost_fn']:g})")
    save(fig, name, "Expected cost against decision threshold on the out-of-fold dev predictions; the chosen threshold is marked.")


# ------------------------------------------------------------------ ablations
def fig_bar(save, labels, vals, sds, ylabel, name, caption, ref=None, ref_label=None, highlight=None, horizontal=False):
    fig, ax = plt.subplots(figsize=(max(3.6, 0.7 * len(labels) + 1.5), 2.9))
    x = np.arange(len(labels))
    cols = [CLEAN if (highlight is not None and i == highlight) else (NEUTRAL if highlight is not None else CLEAN) for i in range(len(labels))]
    ax.bar(x, vals, yerr=sds if sds is not None else None, color=cols, width=0.55, error_kw={"lw": 0.9, "capsize": 2, "ecolor": INK2})
    for i, v in enumerate(vals):
        ax.text(i, (v + (sds[i] if sds is not None and np.isfinite(sds[i]) else 0)) + 0.01, f"{v:.2f}", ha="center", fontsize=7.5)
    if ref is not None:
        ax.axhline(ref, color=INK2, ls="--", lw=0.9)
        ax.text(len(labels) - 0.5, ref + 0.01, ref_label or "", ha="right", fontsize=7.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20 if len(labels) > 4 else 0, ha="right" if len(labels) > 4 else "center")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    save(fig, name, caption)


def fig_learning_curve(save, lc: dict, labels, winner, baseline):
    fig, ax = plt.subplots(figsize=(4.3, 3.0))
    for k, (n, d) in enumerate(lc.items()):
        col = CLEAN if n == winner else HARD
        ax.plot(d["n_train"], d["auc_mean"], color=col, lw=1.6, marker="o", ms=4, markeredgecolor="white", label=labels[n])
        ax.fill_between(d["n_train"], d["auc_mean"] - d["auc_sd"].fillna(0), d["auc_mean"] + d["auc_sd"].fillna(0), color=col, alpha=0.12, lw=0)
    ax.set(xlabel="Training nuts", ylabel="ROC AUC (validation folds)")
    ax.legend(loc="lower right")
    save(fig, "fig_learning_curve", "Learning curve: validation ROC AUC against the number of training nuts (mean ± SD).")


def fig_loto(save, loto: dict, labels, cv_ref=None):
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    names = list(loto)
    groups = list(loto[names[0]]["held_out"])
    w = 0.8 / len(names)
    for k, n in enumerate(names):
        d = loto[n].set_index("held_out").reindex(groups)
        ax.bar(np.arange(len(groups)) + (k - (len(names) - 1) / 2) * w, d["roc_auc"], width=w * 0.9,
               color=SERIES[k % len(SERIES)], label=labels[n])
    ax.axhline(0.5, color=NEUTRAL, lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{g}\n(held out)" for g in groups])
    ax.set(ylabel="ROC AUC on the unseen tree", ylim=(0, 1.05))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_leave_one_tree_out", "Train on two trees, test on the third (leave-one-tree-out). Dashed: chance (0.5).")


def fig_resolution(save, rows):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.bar([str(r["size"]) for r in rows], [r["auc_mean"] for r in rows], yerr=[r["auc_sd"] for r in rows], color=CLEAN, width=0.45,
           error_kw={"lw": 0.9, "capsize": 2, "ecolor": INK2})
    for i, r in enumerate(rows):
        ax.text(i, r["auc_mean"] + r["auc_sd"] + 0.01, f"{r['auc_mean']:.3f}", ha="center", fontsize=8)
    ax.set(xlabel="Input size (px)", ylabel="ROC AUC", ylim=(0.4, 1.08))
    ax.grid(axis="x", visible=False)
    save(fig, "fig_resolution", "Embedding linear probe at different input sizes (same folds).")


# ------------------------------------------------------------------ physical
def fig_physical(save, used, cfg, phys):
    items = [(nm, cfg["physical"][f"{nm}_column"]) for nm in ("moisture", "thickness") if phys["available"].get(nm)]
    if not items:
        return
    pos, neg = cfg["data"]["pos_name"], cfg["data"]["neg_name"]
    fig, axes = plt.subplots(1, len(items), figsize=(3.3 * len(items), 3.0), squeeze=False)
    for ax, (nm, col) in zip(axes[0], items):
        d = used[used[col].notna()]
        data = [d.loc[d.y == 1, col], d.loc[d.y == 0, col]]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={"color": INK, "lw": 1.4},
                        whiskerprops={"color": INK2}, capprops={"color": INK2})
        for patch, c in zip(bp["boxes"], (CLEAN, HARD)):
            patch.set(facecolor=c, alpha=0.55, edgecolor=INK2)
        rng = np.random.default_rng(0)
        for i, v in enumerate(data, 1):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=7, color=INK2, alpha=0.5, linewidths=0)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"{pos}\n(machine)", f"{neg}\n(sun drying)"])
        lab, unit = {"moisture": ("Husk moisture", "% w.b."), "thickness": ("Husk thickness", "mm")}[nm]
        ax.set_ylabel(f"{lab} ({unit})")
        mw = phys[f"{nm}_mw"]
        ax.set_title(f"Mann-Whitney p {'< 0.001' if mw['p'] < 0.001 else '= %.3f' % mw['p']}", fontsize=8, color=INK2)
        ax.grid(axis="x", visible=False)
    save(fig, "fig_physical_by_class", "Husk moisture and husk thickness of Clean and Hard nuts (box: IQR, dots: nuts).")


def fig_pclean(save, pc, label, name, what):
    fig, ax = plt.subplots(figsize=(4.0, 2.9))
    g, p = np.array(pc["grid"]), np.array(pc["p_clean"])
    ax.plot(g, p, color=CLEAN, lw=2)
    ax.axhline(pc["threshold"], color=NEUTRAL, ls="--", lw=0.8)
    if np.isfinite(pc["window"][0]):
        ax.axvspan(pc["window"][0], pc["window"][1], color=CLEAN, alpha=0.1, lw=0)
    ax.set(xlabel=label, ylabel="P(Clean)", ylim=(0, 1.02))
    save(fig, name, f"Probability of clean machine dehusking against {what} (quadratic logistic fit; shaded: P ≥ {pc['threshold']:.1f}).")


def fig_regression(save, reg):
    items = list(reg.items())
    fig, axes = plt.subplots(1, len(items), figsize=(3.3 * len(items), 3.1), squeeze=False)
    for ax, (nm, v) in zip(axes[0], items):
        t, p = np.array(v["oof_true"]), np.array(v["oof_pred"])
        ax.scatter(t, p, s=9, color=CLEAN, alpha=0.6, linewidths=0)
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
        ax.plot([lo, hi], [lo, hi], color=NEUTRAL, lw=0.8, ls="--")
        unit = "% w.b." if nm == "moisture" else "mm"
        ax.set(xlabel=f"Measured husk {nm} ({unit})", ylabel="Estimated from photo")
        ax.set_title(f"CV R² = {v['cv_r2_mean']:.2f}", fontsize=8, color=INK2)
    save(fig, "fig_image_regression", "Husk moisture and thickness estimated from the before-photo (out-of-fold, first CV repeat).")


# ------------------------------------------------------------------ explain
def fig_importance(save, names, vals, sds, xlabel, name, caption, top=15):
    names, vals = list(names)[:top], np.asarray(vals)[:top]
    fig, ax = plt.subplots(figsize=(4.8, 0.28 * len(names) + 0.9))
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, xerr=None if sds is None else np.asarray(sds)[:top], color=CLEAN, height=0.6,
            error_kw={"lw": 0.8, "ecolor": INK2})
    ax.set_yticks(y)
    ax.set_yticklabels([pretty_feature(n) for n in names])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    save(fig, name, caption)


def fig_shap_beeswarm(save, shap_res, top=12):
    import shap
    X, sv = shap_res["X"], shap_res["values"]
    fig = plt.figure(figsize=(5.2, 4.2))
    shap.summary_plot(sv, X.rename(columns=pretty_feature), max_display=top, show=False, plot_size=None)
    save(plt.gcf(), "fig_shap_beeswarm", "SHAP values for the LightGBM model: effect of each descriptor on P(Clean).")


def fig_gradcam(save, panel):
    if not panel:
        return
    import cv2
    n = len(panel)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.4), squeeze=False)
    for i, p in enumerate(panel):
        crop = p["crop"][:, :, ::-1]
        heat = cv2.applyColorMap((p["cam"] * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, :, ::-1]
        axes[0, i].imshow(crop)
        axes[1, i].imshow((0.55 * crop + 0.45 * heat).astype(np.uint8))
        axes[0, i].set_title(f"{'Clean' if p['true'] else 'Hard'}\npred {'Clean' if p['pred'] else 'Hard'}", fontsize=7, color=INK2)
        for a in axes[:, i]:
            a.axis("off")
    save(fig, "fig_gradcam", "Grad-CAM of the fine-tuned CNN on test nuts (bright = regions that drive the predicted class).")


# ------------------------------------------------------------------ field
def fig_drying(save, curves: pd.DataFrame, by: str, order, window):
    d = curves[curves["part"] == "husk"] if (curves["part"] == "husk").any() else curves
    col = "moisture_mean" if d["moisture_mean"].notna().any() else "loss_pct_mean"
    se = "moisture_se" if col == "moisture_mean" else "loss_pct_se"
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    groups = [g for g in order if g in set(d[by])] + sorted(set(d[by]) - set(order))
    for k, g in enumerate(groups):
        s = d[d[by] == g].sort_values("day")
        ax.errorbar(s["day"], s[col], yerr=s[se].fillna(0), color=SERIES[k % len(SERIES)], lw=1.5, marker="o", ms=4,
                    markeredgecolor="white", capsize=2, label=str(g))
    if col == "moisture_mean" and window is not None and np.isfinite(window[1]):
        ax.axhline(window[1], color=NEUTRAL, ls="--", lw=0.9)
    ax.set(xlabel="Days of sun drying", ylabel="Husk moisture (% w.b.)" if col == "moisture_mean" else "Weight loss (%)")
    ax.legend(title=by.title())
    save(fig, "fig_drying_curves", "Sun-drying curves of the husk by husk colour (mean ± SE).")


def fig_farmers(save, t):
    keys = [("balanced_accuracy", "Balanced acc."), ("sensitivity", "Sensitivity"), ("specificity", "Specificity")]
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    x = np.arange(len(keys))
    for k, (who, col) in enumerate((("farmers", HARD), ("model", CLEAN))):
        vals = [(t["farmers"] if who == "farmers" else t["model_metrics"])[a] for a, _ in keys]
        ci = [(t["farmers_ci"] if who == "farmers" else t["model_ci"])[a] for a, _ in keys]
        err = np.array([[v - c[0], c[1] - v] for v, c in zip(vals, ci)]).T
        ax.bar(x + (k - 0.5) * 0.36, vals, 0.34, color=col, label="Farmers (majority)" if who == "farmers" else t["model"],
               yerr=np.clip(err, 0, None), error_kw={"lw": 0.8, "capsize": 2, "ecolor": INK2})
    ax.set_xticks(x)
    ax.set_xticklabels([b for _, b in keys])
    ax.set(ylim=(0, 1.1), ylabel="Score on locked test nuts")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_farmers_vs_model", "Farmers' majority grade against the selected model on the same locked test nuts (95 % CI).")
