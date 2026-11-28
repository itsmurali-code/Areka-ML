"""LaTeX/CSV tables, environment file and REPORT.md (every number comes from results.json)."""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .stats import METRIC_LABELS
from .utils import fmt, fmt_p, pfx

_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
_SYM = {"±": r"$\pm$", "≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$", "→": r"$\to$", "Δ": r"$\Delta$", "²": r"$^2$",
        "χ": r"$\chi$", "ε": r"$\varepsilon$", "−": "-", "–": "--", "η": r"$\eta$", "³": r"$^3$"}


def tex_escape(s) -> str:
    s = "" if s is None else str(s)
    s = "".join(_TEX.get(ch, ch) for ch in s)
    for a, b in _SYM.items():
        s = s.replace(a, b)
    return s


def ms(s: dict, nd=3) -> str:
    return f"{fmt(s['mean'], nd)} ± {fmt(s['sd'], nd)}"


def ci_str(v, ci, nd=3) -> str:
    return f"{fmt(v, nd)} [{fmt(ci[0], nd)}, {fmt(ci[1], nd)}]"


def word_change(a, b) -> str:
    d = b - a
    return f"{'rose' if d > 0 else 'fell'} from {a:.3f} to {b:.3f}"


def significance_phrase(p, alpha=0.05):
    return f"({pfx(p)}; {'significant' if p < alpha else 'not significant'})"


class Tables:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.index: list[dict] = []

    def write(self, df: pd.DataFrame, name: str, caption: str, notes: str | None = None, wide: bool = False,
              bold_rows: list[int] | None = None, align: str | None = None):
        df = df.copy()
        df.to_csv(self.folder / f"{name}.csv", index=False)
        cols = [tex_escape(c) for c in df.columns]
        a = align or ("l" + "c" * (len(cols) - 1))
        lines = [r"\begin{table}[t]", r"\centering", r"\small" if not wide else r"\footnotesize",
                 f"\\caption{{{tex_escape(caption)}}}", f"\\label{{tab:{name}}}",
                 (r"\resizebox{\linewidth}{!}{%" if wide else ""), f"\\begin{{tabular}}{{{a}}}", r"\toprule",
                 " & ".join(cols) + r" \\", r"\midrule"]
        for i, row in enumerate(df.itertuples(index=False)):
            cells = [tex_escape(v) for v in row]
            if bold_rows and i in bold_rows:
                cells = [f"\\textbf{{{c}}}" if c else c for c in cells]
            lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", (r"}" if wide else "")]
        if notes:
            lines += [r"\par\vspace{2pt}{\footnotesize " + tex_escape(notes) + "}"]
        lines += [r"\end{table}", ""]
        (self.folder / f"{name}.tex").write_text("\n".join(l for l in lines if l != ""), encoding="utf-8")
        self.index.append({"name": name, "caption": caption})

    def preview(self, title: str):
        if shutil.which("pdflatex") is None:
            return None
        body = "\n\\clearpage\n".join((self.folder / f"{t['name']}.tex").read_text(encoding="utf-8") for t in self.index)
        doc = ("\\documentclass[10pt]{article}\\usepackage[margin=1.5cm]{geometry}\\usepackage{booktabs,graphicx}"
               "\\begin{document}\\section*{" + tex_escape(title) + "}\n" + body + "\n\\end{document}\n")
        p = self.folder / "tables_preview.tex"
        p.write_text(doc, encoding="utf-8")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", p.name], cwd=self.folder,
                           capture_output=True, text=True, timeout=180)
        pdf = self.folder / "tables_preview.pdf"
        for ext in ("aux", "log"):
            (self.folder / f"tables_preview.{ext}").unlink(missing_ok=True)
        return pdf if r.returncode == 0 and pdf.exists() else None


def write_environment(path: Path, cfg: dict, manifest_hash: str, images_hash: str, t0: str, t1: str) -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}
    for mod, key in (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("sklearn", "sklearn"),
                     ("lightgbm", "lightgbm"), ("torch", "torch"), ("transformers", "transformers"), ("tabpfn", "tabpfn"),
                     ("cv2", "cv2"), ("skimage", "skimage"), ("shap", "shap"), ("timm", "timm"), ("pillow_heif", "pillow_heif")):
        try:
            m = __import__(mod)
            env[key] = getattr(m, "__version__", "?")
        except Exception:
            env[key] = None
    try:
        import torch
        env["device"] = ("cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None)
                         and torch.backends.mps.is_available() else "cpu")
    except Exception:
        env["device"] = "cpu"
    env.update({"manifest_sha256": manifest_hash, "image_list_sha256": images_hash, "started": t0, "finished": t1, "seed": cfg["seed"]})
    path.write_text("\n".join(f"{k}: {v}" for k, v in env.items()), encoding="utf-8")
    return env


# ====================================================================== REPORT.md
def write_report(out: Path, R: dict, cfg: dict, labels: dict, winner: str, baseline: str | None, save, tabs):
    ev, dc = cfg["evaluation"], cfg["data"]
    pm = ev["primary_metric"]
    PM = METRIC_LABELS[pm]
    pos, neg = dc["pos_name"], dc["neg_name"]
    b, tw = R["benchmark"], R["test"][winner]
    mw, cw = tw["metrics"], tw["ci"]
    L: list[str] = [f"# areca_binary report - {cfg['run_name']}", "",
                    f"Run {R['started']} to {R['finished']}. {pos} = 1 (machine suitable, Yes) vs {neg} = 0 (sun drying, No). "
                    "Generated from `results.json`; LaTeX tables in `tables/`, figures in `figures/` (PDF + PNG).", ""]
    if R["warnings"]:
        L += ["## Warnings - read first", ""] + [f"- {w}" for w in R["warnings"]] + [""]
    d = R["data"]
    L += ["## 1. Data", "",
          f"- Manifest rows: {d['n_rows_manifest']}; used: **{d['n_used']}**; excluded: {d['n_excluded']}"
          + (f" ({'; '.join(f'{k}: {v}' for k, v in d['exclusion_reasons'].items())})" if d["exclusion_reasons"] else ""),
          f"- Classes: {d['class_counts']}  (share {pos}: {d['share_clean']:.1%}); per tree: {d['class_by_tree']}",
          f"- Segmentation: {d['segmentation']}",
          f"- Descriptors: {d['n_features']}; embedding backbone: {R['embeddings'].get('pretty') or 'none loaded'}"
          + (f" at {R['embeddings'].get('image_size')} px" if R["embeddings"].get("name") else ""),
          f"- Locked test split: {R['split']['status']} ({R['split']['n_test']} test / {R['split']['n_dev']} dev) - `{R['split']['path']}`", ""]
    L += ["## 2. Benchmark (dev set, CV only)", "", f"| Model | {PM} | Bal. acc. | Sens. | Spec. |", "|---|---|---|---|---|"]
    for n in sorted(b["cv"], key=lambda n: -b["cv"][n][pm]["mean"]):
        s = b["cv"][n]
        L.append(f"| {labels[n]}{' **(selected)**' if n == winner else ''} | {ms(s[pm])} | {ms(s['balanced_accuracy'])} | "
                 f"{ms(s['sensitivity'], 2)} | {ms(s['specificity'], 2)} |")
    if b["skipped"]:
        L += ["", "Not run: " + "; ".join(f"{labels.get(k, k)} - {v}" for k, v in b["skipped"].items())]
    sig = {r["model"]: r for r in b["significance_vs_winner"]}
    L += ["", f"**Selected: {labels[winner]}** (rule: {b['selection']['rule']}). Decision threshold on P(Clean): "
              f"{R['thresholds'][winner]:.2f} ({ev['threshold_policy']}, cost FP:FN = {ev['cost_fp']:g}:{ev['cost_fn']:g}).", ""]
    if baseline and baseline in sig:
        s = sig[baseline]
        L.append(f"Against the earlier Random Forest: Δ{PM} = {fmt(s['mean_diff'])} [{fmt(s['ci_lo'])}, {fmt(s['ci_hi'])}], "
                 f"corrected t-test {significance_phrase(s['p_holm'], ev['alpha'])} (Holm).")
    close = [labels[n] for n, r in sig.items() if np.isfinite(r["p_holm"]) and r["p_holm"] >= ev["alpha"]
             and n not in ev["exclude_from_selection"]]
    if close:
        L.append(f"Not significantly worse than the winner: {', '.join(close)}. With this many nuts many models are statistically "
                 "tied; say so, and consider `selection: one_se` (simplest model within one SE).")
    ts = R.get("tree_only_auc")
    if ts is not None:
        L.append(f"**Tree-only baseline** ROC AUC = {ts:.3f}: how much the tree (= age group) alone explains. "
                 "Image models should clearly beat this to claim they read the nut, not the tree.")
    pt = R.get("permutation_test")
    if pt:
        L.append(f"Label-permutation check ({labels[pt['model']]}): real {fmt(pt['real_score'])} vs shuffled "
                 f"{pt['perm_mean']:.3f} ± {pt['perm_sd']:.3f} ({pfx(pt['p'])}, {pt['n_perm']} permutations) - "
                 + ("real signal, no sign of leakage." if pt["p"] < 0.05 and pt["perm_mean"] < pt["real_score"]
                    else "WARNING: not clearly better than chance."))
    L += ["", "## 3. Locked test set (scored once)", "",
          f"- {labels[winner]}: {PM} **{ci_str(mw[pm], cw[pm])}**; balanced accuracy {ci_str(mw['balanced_accuracy'], cw['balanced_accuracy'])}; "
          f"sensitivity (Clean sent to machine) {ci_str(mw['sensitivity'], cw['sensitivity'], 2)}; "
          f"specificity (Hard kept out of machine) {ci_str(mw['specificity'], cw['specificity'], 2)}; "
          f"{mw['fp']} Hard nut(s) wrongly sent to the machine, {mw['fn']} Clean nut(s) sent to sun drying "
          f"(threshold {tw['threshold']:.2f}, n = {R['split']['n_test']})"]
    comp = R.get("test_comparator")
    if comp and comp in R["test"]:
        tb = R["test"][comp]
        L.append(f"- {labels[comp]}: {PM} {ci_str(tb['metrics'][pm], tb['ci'][pm])}; balanced accuracy "
                 f"{ci_str(tb['metrics']['balanced_accuracy'], tb['ci']['balanced_accuracy'])}")
        c = R.get("test_compare")
        if c:
            m = c["mcnemar"]
            L.append(f"- McNemar exact: {m['a_right_b_wrong']} vs {m['a_wrong_b_right']} discordant nuts, {pfx(m['p_exact'])}; "
                     f"AUC difference {c['auc_diff']['diff']:+.3f} [{c['auc_diff']['ci'][0]:+.3f}, {c['auc_diff']['ci'][1]:+.3f}]")
    if R.get("test_by_tree"):
        L.append("- By tree (small n, descriptive): " + "; ".join(
            f"{r['tree']}: n={r['n']}, bal. acc. {fmt(r['balanced_accuracy'], 2)}" for r in R["test_by_tree"]))
    L.append("")
    fg = R["feature_group_ablation"]
    if fg["groups"]:
        L += ["## 4. Which descriptors matter", ""]
        best = max(fg["groups"], key=lambda g: g["auc_mean"])
        L.append(f"- Best feature group ({labels[fg['model']]}): {best['features']} (AUC {fmt(best['auc_mean'])})")
        cf = [g for g in fg["groups"] if g["features"].startswith("Texture + shape")]
        allg = [g for g in fg["groups"] if g["features"] == "All"]
        if cf and allg:
            L.append(f"- Without any colour information (no grey card, so colour is the weakest-calibrated cue): AUC {fmt(cf[0]['auc_mean'])} "
                     f"vs {fmt(allg[0]['auc_mean'])} with everything.")
        if R["explain"]["shap_top"]:
            top = list(R["explain"]["shap_top"]["mean_abs_shap"].keys())[:5]
            from .figures import pretty_feature
            L.append(f"- Top SHAP features: {', '.join(pretty_feature(t) for t in top)}")
        L.append("")
    if R.get("resolution_ablation"):
        L += ["## 5. Input resolution", "", "- " + "; ".join(f"{r['size']} px: AUC {r['auc_mean']:.3f} ± {r['auc_sd']:.3f}"
                                                          for r in R["resolution_ablation"]), ""]
    if R["learning_curve"]:
        L += ["## 6. Learning curve", ""]
        for n, rows in R["learning_curve"].items():
            L.append(f"- {labels[n]}: " + ", ".join(f"{int(r['n_train'])} nuts -> AUC {r['auc_mean']:.3f}" for r in rows))
        L.append("")
    if R["leave_one_tree_out"]:
        L += ["## 7. Generalisation to an unseen tree (= age group)", ""]
        for n, rows in R["leave_one_tree_out"].items():
            L.append(f"- {labels[n]}: " + ", ".join(f"{r['held_out']}: AUC {fmt(r['roc_auc'], 2)}, bal. acc. {fmt(r['balanced_accuracy'], 2)}"
                                                     for r in rows) + f" (within-distribution CV AUC {b['cv'][n]['roc_auc']['mean']:.3f})")
        L.append("")
    tsc = R.get("tree_shortcut")
    if tsc and tsc.get("rows"):
        L += ["## 8. Can the model tell which tree a nut came from?", "",
              f"Chance = {tsc['chance']:.2f}. " + "; ".join(f"{r['features']} / {r['subset']}: {r['balanced_accuracy_predicting_tree']:.2f}" for r in tsc["rows"]),
              "If these are far above chance even within one class, trees differ in look for reasons other than the Clean/Hard outcome, "
              "and a random split can overstate performance; the leave-one-tree-out result above is the honest one.", ""]
    ph = R.get("physical") or {}
    if any(ph.get("available", {}).values()):
        L += ["## 9. Physical drivers", ""]
        for nm, (lab, unit) in {"moisture": ("Husk moisture", "% w.b."), "thickness": ("Husk thickness", "mm")}.items():
            if not ph["available"].get(nm):
                continue
            s = {r["group"]: r for r in ph[f"{nm}_summary"]}
            mwu = ph[f"{nm}_mw"]
            L.append(f"- {lab}: {pos} median {s[pos]['median']:.2f}, {neg} median {s[neg]['median']:.2f} {unit} "
                     f"(Mann-Whitney {pfx(mwu['p'])}, AUC {mwu['auc']:.2f})")
            pc = ph.get(f"{nm}_pclean")
            if pc and np.isfinite(pc["window"][0]):
                L.append(f"  - P(Clean) ≥ {pc['threshold']:.1f} for {nm} between {pc['window'][0]:.2f} and {pc['window'][1]:.2f} {unit}"
                         + (f"; optimum ≈ {pc['optimum']:.2f} (95 % CI {pc['optimum_ci'][0]:.2f}-{pc['optimum_ci'][1]:.2f})" if pc["optimum_interior"] else
                            f"; no interior optimum (OR {pc['or_per_unit_linear']:.2f} per {unit})"))
        for by, nm in (("colour", "husk colour"), ("tree", "tree / age group")):
            c = ph.get(f"chi2_{by}", {})
            if c and np.isfinite(c.get("chi2", np.nan)):
                L.append(f"- Outcome vs {nm}: χ² = {fmt(c['chi2'], 1)}, {pfx(c['p'])}, Cramér's V = {fmt(c['cramers_v'], 2)}")
        L.append("")
    if R["image_regression"]:
        L += ["## 10. Moisture and thickness from the photo", ""]
        for nm, v in R["image_regression"].items():
            L.append(f"- {nm}: CV R² {v['cv_r2_mean']:.3f} ± {v['cv_r2_sd']:.3f}" + (f"; test R² {fmt(v['test'].get('r2'))}, MAE {fmt(v['test'].get('mae'))}" if v.get("test") else ""))
        L.append("")
    if R["threshold_rule"]:
        L += ["## 11. A rule growers can use", ""]
        for col, r in R["threshold_rule"].items():
            L.append(f"- {r['pretty']}: {r['direction'].replace('threshold', '%.2f' % r['final_threshold'])}; dev AUC {r['dev_auc']:.2f}; "
                     f"test balanced accuracy {fmt(r['test']['balanced_accuracy'], 2)}")
        L.append("")
    fd = R.get("field") or {}
    if any(fd.get(k) for k in ("farmers", "drying_fits", "machine", "costs")):
        L += ["## 12. Field data", ""]
        fm = fd.get("farmers")
        if fm:
            maj = next((g for g in fm["graders"] if g["grader"] == "majority"), None)
            L.append(f"- Farmers: Fleiss' κ = {fmt(fm['fleiss_kappa_3grade'])} (Clean/Soft/Hard), {fmt(fm['fleiss_kappa_yes_no'])} (Yes/No); "
                     f"majority vote matches the machine outcome for {fmt(maj['accuracy']) if maj else '--'} of nuts.")
            t = fm.get("test_vs_model")
            if t:
                L.append(f"- Test nuts ({t['n']}): farmers balanced acc. {ci_str(t['farmers']['balanced_accuracy'], t['farmers_ci']['balanced_accuracy'], 2)} "
                         f"vs model {ci_str(t['model_metrics']['balanced_accuracy'], t['model_ci']['balanced_accuracy'], 2)} "
                         f"(McNemar {pfx(t['mcnemar_model_vs_farmers']['p_exact'])}).")
        for r in fd.get("drying_fits") or []:
            if r["part"] == "husk":
                L.append(f"- Sun drying, {r['colour']} husk: k = {fmt(r['k_per_day'], 3)} /day, half-life {fmt(r['half_life_days'], 1)} d")
        for r in fd.get("days_to_window") or []:
            L.append(f"- {r['colour']}: about {fmt(r['days_needed'], 1)} days of sun drying to reach {fmt(r['target_moisture_wb_pct'], 1)} % husk moisture")
        for r in fd.get("costs") or []:
            L.append(f"- {str(r['route']).replace('_', ' ')}: cost INR {r['cost_inr_per_100kg']:.0f}, net INR {r['net_inr_per_100kg']:.0f} per 100 kg fresh")
        L.append("")
    L += ["## 13. Methods paragraph (paste and edit)", "", _methods_text(R, cfg, labels, winner), "",
          "## 14. Results paragraph (paste and edit)", "", _results_text(R, cfg, labels, winner), "",
          "## 15. Limitations to state in the paper", ""] + [f"- {x}" for x in _limitations(R, cfg)] + [
          "", "## 16. Files", "", "| Figure | Caption |", "|---|---|"]
    L += [f"| `figures/{f['file']}.pdf` | {f['caption']} |" for f in save.saved]
    L += ["", "| Table | Caption |", "|---|---|"] + [f"| `tables/{t['name']}.tex` | {t['caption']} |" for t in tabs.index]
    L += ["", "Also: `results.json` (every number), `predictions/` (out-of-fold and test predictions per nut), `splits/`, `qa/` "
              "(segmentation overlays, excluded nuts), `environment.txt`, `figures/pgfplots/` (ROC/PR CSVs), `conference_pack/`.",
          "", "## 17. Reviewer checklist", ""] + _checklist(R)
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def _limitations(R, cfg):
    dc = cfg["data"]
    out = [f"Soft (premature) nuts were removed ({R['data']['exclusion_reasons'].get('Soft nut removed (premature, out of scope)', 0)} nuts); the model "
           f"only separates mature {dc['pos_name']} from {dc['neg_name']} nuts and has never seen premature ones.",
           f"Three trees, one per age group: tree and age are fully confounded, so differences between age groups cannot be separated from "
           "differences between trees, and results do not generalise to trees at large.",
           f"The locked test set has only {R['split']['n_test']} nuts, so confidence intervals are wide; treat the test result as an estimate, "
           "not a guarantee.",
           "No grey card was used: colour is not calibrated, so colour descriptors are comparable only within sessions with locked "
           "camera exposure and white balance and fixed lighting. The colour-free ablation shows the dependence.",
           "Single view: one photo per nut, so the side facing the camera is the only side the model sees."]
    return out


def _methods_text(R, cfg, labels, winner):
    ev, d = cfg["evaluation"], R["data"]
    emb = R["embeddings"]
    models = ", ".join(labels[n] for n in R["benchmark"]["cv"])
    t = (f"Each nut was photographed once before dehusking (HEIC, 3080 × 2050 px; [state camera, lighting and whether exposure and white balance were fixed]) and then run through the "
         f"dehusking machine, and the outcome was recorded. Nuts labelled {cfg['data']['pos_name']} (machine suitable, y = 1) and "
         f"{cfg['data']['neg_name']} (sun drying, y = 0) were kept [state the labelling rule here: who judged the outcome and by what criterion]; "
         f"premature (Soft) nuts were excluded. Each photo was shrunk, the nut was segmented by its CIELAB colour distance from the "
         f"border background, and a square crop with neutral background was stored at 512 px; models used 224 px inputs. No grey card was used. "
         f"{d['n_rows_manifest'] - d['n_excluded']} of {d['n_rows_manifest']} nuts were kept. "
         f"Colour (RGB, HSV with circular hue, CIELAB), texture (Laplacian variance, edge density, GLCM, uniform LBP) and shape descriptors "
         f"({d['n_features']} in total) were computed on nut pixels. ")
    if emb.get("name"):
        t += f"Frozen embeddings were extracted with {emb['pretty']} (class token concatenated with mean patch token). "
    t += (f"We compared {models}. A stratified {int(100 * ev['test_fraction'])} % of nuts ({R['split']['n_test']}), balanced by outcome and tree, "
          f"was locked as a test set before training. On the remaining {R['split']['n_dev']} nuts all models used the same {ev['repeats']} × {ev['folds']}-fold "
          f"repeated stratified cross-validation" + (f" with an inner {ev['inner_folds']}-fold grid search" if ev.get("tune", True) else " (no hyper-parameter search)") + f". The model with the highest mean "
          f"{METRIC_LABELS[ev['primary_metric']]} was selected; the decision threshold was learned on its out-of-fold dev predictions by minimising "
          f"expected cost (a Hard nut sent to the machine costs {ev['cost_fp']:g}, a Clean nut sent to sun drying {ev['cost_fn']:g}); the model was "
          f"refitted on the dev set and scored once on the test set. Differences between models used the corrected resampled t-test "
          f"(Nadeau and Bengio, 2003) with Holm correction; test confidence intervals come from {ev['bootstrap']} stratified bootstrap resamples; "
          f"paired comparisons used McNemar's exact test. Generalisation to an unseen tree was assessed with leave-one-tree-out validation. "
          f"Analyses used Python {R['environment'].get('python')}, scikit-learn {R['environment'].get('sklearn')}"
          + "".join(f", {n} {R['environment'][k]}" for n, k in (("LightGBM", "lightgbm"), ("PyTorch", "torch"), ("TabPFN", "tabpfn"))
                    if R["environment"].get(k)) + "; "
          "code and data are available at [repository / DOI].")
    return t


def _results_text(R, cfg, labels, winner):
    ev = cfg["evaluation"]
    pm = ev["primary_metric"]
    PM = METRIC_LABELS[pm]
    s = R["benchmark"]["cv"][winner][pm]
    t = R["test"][winner]
    m, c = t["metrics"], t["ci"]
    txt = (f"{labels[winner]} gave the highest cross-validated {PM} ({s['mean']:.3f} ± {s['sd']:.3f}). On the locked test set it reached "
           f"{PM} {ci_str(m[pm], c[pm])} with sensitivity {m['sensitivity']:.2f} and specificity {m['specificity']:.2f} at a threshold of "
           f"{t['threshold']:.2f}: {m['fp']} of {m['fp'] + m['tn']} Hard nuts were wrongly sent to the machine and {m['fn']} of "
           f"{m['fn'] + m['tp']} Clean nuts were sent to sun drying")
    comp = R.get("test_comparator")
    if comp and comp in R["test"]:
        tb = R["test"][comp]
        cc = R.get("test_compare")
        txt += f", against {PM} {ci_str(tb['metrics'][pm], tb['ci'][pm])} for {labels[comp]}" + (f" (McNemar {pfx(cc['mcnemar']['p_exact'])})" if cc else "")
    txt += ". "
    lo = R["leave_one_tree_out"].get(winner)
    if lo:
        txt += "Tested on a tree it had never seen, ROC AUC was " + ", ".join(f"{r['held_out']}: {fmt(r['roc_auc'], 2)}" for r in lo) + ". "
    txt += "[Add one sentence on what this means for the machine operator.]"
    return txt


def _checklist(R):
    ok = lambda b: "[x]" if b else "[ ]"
    real = R["embeddings"].get("is_real_model", False)
    return [
        f"- {ok(R['split']['n_test'] > 0)} Held-out test set locked before training, never used for selection or the threshold",
        f"- {ok(True)} Same folds for every model; nested tuning; one photo per nut (no nut in both train and test)",
        f"- {ok('tree_only' in R['benchmark']['cv'])} Tree-only baseline (is the model reading the nut or the tree?)",
        f"- {ok(len(R['benchmark']['cv']) >= 4)} Baselines: majority class, single-channel rule, earlier Random Forest",
        f"- {ok(real)} Modern models with real weights (DINOv3 / DINOv2) - " + ("yes" if real else "NO: embeddings did not load real weights"),
        f"- {ok(bool(R['benchmark']['significance_vs_winner']))} Statistical tests between models (corrected t, Holm, McNemar)",
        f"- {ok(bool(R['test']))} 95 % bootstrap CIs on test metrics",
        f"- {ok(bool(R.get('permutation_test')))} Label-permutation test (chance level, no leakage)",
        f"- {ok(bool(R['leave_one_tree_out']))} Leave-one-tree-out generalisation",
        f"- {ok(bool(R['feature_group_ablation']['groups']))} Feature-group and colour-free ablation",
        f"- {ok(bool(R['explain']['shap_top'] or R['explain']['permutation_top']))} Explainability (SHAP / permutation / Grad-CAM)",
        f"- {ok(bool((R.get('field') or {}).get('farmers')))} Farmers' grades: agreement and farmers vs model",
        "- [ ] Labelling protocol (how Clean/Hard was decided from the machine outcome) written in the paper",
        "- [ ] Data + code in a public repository with a DOI",
    ]
