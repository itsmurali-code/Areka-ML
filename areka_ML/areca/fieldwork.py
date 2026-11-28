"""Field data: caliper sizes, weights, sun-drying log, farmer grades, machine settings and processing costs.

Files (all optional except the manifest):
  manifest.csv             one row per nut (sizes, weights, farmer grades)
  drying_log.csv           long format: nut_id, part, day, weight_g   (part = husk | kernel | whole)
  machine_settings.csv     one row per machine / session
  processing_costs.csv     one row per processing route
  local_grades.csv         the local trade-grade names (reference list)

Moisture conventions
  wet basis  m  = (W - Wd) / W  x 100       (what growers and the paper quote)
  dry basis  X  = (W - Wd) / Wd             (used for drying kinetics)
  Lewis (Newton) thin-layer model: MR = X_t / X_0 = exp(-k t), equilibrium moisture ~0 for open sun drying.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FIELD_NUMERIC = [
    "height_before_mm", "width_before_mm", "circumference_mm", "height_after_mm", "width_after_mm",
    "whole_nut_weight_g", "husk_weight_g", "kernel_weight_g", "husk_dry_g", "kernel_dry_g",
    "moisture_pct", "husk_thickness_mm", "husk_removed_pct", "breakage", "hours_since_harvest",
]
FARMER_COLUMNS = ["farmer1_grade", "farmer2_grade", "farmer3_grade"]
GRADES = ["Clean", "Soft", "Hard"]


# ---------------------------------------------------------------- derivations
def _norm_grade(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
        return None
    s = str(v).strip().lower()
    for g in GRADES:
        if s == g.lower() or s == g.lower()[0]:
            return g
    return None


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Fill thickness / moisture / size columns from the raw caliper and weight readings."""
    d = df
    for c in FIELD_NUMERIC:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    if "moisture_pct" not in d.columns:
        d["moisture_pct"] = np.nan
    if {"husk_weight_g", "husk_dry_g"} <= set(d.columns):
        wb = (d["husk_weight_g"] - d["husk_dry_g"]) / d["husk_weight_g"] * 100.0
        d["moisture_pct"] = d["moisture_pct"].fillna(wb)
    if "husk_thickness_mm" not in d.columns:
        d["husk_thickness_mm"] = np.nan
    if {"width_before_mm", "width_after_mm"} <= set(d.columns):
        side = (d["width_before_mm"] - d["width_after_mm"]) / 2.0
        d["husk_thickness_side_mm"] = side
        d["husk_thickness_mm"] = d["husk_thickness_mm"].fillna(side)
    if {"height_before_mm", "height_after_mm"} <= set(d.columns):
        d["husk_thickness_end_mm"] = (d["height_before_mm"] - d["height_after_mm"]) / 2.0
    if {"height_before_mm", "width_before_mm"} <= set(d.columns):
        d["nut_aspect_ratio"] = d["height_before_mm"] / d["width_before_mm"]
        d["nut_volume_cm3"] = np.pi / 6.0 * d["height_before_mm"] * d["width_before_mm"] ** 2 / 1000.0
    if {"circumference_mm", "width_before_mm"} <= set(d.columns):
        d["circumference_check"] = d["circumference_mm"] / (np.pi * d["width_before_mm"])
    if {"husk_weight_g", "whole_nut_weight_g"} <= set(d.columns):
        d["husk_fraction_pct"] = d["husk_weight_g"] / d["whole_nut_weight_g"] * 100.0
    if {"kernel_weight_g", "kernel_dry_g"} <= set(d.columns):
        d["kernel_moisture_pct"] = (d["kernel_weight_g"] - d["kernel_dry_g"]) / d["kernel_weight_g"] * 100.0
    for c in FARMER_COLUMNS:
        if c in d.columns:
            d[c] = [_norm_grade(v) for v in d[c]]
    return d


def field_qa(d: pd.DataFrame) -> list[dict]:
    """Flag readings that are physically impossible - usually a typing slip."""
    out = []
    chk = [("width_after_mm", "width_before_mm", "kernel wider than whole nut"),
           ("height_after_mm", "height_before_mm", "kernel taller than whole nut"),
           ("husk_weight_g", "whole_nut_weight_g", "husk heavier than whole nut"),
           ("husk_dry_g", "husk_weight_g", "dry husk heavier than fresh husk"),
           ("kernel_dry_g", "kernel_weight_g", "dry kernel heavier than fresh kernel")]
    for small, big, msg in chk:
        if {small, big} <= set(d.columns):
            bad = d[small].notna() & d[big].notna() & (d[small] > d[big])
            out += [{"nut_id": n, "issue": msg} for n in d.loc[bad, "nut_id"]]
    if "circumference_check" in d.columns:
        bad = d["circumference_check"].notna() & ~d["circumference_check"].between(0.85, 1.25)
        out += [{"nut_id": n, "issue": "circumference does not match width (check reading)"} for n in d.loc[bad, "nut_id"]]
    if d["moisture_pct"].notna().any():
        bad = d["moisture_pct"].notna() & ~d["moisture_pct"].between(5, 95)
        out += [{"nut_id": n, "issue": "moisture outside 5-95 % (check entry)"} for n in d.loc[bad, "nut_id"]]
    if d["husk_thickness_mm"].notna().any():
        bad = d["husk_thickness_mm"].notna() & ~d["husk_thickness_mm"].between(0.5, 30)
        out += [{"nut_id": n, "issue": "husk thickness outside 0.5-30 mm (check entry)"} for n in d.loc[bad, "nut_id"]]
    return out


# ---------------------------------------------------------------- farmer agreement
def fleiss_kappa(ratings: np.ndarray, n_cat: int) -> float:
    """ratings: n_items x n_raters integer codes (no missing)."""
    n, r = ratings.shape
    counts = np.stack([(ratings == k).sum(1) for k in range(n_cat)], axis=1).astype(float)
    p_j = counts.sum(0) / (n * r)
    P_i = ((counts ** 2).sum(1) - r) / (r * (r - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return float((P_bar - P_e) / (1 - P_e)) if P_e < 1 else np.nan


def farmer_agreement(used: pd.DataFrame, test_idx, test_p1, test_thr, model_label, seed=0, boots=1000):
    """Farmers' visual grades (Clean / Soft / Hard) against the machine outcome and against the model.
    A farmer 'says Yes' (send to machine) only when he grades Clean."""
    from sklearn.metrics import cohen_kappa_score
    from .stats import bootstrap_metrics, compute_metrics, mcnemar_exact
    cols = [c for c in FARMER_COLUMNS if c in used.columns and used[c].notna().any()]
    if len(cols) < 2:
        return None
    code = {g: i for i, g in enumerate(GRADES)}
    R = used[cols].apply(lambda s: s.map(code))
    full = R.dropna()
    out = {"n_raters": len(cols), "n_nuts_all_graded": int(len(full))}
    out["fleiss_kappa_3grade"] = fleiss_kappa(full.to_numpy(int), 3) if len(full) >= 10 else np.nan
    yes = (used[cols] == "Clean").astype(float).where(used[cols].notna())
    ybin = yes.dropna()
    out["fleiss_kappa_yes_no"] = fleiss_kappa(ybin.to_numpy(int), 2) if len(ybin) >= 10 else np.nan
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            m = R[cols[i]].notna() & R[cols[j]].notna()
            if m.sum() >= 10:
                pairs.append({"pair": f"{cols[i]} vs {cols[j]}", "n": int(m.sum()),
                              "cohen_kappa": float(cohen_kappa_score(R.loc[m, cols[i]], R.loc[m, cols[j]])),
                              "agreement": float((R.loc[m, cols[i]] == R.loc[m, cols[j]]).mean())})
    out["pairwise"] = pairs
    n_rated = yes.notna().sum(axis=1)
    maj = pd.Series(np.where(n_rated > 0, (yes.sum(axis=1) > n_rated / 2).astype(float), np.nan), index=used.index)
    y = used["y"].to_numpy()
    rows = []
    for c in cols + ["majority"]:
        g = (yes[c] if c != "majority" else maj).to_numpy(float)
        m = np.isfinite(g)
        if m.sum() < 5:
            continue
        mm = compute_metrics(y[m], g[m], 0.5)
        rows.append({"grader": c, "n": int(m.sum()), "accuracy": mm["accuracy"], "balanced_accuracy": mm["balanced_accuracy"],
                     "sensitivity": mm["sensitivity"], "specificity": mm["specificity"],
                     "kappa_vs_machine": mm["kappa"]})
    out["graders"] = rows
    yt = y[test_idx]
    gt = maj.to_numpy(float)[test_idx]
    m = np.isfinite(gt)
    cmp_ = None
    if m.sum() >= 10 and test_p1 is not None:
        pm = (np.asarray(test_p1) >= test_thr).astype(int)
        keys = ("accuracy", "balanced_accuracy", "sensitivity", "specificity")
        mf = compute_metrics(yt[m], gt[m], 0.5)
        mm = compute_metrics(yt[m], np.asarray(test_p1)[m], test_thr)
        cf = bootstrap_metrics(yt[m], gt[m], 0.5, boots, seed, keys=keys)
        cm = bootstrap_metrics(yt[m], np.asarray(test_p1)[m], test_thr, boots, seed, keys=keys)
        cmp_ = {"n": int(m.sum()), "model": model_label,
                "farmers": {k: mf[k] for k in keys}, "farmers_ci": cf,
                "model_metrics": {k: mm[k] for k in keys}, "model_ci": cm,
                "mcnemar_model_vs_farmers": mcnemar_exact(pm[m] == yt[m], gt[m].astype(int) == yt[m])}
    out["test_vs_model"] = cmp_
    return out


# ---------------------------------------------------------------- sun drying
def load_drying(path, used: pd.DataFrame):
    if path is None or not path.exists():
        return None
    log = pd.read_csv(path, dtype={"nut_id": str})
    log.columns = [c.strip().lower() for c in log.columns]
    need = {"nut_id", "part", "day", "weight_g"}
    if not need <= set(log.columns):
        raise ValueError(f"{path.name} needs columns {sorted(need)}")
    log["part"] = log["part"].astype(str).str.strip().str.lower()
    log["day"] = pd.to_numeric(log["day"], errors="coerce")
    log["weight_g"] = pd.to_numeric(log["weight_g"], errors="coerce")
    log = log.dropna(subset=["day", "weight_g"])
    log = log[log["nut_id"].isin(set(used["nut_id"]))]
    return log if len(log) else None


def drying_kinetics(log: pd.DataFrame | None, used: pd.DataFrame, by: str = "colour", order=None):
    """Weight-loss and moisture curves per part, Lewis drying constant k per group."""
    if log is None or log.empty:
        return None
    meta = used.set_index("nut_id")
    res = {"curves": [], "fits": []}
    for part in sorted(log["part"].unique()):
        L = log[log["part"] == part].copy()
        w0 = L[L["day"] == 0].set_index("nut_id")["weight_g"]
        fresh_col = {"husk": "husk_weight_g", "kernel": "kernel_weight_g", "whole": "whole_nut_weight_g"}.get(part)
        if fresh_col and fresh_col in meta.columns:
            w0 = w0.combine_first(meta[fresh_col].dropna())
        dry_col = {"husk": "husk_dry_g", "kernel": "kernel_dry_g"}.get(part)
        wd = meta[dry_col] if dry_col and dry_col in meta.columns else None
        L["w0"] = L["nut_id"].map(w0)
        L["loss_pct"] = (L["w0"] - L["weight_g"]) / L["w0"] * 100.0
        if wd is not None:
            L["wd"] = L["nut_id"].map(wd)
            L["moisture_wb_pct"] = (L["weight_g"] - L["wd"]) / L["weight_g"] * 100.0
            L["X"] = (L["weight_g"] - L["wd"]) / L["wd"]
        L[by] = L["nut_id"].map(meta[by])
        groups = [g for g in (order or []) if g in set(L[by])] + sorted(set(L[by].dropna()) - set(order or []))
        for g in groups:
            G = L[L[by] == g]
            for day, D in G.groupby("day"):
                res["curves"].append({
                    "part": part, by: g, "day": day, "n": len(D), "loss_pct_mean": D["loss_pct"].mean(),
                    "loss_pct_se": D["loss_pct"].std(ddof=1) / np.sqrt(len(D)) if len(D) > 1 else 0,
                    "moisture_mean": D["moisture_wb_pct"].mean() if "moisture_wb_pct" in D else np.nan,
                    "moisture_se": (D["moisture_wb_pct"].std(ddof=1) / np.sqrt(len(D))) if "moisture_wb_pct" in D and len(D) > 1 else np.nan})
            if "X" in G.columns:
                x0 = G[G["day"] == 0].set_index("nut_id")["X"]
                if x0.empty and wd is not None and fresh_col in meta.columns:
                    x0 = ((meta[fresh_col] - wd) / wd).reindex(G["nut_id"].unique())
                H = G[G["day"] > 0].copy()
                H["MR"] = H["X"] / H["nut_id"].map(x0)
                H = H[(H["MR"] > 0.005) & (H["MR"] < 1.5) & np.isfinite(H["MR"])]
                if len(H) >= 5:
                    t, lmr = H["day"].to_numpy(float), np.log(H["MR"].to_numpy(float))
                    k = -float((t * lmr).sum() / (t * t).sum())        # least squares through the origin
                    ss = ((lmr - (-k * t)) ** 2).sum()
                    r2 = 1 - ss / max(((lmr - lmr.mean()) ** 2).sum(), 1e-12)
                    x0g = float(np.nanmedian(x0.to_numpy(float))) if len(x0) else np.nan
                    res["fits"].append({"part": part, by: g, "n_points": int(len(H)), "k_per_day": k,
                                        "half_life_days": np.log(2) / k if k > 0 else np.nan, "r2_log": float(r2),
                                        "median_X0": x0g,
                                        "median_m0_wb_pct": 100 * x0g / (1 + x0g) if np.isfinite(x0g) else np.nan})
    res["curves"] = pd.DataFrame(res["curves"])
    res["fits"] = pd.DataFrame(res["fits"])
    res["by"] = by
    return res


def days_to_window(fits: pd.DataFrame, window_hi_wb: float, part: str = "husk", by: str = "colour"):
    """Days of sun drying for the median nut of each group to fall from its starting husk
    moisture to the upper edge of the clean-dehusking window (Lewis model)."""
    if fits is None or fits.empty or window_hi_wb is None or not np.isfinite(window_hi_wb):
        return pd.DataFrame()
    xs = window_hi_wb / (100 - window_hi_wb)
    rows = []
    for r in fits[fits["part"] == part].to_dict("records"):
        x0, k = r["median_X0"], r["k_per_day"]
        if not (np.isfinite(x0) and k > 0):
            continue
        t = np.log(x0 / xs) / k if x0 > xs else 0.0
        rows.append({by: r[by], "start_moisture_wb_pct": r["median_m0_wb_pct"], "k_per_day": k,
                     "target_moisture_wb_pct": window_hi_wb, "days_needed": t})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- machine + costs
MACHINE_COLUMNS = ["machine_id", "motor_rating_kw", "motor_rpm", "drum_diameter_mm", "drum_rpm", "tooth_width_mm",
                   "cup_angle_deg", "n_cups", "feed_rate_kg_per_h", "notes"]
COST_COLUMNS = ["route", "fresh_kg_processed", "labour_hours", "labour_rate_inr_per_hour", "electricity_kwh",
                "tariff_inr_per_kwh", "other_cost_inr", "dry_output_kg", "local_grade", "market_price_inr_per_kg", "notes"]
DRYING_COLUMNS = ["nut_id", "part", "day", "weight_g"]


def machine_table(path):
    if path is None or not path.exists():
        return None
    m = pd.read_csv(path)
    m.columns = [c.strip().lower() for c in m.columns]
    m = m.dropna(how="all", subset=[c for c in m.columns if c != "machine_id"])
    if m.empty:
        return None
    if {"drum_diameter_mm", "drum_rpm"} <= set(m.columns):
        m["drum_tip_speed_m_s"] = np.pi * pd.to_numeric(m["drum_diameter_mm"], errors="coerce") / 1000.0 \
            * pd.to_numeric(m["drum_rpm"], errors="coerce") / 60.0
    return m


def cost_table(path):
    """Cost and return per 100 kg of fresh nuts for each processing route."""
    if path is None or not path.exists():
        return None
    c = pd.read_csv(path)
    c.columns = [x.strip().lower() for x in c.columns]
    num = [x for x in COST_COLUMNS if x not in ("route", "local_grade", "notes")]
    for x in num:
        c[x] = pd.to_numeric(c[x], errors="coerce") if x in c.columns else np.nan
    c = c[c["fresh_kg_processed"].notna() & (c["fresh_kg_processed"] > 0)].copy()
    if c.empty:
        return None
    c = c.fillna({x: 0.0 for x in num if x != "fresh_kg_processed"})
    f = c["fresh_kg_processed"]
    c["labour_inr_per_100kg"] = c["labour_hours"] * c["labour_rate_inr_per_hour"] / f * 100
    c["electricity_inr_per_100kg"] = c["electricity_kwh"] * c["tariff_inr_per_kwh"] / f * 100
    c["other_inr_per_100kg"] = c["other_cost_inr"] / f * 100
    c["cost_inr_per_100kg"] = c[["labour_inr_per_100kg", "electricity_inr_per_100kg", "other_inr_per_100kg"]].sum(axis=1)
    c["dry_yield_pct"] = c["dry_output_kg"] / f * 100
    c["revenue_inr_per_100kg"] = c["dry_output_kg"] / f * 100 * c["market_price_inr_per_kg"]
    c["net_inr_per_100kg"] = c["revenue_inr_per_100kg"] - c["cost_inr_per_100kg"]
    return c


LOCAL_GRADES = [
    # name, Kannada, what it is (as listed by APMC / growers; confirm locally)
    ("Hasi adike", "ಹಸಿ ಅಡಿಕೆ", "fresh nut with husk, as picked"),
    ("Saraku", "ಸರಕು", "red (boiled) grade, highest price at Shivamogga APMC"),
    ("Bette", "ಬೆಟ್ಟೆ", "red (boiled) grade"),
    ("Rashi", "ರಾಶಿ", "red (boiled) main bulk grade"),
    ("Gorabalu", "ಗೊರಬಲು", "lower-priced grade"),
    ("Kempugotu", "ಕೆಂಪುಗೋಟು", "red grade, lower price"),
    ("Sippegotu", "ಸಿಪ್ಪೆಗೋಟು", "dried with husk on, lowest price"),
    ("Chali", "ಚಾಲಿ", "white grade: ripe nuts sun-dried with husk, then dehusked"),
    ("Bilegotu", "ಬಿಳೆಗೋಟು", "white grade, lower price"),
]
