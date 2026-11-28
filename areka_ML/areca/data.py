"""Manifest loading, label handling (Clean = 1, Hard = 0, Soft removed) and image discovery.

One row per nut, ONE before-image per nut (any of .heic .jpg .png ...). The after-image, when present,
is used only for quality checks and figures, never as a model input (it would leak the label).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from .fieldwork import COST_COLUMNS, DRYING_COLUMNS, LOCAL_GRADES, MACHINE_COLUMNS, derive, field_qa
from .utils import resolve_path

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".heic", ".heif"}


def _find(root: Path, patterns, **kw) -> Path | None:
    for pat in patterns:
        rel = pat.format(**kw)
        hits = sorted(h for h in glob.glob(str(root / rel)) if Path(h).suffix.lower() in IMAGE_EXT)
        if hits:
            return Path(hits[0])
    return None


def _as_path(root: Path, v) -> Path | None:
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "nan", "None"):
        return None
    p = Path(str(v).strip())
    return p if p.is_absolute() else root / p


def parse_label(v, dc: dict):
    """-> (y, status). y is 1 (Clean), 0 (Hard) or None. status: ok | dropped | invalid | missing."""
    if v is None or pd.isna(v) or str(v).strip() == "":
        return None, "missing"
    s = str(v).strip().lower()
    if s in [x.lower() for x in dc["pos_values"]] or s == dc["pos_name"].lower():
        return 1, "ok"
    if s in [x.lower() for x in dc["neg_values"]] or s == dc["neg_name"].lower():
        return 0, "ok"
    if s in [x.lower() for x in dc["drop_values"]]:
        return None, "dropped"
    return None, "invalid"


def load_manifest(cfg: dict, log) -> tuple[pd.DataFrame, list[dict]]:
    """Return (dataframe, qa_issues). Rows that cannot be used are kept but flagged
    with usable=False and an exclusion_reason (written to qa/excluded_nuts.csv)."""
    dc = cfg["data"]
    stage = dc["stage"]
    manifest = resolve_path(cfg, dc["manifest"])
    root = resolve_path(cfg, dc["image_root"])
    if not manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest}. Create a blank one with:  python run_all.py --template data/manifest.csv")
    df = pd.read_csv(manifest, dtype=str, keep_default_na=True)
    df.columns = [c.strip().lower() for c in df.columns]
    idc, lab = dc["id_column"].lower(), dc["label_column"].lower()
    for need in (idc, lab):
        if need not in df.columns:
            raise ValueError(f"Manifest is missing required column '{need}'")
    df = df.rename(columns={idc: "nut_id", lab: "label_raw"})
    df["nut_id"] = df["nut_id"].astype(str).str.strip()
    df = df[df["nut_id"].notna() & (df["nut_id"] != "") & (df["nut_id"].str.lower() != "nan")].copy()

    parsed = [parse_label(v, dc) for v in df["label_raw"]]
    df["y"] = [p[0] if p[0] is not None else -1 for p in parsed]
    df["label_status"] = [p[1] for p in parsed]
    df["label"] = [dc["pos_name"] if p[0] == 1 else dc["neg_name"] if p[0] == 0 else None for p in parsed]

    for c in ("age_group", "colour", "variety", "garden", "harvest_date", "labeller", "machine_id", "tree_id"):
        if c in df.columns:
            df[c] = [None if pd.isna(v) else str(v).strip() for v in df[c]]
    if "colour" in df.columns:
        df["colour"] = df["colour"].str.lower()
    df = derive(df)

    qa: list[dict] = []
    for c in ("age_group", "colour"):
        if c not in df.columns:
            df[c] = "unknown"
            qa.append({"nut_id": "*", "issue": f"column '{c}' missing - filled with 'unknown'"})
        df[c] = df[c].fillna("unknown")
    tc = dc["tree_column"].lower()
    if tc in df.columns:
        df["tree"] = df[tc].fillna("unknown")
    else:
        df["tree"] = df["age_group"]
        qa.append({"nut_id": "*", "issue": f"no '{tc}' column: tree is taken to be the age group "
                                           "(one tree per age group), so tree and age are the same thing"})

    # image discovery (before image for the model, after image for QA only)
    icol = dc["image_column"].format(stage=stage).lower()
    acol = "after_image"
    paths, apaths = [], []
    for _, r in df.iterrows():
        nid = r["nut_id"]
        p = _as_path(root, r.get(icol)) if icol in df.columns else None
        if p is None:
            p = _find(root, dc["image_patterns"], stage=stage, nut_id=nid)
        paths.append(str(p) if p is not None else None)
        ap = _as_path(root, r.get(acol)) if acol in df.columns else None
        if ap is None:
            ap = _find(root, ["after/{nut_id}.*", "after/{nut_id}_*.*"], nut_id=nid)
        apaths.append(str(ap) if ap is not None else None)
    df["image_path"], df["after_path"] = paths, apaths

    reason = []
    seen = set()
    for nid, st, p in zip(df["nut_id"], df["label_status"], df["image_path"]):
        if nid in seen:
            reason.append("duplicate nut_id")
        elif st == "dropped":
            reason.append("Soft nut removed (premature, out of scope)")
        elif st != "ok":
            reason.append(f"label {st}")
        elif p is None:
            reason.append("no image found")
        elif not Path(p).exists():
            reason.append("image path does not exist")
        else:
            reason.append(None)
        seen.add(nid)
    df["exclusion_reason"] = reason
    for nid, rsn in df.loc[df["exclusion_reason"].notna(), ["nut_id", "exclusion_reason"]].itertuples(index=False):
        qa.append({"nut_id": nid, "issue": rsn})
    qa += field_qa(df)
    df["usable"] = df["exclusion_reason"].isna()
    n_soft = int((df["label_status"] == "dropped").sum())
    log.info(f"Manifest: {len(df)} rows -> {int(df['usable'].sum())} usable "
             f"({int((df['y'] == 1).sum())} {dc['pos_name']}, {int((df['y'] == 0).sum())} {dc['neg_name']} among labelled), "
             f"{n_soft} Soft removed")
    return df.reset_index(drop=True), qa


def strata_labels(df: pd.DataFrame, columns: list[str], min_count: int) -> np.ndarray:
    """Combine strata columns into one label; fall back to fewer columns if a stratum is too small."""
    cols = [c for c in columns if c in df.columns]
    while cols:
        s = df[cols].astype(str).agg("|".join, axis=1).to_numpy()
        _, counts = np.unique(s, return_counts=True)
        if counts.min() >= min_count:
            return s
        cols = cols[:-1]
    return df["y"].astype(str).to_numpy()


def check_data(cfg: dict, log) -> dict:
    """What `--check-data` prints: counts, class ratio per tree, images found. No model is run."""
    df, qa = load_manifest(cfg, log)
    dc = cfg["data"]
    lab = df[df["label_status"].isin(["ok", "dropped"])]
    print("\n=== Raw labels (before any removal) ===")
    print(df["label_raw"].fillna("<empty>").value_counts().to_string())
    print(f"\n=== Usable nuts: {int(df['usable'].sum())} of {len(df)} ===")
    u = df[df["usable"]]
    if len(u):
        t = pd.crosstab(u["tree"], u["label"], margins=True)
        print(t.to_string())
        ratio = (u["y"] == 1).mean()
        print(f"\n{dc['pos_name']} (Yes, machine) share overall: {ratio:.1%}   |   {dc['neg_name']} (No, sun drying): {1 - ratio:.1%}")
        print("\nShare of Clean per tree:")
        print((u.groupby("tree")["y"].mean().round(3)).to_string())
    ex = df[~df["usable"]]
    if len(ex):
        print("\n=== Excluded ===")
        print(ex["exclusion_reason"].value_counts().to_string())
    n_img = int(df["image_path"].notna().sum())
    n_aft = int(df["after_path"].notna().sum())
    print(f"\nBefore images found: {n_img}/{len(df)}   after images found: {n_aft}/{len(df)}")
    if n_img:
        from .imaging import read_image
        for p in [x for x in df["image_path"].dropna()][:3]:
            im = read_image(p)
            print(f"  e.g. {Path(p).name}: {im.shape[1]}x{im.shape[0]} px after loading")
    if qa:
        pd.DataFrame(qa).to_csv(resolve_path(cfg, dc["manifest"]).parent / "manifest_issues.csv", index=False)
        print(f"\n{len(qa)} issues written to manifest_issues.csv next to the manifest.")
    return {"n_rows": len(df), "n_usable": int(df["usable"].sum())}


def manifest_template(path: Path, n_rows: int = 5) -> None:
    cols = ["nut_id", "label", "farmer1_grade", "farmer2_grade", "farmer3_grade", "age_group", "tree_id", "colour",
            "variety", "garden", "harvest_date", "hours_since_harvest", "machine_id",
            "before_image", "after_image",
            "height_before_mm", "width_before_mm", "circumference_mm", "height_after_mm", "width_after_mm",
            "whole_nut_weight_g", "husk_weight_g", "kernel_weight_g", "husk_dry_g", "kernel_dry_g",
            "moisture_pct", "husk_removed_pct", "breakage", "local_grade", "labeller", "notes"]
    rows = []
    for i in range(1, n_rows + 1):
        r = {c: "" for c in cols}
        r.update({"nut_id": f"N{i:03d}", "age_group": "16-25", "tree_id": "T2", "colour": "yellow",
                  "variety": "", "machine_id": "M1", "before_image": f"before/N{i:03d}.heic",
                  "after_image": f"after/N{i:03d}.heic"})
        rows.append(r)
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    folder = path.parent
    pd.DataFrame([{"nut_id": "N001", "part": p, "day": d, "weight_g": ""} for p in ("husk", "kernel") for d in (0, 1, 2, 3, 5, 7)],
                 columns=DRYING_COLUMNS).to_csv(folder / "drying_log_template.csv", index=False)
    pd.DataFrame([{"machine_id": "M1", **{c: "" for c in MACHINE_COLUMNS[1:]}}], columns=MACHINE_COLUMNS
                 ).to_csv(folder / "machine_settings_template.csv", index=False)
    pd.DataFrame([{"route": r, **{c: "" for c in COST_COLUMNS[1:]}} for r in
                  ("manual_peeling", "machine", "sun_drying")], columns=COST_COLUMNS
                 ).to_csv(folder / "processing_costs_template.csv", index=False)
    pd.DataFrame(LOCAL_GRADES, columns=["grade", "kannada", "meaning"]).to_csv(folder / "local_grades.csv", index=False)
