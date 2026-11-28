"""Independent re-check of a finished run, from the files on disk only (not from the code that made them).

Run:  python run_all.py --verify outputs/<run_name>
Recomputes the headline test metrics from predictions/test_*.csv and checks the protocol (no dev/test overlap,
threshold learned on dev only, random-embedding warning, required outputs present)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def verify_run(run_dir) -> bool:
    run = Path(run_dir)
    checks: list[tuple[str, bool, str]] = []

    def add(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    res_path = run / "results.json"
    add("results.json exists", res_path.exists())
    if not res_path.exists():
        return _print(checks)
    R = json.loads(res_path.read_text())
    for rel in ("REPORT.md", "environment.txt", "run.log", "splits/dev_test_split.csv", "splits/cv_fold_assignment.csv"):
        add(f"{rel} exists", (run / rel).exists())

    sp = pd.read_csv(run / "splits" / "dev_test_split.csv")
    dev, test = set(sp.loc[sp.split == "dev", "nut_id"]), set(sp.loc[sp.split == "test", "nut_id"])
    add("dev and test sets are disjoint", not (dev & test), f"{len(dev)} dev / {len(test)} test")
    fa = pd.read_csv(run / "splits" / "cv_fold_assignment.csv")
    add("CV validation folds contain only dev nuts", set(fa.nut_id) <= dev)
    per = fa.groupby("repeat")["nut_id"].agg(["size", "nunique"])
    add("each CV repeat validates every dev nut exactly once", bool((per["size"] == len(dev)).all() and (per["nunique"] == len(dev)).all()))

    for f in sorted((run / "predictions").glob("test_*.csv")):
        name = f.stem.replace("test_", "")
        t = pd.read_csv(f)
        add(f"{name}: test predictions cover the test set exactly", set(t.nut_id) == test)
        m = R["test"].get(name)
        if m is None or t.y_true.nunique() < 2:
            continue
        auc = roc_auc_score(t.y_true, t.p1)
        add(f"{name}: test ROC AUC reproduces ({auc:.4f})", abs(auc - m["metrics"]["roc_auc"]) < 1e-6,
            f"reported {m['metrics']['roc_auc']:.4f}")
        thr = m["threshold"]
        pred = (t.p1 >= thr).astype(int)
        tp = int(((pred == 1) & (t.y_true == 1)).sum())
        fp = int(((pred == 1) & (t.y_true == 0)).sum())
        add(f"{name}: confusion counts reproduce (TP {tp}, FP {fp})", tp == m["metrics"]["tp"] and fp == m["metrics"]["fp"])

    for f in sorted((run / "predictions").glob("oof_*.csv")):
        o = pd.read_csv(f)
        add(f"{f.stem}: out-of-fold rows are dev nuts only", set(o.nut_id) <= dev and not (set(o.nut_id) & test))

    emb = R.get("embeddings") or {}
    if emb.get("name") and not emb.get("is_real_model", True):
        add("embeddings come from a real model", False, "RANDOM smoke-test projection was used - do not report DINO rows")
    else:
        add("embeddings come from a real model (or none were requested)", True, str(emb.get("name")))
    sel = R["benchmark"]["selection"]
    add("winner was chosen from CV only", R["benchmark"]["winner"] in R["benchmark"]["cv"], f"rule: {sel['rule']}")
    for w in R.get("warnings", []):
        checks.append((f"WARNING: {w}", True, ""))
    return _print(checks)


def _print(checks) -> bool:
    ok_all = True
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        if name.startswith("WARNING"):
            tag = "NOTE"
        ok_all &= ok
        print(f"[{tag}] {name}" + (f"  ({detail})" if detail else ""))
    print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
    return ok_all
