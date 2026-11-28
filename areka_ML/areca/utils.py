"""Config loading, logging, seeding, hashing and small helpers."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# --------------------------------------------------------------------------
# Defaults. Every key the code reads lives here, so a minimal config.yaml works.
# Label convention used everywhere: y = 1  ->  Clean (machine suitable, "Yes")
#                                   y = 0  ->  Hard  (sun drying,       "No")
# --------------------------------------------------------------------------
DEFAULTS: dict = {
    "run_name": "areca_binary",
    "seed": 42,
    "n_jobs": 2,
    "output_dir": "outputs",
    "data": {
        "manifest": "data/manifest.csv",
        "image_root": "data/images",
        "stage": "before",                      # the model only ever sees the BEFORE photo
        "image_column": "before_image",
        "image_patterns": ["{stage}/{nut_id}.*", "{stage}/{nut_id}_*.*", "{nut_id}.*", "{stage}/*{nut_id}.*"],
        "id_column": "nut_id",
        "label_column": "label",
        "pos_name": "Clean",                    # y = 1, machine suitable
        "neg_name": "Hard",                     # y = 0, sun drying
        "pos_values": ["clean", "yes", "y", "1", "true", "suitable", "machine"],
        "neg_values": ["hard", "no", "n", "0", "false", "unsuitable", "sun", "sun drying"],
        "drop_values": ["soft"],                # premature nuts: removed, logged, never trained on
        "tree_column": "tree_id",               # falls back to age_group when the column is absent
        "strata_columns": ["label", "tree"],
        "age_groups": ["6-15", "16-25", "26-35"],
        "colours": ["green", "yellow", "orange", "red"],
        "drying_log": "drying_log.csv",         # optional, next to the manifest
        "machine_settings": "machine_settings.csv",
        "processing_costs": "processing_costs.csv",
    },
    "preprocess": {
        "max_side": 1600,                       # the 3080x2050 photo is shrunk to this for segmentation
        "crop_size": 512,                       # cached nut crops are 512 x 512; models resize to 224 or 512
        "margin": 0.06,
        "white_balance": {"method": "none", "max_gain": 2.0},   # none | grayworld | background
        "segment": {"method": "auto",           # auto (colour distance, then HSV) | delta_e | hsv
                    "border_frac": 0.06, "min_delta_e": 14.0, "max_delta_e": 60.0,
                    "morph_kernel": 7, "min_area_frac": 0.01, "max_area_frac": 0.80,
                    "reject_border": True, "erode_px": 4,
                    "hsv_lower": [0, 40, 40], "hsv_upper": [179, 255, 255]},
        "on_fail": "exclude",                   # exclude | center_crop
        "qa_images": 24,
    },
    "features": {
        "groups": ["rgb", "hsv", "lab", "texture", "shape"],
        "use_caliper": False,                   # add height/width/circumference (mm) as inputs?
        "mm_per_px": None,
    },
    "embeddings": {
        "backbones": ["dinov3_vitb16", "dinov2_base", "timm_convnext_tiny"],
        "allow_random_fallback": False,         # smoke tests only, never for the paper
        "image_size": 224,
        "batch_size": 16,
        "device": "auto",
        "cache_dir": "cache",
    },
    "models": ["tree_only", "majority", "colour_rule", "logreg_handcrafted", "rf_handcrafted",
               "lgbm_handcrafted", "tabpfn_handcrafted", "dino_linear", "dino_fusion", "cnn_finetune"],
    "evaluation": {
        "test_fraction": 0.20,
        "locked_split_file": None,              # default: next to the manifest
        "folds": 5,
        "repeats": 10,
        "primary_metric": "roc_auc",
        "selection": "best_mean",               # best_mean | one_se
        "exclude_from_selection": ["majority", "tree_only"],
        "baseline_model": "rf_handcrafted",     # the earlier paper's method, always reported on test
        "tune": True,
        "inner_folds": 3,
        "bootstrap": 2000,
        "test_report": "winner_and_baseline",   # winner_and_baseline | all
        "alpha": 0.05,
        "cost_fp": 2.0,                         # cost of sending a HARD nut into the machine (breakage, jam)
        "cost_fn": 1.0,                         # cost of sun-drying a nut the machine could have handled
        "threshold_policy": "min_cost",         # min_cost | youden | fixed
        "fixed_threshold": 0.5,
    },
    "analyses": {
        "feature_group_ablation": True,
        "colour_free_ablation": True,
        "resolution_ablation": [224, 512],      # DINO linear probe at these input sizes ([] = off)
        "learning_curve": [40, 80, 120, 160],
        "leave_one_tree_out": True,
        "tree_shortcut_check": True,
        "physical": True,
        "regression": True,
        "explain": True,
        "permutation_test": 100,
        "farmers": True,
    },
    "cnn": {
        "enabled": "auto",                      # auto = only when a GPU / Apple MPS is present
        "arch": "efficientnet_b0",
        "pretrained": True,
        "allow_random_init": False,
        "epochs": 15,
        "batch_size": 16,
        "lr": 3.0e-4,
        "weight_decay": 1.0e-4,
        "repeats": 1,                           # CNN on the first CV repeat only (5 folds)
        "image_size": 224,
        "gradcam_examples": 4,
    },
    "physical": {
        "moisture_column": "moisture_pct",
        "thickness_column": "husk_thickness_mm",
        "clean_window_threshold": 0.5,
        "bootstrap": 500,
    },
    "report": {"formats": ["pdf", "png"], "dpi": 300},
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | None, overrides: dict | None = None) -> dict:
    user = {}
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
    cfg = deep_merge(DEFAULTS, user)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["_config_path"] = str(Path(path).resolve()) if path else None
    cfg["_base_dir"] = str(Path(path).resolve().parent) if path else os.getcwd()
    return cfg


def resolve_path(cfg: dict, p) -> Path | None:
    if p is None:
        return None
    p = Path(p)
    return (p if p.is_absolute() else Path(cfg["_base_dir"]) / p).resolve()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


_LOGGER = None


def get_logger(out_dir: Path | None = None) -> logging.Logger:
    global _LOGGER
    if _LOGGER is not None and out_dir is None:
        return _LOGGER
    log = logging.getLogger("areca")
    log.setLevel(logging.INFO)
    log.propagate = False
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
        log.addHandler(h)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for h in list(log.handlers):
            if isinstance(h, logging.FileHandler):
                log.removeHandler(h)
        fh = logging.FileHandler(out_dir / "run.log", mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
        log.addHandler(fh)
    _LOGGER = log
    return log


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def lap(self) -> float:
        t = time.time() - self.t0
        self.t0 = time.time()
        return t


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def dump_json(obj, path: Path) -> None:
    def clean(x):
        if isinstance(x, (float, np.floating)) and not np.isfinite(x):
            return None
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(clean(obj), fh, indent=2, cls=NpEncoder)


def fmt(x, nd: int = 3) -> str:
    try:
        if x is None or not np.isfinite(float(x)):
            return "--"
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def fmt_p(p) -> str:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "--"
    if not np.isfinite(p):
        return "--"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def pfx(p) -> str:
    """'p < 0.001' or 'p = 0.034' for running text."""
    s = fmt_p(p)
    return f"p {s[0]} {s[1:]}" if s.startswith("<") else f"p = {s}"
