"""Synthetic data for smoke tests ONLY. Nothing produced from it is a result about areca nuts.

Makes: before/after JPEGs of one ellipse 'nut' per image, a manifest with field columns, farmer grades,
a drying log, machine settings and processing costs - so every code path of the pipeline can be exercised."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TREES = [("T1", "6-15", 8), ("T2", "16-25", 0), ("T3", "26-35", -8)]     # tree, age group, brightness shift


def _nut_image(rng, kind, shift, size=(480, 640)):
    h, w = size
    bg = np.array([196, 200, 204], float) + shift + rng.normal(0, 1.5, 3)          # BGR, light grey sheet
    img = np.ones((h, w, 3), float) * bg
    img += rng.normal(0, 2.0, img.shape)
    # nut colour: Clean greener, Hard more yellow / brown, Soft pale small green
    if kind == "clean":
        col = np.array([68, 148, 100]) + rng.normal(0, 18, 3)           # BGR
    elif kind == "hard":
        col = np.array([62, 142, 118]) + rng.normal(0, 18, 3)
    else:
        col = np.array([110, 170, 120]) + rng.normal(0, 10, 3)
    ax = rng.uniform(95, 125) * (0.75 if kind == "soft" else 1.0)
    ay = ax * rng.uniform(0.82, 1.0)
    cx, cy = w / 2 + rng.uniform(-30, 30), h / 2 + rng.uniform(-20, 20)
    yy, xx = np.mgrid[0:h, 0:w]
    ang = rng.uniform(0, np.pi)
    xr = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
    yr = -(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)
    d = (xr / ax) ** 2 + (yr / ay) ** 2
    mask = d <= 1.0
    shade = 1.0 - 0.25 * np.clip(d, 0, 1) + 0.08 * (xr / ax)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3) * 18
    if kind == "hard":
        tex *= 1.1
    nut = col[None, None, :] * shade[..., None] + tex[..., None] + shift * 0.5
    img[mask] = nut[mask]
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_synthetic(out_dir, n: int = 120, seed: int = 0, share_clean: float = 0.60, share_soft: float = 0.10):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    for sub in ("images/before", "images/after"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows, drying = [], []
    colours = ["green", "yellow", "orange", "red"]
    for i in range(n):
        tree, age, shift = TREES[i % 3]
        u = rng.random()
        kind = "soft" if u < share_soft else "clean" if u < share_soft + (1 - share_soft) * share_clean else "hard"
        nid = f"S{i + 1:03d}"
        cv2.imwrite(str(out / "images/before" / f"{nid}.jpg"), _nut_image(rng, kind, shift))
        cv2.imwrite(str(out / "images/after" / f"{nid}.jpg"), _nut_image(rng, "soft", shift))
        if kind == "clean":
            moist, thick = rng.normal(58, 5), rng.normal(4.0, 0.6)
        elif kind == "hard":
            moist = rng.normal(44, 6) if rng.random() < 0.5 else rng.normal(73, 4)
            thick = rng.normal(5.4, 0.8)
        else:
            moist, thick = rng.normal(80, 3), rng.normal(2.5, 0.4)
        wid = rng.normal(38, 3)
        hei = wid * rng.uniform(1.0, 1.15)
        whole = rng.normal(48, 6)
        husk = whole * rng.uniform(0.55, 0.65)
        husk_dry = husk * (1 - moist / 100)
        truth = {"clean": "Clean", "hard": "Hard", "soft": "Soft"}[kind]
        farmers = {}
        for f in (1, 2, 3):
            farmers[f"farmer{f}_grade"] = truth if rng.random() < 0.8 else rng.choice(["Clean", "Soft", "Hard"])
        colour = colours[min(3, max(0, int(rng.normal({"clean": 1.0, "hard": 2.0, "soft": 0.2}[kind], 0.8))))]
        rows.append({"nut_id": nid, "label": truth, **farmers, "age_group": age, "tree_id": tree, "colour": colour,
                     "variety": "", "garden": "synthetic", "harvest_date": "", "hours_since_harvest": "",
                     "machine_id": "M1", "before_image": f"before/{nid}.jpg", "after_image": f"after/{nid}.jpg",
                     "height_before_mm": round(hei, 1), "width_before_mm": round(wid, 1),
                     "circumference_mm": round(np.pi * wid * rng.uniform(0.95, 1.1), 1),
                     "height_after_mm": round(hei - 2 * thick, 1), "width_after_mm": round(wid - 2 * thick, 1),
                     "whole_nut_weight_g": round(whole, 2), "husk_weight_g": round(husk, 2), "kernel_weight_g": "",
                     "husk_dry_g": round(husk_dry, 2), "kernel_dry_g": "", "moisture_pct": round(moist, 2),
                     "husk_removed_pct": "", "breakage": "", "local_grade": "", "labeller": "synthetic", "notes": ""})
        x0 = (husk - husk_dry) / husk_dry
        k = {"green": 0.12, "yellow": 0.16, "orange": 0.2, "red": 0.24}[colour] * rng.uniform(0.85, 1.15)
        for day in (0, 1, 2, 3, 5, 7):
            drying.append({"nut_id": nid, "part": "husk", "day": day,
                           "weight_g": round(husk_dry * (1 + x0 * np.exp(-k * day)) * rng.normal(1, 0.01), 3)})
    # the images folder is image_root; the manifest sits one level up
    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest.csv", index=False)
    pd.DataFrame(drying).to_csv(out / "drying_log.csv", index=False)
    pd.DataFrame([{"machine_id": "M1", "motor_rating_kw": 1.5, "motor_rpm": 1440, "drum_diameter_mm": 250,
                   "drum_rpm": 90, "tooth_width_mm": 8, "cup_angle_deg": 30, "n_cups": 6, "feed_rate_kg_per_h": 60,
                   "notes": "synthetic"}]).to_csv(out / "machine_settings.csv", index=False)
    pd.DataFrame([
        {"route": "manual_peeling", "fresh_kg_processed": 100, "labour_hours": 16, "labour_rate_inr_per_hour": 50, "electricity_kwh": 0,
         "tariff_inr_per_kwh": 7, "other_cost_inr": 0, "dry_output_kg": 22, "local_grade": "Rashi", "market_price_inr_per_kg": 400, "notes": "synthetic"},
        {"route": "machine", "fresh_kg_processed": 100, "labour_hours": 2, "labour_rate_inr_per_hour": 50, "electricity_kwh": 3,
         "tariff_inr_per_kwh": 7, "other_cost_inr": 40, "dry_output_kg": 21, "local_grade": "Rashi", "market_price_inr_per_kg": 400, "notes": "synthetic"},
    ]).to_csv(out / "processing_costs.csv", index=False)
    cfg_txt = (
        "# Synthetic smoke-test config (generated). NOT a result about areca nuts.\n"
        "run_name: synthetic_smoke\nseed: 1\noutput_dir: outputs\n"
        "data:\n  manifest: manifest.csv\n  image_root: images\n"
        "preprocess:\n  crop_size: 256\n  max_side: 640\n"
        "embeddings:\n  allow_random_fallback: true\n  cache_dir: cache\n"
        "evaluation:\n  repeats: 2\n  bootstrap: 300\n  tune: false\n"
        "analyses:\n  learning_curve: [30, 60]\n  permutation_test: 10\n  resolution_ablation: [224]\n"
        "cnn:\n  enabled: false\n"
        "physical:\n  bootstrap: 100\n"
        "report:\n  formats: [png]\n  dpi: 100\n")
    (out / "config.yaml").write_text(cfg_txt)
    return out
