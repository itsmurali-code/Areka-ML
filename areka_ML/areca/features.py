"""Handcrafted colour, texture and shape descriptors, computed on nut pixels only (single view).

Notes that matter for the paper
-------------------------------
* Hue is circular. Red areca husk sits at both ends of OpenCV's 0-179 hue scale, so a plain mean of hue
  puts a red nut near green. Hue is summarised with circular statistics (signed circular mean in degrees,
  sin/cos means and circular spread).
* CIELAB values are converted to true L* (0-100), a*, b* (-128..127) from OpenCV's 8-bit encoding.
* Edge density is divided by the number of (eroded) nut pixels, not the image size.
* There is no grey card, so colour descriptors are only comparable within a session with locked camera
  settings. The colour-free ablation (texture + shape only) shows how much of the result depends on colour.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import graycomatrix, local_binary_pattern

GROUP_PREFIX = {"rgb": "rgb_", "hsv": "hsv_", "lab": "lab_", "texture": "tex_", "shape": "shape_", "caliper": "cal_"}
COLOUR_GROUPS = ["rgb", "hsv", "lab"]


def _circ_stats_deg(angles_deg: np.ndarray):
    a = np.deg2rad(angles_deg)
    s, c = np.sin(a).mean(), np.cos(a).mean()
    r = float(np.hypot(s, c))
    mean = float(np.rad2deg(np.arctan2(s, c)))
    cstd = float(np.rad2deg(np.sqrt(max(-2.0 * np.log(max(r, 1e-9)), 0.0))))
    return mean, float(s), float(c), cstd


def _glcm_props(grey: np.ndarray, mask: np.ndarray, levels: int = 32) -> dict:
    q = (grey.astype(np.float32) / 256.0 * levels).astype(np.uint8) + 1      # 1..levels
    q[mask == 0] = 0                                                         # 0 = background
    g = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=levels + 1, symmetric=True, normed=False).astype(np.float64)
    g = g[1:, 1:, :, :]                                                      # drop background pairs
    keys = ("tex_glcm_contrast", "tex_glcm_homogeneity", "tex_glcm_energy", "tex_glcm_correlation", "tex_glcm_entropy")
    tot = g.sum(axis=(0, 1), keepdims=True)
    if tot.sum() == 0:
        return {k: np.nan for k in keys}
    p = g / np.maximum(tot, 1e-12)
    i, j = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    i, j = i[:, :, None, None], j[:, :, None, None]
    contrast = (p * (i - j) ** 2).sum(axis=(0, 1))
    homog = (p / (1.0 + np.abs(i - j))).sum(axis=(0, 1))
    energy = np.sqrt((p ** 2).sum(axis=(0, 1)))
    mu_i, mu_j = (p * i).sum(axis=(0, 1)), (p * j).sum(axis=(0, 1))
    sd_i = np.sqrt((p * (i - mu_i) ** 2).sum(axis=(0, 1)))
    sd_j = np.sqrt((p * (j - mu_j) ** 2).sum(axis=(0, 1)))
    corr = (p * (i - mu_i) * (j - mu_j)).sum(axis=(0, 1)) / np.maximum(sd_i * sd_j, 1e-12)
    ent = -(p * np.log2(np.maximum(p, 1e-12))).sum(axis=(0, 1))
    return dict(zip(keys, (float(contrast.mean()), float(homog.mean()), float(energy.mean()),
                           float(corr.mean()), float(ent.mean()))))


def nut_features(img: np.ndarray, mask: np.ndarray, erode_px: int = 4, extra_shape: dict | None = None) -> dict:
    """All descriptors for one nut. img is BGR uint8 (the 512 crop), mask is 0/255."""
    m = mask > 0
    if int(m.sum()) < 50:
        return {}
    f: dict = {}
    px = img[m].astype(np.float32)
    B, G, R = px[:, 0], px[:, 1], px[:, 2]
    tot = np.maximum(R + G + B, 1.0)
    r, g, b = R / tot, G / tot, B / tot
    f["rgb_R_mean"], f["rgb_G_mean"], f["rgb_B_mean"] = float(R.mean()), float(G.mean()), float(B.mean())
    f["rgb_R_std"], f["rgb_G_std"], f["rgb_B_std"] = float(R.std()), float(G.std()), float(B.std())
    f["rgb_r_chroma"], f["rgb_g_chroma"] = float(r.mean()), float(g.mean())
    f["rgb_ExG"] = float((2 * g - r - b).mean())
    f["rgb_ExR"] = float((1.4 * r - g).mean())
    f["rgb_G_over_R"] = float(G.mean() / max(R.mean(), 1e-6))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[m].astype(np.float32)
    hmean, hsin, hcos, hstd = _circ_stats_deg(hsv[:, 0] * 2.0)
    f["hsv_H_circmean_deg"], f["hsv_H_sin"], f["hsv_H_cos"], f["hsv_H_circstd_deg"] = hmean, hsin, hcos, hstd
    f["hsv_S_mean"], f["hsv_S_std"] = float(hsv[:, 1].mean()), float(hsv[:, 1].std())
    f["hsv_V_mean"], f["hsv_V_std"] = float(hsv[:, 2].mean()), float(hsv[:, 2].std())
    f["hsv_dark_spot_frac"] = float((hsv[:, 2] < 0.5 * np.median(hsv[:, 2])).mean())

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[m].astype(np.float32)
    L, A, Bb = lab[:, 0] * 100.0 / 255.0, lab[:, 1] - 128.0, lab[:, 2] - 128.0
    f["lab_L_mean"], f["lab_L_std"] = float(L.mean()), float(L.std())
    f["lab_a_mean"], f["lab_a_std"] = float(A.mean()), float(A.std())
    f["lab_b_mean"], f["lab_b_std"] = float(Bb.mean()), float(Bb.std())
    f["lab_chroma_mean"] = float(np.hypot(A, Bb).mean())
    hab, _, _, habstd = _circ_stats_deg(np.rad2deg(np.arctan2(Bb, A)))
    f["lab_hue_angle_deg"], f["lab_hue_angle_std"] = hab, habstd
    f["lab_a_over_b"] = float(A.mean() / (Bb.mean() if abs(Bb.mean()) > 1e-3 else 1e-3))

    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    inner = cv2.erode(mask, k) > 0
    ni = int(inner.sum())
    if ni > 30:
        lap = cv2.Laplacian(grey, cv2.CV_64F)
        f["tex_laplacian_var"] = float(lap[inner].var())
        edges = cv2.Canny(grey, 50, 150) > 0
        f["tex_edge_density"] = float(edges[inner].sum() / ni)
        f.update(_glcm_props(grey, inner.astype(np.uint8)))
        lbp = local_binary_pattern(grey, P=8, R=1, method="uniform")
        hist = np.bincount(lbp[inner].astype(int), minlength=10)[:10].astype(np.float64)
        hist /= max(hist.sum(), 1.0)
        for i_, v in enumerate(hist):
            f[f"tex_lbp_{i_}"] = float(v)
        f["tex_lbp_entropy"] = float(-(hist * np.log2(np.maximum(hist, 1e-12))).sum())

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area, per = float(cv2.contourArea(c)), float(cv2.arcLength(c, True))
        if len(c) >= 5:
            (_, _), (ma, mi), _ = cv2.fitEllipse(c)
            f["shape_aspect_ratio"] = float(max(ma, mi) / max(min(ma, mi), 1e-6))
        f["shape_solidity"] = area / max(float(cv2.contourArea(cv2.convexHull(c))), 1e-6)
        f["shape_circularity"] = 4 * np.pi * area / max(per * per, 1e-6)
    for k_, v in (extra_shape or {}).items():
        f[k_] = v
    return f


def _one(nid, crop, mask, erode_px, extra):
    return nid, nut_features(crop, mask, erode_px, extra)


def build_feature_table(recs: dict, ids: list[str], cfg: dict, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per nut (index = nut_id). Optional caliper columns come from the manifest."""
    erode = cfg["preprocess"]["segment"]["erode_px"]
    res = Parallel(n_jobs=cfg["n_jobs"], backend="loky")(
        delayed(_one)(nid, recs[nid]["crop"], recs[nid]["mask"], erode,
                      {"shape_size_frac": recs[nid]["stats"].get("size_frac", np.nan),
                       "shape_bbox_aspect": recs[nid]["stats"].get("bbox_aspect", np.nan)}) for nid in ids)
    tab = pd.DataFrame({nid: f for nid, f in res}).T.reindex(ids)
    tab = tab.apply(pd.to_numeric, errors="coerce")
    groups = cfg["features"]["groups"]
    cols = select_groups(tab.columns, groups)
    tab = tab[cols]
    if cfg["features"].get("use_caliper") and df is not None:
        cal = df.set_index("nut_id").reindex(ids)
        for c in ("height_before_mm", "width_before_mm", "circumference_mm"):
            if c in cal.columns:
                tab["cal_" + c] = pd.to_numeric(cal[c], errors="coerce").to_numpy()
    tab = tab.loc[:, tab.notna().any()]
    tab.index.name = "nut_id"
    return tab


def select_groups(columns, groups: list[str]) -> list[str]:
    pref = tuple(GROUP_PREFIX[g] for g in groups if g in GROUP_PREFIX)
    return [c for c in columns if c.startswith(pref)]
