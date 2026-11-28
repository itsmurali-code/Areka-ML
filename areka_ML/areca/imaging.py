"""Reading photos (HEIC included), optional white balance, nut segmentation, square crop, and the crop cache.

There is no grey card in this dataset, so colour is NOT calibrated. White balance defaults to "none"
(correct when the camera and lights were locked for the whole session). Two optional fallbacks exist:
"grayworld" and "background" (see white_balance), and the report flags the limitation.

Segmentation: the background colour is measured from the photo border, every pixel gets a colour distance
(CIELAB delta E) from it, the distance is thresholded (Otsu, bounded), and the largest connected blob is
the nut. If that fails, an HSV saturation mask is tried (method: auto). The crop is square, the background
is painted neutral grey, and it is stored at 512 x 512 so every model can resize to 224 or 512.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

BG_VALUE = (104, 116, 124)   # neutral grey painted around the nut (BGR)


# ---------------------------------------------------------------- reading
def read_image(path: str, max_side: int | None = None) -> np.ndarray:
    """Read any photo as BGR uint8, EXIF-rotated upright, optionally shrunk so the long side <= max_side."""
    from PIL import Image, ImageOps
    ext = Path(path).suffix.lower()
    if ext in (".heic", ".heif"):
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError as e:
            raise ImportError("HEIC photos need pillow-heif: pip install pillow-heif") from e
    im = Image.open(path)
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    return np.ascontiguousarray(np.asarray(im)[:, :, ::-1])


# ---------------------------------------------------------------- white balance
def white_balance(img: np.ndarray, wb: dict, seg_border_frac: float = 0.06) -> tuple[np.ndarray, dict]:
    method = (wb or {}).get("method", "none")
    info = {"wb_method": method}
    if method == "none":
        return img, info
    f = img.astype(np.float32)
    if method == "grayworld":
        means = f.reshape(-1, 3).mean(axis=0)
    elif method == "background":
        means = _border_pixels(f, seg_border_frac).mean(axis=0)
    else:
        raise ValueError(f"unknown white_balance.method '{method}'")
    gains = np.clip(means.mean() / np.maximum(means, 1e-6), 1 / wb.get("max_gain", 2.0), wb.get("max_gain", 2.0))
    out = np.clip(f * gains[None, None, :], 0, 255).astype(np.uint8)
    info.update({"gain_b": float(gains[0]), "gain_g": float(gains[1]), "gain_r": float(gains[2])})
    return out, info


def _border_pixels(img, frac):
    h, w = img.shape[:2]
    b = max(2, int(frac * min(h, w)))
    parts = [img[:b].reshape(-1, img.shape[2]), img[-b:].reshape(-1, img.shape[2]),
             img[:, :b].reshape(-1, img.shape[2]), img[:, -b:].reshape(-1, img.shape[2])]
    return np.concatenate(parts, axis=0)


# ---------------------------------------------------------------- segmentation
def _clean_mask(m: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=2)


def largest_component(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    if not cnts:
        return out
    c = max(cnts, key=cv2.contourArea)
    cv2.drawContours(out, [c], -1, 255, thickness=cv2.FILLED)    # also fills holes
    return out


def mask_delta_e(img: np.ndarray, seg: dict) -> tuple[np.ndarray, dict]:
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)        # L 0..100, a/b ~ -127..127
    bg = np.median(_border_pixels(lab, seg["border_frac"]), axis=0)
    de = np.sqrt(((lab - bg[None, None, :]) ** 2).sum(axis=2))
    de = cv2.GaussianBlur(de, (5, 5), 0)
    u8 = np.clip(de * 2.55, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(otsu / 2.55, seg["min_delta_e"], seg["max_delta_e"]))
    m = ((de > thr) * 255).astype(np.uint8)
    return _clean_mask(m, seg["morph_kernel"]), {"delta_e_threshold": thr}


def mask_hsv(img: np.ndarray, seg: dict) -> tuple[np.ndarray, dict]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(seg["hsv_lower"], np.uint8), np.array(seg["hsv_upper"], np.uint8))
    return _clean_mask(m, seg["morph_kernel"]), {}


def _judge(mask: np.ndarray, seg: dict) -> dict:
    h, w = mask.shape
    area = float((mask > 0).sum())
    ys, xs = np.nonzero(mask)
    touches = bool(len(xs) and (xs.min() == 0 or ys.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1))
    frac = area / float(h * w)
    ok = seg["min_area_frac"] <= frac <= seg["max_area_frac"]
    if seg.get("reject_border", True) and touches:
        ok = False
    return {"area_frac": frac, "touches_border": touches, "seg_ok": bool(ok)}


def segment_nut(img: np.ndarray, seg: dict) -> tuple[np.ndarray, dict]:
    method = seg.get("method", "auto")
    order = {"auto": ["delta_e", "hsv"], "delta_e": ["delta_e"], "hsv": ["hsv"]}.get(method)
    if order is None:
        raise ValueError(f"unknown segment.method '{method}'")
    best = None
    for name in order:
        raw, extra = (mask_delta_e if name == "delta_e" else mask_hsv)(img, seg)
        mask = largest_component(raw)
        info = {"seg_method_used": name, **extra, **_judge(mask, seg)}
        if best is None:
            best = (mask, info)
        if info["seg_ok"]:
            return mask, info
    return best


def tight_crop(img: np.ndarray, mask: np.ndarray, margin: float, size: int):
    """Square crop around the mask, background painted neutral grey, resized to size x size.
    Returns (crop_bgr, crop_mask, scale_info)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        c = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        return c, np.zeros((size, size), np.uint8)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * margin)) + 2
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    h, w = mask.shape
    canvas = np.empty((side, side, 3), np.uint8)
    canvas[:] = BG_VALUE
    cmask = np.zeros((side, side), np.uint8)
    sx0, sy0 = cx - side // 2, cy - side // 2
    ix0, iy0 = max(sx0, 0), max(sy0, 0)
    ix1, iy1 = min(sx0 + side, w), min(sy0 + side, h)
    sub, subm = img[iy0:iy1, ix0:ix1], mask[iy0:iy1, ix0:ix1]
    ox, oy = ix0 - sx0, iy0 - sy0
    region = canvas[oy:oy + sub.shape[0], ox:ox + sub.shape[1]]
    region[subm > 0] = sub[subm > 0]
    cmask[oy:oy + sub.shape[0], ox:ox + sub.shape[1]] = subm
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    cmask = cv2.resize(cmask, (size, size), interpolation=cv2.INTER_NEAREST)
    return canvas, cmask


# ---------------------------------------------------------------- one nut
def process_image(path: str, pre: dict, qa_size: int = 420):
    """-> (crop, mask, stats, qa_thumbnail). crop/mask are None when segmentation fails and on_fail=exclude."""
    img0 = read_image(path, pre["max_side"])
    img, wbinfo = white_balance(img0, pre["white_balance"], pre["segment"]["border_frac"])
    mask, info = segment_nut(img, pre["segment"])
    h, w = img.shape[:2]
    area = float((mask > 0).sum())
    stats = {**wbinfo, **info, "img_h": h, "img_w": w, "area_px": area,
             "size_frac": float(np.sqrt(4 * area / np.pi) / max(h, w)) if area else np.nan}
    ys, xs = np.nonzero(mask)
    if len(xs):
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        stats["bbox_aspect"] = float(max(bw, bh) / max(min(bw, bh), 1))
    ok = info["seg_ok"]
    on_fail = pre.get("on_fail", "exclude")
    if not ok and on_fail == "center_crop":
        s = int(0.6 * min(h, w))
        m2 = np.zeros_like(mask)
        cv2.circle(m2, (w // 2, h // 2), s // 2, 255, -1)
        mask, stats["seg_method_used"] = m2, "center_crop(fallback)"
    keep = ok or on_fail == "center_crop"
    crop = cmask = None
    if keep:
        crop, cmask = tight_crop(img, mask, pre["margin"], pre["crop_size"])
    # QA thumbnail: photo with the mask outline next to the crop
    sc = qa_size / max(h, w)
    th = cv2.resize(img0, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    cnts, _ = cv2.findContours(cv2.resize(mask, (th.shape[1], th.shape[0]), interpolation=cv2.INTER_NEAREST),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(th, cnts, -1, (0, 255, 0) if ok else (0, 0, 255), 2)
    cr = cv2.resize(crop, (qa_size, qa_size)) if crop is not None else np.full((qa_size, qa_size, 3), 40, np.uint8)
    canvas = np.full((qa_size, th.shape[1] + qa_size, 3), 30, np.uint8)
    canvas[:th.shape[0], :th.shape[1]] = th
    canvas[:, th.shape[1]:] = cr
    return crop, cmask, stats, canvas


def _sig(path: str, pre: dict) -> str:
    p = Path(path)
    st = p.stat()
    key = json.dumps({"p": str(p), "size": st.st_size, "mtime": int(st.st_mtime), "pre": pre}, sort_keys=True, default=str)
    return hashlib.sha256(key.encode()).hexdigest()[:20]


def _work(nid: str, path: str, pre: dict, cache: Path, want_qa: bool):
    sig = _sig(path, pre)
    cj, cpng, mpng = cache / f"{nid}.json", cache / f"{nid}.png", cache / f"{nid}_mask.png"
    if cj.exists():
        try:
            d = json.loads(cj.read_text())
            if d.get("sig") == sig:
                if d["stats"].get("kept"):
                    return nid, cv2.imread(str(cpng)), cv2.imread(str(mpng), cv2.IMREAD_GRAYSCALE), d["stats"], None, True
                return nid, None, None, d["stats"], None, True
        except Exception:
            pass
    try:
        crop, mask, stats, qa = process_image(path, pre)
        stats["kept"] = crop is not None
        stats["error"] = None
    except Exception as e:  # unreadable file
        crop, mask, qa = None, None, None
        stats = {"kept": False, "seg_ok": False, "error": f"{type(e).__name__}: {str(e)[:120]}"}
    if crop is not None:
        cv2.imwrite(str(cpng), crop)
        cv2.imwrite(str(mpng), mask)
    cj.write_text(json.dumps({"sig": sig, "stats": stats}, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return nid, crop, mask, stats, qa, False


def preprocess_all(df: pd.DataFrame, cfg: dict, cache_dir: Path, qa_dir: Path, log):
    """Process every usable nut (cached). Returns (records, qa_dataframe).
    records[nut_id] = {"crop": BGR 512, "mask": 0/255, "stats": {...}} for nuts that segmented."""
    pre = cfg["preprocess"]
    cache = cache_dir / f"crops_{pre['crop_size']}"
    cache.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)
    todo = [(r.nut_id, r.image_path) for r in df[df["usable"]].itertuples(index=False)]
    log.info(f"Preprocessing {len(todo)} photos (HEIC decode + segmentation; cached after the first run) ...")
    res = Parallel(n_jobs=cfg["n_jobs"], backend="loky", verbose=0)(
        delayed(_work)(nid, p, pre, cache, True) for nid, p in todo)
    recs, rows, n_qa = {}, [], 0
    for nid, crop, mask, stats, qa, cached in res:
        ok = crop is not None
        if ok:
            recs[nid] = {"crop": crop, "mask": mask, "stats": stats}
        rows.append({"nut_id": nid, "kept": ok, "cached": cached,
                     **{k: stats.get(k) for k in ("seg_method_used", "seg_ok", "area_frac", "size_frac", "touches_border",
                                                   "delta_e_threshold", "error")}})
        if qa is not None and (not stats.get("seg_ok") or n_qa < pre["qa_images"]):
            cv2.imwrite(str(qa_dir / f"seg_{nid}_{'OK' if stats.get('seg_ok') else 'FAILED'}.jpg"), qa)
            n_qa += 1
    qdf = pd.DataFrame(rows)
    n_fail = int((~qdf["kept"]).sum()) if len(qdf) else 0
    log.info(f"Segmentation: {len(recs)} kept, {n_fail} failed"
             + (f"  -> look at qa/seg_*_FAILED.jpg and adjust preprocess.segment in config.yaml" if n_fail else ""))
    return recs, qdf
