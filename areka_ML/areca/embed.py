"""Frozen foundation-model embeddings (DINOv3 -> DINOv2 -> timm fallback), one image per nut.

The first backbone in ``embeddings.backbones`` that loads is used, and the resolved name is written into
results.json and the report, so the paper always states the model that actually ran.

DINOv3 weights on Hugging Face are gated: accept the licence on the model page once, then
``huggingface-cli login`` (or set HF_TOKEN) on the machine that runs this.

``random-test`` is NOT a model: a fixed random projection of down-sampled pixels, used only to smoke-test
the pipeline when no weights are available. Results from it must never be reported.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

BACKBONES = {
    "dinov3_vitb16": ("hf", "facebook/dinov3-vitb16-pretrain-lvd1689m", "DINOv3 ViT-B/16 (distilled, LVD-1689M)"),
    "dinov3_vits16": ("hf", "facebook/dinov3-vits16-pretrain-lvd1689m", "DINOv3 ViT-S/16 (distilled, LVD-1689M)"),
    "dinov3_vitl16": ("hf", "facebook/dinov3-vitl16-pretrain-lvd1689m", "DINOv3 ViT-L/16 (distilled, LVD-1689M)"),
    "dinov3_convnext_tiny": ("hf", "facebook/dinov3-convnext-tiny-pretrain-lvd1689m", "DINOv3 ConvNeXt-T (distilled)"),
    "dinov2_base": ("hf", "facebook/dinov2-base", "DINOv2 ViT-B/14"),
    "dinov2_small": ("hf", "facebook/dinov2-small", "DINOv2 ViT-S/14"),
    "timm_convnext_tiny": ("timm", "convnext_tiny.fb_in22k_ft_in1k", "ConvNeXt-T (ImageNet-22k, timm)"),
    "timm_efficientnet_b0": ("timm", "efficientnet_b0.ra_in1k", "EfficientNet-B0 (ImageNet-1k, timm)"),
    "random-test": ("random", None, "RANDOM PROJECTION (smoke test only - not a model)"),
}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _device(pref: str):
    import torch
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


class _HF:
    def __init__(self, repo, device):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.model = AutoModel.from_pretrained(repo).to(device).eval()
        self.device = device
        self.n_reg = int(getattr(self.model.config, "num_register_tokens", 0) or 0)

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        t = self.torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device)
        with self.torch.no_grad():
            out = self.model(pixel_values=t)
        hs = out.last_hidden_state
        if hs.dim() == 3:                                   # ViT: CLS + registers + patches
            feat = self.torch.cat([hs[:, 0], hs[:, 1 + self.n_reg:].mean(dim=1)], dim=1)
        else:                                               # ConvNeXt: B x C x H x W
            feat = out.pooler_output if getattr(out, "pooler_output", None) is not None else hs.mean(dim=(2, 3))
        return feat.float().cpu().numpy()


class _Timm:
    def __init__(self, name, device):
        import timm
        import torch
        self.torch = torch
        self.model = timm.create_model(name, pretrained=True, num_classes=0).to(device).eval()
        self.device = device

    def __call__(self, batch):
        t = self.torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device)
        with self.torch.no_grad():
            return self.model(t).float().cpu().numpy()


class _Random:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(size=(16 * 16 * 3, 64)).astype(np.float32) / np.sqrt(16 * 16 * 3)

    def __call__(self, batch):
        import cv2
        small = np.stack([cv2.resize(b, (16, 16), interpolation=cv2.INTER_AREA) for b in batch])
        return small.reshape(len(batch), -1) @ self.W


def load_backbone(ecfg: dict, log):
    attempts = []
    names = list(ecfg["backbones"])
    if ecfg.get("allow_random_fallback") and "random-test" not in names:
        names.append("random-test")
    dev = None
    for name in names:
        kind, repo, pretty = BACKBONES.get(name, (None, None, None))
        if kind is None:
            attempts.append({"backbone": name, "error": "unknown backbone name"})
            continue
        try:
            if kind == "random":
                fn = _Random()
            else:
                dev = dev or _device(ecfg.get("device", "auto"))
                fn = _HF(repo, dev) if kind == "hf" else _Timm(repo, dev)
            log.info(f"Embeddings: using {pretty}")
            attempts.append({"backbone": name, "ok": True})
            return fn, {"name": name, "repo": repo, "pretty": pretty, "is_real_model": kind != "random",
                        "device": str(dev) if dev else "cpu", "attempts": attempts}
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            attempts.append({"backbone": name, "error": msg})
            log.info(f"Embeddings: {name} unavailable ({msg})")
    return None, {"name": None, "attempts": attempts, "is_real_model": False}


def _prep(crop_bgr: np.ndarray, size: int) -> np.ndarray:
    import cv2
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return ((rgb.astype(np.float32) / 255.0) - MEAN) / STD


def embed_images(fn, crops: list, size: int, batch_size: int, log=None) -> np.ndarray:
    outs = []
    for i in range(0, len(crops), batch_size):
        outs.append(fn(np.stack([_prep(c, size) for c in crops[i:i + batch_size]])))
        if log and (i // batch_size) % 10 == 0:
            log.info(f"  embedded {min(i + batch_size, len(crops))}/{len(crops)} nuts")
    return np.concatenate(outs) if outs else np.zeros((0, 1), np.float32)


def compute_embeddings(recs: dict, nut_ids: list[str], ecfg: dict, cache_dir: Path, log, size: int | None = None,
                       backbone_fn=None, info=None):
    """Return (DataFrame indexed by nut_id, info). ``size`` overrides embeddings.image_size
    (used by the 224-vs-512 ablation); pass backbone_fn/info to reuse an already loaded backbone."""
    if backbone_fn is None:
        backbone_fn, info = load_backbone(ecfg, log)
    if backbone_fn is None:
        return None, info, None
    size = int(size or ecfg.get("image_size", 224))
    h = hashlib.sha256()
    h.update(f"{info['name']}|{size}".encode())
    for nid in nut_ids:
        h.update(nid.encode())
        h.update(recs[nid]["crop"][::16, ::16].tobytes())
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"emb_{info['name']}_{size}_{h.hexdigest()[:16]}.npz"
    if cpath.exists():
        z = np.load(cpath, allow_pickle=True)
        E = z["E"]
        log.info(f"Embeddings @{size}px: cache hit {cpath.name}")
    else:
        E = embed_images(backbone_fn, [recs[n]["crop"] for n in nut_ids], size, int(ecfg.get("batch_size", 16)), log)
        np.savez_compressed(cpath, E=E)
    cols = [f"emb_{i:04d}" for i in range(E.shape[1])]
    out = pd.DataFrame(E.astype(np.float32), index=nut_ids, columns=cols)
    out.index.name = "nut_id"
    info = {**info, "dim": int(E.shape[1]), "image_size": size}
    return out, info, backbone_fn
