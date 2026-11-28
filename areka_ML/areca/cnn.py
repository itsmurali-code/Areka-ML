"""Fine-tuned CNN (timm), binary, one image per nut, with Grad-CAM.

Augmentation is geometric only (flips, 90-degree rotations) plus +-5 % brightness. Hue and saturation are NOT
jittered: husk colour is part of the signal being learned.

Runs on an NVIDIA GPU (Colab T4) or on Apple Silicon (MPS, used automatically on your MacBook Air M2).
On a plain CPU it is skipped unless ``cnn.enabled: true``.
Inside every training fold a stratified 15 % of the TRAINING nuts is held out to pick the best epoch, so the
validation nuts of the CV fold are never used for early stopping.
"""
from __future__ import annotations

import numpy as np

_STORE: dict = {}          # crops live here, not in estimator params (avoids deep copies)


def register_crops(crops: dict, key: str = "default") -> None:
    _STORE[key] = crops


def torch_available() -> bool:
    try:
        import timm    # noqa: F401
        import torch   # noqa: F401
        return True
    except Exception:
        return False


def best_device():
    """CUDA (NVIDIA / Colab) > MPS (Apple Silicon Mac) > CPU."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def gpu_available() -> bool:
    try:
        return best_device().type in ("cuda", "mps")
    except Exception:
        return False


class CNNClassifier:
    """sklearn-style estimator: fit(X, y) / predict_proba(X) where X is a DataFrame indexed by nut_id
    (its columns are ignored). predict_proba returns an (n, 2) array [P(Hard), P(Clean)]."""

    def __init__(self, arch="efficientnet_b0", pretrained=True, allow_random_init=False, epochs=15,
                 batch_size=16, lr=3e-4, weight_decay=1e-4, image_size=224, seed=0, store="default"):
        self.arch, self.pretrained, self.allow_random_init = arch, pretrained, allow_random_init
        self.epochs, self.batch_size, self.lr, self.weight_decay = epochs, batch_size, lr, weight_decay
        self.image_size, self.seed, self.store = image_size, seed, store
        self.weights_used_ = None

    def _tensorize(self, crops_list):
        import cv2
        import torch
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        arr = []
        for c in crops_list:
            rgb = cv2.cvtColor(cv2.resize(c, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB)
            arr.append(((rgb.astype(np.float32) / 255.0) - mean) / std)
        return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous()

    def _crops(self, nut_ids):
        store = _STORE[self.store]
        return [store[n]["crop"] for n in nut_ids]

    def _build(self):
        import timm
        try:
            m = timm.create_model(self.arch, pretrained=self.pretrained, num_classes=2)
            self.weights_used_ = "imagenet_pretrained" if self.pretrained else "random_init"
        except Exception as e:
            if not self.allow_random_init:
                raise RuntimeError(f"pretrained {self.arch} weights unavailable: {type(e).__name__}") from e
            m = timm.create_model(self.arch, pretrained=False, num_classes=2)
            self.weights_used_ = "random_init(weights_unavailable)"
        return m

    @staticmethod
    def _augment(x, rng):
        import torch
        if rng.random() < 0.5:
            x = torch.flip(x, dims=[3])
        if rng.random() < 0.5:
            x = torch.flip(x, dims=[2])
        k = int(rng.integers(0, 4))
        if k:
            x = torch.rot90(x, k, dims=[2, 3])
        return x * float(rng.uniform(0.95, 1.05))

    def fit(self, X, y):
        import torch
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedShuffleSplit
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = best_device()
        self.device_ = dev
        nut_ids = list(X.index)
        y = np.asarray(y).astype(int)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=self.seed)
        tr, va = next(sss.split(np.zeros(len(y)), y))
        tr_ids, va_ids = [nut_ids[i] for i in tr], [nut_ids[i] for i in va]
        Xtr = self._tensorize(self._crops(tr_ids))
        ytr = torch.tensor(y[tr], dtype=torch.long)
        model = self._build().to(dev)
        counts = np.bincount(ytr.numpy(), minlength=2).astype(np.float32)
        w = torch.tensor(counts.sum() / np.maximum(counts, 1) / 2, dtype=torch.float32, device=dev)
        lossf = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = max(1, int(np.ceil(len(Xtr) / self.batch_size))) * self.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.15)
        best, best_state, self.history_ = -1.0, None, []
        for ep in range(self.epochs):
            model.train()
            perm = rng.permutation(len(Xtr))
            tot = 0.0
            for i in range(0, len(perm), self.batch_size):
                idx = perm[i:i + self.batch_size]
                if len(idx) < 2:
                    continue
                xb = self._augment(Xtr[idx], rng).to(dev)
                yb = ytr[idx].to(dev)
                opt.zero_grad()
                loss = lossf(model(xb), yb)
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(idx)
            self.model_ = model
            pv = self.predict_proba(X.loc[va_ids])[:, 1]
            auc = roc_auc_score(y[va], pv) if len(np.unique(y[va])) > 1 else -pv.mean()
            self.history_.append({"epoch": ep + 1, "train_loss": tot / len(Xtr), "val_auc": float(auc)})
            if auc > best:
                best = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        self.model_ = model.eval()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        import torch
        nut_ids = list(X.index)
        crops = self._crops(nut_ids)
        model = self.model_.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(crops), 64):
                xb = self._tensorize(crops[i:i + 64]).to(self.device_)
                out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 2))

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def gradcam(self, crop_bgr: np.ndarray, target: int | None = None):
        """Grad-CAM heat map (H x W in [0, 1]) on the last feature map. target: 1 = Clean, 0 = Hard."""
        import cv2
        import torch
        m = self.model_.eval()
        x = self._tensorize([crop_bgr]).to(self.device_)
        feats = m.forward_features(x)
        feats.retain_grad()
        logits = m.forward_head(feats)
        c = int(logits.argmax(1)) if target is None else int(target)
        m.zero_grad()
        logits[0, c].backward()
        wts = feats.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((wts * feats).sum(1))[0].detach().cpu().numpy()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cv2.resize(cam, (crop_bgr.shape[1], crop_bgr.shape[0])), c


def prefetch(ccfg: dict) -> str:
    """Download the pretrained CNN weights once (so a later run works offline)."""
    if not torch_available():
        return "torch/timm not installed - CNN will be skipped"
    import timm
    try:
        timm.create_model(ccfg["arch"], pretrained=True, num_classes=2)
        return f"{ccfg['arch']} pretrained weights ready"
    except Exception as e:
        return f"could not download {ccfg['arch']} weights: {type(e).__name__}: {str(e)[:120]}"
