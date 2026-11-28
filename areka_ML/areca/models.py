"""Candidate models. Every candidate predicts p1 = P(Clean = machine suitable).

Inputs
  meta        - the tree identity only (a diagnostic baseline: how much does the tree alone tell?)
  handcrafted - colour / texture / shape descriptors (features.py)
  embedding   - frozen DINOv3 (or fallback) embeddings
  fusion      - embedding (PCA-32 inside each fold) + handcrafted
  image       - the 512 crop itself (CNN)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class Candidate:
    name: str
    label: str
    inputs: str
    make: Callable[[int], object] | None
    grid: dict | None = None
    complexity: int = 0
    family: str = ""
    description: str = ""
    available: bool = True
    unavailable_reason: str | None = None
    meta: dict = field(default_factory=dict)


def _lr(C=1.0, seed=0):
    return LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=seed)


class SafePCA(PCA):
    """PCA that shrinks n_components when a (small learning-curve) training set has fewer samples than that."""

    def _clamp(self, X):
        n = min(np.shape(X))
        if isinstance(self.n_components, int) and self.n_components > n - 1:
            self.n_components = max(1, n - 1)

    def fit(self, X, y=None):
        self._clamp(X)
        return super().fit(X, y)

    def fit_transform(self, X, y=None):
        self._clamp(X)
        return super().fit_transform(X, y)


def make_fusion(seed: int, n_pca: int = 32):
    """Columns are picked by name (emb_* vs the rest), so the same model works on any feature table."""
    ct = ColumnTransformer([
        ("emb", Pipeline([("sc", StandardScaler()), ("pca", SafePCA(n_components=n_pca, random_state=seed))]),
         make_column_selector(pattern=r"^emb_")),
        ("hand", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
         make_column_selector(pattern=r"^(?!emb_)")),
    ])
    return Pipeline([("ct", ct), ("clf", _lr(seed=seed))])


def build_candidates(cfg: dict, hand_cols: list[str], emb_info: dict | None, log) -> list[Candidate]:
    want = cfg["models"]
    seed = cfg["seed"]
    dc = cfg["data"]
    green_col = next((c for c in ("rgb_ExG", "rgb_G_mean") if c in hand_cols), hand_cols[0] if hand_cols else None)
    C: list[Candidate] = []

    C.append(Candidate("tree_only", "Tree identity only", "meta",
                       lambda s: Pipeline([("clf", _lr(seed=s))]), None, 0, "baseline",
                       "Logistic regression on which tree the nut came from: how much of the label the tree alone explains "
                       "(tree and age group are the same thing in this dataset)."))
    C.append(Candidate("majority", "Majority class", "handcrafted",
                       lambda s: DummyClassifier(strategy="prior"), None, 0, "baseline",
                       "Always predicts the most frequent class (lower bound)."))

    def colour_rule(s):
        ct = ColumnTransformer([("g", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                                 [green_col])])
        return Pipeline([("sel", ct), ("clf", _lr(seed=s))])
    C.append(Candidate("colour_rule", "Green-channel rule", "handcrafted", colour_rule, None, 1, "rule",
                       f"One-feature logistic rule on mean {green_col}: the threshold rule a grower could apply."))

    C.append(Candidate(
        "logreg_handcrafted", "Logistic regression", "handcrafted",
        lambda s: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", _lr(seed=s))]),
        {"clf__C": [0.03, 0.3, 3.0]}, 2, "linear",
        "L2 logistic regression, class-balanced, on standardised descriptors."))

    C.append(Candidate(
        "rf_handcrafted", "Random Forest (previous work)", "handcrafted",
        lambda s: Pipeline([("imp", SimpleImputer(strategy="median")),
                            ("clf", RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                                           n_jobs=1, random_state=s))]),
        {"clf__max_depth": [None, 6], "clf__min_samples_leaf": [1, 3]}, 4, "trees",
        "Random Forest on the colour/texture descriptors - the method of the earlier paper."))

    try:
        from lightgbm import LGBMClassifier

        def lgbm(s):
            return LGBMClassifier(objective="binary", learning_rate=0.05, n_estimators=200, num_leaves=6,
                                  min_child_samples=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                                  reg_lambda=1.0, class_weight="balanced", random_state=s, n_jobs=1, verbose=-1)
        C.append(Candidate("lgbm_handcrafted", "LightGBM", "handcrafted", lgbm,
                           {"n_estimators": [100, 300], "num_leaves": [4, 8]}, 5, "trees",
                           "Gradient-boosted trees (LightGBM), class-balanced; explained with SHAP."))
    except Exception as e:
        C.append(Candidate("lgbm_handcrafted", "LightGBM", "handcrafted", None, available=False,
                           unavailable_reason=f"lightgbm not installed ({type(e).__name__})"))

    tab = Candidate("tabpfn_handcrafted", "TabPFN", "handcrafted", None, None, 6, "foundation-tabular",
                    "TabPFN tabular foundation model (in-context learning, no tuning) on the descriptors.")
    try:
        import tabpfn as _tp
        from tabpfn import TabPFNClassifier
        rng = np.random.default_rng(0)
        Xt, yt = rng.normal(size=(30, 4)), np.repeat([0, 1], 15)
        TabPFNClassifier(device="cpu", n_estimators=1).fit(Xt, yt).predict_proba(Xt)

        def tabpfn(s):
            return Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("clf", TabPFNClassifier(random_state=s, n_estimators=8, device="cpu"))])
        tab.make = tabpfn
        tab.meta["version"] = getattr(_tp, "__version__", "?")
    except Exception as e:
        tab.available = False
        tab.unavailable_reason = f"{type(e).__name__}: {(str(e).splitlines() or [''])[0][:160]}"
    C.append(tab)

    emb_ok = bool(emb_info and emb_info.get("name"))
    emb_label = (emb_info or {}).get("pretty", "DINOv3")
    emb_reason = None if emb_ok else "no embedding backbone could be loaded"
    is_v3 = emb_ok and "dinov3" in emb_info["name"]
    C.append(Candidate(
        "dino_linear", f"{'DINOv3' if is_v3 else 'Foundation'} linear probe", "embedding",
        lambda s: Pipeline([("sc", StandardScaler()), ("clf", _lr(seed=s))]),
        {"clf__C": [0.001, 0.01, 0.1]}, 7, "foundation-vision",
        f"Logistic-regression probe on frozen {emb_label} embeddings (CLS + mean patch).",
        available=emb_ok, unavailable_reason=emb_reason))
    C.append(Candidate(
        "dino_fusion", "Fusion (embedding + descriptors)", "fusion", lambda s: make_fusion(s, 32),
        {"clf__C": [0.03, 0.3, 3.0]}, 8, "foundation-vision",
        f"Logistic regression on PCA-32 of {emb_label} embeddings concatenated with the descriptors.",
        available=emb_ok, unavailable_reason=emb_reason))

    from .cnn import gpu_available, torch_available
    cc = cfg["cnn"]
    cnn_ok, cnn_reason = True, None
    if cc["enabled"] is False:
        cnn_ok, cnn_reason = False, "disabled in config"
    elif not torch_available():
        cnn_ok, cnn_reason = False, "torch/timm not installed"
    elif cc["enabled"] == "auto" and not gpu_available():
        cnn_ok, cnn_reason = False, "no GPU / Apple MPS found; set cnn.enabled: true to force CPU training"

    def cnn(s):
        from .cnn import CNNClassifier
        return CNNClassifier(arch=cc["arch"], pretrained=cc["pretrained"], allow_random_init=cc.get("allow_random_init", False),
                             epochs=cc["epochs"], batch_size=cc["batch_size"], lr=cc["lr"],
                             weight_decay=cc["weight_decay"], image_size=cc["image_size"], seed=s)
    C.append(Candidate("cnn_finetune", f"Fine-tuned CNN ({cc['arch']})", "image", cnn, None, 9, "cnn",
                       f"{cc['arch']} fine-tuned end-to-end on the nut crop; Grad-CAM.",
                       available=cnn_ok, unavailable_reason=cnn_reason, meta={"repeats": cc.get("repeats", 1)}))

    out = [c for c in C if c.name in want]
    for c in out:
        if not c.available:
            log.info(f"Model {c.name}: SKIPPED - {c.unavailable_reason}")
    return out
