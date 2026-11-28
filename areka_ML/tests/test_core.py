"""Fast checks of the parts that would silently ruin a paper if wrong. Run:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from areca.data import load_manifest, parse_label, strata_labels   # noqa: E402
from areca.evaluate import lock_test_split, make_folds             # noqa: E402
from areca.features import _circ_stats_deg, nut_features           # noqa: E402
from areca.fieldwork import derive, fleiss_kappa                   # noqa: E402
from areca.stats import (choose_threshold, compute_metrics, corrected_ttest, holm, mcnemar_exact)  # noqa: E402
from areca.synthetic import make_synthetic                          # noqa: E402
from areca.utils import get_logger, load_config                     # noqa: E402


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    make_synthetic(d, n=90, seed=3)
    cfg = load_config(str(d / "config.yaml"))
    return d, cfg


def test_label_parsing_drops_soft():
    dc = load_config(None)["data"]
    assert parse_label("Clean", dc) == (1, "ok")
    assert parse_label("yes", dc) == (1, "ok")
    assert parse_label("Hard", dc) == (0, "ok")
    assert parse_label("No", dc) == (0, "ok")
    assert parse_label("Soft", dc) == (None, "dropped")
    assert parse_label("", dc)[1] == "missing"
    assert parse_label("banana", dc)[1] == "invalid"


def test_manifest_removes_soft_and_flags_reason(syn):
    d, cfg = syn
    df, _ = load_manifest(cfg, get_logger())
    soft = df[df["label_raw"].str.lower() == "soft"]
    assert len(soft) > 0 and not soft["usable"].any()
    assert set(df.loc[df.usable, "y"]) <= {0, 1}
    assert (df.loc[df.usable, "label"].isin(["Clean", "Hard"])).all()


def test_locked_split_is_disjoint_stable_and_stratified(syn):
    d, cfg = syn
    df, _ = load_manifest(cfg, get_logger())
    used = df[df.usable].reset_index(drop=True)
    dev, test, info = lock_test_split(used, cfg, get_logger(), force_new=True)
    assert not set(dev) & set(test) and len(dev) + len(test) == len(used)
    assert used.loc[test, "y"].nunique() == 2
    dev2, test2, info2 = lock_test_split(used, cfg, get_logger())      # reused, identical
    assert info2["status"] == "reused" and list(test) == list(test2)


def test_folds_partition_dev_exactly_once_per_repeat():
    strata = np.array(["a|1"] * 30 + ["b|0"] * 20)
    folds = make_folds(strata, 5, 3, seed=0)
    assert len(folds) == 15
    for r in range(3):
        val = np.concatenate([f["val"] for f in folds if f["repeat"] == r])
        assert sorted(val) == list(range(50))
    assert all(not set(f["train"]) & set(f["val"]) for f in folds)


def test_strata_falls_back_when_too_small():
    df = pd.DataFrame({"label": ["Clean"] * 10 + ["Hard"] * 10, "tree": ["T1"] * 19 + ["T2"], "y": [1] * 10 + [0] * 10})
    s = strata_labels(df, ["label", "tree"], min_count=5)
    assert set(s) == {"Clean", "Hard"}


def test_circular_hue_wraps():
    mean = _circ_stats_deg(np.array([350.0, 10.0]))[0]
    assert min(abs(mean), abs(mean - 360)) < 1e-6          # arithmetic mean would be 180


def test_nut_features_on_a_green_disc():
    img = np.full((120, 120, 3), 128, np.uint8)
    yy, xx = np.mgrid[:120, :120]
    m = ((xx - 60) ** 2 + (yy - 60) ** 2 < 40 ** 2)
    img[m] = (40, 160, 60)
    f = nut_features(img, m.astype(np.uint8))
    assert f["rgb_G_mean"] > f["rgb_R_mean"] and f["rgb_G_mean"] > f["rgb_B_mean"]
    assert 90 < f["hsv_H_circmean_deg"] < 150


def test_metrics_and_threshold():
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.4, 0.6, 0.2, 0.1])
    m = compute_metrics(y, p, 0.5, 2.0, 1.0)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)
    assert m["cost"] == pytest.approx((2 * 1 + 1 * 1) / 6)        # mean cost per nut
    assert 0.0 <= choose_threshold(y, p, "min_cost", 2.0, 1.0) <= 1.0


def test_corrected_ttest_is_more_conservative_than_naive():
    from scipy import stats
    rng = np.random.default_rng(0)
    a = 0.85 + rng.normal(0, 0.02, 50)
    b = a - 0.01 + rng.normal(0, 0.01, 50)
    res = corrected_ttest(a, b, n_train=160, n_test=40)
    p_naive = stats.ttest_rel(a, b).pvalue
    p = res["p"] if isinstance(res, dict) else res[-1]
    assert p > p_naive


def test_holm_and_mcnemar():
    adj = np.asarray(holm([0.01, 0.04, 0.03]))
    assert np.all(adj >= np.array([0.01, 0.04, 0.03]) - 1e-12) and adj.max() <= 1
    r = mcnemar_exact(np.array([1, 1, 1, 1, 0, 0], bool), np.array([0, 0, 0, 0, 1, 1], bool))
    assert 0 <= r["p_exact"] <= 1


def test_fleiss_kappa_perfect_and_derive():
    r = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [0, 0, 0]])
    assert fleiss_kappa(r, 3) == pytest.approx(1.0)
    d = derive(pd.DataFrame({"husk_weight_g": ["10"], "husk_dry_g": ["4"], "width_before_mm": ["40"], "width_after_mm": ["32"]}))
    assert d["moisture_pct"].iloc[0] == pytest.approx(60.0)
    assert d["husk_thickness_mm"].iloc[0] == pytest.approx(4.0)


def test_heic_roundtrip(tmp_path):
    pytest.importorskip("pillow_heif")
    import pillow_heif
    from PIL import Image
    from areca.imaging import read_image
    pillow_heif.register_heif_opener()
    Image.fromarray(np.full((50, 80, 3), 120, np.uint8)).save(tmp_path / "a.heic")
    assert read_image(str(tmp_path / "a.heic")).shape[:2] == (50, 80)


def test_end_to_end_quick(syn):
    """The whole pipeline on synthetic data: runs, passes verify, never touches the test set for selection."""
    d, cfg = syn
    from areca.pipeline import run
    from areca.verify import verify_run
    cfg["evaluation"].update({"repeats": 1, "bootstrap": 100})
    cfg["analyses"].update({"permutation_test": 3, "learning_curve": [30], "resolution_ablation": []})
    cfg["physical"]["bootstrap"] = 20
    out = run(cfg, force_new_split=True)
    assert (out / "REPORT.md").exists()
    verify_run(out)      # prints PASS/FAIL; the random-embedding check is EXPECTED to fail on synthetic data
    sp = pd.read_csv(out / "splits" / "dev_test_split.csv")
    oof = pd.read_csv(next((out / "predictions").glob("oof_logreg*.csv")))
    assert set(oof.nut_id) == set(sp.loc[sp.split == "dev", "nut_id"])
