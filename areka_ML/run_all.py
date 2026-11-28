"""areca_binary - Clean (machine suitable) vs Hard (sun drying) from one before-photo per nut.

Typical use (see README.md):
  python run_all.py --template data/manifest.csv     # blank manifest + field-data templates
  python run_all.py --check-data                     # class ratio per tree, images found
  python run_all.py --prefetch                       # download DINOv3 / EfficientNet weights once
  python run_all.py --quick                          # fast rehearsal (2 repeats, no tuning, no CNN)
  python run_all.py                                  # the full study
  python run_all.py --verify outputs/areca_binary    # re-check a finished run from its files
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from areca.utils import deep_merge, get_logger, load_config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--quick", action="store_true", help="2 repeats, no tuning, no CNN, small bootstrap")
    ap.add_argument("--force-new-split", action="store_true", help="discard the locked test split (use only before any result is seen)")
    ap.add_argument("--check-data", action="store_true")
    ap.add_argument("--template", metavar="CSV", help="write a blank manifest + field-data templates next to CSV")
    ap.add_argument("--make-synthetic", metavar="DIR", help="write synthetic smoke-test data (NOT results) to DIR")
    ap.add_argument("--n", type=int, default=120, help="number of synthetic nuts")
    ap.add_argument("--prefetch", action="store_true", help="download the embedding / CNN weights, then stop")
    ap.add_argument("--verify", metavar="RUN_DIR")
    ap.add_argument("--pack", metavar="RUN_DIR", help="zip a finished run's tables, figures and report")
    a = ap.parse_args(argv)

    if a.verify:
        from areca.verify import verify_run
        return 0 if verify_run(a.verify) else 1
    if a.pack:
        d = Path(a.pack)
        print("wrote", shutil.make_archive(str(d) + "_pack", "zip", d, "."))
        return 0
    if a.template:
        from areca.data import manifest_template
        p = Path(a.template)
        p.parent.mkdir(parents=True, exist_ok=True)
        manifest_template(p)
        print(f"Wrote {p} and the drying / machine / cost templates beside it.")
        return 0
    if a.make_synthetic:
        from areca.synthetic import make_synthetic
        d = make_synthetic(a.make_synthetic, a.n)
        print(f"Synthetic smoke-test data in {d}. Run:  python run_all.py --config {d}/config.yaml")
        return 0

    cfg = load_config(a.config if Path(a.config).exists() else None)
    if a.run_name:
        cfg["run_name"] = a.run_name
    if a.quick:
        cfg = deep_merge(cfg, {"evaluation": {"repeats": 2, "tune": False, "bootstrap": 300},
                               "analyses": {"permutation_test": 20, "learning_curve": [40, 80]},
                               "cnn": {"enabled": False}, "physical": {"bootstrap": 100}})
        cfg["run_name"] += "_quick"
    log = get_logger()
    if a.check_data:
        from areca.data import check_data
        check_data(cfg, log)
        return 0
    if a.prefetch:
        from areca.embed import load_backbone
        from areca.cnn import prefetch
        fn, info = load_backbone(cfg["embeddings"], log)
        print("embedding backbone:", info)
        print("CNN weights:", prefetch(cfg["cnn"]))
        return 0
    from areca.pipeline import run
    out = run(cfg, force_new_split=a.force_new_split)
    print(f"\nFinished. Open {out / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
