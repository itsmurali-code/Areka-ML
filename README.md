# Areca Nut Binary Classification

> **See. Sort. Profit.** — Using Machine Learning for post-processing of agricultural harvest.

<p align="center">
  <img src="https://img.shields.io/badge/AUC-0.878-6B2FA0?style=for-the-badge" alt="AUC"/>
  <img src="https://img.shields.io/badge/Models-8-2ecc71?style=for-the-badge" alt="Models"/>
  <img src="https://img.shields.io/badge/Nuts-349-e85d26?style=for-the-badge" alt="Nuts"/>
  <img src="https://img.shields.io/badge/Device_Cost-₹3,000-1a7a4c?style=for-the-badge" alt="Cost"/>
</p>

### Built With

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge&logo=lightgbm&logoColor=white" alt="LightGBM"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logoColor=white" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/SHAP-FF6F00?style=for-the-badge&logoColor=white" alt="SHAP"/>
  <img src="https://img.shields.io/badge/DINOv2-Meta_AI-0467DF?style=for-the-badge&logo=meta&logoColor=white" alt="DINOv2"/>
  <img src="https://img.shields.io/badge/ESP32--S3-E7352C?style=for-the-badge&logo=espressif&logoColor=white" alt="ESP32"/>
  <img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HuggingFace"/>
</p>

A computer vision + ML pipeline that classifies areca nuts (*Areca catechu*) from a **single before-photo** as either:
- **Clean (y=1)** — suitable for the dehusking machine → Rashi Idi (₹118/kg fresh)
- **Hard (y=0)** — requires 40-day sun drying → Chali (₹199/kg fresh)

Mis-routing a Hard nut through the machine costs **₹129/kg** in damaged product, extra drying, and polishing.

**Key result:** Random Forest achieves **AUC 0.878** on a locked test set (n=70), using 53 handcrafted features (colour, texture, shape) from segmented nut images. An ESP32-S3-CAM device (₹3,000 / $35) can deploy this inline with the dehusking machine.

## Authors

- **Murali S.S.** — Project Intern, Computational Intelligence Lab, Dept of Aerospace Engineering, IISc Bengaluru
- **Prof. S.N. Omkar** — Chief Research Scientist, Dept of Aerospace Engineering, IISc Bengaluru

## Dataset

- 349 usable nuts from 3 trees (T15: 6–15 yr, T25: 16–25 yr, T35: 26–35 yr)
- 189 Clean, 160 Hard (after removing segmentation failures)
- Before/after photo pairs (HEIC 3080×2050 and JPEG 256×180)

> **Note:** The actual images and manifest are not included in this repo. See [Data Setup](#data-setup) below.

## Models Compared

| Model | CV AUC | Description |
|---|---|---|
| **Random Forest** | **0.867 ± 0.041** | Winner. 53 handcrafted features |
| LightGBM | 0.859 | Gradient boosting on descriptors |
| DINOv2 Linear Probe | 0.845 | Frozen ViT-B/14 embeddings + logistic regression |
| Logistic Regression | 0.817 | Colour + texture + shape features |
| DINOv2 Fusion | — | Embedding (PCA) + descriptors |
| Colour Rule | — | Single green-channel threshold |
| Tree Identity Only | 0.620 | Baseline: predict by tree age alone |
| Majority Class | 0.500 | Floor baseline |

## Protocol

- **20% locked test set** — stratified by outcome × tree, never touched during training
- **10×5 repeated stratified CV** — same folds for every model, inner 3-fold grid search
- Winner chosen by CV ROC AUC only; decision threshold learned on out-of-fold dev predictions
- **Statistical tests:** 95% bootstrap CIs, McNemar exact test, corrected resampled t-test (Nadeau & Bengio) with Holm correction, label-permutation test (p=0.010)
- **Ablations:** colour-free (AUC drops 0.865→0.718), leave-one-tree-out (LOTO)
- **Known limitation:** LOTO on T25 drops to AUC 0.39 — tree confound, needs more trees

## Economic Analysis (per 100 kg fresh nuts)

| Scenario | Revenue |
|---|---|
| No sorting (all to machine) | ₹9,675 |
| Human sorter (₹500 labour) | ₹15,044 |
| **AI classifier (₹0 sorting cost)** | **₹16,194** |
| Perfect classifier | ₹15,343 |

**AI saves ₹6,520 per 100 kg** vs no sorting — through labour elimination (₹500), time savings (3.5–4 hrs), avoided polisher electricity, and correct revenue routing.

## Features (53 total)

- **Colour:** RGB means/stds, HSV (circular hue via sin/cos), CIELAB (L*, a*, b*)
- **Texture:** GLCM (contrast, correlation, energy, homogeneity), LBP histogram
- **Shape:** area, perimeter, circularity, size fraction, solidity, eccentricity

Top SHAP features: HSV H sin, HSV V std, Lab a* std, shape size fraction.

## Installation

```bash
git clone https://github.com/<your-username>/areca-binary.git
cd areca-binary
python3 -m venv .venv && source .venv/bin/activate

# macOS
brew install libomp  # LightGBM needs it
pip install -r requirements.txt

# Linux
pip install -r requirements.txt
```

## Data Setup

1. Create the folder structure:
```
data/
  images/
    before/    # put nut photos here (HEIC or JPEG)
    after/     # optional: post-machine photos
```

2. Generate manifest template:
```bash
python run_all.py --template data/manifest.csv
```

3. Fill `data/manifest.csv` with columns:
   - `nut_id` — unique identifier (e.g., A15A01)
   - `label` — Clean, Hard, or Soft (Soft removed automatically; Grade 2 = Clean)
   - `tree_id` — tree identifier (e.g., T15, T25, T35)
   - `age_group` — tree age group
   - `before_image` — path to before photo (e.g., `before/B15A01.heic`)
   - `after_image` — optional path to after photo

4. Verify setup:
```bash
python run_all.py --check-data
```

## Usage

```bash
# Quick rehearsal (minutes)
python run_all.py --quick

# Full study
python run_all.py

# Verify results independently
python run_all.py --verify outputs/areca_binary

# Run tests
python -m pytest -q

# Smoke test with synthetic data (no real images needed)
python run_all.py --make-synthetic /tmp/syn
python run_all.py --config /tmp/syn/config.yaml
```

### Pre-fetch model weights
```bash
python run_all.py --prefetch
```
DINOv3 is gated on Hugging Face — accept the licence and run `huggingface-cli login`, otherwise DINOv2 is used automatically.

## Outputs (`outputs/<run_name>/`)

| File | Description |
|---|---|
| `REPORT.md` | Full methods + results text (read first) |
| `tables/` | CSV + LaTeX tables |
| `figures/` | PDF + PNG plots, pgfplots CSVs |
| `predictions/` | Per-nut out-of-fold and test predictions |
| `splits/` | Train/test split files |
| `qa/` | Segmentation overlays — **look at them** |
| `results.json` | Machine-readable results |
| `environment.txt` | Package versions |

## Hardware Deployment (Proposed)

**Production:** ESP32-S3-CAM (₹3,000 / $35)
- OV2640 camera, 240 MHz dual-core, 512 KB SRAM
- Classifies at 2 nuts/second inline with the feed chute
- Payback after 46 kg of nuts

**Development/Prototyping:** Raspberry Pi Zero 2W

## Project Structure

```
areca_binary/
├── run_all.py          # CLI entry point
├── config.yaml         # Study configuration
├── requirements.txt    # Python dependencies
├── areca/
│   ├── __init__.py
│   ├── pipeline.py     # Main orchestration
│   ├── data.py         # Data loading + manifest parsing
│   ├── features.py     # 53 handcrafted feature extraction
│   ├── embed.py        # DINOv2/v3 embeddings
│   ├── models.py       # Model definitions + grid search
│   ├── evaluate.py     # CV, statistical tests, ablations
│   ├── explain.py      # SHAP explanations
│   ├── figures.py      # All publication figures
│   ├── report.py       # Auto-generated REPORT.md
│   ├── stats.py        # Statistical utilities
│   ├── physical.py     # Drying kinetics, moisture models
│   ├── fieldwork.py    # Economic cost analysis
│   ├── cnn.py          # EfficientNet fine-tuning
│   ├── synthetic.py    # Synthetic data generator
│   ├── verify.py       # Independent result verification
│   └── utils.py        # Configuration, logging, helpers
├── tests/
│   └── test_core.py    # 13 unit tests
└── data/
    └── images/         # YOUR photos go here (not in repo)
```

## Citation

If you use this code, please cite:

```
Murali S.S. and S.N. Omkar, "Binary Classification of Areca Nuts for
Machine Suitability Using Computer Vision and Random Forest," Computational
Intelligence Lab, Dept of Aerospace Engineering, IISc Bengaluru, 2026.
```

## License

MIT License. See [LICENSE](LICENSE) for details.
