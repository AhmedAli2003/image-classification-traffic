# Traffic Sign Classification — ResNet50 from scratch

Image classification of German traffic signs (GTSRB, 43 classes) with a **ResNet50
trained entirely from scratch** (no pretrained weights, no transfer learning), plus a
Streamlit web app for real-time predictions.

## Dataset

[GTSRB — German Traffic Sign Recognition Benchmark](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
(Kaggle): ~39,000 training images across 43 heavily imbalanced classes (from ~200 to
~2,000 images per class), plus an official 12,630-image test set labeled via `Test.csv`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# GPU (NVIDIA, CUDA 12.8):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# or CPU-only: pip install torch torchvision

pip install streamlit scikit-learn matplotlib seaborn pandas kagglehub
```

## Pipeline

```powershell
python download_data.py        # download GTSRB into ./data, print class counts
python train.py --smoke        # quick 1-epoch pipeline check on ~512 images
python train.py                # full training (~40 epochs, early stopping)
python evaluate.py             # test-set metrics + confusion matrix -> outputs/
streamlit run app.py           # web app
```

## Assignment requirement → code mapping

| Requirement | Where |
|---|---|
| Public dataset (Kaggle) | `download_data.py` — GTSRB via kagglehub |
| ResNet50 without transfer learning | `common.py` → `build_model()` uses `resnet50(weights=None)` |
| Preprocessing & augmentation | `common.py` — resize to 64×64, normalization; rotation/crop/color-jitter/translation (no flips: mirrored signs change meaning) |
| Dataset splitting | `train.py` — stratified 85/15 train/val split; official `Test.csv` set kept untouched for final evaluation |
| Training | `train.py` — Adam, label smoothing, class-weighted loss, mixed precision |
| Fine-tuning | `train.py` — `ReduceLROnPlateau` LR scheduling + early stopping (patience 10) |
| Accuracy, precision, recall, F1 per class | `evaluate.py` — `classification_report` → `outputs/classification_report.txt`, `outputs/metrics.json` |
| Confusion matrix | `evaluate.py` → `outputs/confusion_matrix.png` |
| Web app with real-time predictions | `app.py` — Streamlit, multi-file upload, top-5 probabilities |

## Design notes

- **No flips in augmentation** — horizontally mirroring a traffic sign changes its
  meaning (turn-left ↔ turn-right) or produces images that never occur in reality.
- **64×64 input** — GTSRB images range from ~15px to ~250px; small signs upscale
  poorly beyond 64px, and this size trains fast without hurting accuracy.
- **Class-weighted loss** — compensates for the heavy class imbalance.
- The best checkpoint (`models/best_model.pt`) embeds class names, validation
  accuracy and epoch, so the app is self-contained.

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub (the checkpoint `models/best_model.pt` is committed, ~90 MB).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. **Create app** → pick this repo, branch `main`, main file `app.py` → **Deploy**.

`requirements.txt` points pip at the PyTorch CPU wheel index, so the cloud build
installs the small CPU-only torch instead of the multi-GB CUDA build.
