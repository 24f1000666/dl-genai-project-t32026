# Industrial Surface Defect Detection [BSDA2001P]

End-to-end multi-label semantic segmentation pipeline for detecting and localizing four steel surface defect classes (`defect_a`, `defect_b`, `defect_c`, `defect_d`) on `128 × 800` rolled strip images.

## Project Structure

- `notebooks/`:
  - `milestone-1.ipynb`: Exploratory data analysis, class imbalance audit, and RLE decoding checks.
  - `milestone-2.ipynb`: Baseline training driver notebook.
  - `final_notebook.ipynb`: Complete end-to-end Kaggle training, ensemble calibration, error analysis, and submission pipeline.
- `src/`: Modular PyTorch package (`datasets.py`, `models.py`, `losses.py`, `optimization.py`, `train_baseline.py`, `train_final.py`, `inference.py`).
- `requirements.txt`: Python dependencies for reproducibility.

## Key Methodology

- **3-Channel Feature Engineering:** Raw grayscale (Ch 1), isotropic CLAHE `8×8` (Ch 2), and anisotropic CLAHE `4×16` + Sobel gradient magnitude (Ch 3).
- **Imbalance Handling:** Multi-label stratified `85/15` split (`combo_label`) paired with bounded square-root `WeightedRandomSampler`.
- **Hybrid Segmentation Loss:** Weighted combination of Focal BCE (`0.32`), asymmetric Tversky (`0.35`), foreground Dice (`0.25`), and empty-channel FP suppression (`0.08`).
- **Models & Ensemble:** Compares a custom `ScratchUNet` baseline against ImageNet-pretrained `EfficientNet-B3` `FPN` and `U-Net++ (SCSE)`, blended as `0.60 × U-Net++ + 0.40 × FPN` with per-class threshold, peak-confidence, and minimum-area calibration.
- **Experiment Tracking:** Training metrics and GPU telemetry logged via Weights & Biases (W&B).

## Validation Results

| Model Architecture | Backbone | Mean FG Dice | Empty Mask Accuracy | Val Competition Score |
| :--- | :--- | :---: | :---: | :---: |
| Scratch U-Net (Custom Baseline) | Trained from Scratch | 0.1259 | 0.2480 | 0.2426 |
| U-Net++ with SCSE Attention | EfficientNet-B3 + SCSE | 0.3950 | 0.6965 | 0.5449 |
| FPN (Feature Pyramid Network) | EfficientNet-B3 | 0.4833 | 0.8190 | 0.6198 |
| **Calibrated Multi-Model Ensemble** | **U-Net++ (0.60) + FPN (0.40)** | **0.4864** | **0.8093** | **0.6209** |

- **Public Leaderboard Score (after consensus pruning & morphological refinement):** `0.69734`

## Quick Start

```bash
pip install -r requirements.txt
python src/train_final.py
python src/inference.py