# Industrial Surface Defect Detection [BSDA2001P]

End-to-end deep learning segmentation pipeline for industrial surface anomaly detection.

## Project Structure
- `notebooks/`: Driver notebooks for EDA (`milestone-1.ipynb`), baseline training (`milestone-2.ipynb`), and final ensemble execution (`final_notebook.ipynb`).
- `src/`: Modular PyTorch scripts covering dataset loading, RLE decoding, custom losses, model architectures, bounded sampling, and TTA inference.
- `reports/`: Milestone and final project evaluation reports.
- `requirements.txt`: Python package dependencies for reproducibility.

## Key Methodology
- **Data & Augmentation**: Dynamic Kaggle/Local path resolution, CLAHE texture enhancement, and horizontal/vertical flip augmentations.
- **Architecture & Loss**: 3-model ensemble utilizing pretrained encoders with a compound BCE + Dice + Focal loss formulation.
- **Optimization & Inference**: Bounded square-root class balancing sampler, Cosine Annealing scheduler, 4-view Test-Time Augmentation (TTA), and joint post-processing threshold calibration.