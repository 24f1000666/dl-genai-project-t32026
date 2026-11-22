import math
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import WeightedRandomSampler


def get_bounded_sqrt_sampler(train_df):
    combo_counts = train_df["combo_label"].value_counts()
    n_clean = combo_counts.get("clean", 1)

    group_weights = {}
    for group, count in combo_counts.items():
        weight = min(math.sqrt(n_clean / count), 5.5)
        if "defect_a" in group or "defect_b" in group:
            weight = min(weight * 1.20, 6.5)
        group_weights[group] = weight

    sample_weights = [group_weights[label] for label in train_df["combo_label"]]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(train_df),
        replacement=True,
    )


def get_optimizer_and_scheduler(model, lr=4.5e-4, total_steps=480, weight_decay=1e-4):
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=1e-5)
    return optimizer, scheduler


def get_grad_scaler():
    return torch.amp.GradScaler("cuda")