import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

def get_optimizer_and_scheduler(model, learning_rate=1e-4, epochs=15):
    """Configures AdamW optimizer and Cosine Annealing Learning Rate Scheduler."""
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=epochs, T_mult=1, eta_min=1e-6)
    return optimizer, scheduler

def get_grad_scaler():
    """Initializes PyTorch GradScaler for Mixed Precision (AMP) Training."""
    return torch.cuda.amp.GradScaler()