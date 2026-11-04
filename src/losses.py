import torch
import torch.nn as nn

class CompoundLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        loss_bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        
        B, C = probs.shape[:2]
        p_flat = probs.view(B, C, -1)
        y_flat = targets.view(B, C, -1)
        
        intersection = (p_flat * y_flat).sum(dim=-1)
        cardinality = p_flat.sum(dim=-1) + y_flat.sum(dim=-1)
        
        soft_dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss_dice = 1.0 - soft_dice.mean()
        
        return self.alpha * loss_bce + self.beta * loss_dice