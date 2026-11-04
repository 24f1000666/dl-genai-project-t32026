import torch
import torch.nn as nn

class DiceLoss(nn.Module):
    """Calculates Soft Dice Loss for semantic segmentation overlap."""
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        preds = preds.contiguous().view(-1)
        targets = targets.contiguous().view(-1)
        intersection = (preds * targets).sum()
        dice = (2. * intersection + self.smooth) / (preds.sum() + targets.sum() + self.smooth)
        return 1. - dice

class CompoundLoss(nn.Module):
    """Compound Loss combining Binary Cross-Entropy and Dice Loss."""
    def __init__(self, bce_weight=0.4, dice_weight=0.6):
        super(CompoundLoss, self).__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, preds, targets):
        bce_loss = self.bce(preds, targets)
        dice_loss = self.dice(preds, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss