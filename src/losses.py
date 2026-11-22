import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridSegmentationLoss(nn.Module):
    """Combines Focal BCE, asymmetric Tversky, Foreground Dice, and empty-channel FP suppression."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "pos_weight",
            torch.tensor([2.4, 3.3, 1.2, 1.4]).view(1, 4, 1, 1),
        )
        self.register_buffer(
            "class_dice_weights",
            torch.tensor([1.30, 1.40, 0.90, 0.85]),
        )

    def forward(self, logits, targets):
        logits = torch.clamp(logits, -15.0, 15.0)
        bce_raw = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        focal_bce = ((1.0 - pt).clamp(min=1e-4) ** 1.5 * bce_raw).mean()

        bsz, ch, _, _ = probs.shape
        p_flat = probs.view(bsz, ch, -1)
        y_flat = targets.view(bsz, ch, -1)

        tp = (p_flat * y_flat).sum(dim=(0, 2))
        fp = (p_flat * (1.0 - y_flat)).sum(dim=(0, 2))
        fn = ((1.0 - p_flat) * y_flat).sum(dim=(0, 2))

        tversky_score = (tp + 1.0) / (tp + 0.42 * fp + 0.58 * fn + 1.0)
        tversky_loss = ((1.0 - tversky_score) * self.class_dice_weights).mean()

        y_sums = y_flat.sum(dim=2)
        p_sums = p_flat.sum(dim=2)
        inters = (p_flat * y_flat).sum(dim=2)
        pos_mask = y_sums > 0.5

        if pos_mask.any():
            pos_dice = (2.0 * inters[pos_mask] + 1e-2) / (
                p_sums[pos_mask] + y_sums[pos_mask] + 1e-2
            )
            pos_dice_loss = 1.0 - pos_dice.mean()
        else:
            pos_dice_loss = 0.0 * probs.sum()

        emp_mask = ~pos_mask
        if emp_mask.any():
            emp_probs = p_flat[emp_mask]
            emp_fp_loss = (emp_probs ** 2).mean() + 0.12 * emp_probs.max(dim=1).values.mean()
        else:
            emp_fp_loss = 0.0 * probs.sum()

        return (
            0.32 * focal_bce
            + 0.35 * tversky_loss
            + 0.25 * pos_dice_loss
            + 0.08 * emp_fp_loss
        )