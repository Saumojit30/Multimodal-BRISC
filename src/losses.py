"""Multi-task loss functions for joint classification and segmentation."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute batch-averaged soft Dice loss from raw logits and binary targets."""
    probs = torch.sigmoid(logits)
    probs = probs.view(probs.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    intersection = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


class MultiTaskLoss(nn.Module):
    """Combined Cross-Entropy + (BCE + Soft Dice) loss supporting cls, seg, and multitask modes."""

    def __init__(
        self,
        task: str = "multitask",
        cls_weight: float = 1.0,
        seg_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if task not in {"cls", "seg", "multitask"}:
            raise ValueError(f"Unsupported task '{task}'. Choose from 'cls', 'seg', 'multitask'.")
        self.task = task
        self.cls_weight = cls_weight
        self.seg_weight = seg_weight
        self.ce = nn.CrossEntropyLoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        seg_logits: torch.Tensor,
        cls_logits: torch.Tensor,
        masks: torch.Tensor,
        labels: torch.Tensor,
        has_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        zero = seg_logits.new_tensor(0.0)
        cls_loss = zero
        seg_loss = zero

        if self.task in {"cls", "multitask"}:
            cls_loss = self.ce(cls_logits, labels)

        if self.task in {"seg", "multitask"}:
            valid = has_mask.bool()
            if valid.any():
                valid_logits = seg_logits[valid]
                valid_masks = masks[valid]
                seg_loss = 0.5 * self.bce(valid_logits, valid_masks) + 0.5 * soft_dice_loss(
                    valid_logits, valid_masks
                )

        total = self.cls_weight * cls_loss + self.seg_weight * seg_loss
        return {"loss": total, "cls_loss": cls_loss, "seg_loss": seg_loss}
