"""Classification and segmentation metric accumulators."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


class MultiTaskMetrics:
    """Accumulates predictions across an epoch and computes Accuracy, Macro-F1, Dice, and IoU."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self.cls_preds: List[int] = []
        self.cls_targets: List[int] = []
        self.dice_scores: List[float] = []
        self.iou_scores: List[float] = []

    @torch.no_grad()
    def update(
        self,
        seg_logits: torch.Tensor,
        cls_logits: torch.Tensor,
        masks: torch.Tensor,
        labels: torch.Tensor,
        has_mask: torch.Tensor,
    ) -> None:
        preds = cls_logits.argmax(dim=1).cpu().tolist()
        targs = labels.cpu().tolist()
        self.cls_preds.extend(preds)
        self.cls_targets.extend(targs)

        valid = has_mask.bool()
        if valid.any():
            probs = torch.sigmoid(seg_logits[valid])
            pred_masks = (probs > self.threshold).float().view(probs.size(0), -1)
            true_masks = (masks[valid] > 0.5).float().view(probs.size(0), -1)

            intersection = (pred_masks * true_masks).sum(dim=1)
            pred_sum = pred_masks.sum(dim=1)
            true_sum = true_masks.sum(dim=1)
            union = pred_sum + true_sum - intersection

            eps = 1e-6
            # When both ground truth and prediction are empty (e.g. no_tumor), Dice & IoU = 1.0
            both_empty = (pred_sum + true_sum) == 0
            dice = (2.0 * intersection + eps) / (pred_sum + true_sum + eps)
            iou = (intersection + eps) / (union + eps)
            dice = torch.where(both_empty, torch.ones_like(dice), dice)
            iou = torch.where(both_empty, torch.ones_like(iou), iou)

            self.dice_scores.extend(dice.cpu().tolist())
            self.iou_scores.extend(iou.cpu().tolist())

    def compute(self) -> Dict[str, float]:
        acc = accuracy_score(self.cls_targets, self.cls_preds) if self.cls_targets else 0.0
        macro_f1 = (
            f1_score(self.cls_targets, self.cls_preds, average="macro", zero_division=0)
            if self.cls_targets
            else 0.0
        )
        mean_dice = float(np.mean(self.dice_scores)) if self.dice_scores else 0.0
        mean_iou = float(np.mean(self.iou_scores)) if self.iou_scores else 0.0
        return {
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "dice": mean_dice,
            "iou": mean_iou,
        }
