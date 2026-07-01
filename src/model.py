"""Multi-task U-Net model for joint brain tumor classification and segmentation."""

from __future__ import annotations

from typing import Optional, Tuple

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class BriscMultiTaskNet(nn.Module):
    """Shared-encoder U-Net with both a segmentation decoder and a classification head."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 3,
        num_classes: int = 4,
        cls_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=1,
            aux_params={
                "pooling": "avg",
                "dropout": cls_dropout,
                "classes": num_classes,
            },
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(seg_logits, cls_logits)` with shapes `(B, 1, H, W)` and `(B, num_classes)`."""
        seg_logits, cls_logits = self.net(x)
        return seg_logits, cls_logits
