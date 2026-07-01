"""Evaluation script: computes test metrics, confusion matrix, and MRI + mask overlay plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.dataset import CLASS_NAMES, BriscMultiTaskDataset, discover_brisc_samples, split_samples
from src.metrics import MultiTaskMetrics
from src.model import BriscMultiTaskNet
from src.utils import resolve_data_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BRISC 2027 Multi-Task Model")
    parser.add_argument("--checkpoint", type=str, default="outputs/best_model.pt", help="Path to checkpoint")
    parser.add_argument("--data-dir", type=str, default="", help="Override dataset root directory")
    parser.add_argument("--output-dir", type=str, default="outputs/eval", help="Where to save plots and metrics")
    parser.add_argument("--num-overlays", type=int, default=6, help="Number of sample overlays to plot")
    return parser.parse_args()


def _denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = img_tensor.permute(1, 2, 0).cpu().numpy()
    img = np.clip(img * std + mean, 0.0, 1.0)
    return img


def save_overlays(
    samples_viz: List[tuple],
    save_path: Path,
) -> None:
    if not samples_viz:
        return
    n = len(samples_viz)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.2 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, (img, gt_mask, pred_mask, gt_cls, pred_cls) in enumerate(samples_viz):
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"MRI | True: {CLASS_NAMES[gt_cls]}")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(img)
        axes[row, 1].imshow(gt_mask, alpha=0.4, cmap="Greens")
        axes[row, 1].set_title("Ground Truth Mask")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(img)
        axes[row, 2].imshow(pred_mask, alpha=0.4, cmap="Reds")
        axes[row, 2].set_title(f"Pred Mask | Pred: {CLASS_NAMES[pred_cls]}")
        axes[row, 2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    data_dir = resolve_data_dir(args.data_dir or cfg["data"]["data_dir"])
    samples = discover_brisc_samples(data_dir)
    _, val_samples, test_samples = split_samples(
        samples, val_split=cfg["data"]["val_split"], seed=cfg["seed"]
    )
    eval_samples = test_samples if test_samples else val_samples

    eval_ds = BriscMultiTaskDataset(eval_samples, image_size=cfg["data"]["image_size"], is_train=False)
    eval_loader = DataLoader(eval_ds, batch_size=cfg["train"]["batch_size"], shuffle=False)

    model = BriscMultiTaskNet(
        encoder_name=cfg["model"]["encoder_name"],
        encoder_weights=None,
        in_channels=cfg["model"]["in_channels"],
        num_classes=cfg["model"]["num_classes"],
        cls_dropout=cfg["model"]["cls_dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    metrics = MultiTaskMetrics()
    viz_buffer = []

    for batch in eval_loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        masks = batch["mask"].to(device)
        has_mask = batch["has_mask"].to(device)

        seg_logits, cls_logits = model(images)
        metrics.update(seg_logits, cls_logits, masks, labels, has_mask)

        if len(viz_buffer) < args.num_overlays:
            pred_cls = cls_logits.argmax(dim=1).cpu().tolist()
            pred_masks = (torch.sigmoid(seg_logits) > 0.5).squeeze(1).cpu().numpy()
            gt_masks = masks.squeeze(1).cpu().numpy()
            gt_cls = labels.cpu().tolist()
            for i in range(images.size(0)):
                if len(viz_buffer) >= args.num_overlays:
                    break
                viz_buffer.append(
                    (_denormalize(images[i]), gt_masks[i], pred_masks[i], gt_cls[i], pred_cls[i])
                )

    summary = metrics.compute()
    print("Evaluation Summary:", json.dumps(summary, indent=2))
    print("\nClassification Report:")
    print(
        classification_report(
            metrics.cls_targets,
            metrics.cls_preds,
            target_names=list(CLASS_NAMES),
            zero_division=0,
        )
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    cm = confusion_matrix(metrics.cls_targets, metrics.cls_preds, labels=list(range(len(CLASS_NAMES))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(CLASS_NAMES))
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=20)
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    save_overlays(viz_buffer, out_dir / "pred_overlays.png")
    print(f"Saved evaluation artifacts to {out_dir}")


if __name__ == "__main__":
    main()
