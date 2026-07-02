"""CLI training script for BRISC 2027 Multi-Task (Classification + Segmentation)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import BriscMultiTaskDataset, discover_brisc_samples, split_samples
from src.losses import MultiTaskLoss
from src.metrics import MultiTaskMetrics
from src.model import BriscMultiTaskNet
from src.utils import load_config, resolve_data_dir, save_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BRISC 2027 Multi-Task Brain Tumor Model")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--data-dir", type=str, default="", help="Override dataset root directory")
    parser.add_argument("--task", type=str, choices=["cls", "seg", "multitask"], default="", help="Override task")
    parser.add_argument("--epochs", type=int, default=0, help="Override number of epochs")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size")
    parser.add_argument("--encoder", type=str, default="", help="Override encoder backbone")
    parser.add_argument("--output-dir", type=str, default="", help="Override output directory")
    return parser.parse_args()


def _selection_score(task: str, metrics: Dict[str, float]) -> float:
    if task == "cls":
        return metrics["macro_f1"]
    if task == "seg":
        return metrics["dice"]
    return 0.5 * metrics["macro_f1"] + 0.5 * metrics["dice"]


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: MultiTaskLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    grad_clip: float = 1.0,
    use_amp: bool = False,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    metrics = MultiTaskMetrics()
    total_loss = 0.0
    total_cls_loss = 0.0
    total_seg_loss = 0.0

    desc = "Train" if is_train else "Val"
    for batch in tqdm(loader, desc=desc, leave=False):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        has_mask = batch["has_mask"].to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                seg_logits, cls_logits = model(images)
                losses = criterion(seg_logits, cls_logits, masks, labels, has_mask)
                loss = losses["loss"]

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

        total_loss += loss.item()
        total_cls_loss += losses["cls_loss"].item()
        total_seg_loss += losses["seg_loss"].item()
        metrics.update(seg_logits.detach(), cls_logits.detach(), masks, labels, has_mask)

    n = max(len(loader), 1)
    summary = metrics.compute()
    summary["loss"] = total_loss / n
    summary["cls_loss"] = total_cls_loss / n
    summary["seg_loss"] = total_seg_loss / n
    return summary


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.task:
        cfg["task"] = args.task
    if args.epochs > 0:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size > 0:
        cfg["train"]["batch_size"] = args.batch_size
    if args.encoder:
        cfg["model"]["encoder_name"] = args.encoder
    if args.output_dir:
        cfg["train"]["output_dir"] = args.output_dir

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["train"]["amp"] and device.type == "cuda")

    data_dir = resolve_data_dir(args.data_dir or cfg["data"]["data_dir"])
    samples = discover_brisc_samples(data_dir)
    train_samples, val_samples, test_samples = split_samples(
        samples, val_split=cfg["data"]["val_split"], seed=cfg["seed"]
    )
    print(
        f"Dataset: {data_dir} | total={len(samples)} "
        f"| train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}"
    )

    train_ds = BriscMultiTaskDataset(train_samples, image_size=cfg["data"]["image_size"], is_train=True)
    val_ds = BriscMultiTaskDataset(val_samples, image_size=cfg["data"]["image_size"], is_train=False)

    num_workers = int(cfg["data"]["num_workers"])
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=cfg["data"]["pin_memory"] and device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=cfg["data"]["pin_memory"] and device.type == "cuda",
        persistent_workers=num_workers > 0,
    )

    model: torch.nn.Module = BriscMultiTaskNet(
        encoder_name=cfg["model"]["encoder_name"],
        encoder_weights=cfg["model"]["encoder_weights"],
        in_channels=cfg["model"]["in_channels"],
        num_classes=cfg["model"]["num_classes"],
        cls_dropout=cfg["model"]["cls_dropout"],
    ).to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = torch.nn.DataParallel(model)

    criterion = MultiTaskLoss(
        task=cfg["task"],
        cls_weight=cfg["train"]["cls_loss_weight"],
        seg_weight=cfg["train"]["seg_loss_weight"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir = Path(cfg["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    patience_counter = 0
    history = []

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            grad_clip=cfg["train"]["grad_clip"],
            use_amp=use_amp,
        )
        val_metrics = run_epoch(model, val_loader, criterion, device, use_amp=use_amp)
        scheduler.step()

        score = _selection_score(cfg["task"], val_metrics)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics, "score": score})
        print(
            f"Epoch {epoch:02d}/{cfg['train']['epochs']:02d} | "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} | "
            f"acc={val_metrics['accuracy']:.4f} f1={val_metrics['macro_f1']:.4f} "
            f"dice={val_metrics['dice']:.4f} iou={val_metrics['iou']:.4f}"
        )

        if score > best_score:
            best_score = score
            patience_counter = 0
            save_checkpoint(output_dir / "best_model.pt", model, optimizer, epoch, val_metrics, cfg)
        else:
            patience_counter += 1
            if patience_counter >= cfg["train"]["early_stopping_patience"]:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training complete. Best score={best_score:.4f}. Saved to {output_dir}")


if __name__ == "__main__":
    main()
