"""CPU smoke test using synthetic BRISC-2027-like images and masks."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from src.dataset import CLASS_NAMES


def create_synthetic_brisc_dataset(root: Path, num_per_class: int = 4) -> None:
    """Create a tiny synthetic BRISC-style directory tree for end-to-end testing."""
    rng = np.random.default_rng(42)
    for split in ("train", "test"):
        img_dir = root / "segmentation_task" / split / "images"
        mask_dir = root / "segmentation_task" / split / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        token_map = {
            "glioma": "gl",
            "meningioma": "me",
            "pituitary": "pi",
            "no_tumor": "no",
        }
        for cls_name in CLASS_NAMES:
            tok = token_map[cls_name]
            for i in range(num_per_class):
                stem = f"brisc2027_{split}_{i:03d}_{tok}_ax_t1"
                img = rng.integers(20, 180, size=(128, 128, 3), dtype=np.uint8)
                mask = np.zeros((128, 128), dtype=np.uint8)
                if cls_name != "no_tumor":
                    cv2.circle(img, (64, 64), 22, (230, 230, 230), -1)
                    cv2.circle(mask, (64, 64), 22, 255, -1)
                cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
                cv2.imwrite(str(mask_dir / f"{stem}.png"), mask)


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="brisc_smoke_"))
    try:
        data_dir = tmp_dir / "data"
        out_dir = tmp_dir / "outputs"
        create_synthetic_brisc_dataset(data_dir, num_per_class=4)

        # Write a lightweight config without ImageNet weight download for offline/fast CPU test
        cfg_path = tmp_dir / "smoke_config.yaml"
        cfg_path.write_text(
            "\n".join(
                [
                    "seed: 42",
                    'task: "multitask"',
                    "data:",
                    f'  data_dir: "{data_dir.as_posix()}"',
                    "  image_size: 128",
                    "  val_split: 0.25",
                    "  num_workers: 0",
                    "  pin_memory: false",
                    "model:",
                    '  encoder_name: "resnet18"',
                    "  encoder_weights: null",
                    "  in_channels: 3",
                    "  num_classes: 4",
                    "  cls_dropout: 0.1",
                    "train:",
                    "  epochs: 1",
                    "  batch_size: 4",
                    "  lr: 0.001",
                    "  weight_decay: 0.0001",
                    "  amp: false",
                    "  grad_clip: 1.0",
                    "  cls_loss_weight: 1.0",
                    "  seg_loss_weight: 1.0",
                    "  early_stopping_patience: 3",
                    f'  output_dir: "{out_dir.as_posix()}"',
                ]
            ),
            encoding="utf-8",
        )

        print("Running train.py smoke test...")
        subprocess.run(
            [sys.executable, "train.py", "--config", str(cfg_path)],
            check=True,
        )

        print("Running eval.py smoke test...")
        subprocess.run(
            [
                sys.executable,
                "eval.py",
                "--checkpoint",
                str(out_dir / "best_model.pt"),
                "--data-dir",
                str(data_dir),
                "--output-dir",
                str(out_dir / "eval"),
                "--num-overlays",
                "2",
            ],
            check=True,
        )
        print("SMOKE TEST PASSED!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
