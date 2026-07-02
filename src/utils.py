"""Utility helpers for seeding, config loading, Kaggle/Colab data resolution, and checkpoints."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_data_dir(explicit_dir: str = "") -> Path:
    """Resolve BRISC 2027 dataset directory across local, Kaggle, and Colab environments."""
    if explicit_dir:
        path = Path(explicit_dir)
        if not path.exists():
            raise FileNotFoundError(f"Specified data_dir does not exist: {path}")
        return path

    kaggle_candidates = [
        Path("/kaggle/input/brisc2027"),
        Path("/kaggle/input/datasets/briscdataset/brisc2027"),
    ]
    for candidate in kaggle_candidates:
        if candidate.exists():
            return candidate

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for child in kaggle_input.iterdir():
            if child.is_dir() and "brisc" in child.name.lower():
                return child

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "Dataset directory not found in /kaggle/input and 'kagglehub' is not installed. "
            "Pass --data-dir explicitly or install kagglehub."
        ) from exc

    downloaded = kagglehub.dataset_download("briscdataset/brisc2027")
    return Path(downloaded)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    config: Dict[str, Any],
) -> None:
    """Save model and training state checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "config": config,
        },
        path,
    )
