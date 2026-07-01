"""BRISC 2027 dataset discovery, splitting, and paired medical-safe augmentations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset

CLASS_NAMES: Tuple[str, ...] = ("glioma", "meningioma", "pituitary", "no_tumor")
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Token patterns commonly used in BRISC filenames (e.g. brisc2025_train_00001_gl_ax_t1.jpg)
_TOKEN_TO_CLASS = {
    "gl": "glioma",
    "glioma": "glioma",
    "me": "meningioma",
    "meningioma": "meningioma",
    "pi": "pituitary",
    "pituitary": "pituitary",
    "no": "no_tumor",
    "no_tumor": "no_tumor",
    "notumor": "no_tumor",
}


@dataclass(frozen=True)
class BriscSample:
    """Single MRI slice record with optional paired segmentation mask."""

    image_path: Path
    mask_path: Optional[Path]
    label: int
    split_hint: str  # "train", "test", or "unknown"


def infer_class_from_path(path: Path) -> Optional[int]:
    """Infer 4-class tumor label from parent directories or filename tokens."""
    parts_lower = [p.lower() for p in path.parts]
    for part in parts_lower:
        normalized = part.replace("-", "_").replace(" ", "_")
        if normalized in CLASS_TO_IDX:
            return CLASS_TO_IDX[normalized]
        if "pituitary" in normalized:
            return CLASS_TO_IDX["pituitary"]
        if "meningioma" in normalized:
            return CLASS_TO_IDX["meningioma"]
        if "glioma" in normalized:
            return CLASS_TO_IDX["glioma"]
        if "no_tumor" in normalized or "notumor" in normalized:
            return CLASS_TO_IDX["no_tumor"]

    tokens = re.split(r"[_\-\s\.]+", path.stem.lower())
    for tok in tokens:
        if tok in _TOKEN_TO_CLASS:
            return CLASS_TO_IDX[_TOKEN_TO_CLASS[tok]]
    return None


def _infer_split_hint(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    if "train" in parts or "training" in parts:
        return "train"
    if "test" in parts or "testing" in parts:
        return "test"
    return "unknown"


def _is_mask_path(path: Path) -> bool:
    parts_lower = {p.lower() for p in path.parts}
    stem_lower = path.stem.lower()
    return "masks" in parts_lower or "mask" in parts_lower or stem_lower.endswith("_mask")


def _find_mask_for_image(
    img_path: Path,
    mask_by_stem: Dict[str, Path],
) -> Optional[Path]:
    """Locate matching mask by exact stem or `<stem>_mask`."""
    stem = img_path.stem
    if stem in mask_by_stem:
        return mask_by_stem[stem]
    if f"{stem}_mask" in mask_by_stem:
        return mask_by_stem[f"{stem}_mask"]
    return None


def discover_brisc_samples(data_root: str | Path) -> List[BriscSample]:
    """Discover BRISC 2027/2025 image-mask-label samples under `data_root`.

    Supports both:
    - `segmentation_task/{train,test}/{images,masks}`
    - `classification_task/{train,test}/{glioma,meningioma,pituitary,no_tumor}`
    - Flat or custom `{train,test}/{images,masks}` layouts
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    all_files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not all_files:
        raise RuntimeError(f"No image files found under {root}")

    mask_files = [p for p in all_files if _is_mask_path(p)]
    image_files = [p for p in all_files if not _is_mask_path(p)]

    # Index masks by (split_hint, stem) first, then fallback by stem
    mask_by_split_stem: Dict[Tuple[str, str], Path] = {}
    mask_by_stem: Dict[str, Path] = {}
    for m in mask_files:
        split_hint = _infer_split_hint(m)
        mask_by_split_stem[(split_hint, m.stem)] = m
        mask_by_stem[m.stem] = m

    # Prefer segmentation_task images when both classification_task and segmentation_task exist,
    # and also include any classification_task samples (such as `no_tumor`) whose stem isn't
    # already covered by segmentation_task so we neither drop classes nor double-count slices.
    seg_images = [p for p in image_files if "segmentation_task" in {part.lower() for part in p.parts}]
    if seg_images:
        seg_keys = {(_infer_split_hint(p), p.stem) for p in seg_images}
        extra_cls_images = [
            p
            for p in image_files
            if "classification_task" in {part.lower() for part in p.parts}
            and (_infer_split_hint(p), p.stem) not in seg_keys
        ]
        candidate_images = seg_images + extra_cls_images
    else:
        candidate_images = image_files

    samples: List[BriscSample] = []
    for img_path in sorted(candidate_images):
        label = infer_class_from_path(img_path)
        if label is None:
            continue
        split_hint = _infer_split_hint(img_path)
        mask_path = mask_by_split_stem.get((split_hint, img_path.stem))
        if mask_path is None:
            mask_path = _find_mask_for_image(img_path, mask_by_stem)
        samples.append(
            BriscSample(
                image_path=img_path,
                mask_path=mask_path,
                label=label,
                split_hint=split_hint,
            )
        )

    if not samples:
        raise RuntimeError(
            f"Found {len(image_files)} images under {root}, but could not infer tumor class labels. "
            "Expected class folders (glioma, meningioma, pituitary, no_tumor) or filename tokens (_gl_, _me_, _pi_, _no_)."
        )
    return samples


def split_samples(
    samples: List[BriscSample],
    val_split: float = 0.15,
    seed: int = 42,
) -> Tuple[List[BriscSample], List[BriscSample], List[BriscSample]]:
    """Split samples into (train, val, test), preserving official train/test splits when present."""
    train_pool = [s for s in samples if s.split_hint == "train"]
    test_samples = [s for s in samples if s.split_hint == "test"]

    if not train_pool:
        # No explicit train/test folders: carve out test first, then val
        labels = [s.label for s in samples]
        splitter_test = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
        train_val_idx, test_idx = next(splitter_test.split(samples, labels))
        train_pool = [samples[i] for i in train_val_idx]
        test_samples = [samples[i] for i in test_idx]

    train_labels = [s.label for s in train_pool]
    splitter_val = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(splitter_val.split(train_pool, train_labels))

    train_samples = [train_pool[i] for i in train_idx]
    val_samples = [train_pool[i] for i in val_idx]
    return train_samples, val_samples, test_samples


def build_transforms(image_size: int, is_train: bool) -> A.Compose:
    """Build paired image + mask transforms safe for brain MRI slices."""
    if is_train:
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    scale=(0.92, 1.08),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-15, 15),
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                    fill_mask=0,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


class BriscMultiTaskDataset(Dataset):
    """PyTorch Dataset returning (image, label, binary_mask, has_mask)."""

    def __init__(self, samples: List[BriscSample], image_size: int = 256, is_train: bool = True) -> None:
        self.samples = samples
        self.transforms = build_transforms(image_size=image_size, is_train=is_train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        sample = self.samples[index]
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to read image: {sample.image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if sample.mask_path is not None and sample.mask_path.exists():
            mask = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
                has_mask = False
            else:
                mask = (mask > 127).astype(np.uint8)
                has_mask = True
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            # No-tumor slices validly have an all-zero mask
            has_mask = sample.label == CLASS_TO_IDX["no_tumor"]

        augmented = self.transforms(image=image, mask=mask)
        img_tensor = augmented["image"]
        mask_tensor = augmented["mask"].unsqueeze(0).float()

        return {
            "image": img_tensor,
            "label": torch.tensor(sample.label, dtype=torch.long),
            "mask": mask_tensor,
            "has_mask": torch.tensor(has_mask, dtype=torch.bool),
            "path": str(sample.image_path),
        }
