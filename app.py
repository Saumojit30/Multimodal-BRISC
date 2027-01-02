"""Gradio demo app for BRISC 2027 Multi-Task Brain Tumor Detection (Classification + Segmentation).

Works both locally (loading `outputs/run2/outputs/multitask/best_model.pt` or `best_model.pt`)
and on Hugging Face Spaces (auto-downloading `best_model.pt` via `HF_MODEL_REPO`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import gradio as gr
import numpy as np
import torch

from src.dataset import CLASS_NAMES, build_transforms
from src.model import BriscMultiTaskNet

DISPLAY_NAMES: Dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary Tumor",
    "no_tumor": "No Tumor",
}


def resolve_checkpoint_path() -> Path:
    """Locate local checkpoint or download from Hugging Face Hub."""
    candidates = [
        Path(os.environ.get("BRISC_CHECKPOINT", "")) if os.environ.get("BRISC_CHECKPOINT") else None,
        Path("outputs/run2/outputs/multitask/best_model.pt"),
        Path("outputs/multitask/best_model.pt"),
        Path("best_model.pt"),
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return path

    hf_repo = os.environ.get("HF_MODEL_REPO", "Jit0777/brisc2027-multitask-unet")
    hf_filename = os.environ.get("HF_MODEL_FILENAME", "best_model.pt")
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=hf_repo, filename=hf_filename)
    return Path(downloaded)


def load_model_and_config() -> Tuple[BriscMultiTaskNet, dict, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = resolve_checkpoint_path()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    model = BriscMultiTaskNet(
        encoder_name=cfg["model"]["encoder_name"],
        encoder_weights=None,
        in_channels=cfg["model"]["in_channels"],
        num_classes=cfg["model"]["num_classes"],
        cls_dropout=cfg["model"]["cls_dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg, device


MODEL, CFG, DEVICE = load_model_and_config()
IMAGE_SIZE = int(CFG["data"]["image_size"])
TRANSFORMS = build_transforms(image_size=IMAGE_SIZE, is_train=False)


def _create_overlay(image_rgb: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    """Overlay predicted tumor mask (red fill + yellow contour) onto original MRI."""
    h, w = image_rgb.shape[:2]
    mask_resized = cv2.resize(mask_bin.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

    overlay = image_rgb.copy()
    if mask_resized.sum() == 0:
        return overlay

    red_tint = np.zeros_like(image_rgb)
    red_tint[:, :, 0] = 255
    mask_bool = mask_resized > 0
    overlay[mask_bool] = (0.55 * overlay[mask_bool] + 0.45 * red_tint[mask_bool]).astype(np.uint8)

    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 220, 0), thickness=max(1, min(h, w) // 160))
    return overlay


@torch.no_grad()
def predict(image: np.ndarray, mask_threshold: float = 0.5) -> Tuple[np.ndarray, Dict[str, float], str]:
    """Run joint classification + segmentation on an uploaded 2D MRI slice."""
    if image is None:
        raise gr.Error("Please upload a brain MRI slice image first.")

    if image.ndim == 2:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    else:
        image_rgb = image.copy()

    dummy_mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    tensor_img = TRANSFORMS(image=image_rgb, mask=dummy_mask)["image"].unsqueeze(0).to(DEVICE)

    seg_logits, cls_logits = MODEL(tensor_img)
    probs = torch.softmax(cls_logits, dim=1).squeeze(0).cpu().numpy()
    seg_probs = torch.sigmoid(seg_logits).squeeze().cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_key = CLASS_NAMES[pred_idx]
    pred_label = DISPLAY_NAMES[pred_key]

    confidences = {DISPLAY_NAMES[name]: float(probs[i]) for i, name in enumerate(CLASS_NAMES)}

    mask_bin = (seg_probs > mask_threshold).astype(np.uint8)
    if pred_key == "no_tumor":
        mask_bin[:] = 0

    overlay = _create_overlay(image_rgb, mask_bin)
    tumor_pct = 100.0 * float(mask_bin.sum()) / float(mask_bin.size)

    summary = (
        f"### Prediction: **{pred_label}** ({probs[pred_idx] * 100:.1f}% confidence)\n"
        f"- **Estimated Tumor Area:** {tumor_pct:.2f}% of slice (`{int(mask_bin.sum())}` / `{mask_bin.size}` pixels at `{IMAGE_SIZE}×{IMAGE_SIZE}`)\n"
        f"- **Model:** `{CFG['model']['encoder_name']}` Multi-Task U-Net (BRISC 2027 — 98.54% Test Acc, 0.8768 Dice)\n\n"
        "> *Disclaimer: For research and educational demonstration only. Not intended for clinical diagnosis.*"
    )
    return overlay, confidences, summary


def _discover_examples() -> List[List[object]]:
    ex_dir = Path("examples")
    if not ex_dir.exists():
        return []
    files = sorted([p for p in ex_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    return [[str(f)] for f in files]


with gr.Blocks(title="BRISC 2027 — Brain Tumor Detection") as demo:
    gr.Markdown(
        "# Brain Tumor Classification & Segmentation (BRISC 2027)\n"
        "Upload a 2D T1-weighted brain MRI slice (Axial, Coronal, or Sagittal) to predict the tumor type "
        "(**Glioma**, **Meningioma**, **Pituitary Tumor**, or **No Tumor**) and highlight the tumor region."
    )
    with gr.Row():
        with gr.Column(scale=1):
            in_image = gr.Image(type="numpy", label="Upload Brain MRI Slice")
            threshold_slider = gr.Slider(
                minimum=0.1, maximum=0.9, value=0.5, step=0.05, label="Segmentation Mask Threshold"
            )
            run_btn = gr.Button("Analyze MRI", variant="primary")
        with gr.Column(scale=1):
            out_overlay = gr.Image(type="numpy", label="Predicted Tumor Mask Overlay")
            out_probs = gr.Label(num_top_classes=4, label="Tumor Class Probabilities")
            out_summary = gr.Markdown()

    examples = _discover_examples()
    if examples:
        gr.Examples(examples=examples, inputs=in_image, label="Sample BRISC 2027 Test MRIs")

    run_btn.click(fn=predict, inputs=[in_image, threshold_slider], outputs=[out_overlay, out_probs, out_summary])


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
