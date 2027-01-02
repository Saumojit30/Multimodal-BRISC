"""Streamlit demo app for BRISC 2027 Multi-Task Brain Tumor Detection.

Designed for free deployment on Streamlit Community Cloud (share.streamlit.io).
Auto-downloads `best_model.pt` from Hugging Face Hub (`Jit0777/brisc2027-multitask-unet`)
when not present locally.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.dataset import CLASS_NAMES, build_transforms
from src.model import BriscMultiTaskNet

DISPLAY_NAMES: Dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary Tumor",
    "no_tumor": "No Tumor",
}


def resolve_checkpoint_path() -> Path:
    candidates = [
        Path(os.environ.get("BRISC_CHECKPOINT", "")) if os.environ.get("BRISC_CHECKPOINT") else None,
        Path("outputs/run2/outputs/multitask/best_model.pt"),
        Path("outputs/multitask/best_model.pt"),
        Path("best_model.pt"),
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return path

    from huggingface_hub import hf_hub_download

    hf_repo = os.environ.get("HF_MODEL_REPO", "Jit0777/brisc2027-multitask-unet")
    hf_filename = os.environ.get("HF_MODEL_FILENAME", "best_model.pt")
    return Path(hf_hub_download(repo_id=hf_repo, filename=hf_filename))


@st.cache_resource(show_spinner="Loading BRISC 2027 multi-task model...")
def load_model() -> Tuple[BriscMultiTaskNet, dict, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(resolve_checkpoint_path(), map_location=device, weights_only=False)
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


def create_overlay(image_rgb: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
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
def run_inference(
    model: BriscMultiTaskNet,
    cfg: dict,
    device: torch.device,
    image_rgb: np.ndarray,
    mask_threshold: float,
) -> Tuple[np.ndarray, Dict[str, float], np.ndarray]:
    image_size = int(cfg["data"]["image_size"])
    transforms = build_transforms(image_size=image_size, is_train=False)
    dummy_mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    tensor_img = transforms(image=image_rgb, mask=dummy_mask)["image"].unsqueeze(0).to(device)

    seg_logits, cls_logits = model(tensor_img)
    probs = torch.softmax(cls_logits, dim=1).squeeze(0).cpu().numpy()
    seg_probs = torch.sigmoid(seg_logits).squeeze().cpu().numpy()

    pred_key = CLASS_NAMES[int(np.argmax(probs))]
    mask_bin = (seg_probs > mask_threshold).astype(np.uint8)
    if pred_key == "no_tumor":
        mask_bin[:] = 0

    confidences = {DISPLAY_NAMES[name]: float(probs[i]) for i, name in enumerate(CLASS_NAMES)}
    overlay = create_overlay(image_rgb, mask_bin)
    return overlay, confidences, mask_bin


def main() -> None:
    st.set_page_config(page_title="BRISC 2027 — Brain Tumor Detection", page_icon="🧠", layout="wide")
    st.title("🧠 Brain Tumor Classification & Segmentation (BRISC 2027)")
    st.write(
        "Upload a 2D T1-weighted brain MRI slice (Axial, Coronal, or Sagittal) or pick a sample below "
        "to predict the tumor type and highlight the tumor region."
    )

    with st.sidebar:
        st.header("Settings")
        mask_threshold = st.slider("Segmentation Mask Threshold", 0.10, 0.90, 0.50, 0.05)
        st.markdown("---")
        st.subheader("Model Benchmark (893 Test MRIs)")
        st.markdown(
            "- **Accuracy:** 98.54%\n"
            "- **Macro-F1:** 0.9833\n"
            "- **Dice:** 0.8768\n"
            "- **IoU:** 0.8149\n\n"
            "[Model on HF Hub](https://huggingface.co/Jit0777/brisc2027-multitask-unet) · "
            "[GitHub](https://github.com/Saumojit30/Multimodal-BRISC)"
        )

    examples_dir = Path("examples")
    sample_files = sorted(examples_dir.glob("*.jpg")) if examples_dir.exists() else []
    sample_options = ["Upload my own MRI"] + [p.name for p in sample_files]

    choice = st.selectbox("Choose a sample MRI or upload your own:", sample_options, index=1 if sample_files else 0)
    uploaded = st.file_uploader("Upload Brain MRI Slice (.jpg, .png)", type=["jpg", "jpeg", "png"])

    image_rgb = None
    if uploaded is not None:
        image_rgb = np.array(Image.open(uploaded).convert("RGB"))
    elif choice != "Upload my own MRI":
        image_rgb = np.array(Image.open(examples_dir / choice).convert("RGB"))

    if image_rgb is None:
        st.info("Select a sample MRI or upload an image to run analysis.")
        return

    model, cfg, device = load_model()
    overlay, confidences, mask_bin = run_inference(model, cfg, device, image_rgb, mask_threshold)

    top_label = max(confidences, key=confidences.get)
    top_conf = confidences[top_label] * 100.0
    tumor_pct = 100.0 * float(mask_bin.sum()) / float(mask_bin.size)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image_rgb, caption="Input MRI Slice", use_container_width=True)
    with col2:
        st.image(overlay, caption="Predicted Tumor Mask Overlay", use_container_width=True)

    st.subheader(f"Prediction: {top_label} ({top_conf:.1f}% confidence)")
    st.write(f"**Estimated Tumor Area:** {tumor_pct:.2f}% of slice (`{int(mask_bin.sum())}` / `{mask_bin.size}` pixels)")

    for label, score in sorted(confidences.items(), key=lambda x: x[1], reverse=True):
        st.progress(score, text=f"{label}: {score * 100:.1f}%")

    st.caption("Disclaimer: For research and educational demonstration only. Not intended for clinical diagnosis.")


if __name__ == "__main__":
    main()
