# BRISC 2027 — Multi-Task Brain Tumor Detection

Joint **4-class tumor classification** (*Glioma*, *Meningioma*, *Pituitary*, *No tumor*) and **pixel-wise tumor segmentation** built on PyTorch and `segmentation_models_pytorch` for the **BRISC 2027** (`briscdataset/brisc2027`) MRI dataset.

* **Model Weights (Hugging Face Hub):** https://huggingface.co/Jit0777/brisc2027-multitask-unet
* **Interactive Demo:** Run `python app.py` locally (or `demo.launch(share=True)` in Google Colab) — auto-downloads weights from Hugging Face Hub.

## Test Set Results (893 Unseen MRI Slices)

| Metric | Score |
| :--- | :--- |
| **Classification Accuracy** | **98.54%** |
| **Macro-F1** | **0.9833** |
| **Segmentation Dice** | **0.8768** |
| **Segmentation IoU** | **0.8149** |

*(Trained on Kaggle GPU with `resnet34` U-Net + classification head at `384×384` resolution, mixed precision `torch.amp`, and early stopping at epoch 30.)*

## Project Structure

```text
BraintumorDetection/
├── app.py                           # Gradio demo app (local + Hugging Face Spaces)
├── configs/default.yaml             # Training, model, and task configuration
├── examples/                        # Sample BRISC 2027 test MRI slices
├── notebooks/train_kaggle_colab.ipynb  # Thin notebook for Kaggle & Google Colab GPU
├── src/
│   ├── dataset.py                   # BRISC dataset discovery, splits, paired augmentations
│   ├── losses.py                    # Cross-Entropy + (BCE + Soft Dice) multi-task loss
│   ├── metrics.py                   # Accuracy, Macro-F1, Dice, IoU
│   ├── model.py                     # Shared-encoder U-Net + classification head
│   └── utils.py                     # Kaggle/Colab data resolution, seeding, checkpoints
├── train.py                         # CLI trainer (supports --task cls | seg | multitask)
├── eval.py                          # Test evaluation + confusion matrix + mask overlays
├── smoke_test.py                    # CPU smoke test on synthetic BRISC-like data
└── requirements.txt
```

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the Gradio demo locally:**
   ```bash
   python app.py
   ```
   *(Auto-downloads `best_model.pt` from `Jit0777/brisc2027-multitask-unet` if not present locally.)*
3. **Train on Kaggle or Colab GPU:**
   Open [notebooks/train_kaggle_colab.ipynb](notebooks/train_kaggle_colab.ipynb), or run via CLI:
   ```bash
   python train.py --config configs/default.yaml --output-dir outputs/multitask
   python eval.py --checkpoint outputs/multitask/best_model.pt --output-dir outputs/multitask/eval
   ```
