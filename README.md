# BRISC 2027 — Multi-Task Brain Tumor Detection

Joint **4-class tumor classification** (*Glioma*, *Meningioma*, *Pituitary*, *No tumor*) and **pixel-wise tumor segmentation** built on PyTorch and `segmentation_models_pytorch` for the **BRISC 2027** (`briscdataset/brisc2027`) MRI dataset.

## Project Structure

```text
BraintumorDetection/
├── configs/default.yaml             # Training, model, and task configuration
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

## Quickstart (Step-by-Step)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run local CPU smoke test:**
   ```bash
   python smoke_test.py
   ```
3. **Train on Kaggle or Colab GPU:**
   Open [notebooks/train_kaggle_colab.ipynb](notebooks/train_kaggle_colab.ipynb), or run directly via CLI:
   ```bash
   # Optional Step 1: Classification-only baseline
   python train.py --task cls --epochs 5 --output-dir outputs/cls_baseline

   # Step 2: Joint Multi-Task (Classification + Segmentation)
   python train.py --task multitask --epochs 25 --output-dir outputs/multitask
   ```
4. **Evaluate & visualize:**
   ```bash
   python eval.py --checkpoint outputs/multitask/best_model.pt --output-dir outputs/multitask/eval
   ```
