# Bio-U-Net: Multi-Level Information Fusion for Explainable Diagnosis of Melanoma

Reference implementation for *Multi-Level Information Fusion for Explainable Diagnosis of Melanoma Using Dermoscopic Images*.

The framework combines self-supervised pretraining (SimCLR), per-indicator attention-constrained classification + segmentation (shared ResNet50 encoder + U-Net decoder), and a logistic-regression ensemble over five clinical indicators (globules, milia-like cysts, negative network, pigment network, streaks).

## Layout

| Path | What it is |
|---|---|
| `Data/` | Data-prep notebooks (`Data analystic-*-h5py.ipynb`) and the fold-1 train/val CSV splits. Generated `*.h5` files are not bundled — regenerate from the ISIC archive. |
| `Dataset/` | Reference attribute images and `ISIC_2019_Training_GroundTruth.csv`. Download the full ISIC 2018 / 2019 archives from [ISIC](https://challenge.isic-archive.com/data/). |
| `Bio-Unet-stage1/F(CLR) + F(Res) + F(Seg)/` | Stage 1 + 2: per-indicator SimCLR + ResNet50 + U-Net training (5 indicators) and Grad-CAM heatmap extraction. |
| `Bio-Unet-stage1/Mel-detection/` | Stage 3: ensemble logistic regression for melanoma classification. |
| `visualization/` | Figure-generation notebooks (qualitative overlays + per-example Continuous-Dice). |
| `tools/compute_continuous_dice.py` | Standalone evaluation script: reads `val_heatmap.h5` and prints the Continuous Dice on a chosen Grad-CAM layer. |

## Setup

```bash
conda create -n bio-unet python=3.9
conda activate bio-unet
pip install torch torchvision h5py numpy pandas scikit-learn pillow captum monai
```

The original training was done on 4× NVIDIA RTX 2080 Ti (11 GB each).

## Data preparation

1. Download from the [ISIC archive](https://challenge.isic-archive.com/data/):
   - **Dataset A** (labeled): ISIC 2018 Task 1-2 training input + Task 2 ground-truth (5 attribute masks).
   - **Dataset B** (unlabeled, for SimCLR): ISIC 2019 Task 3 training input.
2. Place the unzipped folders under `Dataset/`.
3. Run `Data/Data analystic-train-val-h5py.ipynb` and `Data/Data analystic-vat-h5py.ipynb` to produce `train.h5`, `val.h5`, `unsup.h5`.

## Training pipeline

```bash
# Stage 1 + 2: per-indicator (SimCLR pretrain + ResNet50 + U-Net)
cd "Bio-Unet-stage1/F(CLR) + F(Res) + F(Seg)/globules"
python "SIMCLR+Resnet50+Unet.py"
# repeat for milia_like_cyst, negative, pigment, streaks

# Stage 3: ensemble logistic regression for melanoma classification
cd Bio-Unet-stage1/Mel-detection
jupyter nbconvert --to notebook --execute Shallow_network.ipynb
```

Each run writes per-epoch metrics to `log.txt` and the trained weights to `record_dir/SIMCLR+Resnet50+Unet_best_model.pt`.

## Evaluation: Continuous Dice from Grad-CAM heatmaps

1. **Extract 12 Grad-CAM heatmaps** (one per ResNet50 bottleneck) for every positive validation image:

   ```bash
   cd "Bio-Unet-stage1/F(CLR) + F(Res) + F(Seg)/streaks/Generate_Heatmap_bestmodel"
   python Generate_Heatmap_GPU.py
   ```

   This loads `record_dir/SIMCLR+Resnet50+Unet_best_model.pt`, runs Grad-CAM on layers 4_0, 4_1, 4_2, 5_0, …, 7_2 (layer indices 0..11), and packs the heatmaps + ground-truth masks into `train_heatmap.h5` and `val_heatmap.h5` with datasets `heatmaps[N,12,H,W]` and `masks[N,H,W]` (uint8).

2. **Compute the per-indicator Continuous Dice** on the last-bottleneck heatmap (layer index 11):

   ```bash
   python tools/compute_continuous_dice.py path/to/val_heatmap.h5
   #   layer 11  N=...  Continuous Dice = XX.XX%

   python tools/compute_continuous_dice.py path/to/val_heatmap.h5 --all-layers
   ```

   Dice formula: `D = 2·Σ(p·m) / (Σp + Σm)` with `p = heatmap/255 ∈ [0,1]` and `m` the binarised mask, averaged over images where the indicator is present.

3. **Melanoma AUC** is reported by `Shallow_network.ipynb` after Stage-3 ensemble training; see `Bio-Unet-stage1/Mel-detection/log.txt`.
