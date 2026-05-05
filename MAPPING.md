# Repository contents

Reference implementation of Bio-U-Net — the main pipeline only (no ablations, no baselines, no fold 2-5 runs).

## Layout

| Path | Contents |
|---|---|
| [Data/](Data/) | HDF5/CSV data-prep notebooks (`Data analystic-*-h5py.ipynb`) and the fold-1 train/val splits. Generated `*.h5` files are excluded — regenerate from the ISIC archive. |
| [Dataset/](Dataset/) | Reference attribute images and `ISIC_2019_Training_GroundTruth.csv`. The full ISIC 2018 / 2019 image archives are not included; download from [ISIC](https://challenge.isic-archive.com/data/). |
| [Bio-Unet-stage1/F(CLR) + F(Res) + F(Seg)/](Bio-Unet-stage1/F(CLR) + F(Res) + F(Seg)/) | Stage 1 + 2 — per-indicator (`globules`, `milia_like_cyst`, `negative`, `pigment`, `streaks`) SimCLR pretraining + ResNet50 classification + U-Net segmentation, sharing the encoder. Each indicator subfolder contains `SIMCLR+Resnet50+Unet.{py,ipynb}` (training), `Generate_Heatmap_bestmodel/Generate_Heatmap_GPU.py` (Grad-CAM extraction), `H5py&PT/` (data prep), `batch_script.sh` (SLURM), and `log.txt`. |
| [Bio-Unet-stage1/Mel-detection/](Bio-Unet-stage1/Mel-detection/) | Stage 3 — `Shallow_network.ipynb` ensembles the five frozen encoders with a logistic-regression head for the final melanoma classification, plus `confusion_matrix.ipynb` and `log.txt`. |
| [visualization/](visualization/) | Figure-generation notebooks (qualitative overlays + per-example Continuous-Dice tables). |
| [tools/compute_continuous_dice.py](tools/compute_continuous_dice.py) | Standalone evaluation: reads a `val_heatmap.h5` produced by `Generate_Heatmap_GPU.py` and prints the Continuous Dice on the chosen Grad-CAM layer (default = layer 11, last bottleneck of ResNet50 block 4). |

## End-to-end flow

```
Data/Data analystic-*-h5py.ipynb
    └── train.h5 / val.h5 / unsup.h5

Bio-Unet-stage1/F(CLR) + F(Res) + F(Seg)/<indicator>/SIMCLR+Resnet50+Unet.py
    └── record_dir/SIMCLR+Resnet50+Unet_best_model.pt
    └── log.txt    (per-epoch ResNet AUC + UNet Dice)

Bio-Unet-stage1/F(CLR) + F(Res) + F(Seg)/<indicator>/Generate_Heatmap_bestmodel/Generate_Heatmap_GPU.py
    └── val_heatmap.h5  (heatmaps[N,12,H,W] + masks[N,H,W])
    └── train_heatmap.h5

tools/compute_continuous_dice.py val_heatmap.h5
    └── Continuous Dice (%)

Bio-Unet-stage1/Mel-detection/Shallow_network.ipynb
    └── Melanoma AUC (Stage 3 ensemble)
```
