"""
Compute the Continuous Dice coefficient between Grad-CAM heatmaps and
ground-truth attribute masks, on the positive-only validation subset
(Eq. 9 / Table 2 / Table 5 in the paper).

Pipeline:
    SIMCLR+Resnet50+Unet.py     -> trains the per-indicator model, saves best
                                   checkpoint to record_dir/SIMCLR+Resnet50+Unet_best_model.pt
    Generate_Heatmap_GPU.py     -> extracts 12 Grad-CAM layers per validation
                                   image, packs them with the GT masks into
                                   val_heatmap.h5 (datasets: heatmaps[N,12,H,W],
                                   masks[N,H,W])
    compute_continuous_dice.py  -> averages the Continuous Dice on the chosen
                                   layer's heatmap (default: last bottleneck,
                                   layer index 11) over images where the
                                   indicator is present.

Continuous Dice on a single image, with prediction p in [0,1] and binary mask m:
    D = 2 * sum(p * m) / (sum(p) + sum(m))

Usage:
    python compute_continuous_dice.py path/to/val_heatmap.h5
    python compute_continuous_dice.py path/to/val_heatmap.h5 --layer 11
    python compute_continuous_dice.py path/to/val_heatmap.h5 --all-layers
"""

import argparse
import h5py
import numpy as np


def continuous_dice(heatmap_uint8: np.ndarray, mask_uint8: np.ndarray) -> np.ndarray:
    """Per-image Continuous Dice for a stack of (H, W) maps.
    Heatmap is divided by 255 to map to [0, 1]; mask is binarised."""
    h = heatmap_uint8.astype(np.float32) / 255.0
    m = (mask_uint8 > 0).astype(np.float32)
    inter = (h * m).sum(axis=(1, 2))
    eps = 1e-8
    return (2.0 * inter + eps) / (h.sum(axis=(1, 2)) + m.sum(axis=(1, 2)) + eps)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("h5_path", help="Path to val_heatmap.h5")
    ap.add_argument("--layer", type=int, default=11,
                    help="Grad-CAM layer index to evaluate (default 11 = last bottleneck "
                         "of block 4 in ResNet50, matches paper).")
    ap.add_argument("--all-layers", action="store_true",
                    help="Print Continuous Dice for all 12 layers instead of one.")
    args = ap.parse_args()

    with h5py.File(args.h5_path, "r") as f:
        masks = f["masks"][:]                      # (N, H, W) uint8
        keep = (masks > 0).reshape(masks.shape[0], -1).any(axis=1)
        masks = masks[keep]
        heatmaps_ds = f["heatmaps"]                # (N, 12, H, W) uint8
        n_layers = heatmaps_ds.shape[1]

        if args.all_layers:
            print(f"# {args.h5_path}  (positive samples: {keep.sum()})")
            print(f"{'layer':>5} {'mean Dice':>11}")
            for L in range(n_layers):
                h = heatmaps_ds[:, L][keep]
                d = continuous_dice(h, masks).mean() * 100
                print(f"{L:>5d} {d:>10.2f}%")
        else:
            h = heatmaps_ds[:, args.layer][keep]
            d = continuous_dice(h, masks).mean() * 100
            print(f"layer {args.layer}  N={keep.sum()}  Continuous Dice = {d:.2f}%")


if __name__ == "__main__":
    main()
