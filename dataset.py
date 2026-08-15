"""
dataset.py — SpeedPlusHeatmapDataset
Loads SPEED+ synthetic images paired with pre-computed .npz keypoint maps.

.npz file layout (from kptsmap/):
    arr_0: (H, W, 11)  full-res float64 Gaussian heatmaps, values in [0, 1]
    arr_1: (N_visible, 2)  2D keypoint pixel coords [x, y] in full-res image
           space -- COMPACTED to only the visible keypoints, in the same
           order as the True entries in arr_3. NOT a fixed (11, 2) array --
           this was the source of a real bug: earlier code assumed a fixed
           11-row array, but the generation script only writes visible
           points. Reconstructed to full length via `vis` right after load
           (see __getitem__) so every array is (11, ...) and index-aligned
           from that point on.
    arr_2: (3, 11)     3D body-frame keypoint coords [m]
    arr_3: (11,)       bool visibility mask (True = in-frame)

The Dataset:
  - Reads the .npz for each sample to get 2D keypoints + visibility.
  - Reconstructs the compacted 2D keypoints into a fixed (11, 2) array,
    placing each visible point back at its true index and leaving
    invisible entries as zero -- keeps everything downstream index-aligned
    with `vis`.
  - Loads the corresponding image, resizes to IMG_SIZE × IMG_SIZE.
  - Scales the 2D keypoints from native (1920×1200) → IMG_SIZE space.
  - Applies random crop/scale augmentation (no flips — spacecraft asymmetry).
  - Renders fresh Gaussian heatmaps at HEATMAP_SIZE × HEATMAP_SIZE.
  - Returns: image tensor, heatmap tensor, 2D keypoints (scaled), 3D keypoints,
             visibility mask, and ground-truth pose (t, q) from the JSON.
"""

import os
import json
import glob
import random
import math

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

# ── Constants ─────────────────────────────────────────────────────────────────
IMG_SIZE     = 512          # square input fed to model
HEATMAP_SIZE = 64           # output heatmap spatial size (8× downsample)
NATIVE_W     = 1920         # SPEED+ sensor native width
NATIVE_H     = 1200         # SPEED+ sensor native height
SIGMA        = 2.0          # Gaussian sigma in heatmap pixels
NUM_KPTS     = 11

# ImageNet normalisation for ImageNet-pretrained ResNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _render_gaussian_heatmap(kpts_hm: np.ndarray,
                              visibility: np.ndarray,
                              hm_size: int = HEATMAP_SIZE,
                              sigma: float = SIGMA) -> np.ndarray:
    """
    Render (NUM_KPTS, hm_size, hm_size) float32 Gaussian heatmaps.

    Args:
        kpts_hm:    (11, 2) keypoint [x, y] coords already in heatmap space
        visibility: (11,)   bool mask
    Returns:
        heatmaps: (11, hm_size, hm_size) float32, values in [0, 1]
    """
    heatmaps = np.zeros((NUM_KPTS, hm_size, hm_size), dtype=np.float32)
    xs = np.arange(hm_size, dtype=np.float32)
    ys = np.arange(hm_size, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)  # (hm_size, hm_size)

    for i in range(NUM_KPTS):
        if not visibility[i]:
            continue
        cx, cy = kpts_hm[i]  # x → col, y → row
        # Clamp to check if keypoint is within heatmap bounds
        if cx < 0 or cx >= hm_size or cy < 0 or cy >= hm_size:
            continue
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        heatmaps[i] = blob.astype(np.float32)

    return heatmaps


def _normalize_image(img_tensor: torch.Tensor) -> torch.Tensor:
    """Apply ImageNet mean/std normalisation to a (C, H, W) float32 tensor in [0,1]."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD,  dtype=torch.float32).view(3, 1, 1)
    return (img_tensor - mean) / std


# ── Dataset ───────────────────────────────────────────────────────────────────

class SpeedPlusHeatmapDataset(Dataset):
    """
    SPEED+ heatmap dataset.

    Args:
        kptsmap_dir: path to the kptsmap/ folder (contains img*.npz files)
        images_dir:  path to speedplusv2/synthetic/images/
        json_path:   path to train.json (provides ground-truth pose per image)
        indices:     optional list of integer indices into the sorted npz file list
                     (used to define train/val splits)
        augment:     if True, apply random crop/scale augmentation
        img_size:    square image size fed to the model (default 512)
        heatmap_size: output heatmap spatial size (default 64)
        sigma:       Gaussian sigma in heatmap pixels (default 2.0)
        subset_n:    if given and indices is None, randomly sample this many files
    """

    def __init__(
        self,
        kptsmap_dir: str,
        images_dir:  str,
        json_path:   str,
        indices:     list | None = None,
        file_list:   list | None = None,
        augment:     bool = False,
        img_size:    int  = IMG_SIZE,
        heatmap_size: int = HEATMAP_SIZE,
        sigma:       float = SIGMA,
        subset_n:    int | None = None,
    ):
        self.kptsmap_dir  = kptsmap_dir
        self.images_dir   = images_dir
        self.img_size     = img_size
        self.heatmap_size = heatmap_size
        self.sigma        = sigma
        self.augment      = augment

        # Build filename → pose lookup from JSON
        with open(json_path) as f:
            entries = json.load(f)
        self.pose_lookup = {
            e["filename"]: {
                "t": np.array(e["r_Vo2To_vbs_true"], dtype=np.float32),
                "q": np.array(e["q_vbs2tango_true"],  dtype=np.float32),
            }
            for e in entries
        }

        if file_list is not None:
            all_npz = file_list
        else:
            all_npz = sorted(glob.glob(os.path.join(kptsmap_dir, "*.npz")))
            if indices is not None:
                all_npz = [all_npz[i] for i in indices]
            elif subset_n is not None:
                rng = random.Random(42)
                all_npz = rng.sample(all_npz, min(subset_n, len(all_npz)))

        # Keep files that have a pose entry in the JSON
        self.samples = []
        for npz_path in all_npz:
            stem    = os.path.basename(npz_path).replace(".npz", "")
            img_fn  = stem + ".jpg"
            img_path = os.path.join(images_dir, img_fn)
            if img_fn in self.pose_lookup:
                self.samples.append({
                    "npz":     npz_path,
                    "img":     img_path,
                    "img_fn":  img_fn,
                })

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No valid samples found. Check kptsmap_dir='{kptsmap_dir}', "
                f"images_dir='{images_dir}', json_path='{json_path}'."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]

        # ── Load keypoint data ───────────────────────────────────────────────
        npz = np.load(s["npz"], allow_pickle=True)
        vis = npz["arr_3"].astype(bool)          # (11,)

        # arr_1 and arr_2 are COMPACTED to only the visible keypoints
        # (N_visible, 2) and (3, N_visible) in the same order as the True
        # entries in `vis` -- not fixed 11-element arrays. Reconstruct fixed-length
        # (11, 2) and (3, 11) arrays here so every downstream array (kpts2d,
        # vis, kpts3d) is index-aligned by keypoint id and uniform in size across
        # batch samples. Invisible entries are left as zero.
        kpts2d_raw = npz["arr_1"].astype(np.float32)   # (N_visible, 2)
        kpts2d = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        kpts2d[vis] = kpts2d_raw

        kpts3d_raw = npz["arr_2"].astype(np.float32)   # (3, N_visible)
        kpts3d = np.zeros((3, NUM_KPTS), dtype=np.float32)
        kpts3d[:, vis] = kpts3d_raw

        # ── Load and resize image ────────────────────────────────────────────
        img = Image.open(s["img"]).convert("RGB")
        orig_w, orig_h = img.size  # should be NATIVE_W × NATIVE_H

        # Scale 2D keypoints from native → IMG_SIZE space BEFORE any augmentation
        scale_x = self.img_size / orig_w
        scale_y = self.img_size / orig_h
        kpts2d_scaled = kpts2d.copy()
        kpts2d_scaled[:, 0] *= scale_x   # x
        kpts2d_scaled[:, 1] *= scale_y   # y

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)

        # ── Optional augmentation: random scale + crop ───────────────────────
        if self.augment:
            img, kpts2d_scaled, vis = self._random_scale_crop(
                img, kpts2d_scaled, vis
            )

        # ── Map keypoints from IMG_SIZE → HEATMAP_SIZE space ─────────────────
        hm_scale = self.heatmap_size / self.img_size
        kpts2d_hm = kpts2d_scaled * hm_scale  # (11, 2) in heatmap px coords

        # Update visibility: mask out keypoints outside heatmap bounds
        for i in range(NUM_KPTS):
            if vis[i]:
                cx, cy = kpts2d_hm[i]
                if cx < 0 or cx >= self.heatmap_size or cy < 0 or cy >= self.heatmap_size:
                    vis[i] = False

        # ── Render Gaussian heatmaps ─────────────────────────────────────────
        heatmaps = _render_gaussian_heatmap(
            kpts2d_hm, vis, self.heatmap_size, self.sigma
        )  # (11, H_hm, W_hm) float32

        # ── Convert image to normalised tensor ───────────────────────────────
        img_tensor = TF.to_tensor(img)          # (3, H, W) float32 in [0,1]
        img_tensor = _normalize_image(img_tensor)

        # ── Ground-truth pose ─────────────────────────────────────────────────
        pose = self.pose_lookup[s["img_fn"]]

        return {
            "image":    img_tensor,                          # (3, 512, 512)
            "heatmaps": torch.from_numpy(heatmaps),          # (11, 64, 64)
            "vis":      torch.from_numpy(vis.astype(np.float32)),  # (11,)
            "kpts2d_img": torch.from_numpy(kpts2d_scaled),  # (11, 2) img-space
            "kpts2d_hm":  torch.from_numpy(kpts2d_hm),      # (11, 2) heatmap-space
            "kpts3d":   torch.from_numpy(kpts3d),            # (3, 11)
            "t":        torch.from_numpy(pose["t"]),         # (3,)
            "q":        torch.from_numpy(pose["q"]),         # (4,)  wxyz
            "img_fn":   s["img_fn"],
        }

    # ── Augmentation ──────────────────────────────────────────────────────────

    def _random_scale_crop(
        self,
        img: Image.Image,
        kpts: np.ndarray,
        vis: np.ndarray,
        scale_range: tuple = (0.85, 1.15),
        crop_jitter: float = 0.1,
    ):
        """
        Random scale then center-crop back to img_size.
        Updates 2D keypoints and visibility accordingly.

        Args:
            img:         PIL Image, already at (img_size, img_size)
            kpts:        (11, 2) float32 in img_size pixel coords
            vis:         (11,) bool
            scale_range: (min, max) scale factors
            crop_jitter: max fractional offset from center for crop origin
        Returns:
            img, kpts, vis (all updated)
        """
        S = self.img_size
        scale = random.uniform(*scale_range)
        new_size = int(S * scale)

        # Resize
        img = img.resize((new_size, new_size), Image.BILINEAR)
        kpts = kpts * scale

        # Random crop back to S × S
        max_offset = int(crop_jitter * new_size)
        cx0 = (new_size - S) // 2 + random.randint(-max_offset, max_offset)
        cy0 = (new_size - S) // 2 + random.randint(-max_offset, max_offset)
        cx0 = max(0, min(cx0, new_size - S))
        cy0 = max(0, min(cy0, new_size - S))

        img = img.crop((cx0, cy0, cx0 + S, cy0 + S))
        kpts[:, 0] -= cx0
        kpts[:, 1] -= cy0

        # Update visibility for out-of-crop keypoints
        for i in range(NUM_KPTS):
            if vis[i]:
                x, y = kpts[i]
                if x < 0 or x >= S or y < 0 or y >= S:
                    vis[i] = False

        return img, kpts, vis


# ── Convenience split builder ─────────────────────────────────────────────────

def build_train_val_datasets(
    kptsmap_dir: str,
    images_dir:  str,
    json_path:   str,
    subset_n:    int  = 5000,
    val_frac:    float = 0.2,
    augment_train: bool = True,
    img_size:    int  = IMG_SIZE,
    heatmap_size: int = HEATMAP_SIZE,
    sigma:       float = SIGMA,
    seed:        int  = 42,
) -> tuple["SpeedPlusHeatmapDataset", "SpeedPlusHeatmapDataset"]:
    """
    Build train and validation dataset objects from a random subset of kptsmap files.

    Returns:
        (train_dataset, val_dataset)
    """
    all_npz = sorted(glob.glob(os.path.join(kptsmap_dir, "*.npz")))
    rng = random.Random(seed)
    selected = rng.sample(all_npz, min(subset_n, len(all_npz)))

    n_val   = int(len(selected) * val_frac)
    n_train = len(selected) - n_val
    train_files = selected[:n_train]
    val_files   = selected[n_train:]

    train_ds = SpeedPlusHeatmapDataset(
        kptsmap_dir, images_dir, json_path,
        file_list=train_files, augment=augment_train,
        img_size=img_size, heatmap_size=heatmap_size, sigma=sigma,
    )
    val_ds = SpeedPlusHeatmapDataset(
        kptsmap_dir, images_dir, json_path,
        file_list=val_files, augment=False,
        img_size=img_size, heatmap_size=heatmap_size, sigma=sigma,
    )
    return train_ds, val_ds


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    ROOT = os.path.dirname(__file__)
    train_ds, val_ds = build_train_val_datasets(
        kptsmap_dir = os.path.join(ROOT, "kptsmap"),
        images_dir  = os.path.join(ROOT, "speedplusv2", "synthetic", "images"),
        json_path   = os.path.join(ROOT, "speedplusv2", "synthetic", "train.json"),
        subset_n    = 20,
        val_frac    = 0.2,
    )
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")
    item = train_ds[0]
    for k, v in item.items():
        if hasattr(v, "shape"):
            print(f"  {k}: {v.shape}  dtype={v.dtype}")
        else:
            print(f"  {k}: {v}")
    print("dataset.py smoke test passed ✓")