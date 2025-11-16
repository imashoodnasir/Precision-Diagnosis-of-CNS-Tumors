
from __future__ import annotations
import os
from pathlib import Path
from typing import Tuple, List, Dict
import random
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader

def list_nifti(root: str | Path) -> List[Path]:
    root = Path(root)
    return sorted([p for p in root.rglob("*.nii") if "seg" not in p.name.lower()])

class MultiDomainPatchDataset(Dataset):
    """Multi-domain dataset that:
    - loads 4-channel MRI volumes (T1, T1ce, T2, FLAIR) per subject,
    - loads a corresponding segmentation mask,
    - assigns a classification label and domain id,
    - extracts random 3D patches on-the-fly.
    The exact naming convention is left flexible and may need adaptation.
    """

    def __init__(
        self,
        brats_root: str,
        rembrandt_root: str,
        patch_size: Tuple[int, int, int] = (32, 32, 32),
        mode: str = "train",
        split: Dict[str, float] | None = None,
    ):
        super().__init__()
        self.brats_root = Path(brats_root)
        self.rembrandt_root = Path(rembrandt_root)
        self.patch_size = patch_size
        self.mode = mode

        self.samples = []  # list of dicts: { 'img': Path, 'seg': Path, 'label': int, 'domain': int }

        # Simple example: assume each dataset has subfolders with 'images' and 'labels'
        self._gather_samples(self.brats_root, domain_id=0)
        self._gather_samples(self.rembrandt_root, domain_id=1)

        if not self.samples:
            raise RuntimeError("No samples found. Please adapt dataset paths and naming conventions.")

        # Shuffle and split into train/val/test
        rng = random.Random(42)
        rng.shuffle(self.samples)
        n = len(self.samples)
        if split is None:
            split = {"train": 0.7, "val": 0.15, "test": 0.15}
        n_train = int(split["train"] * n)
        n_val = int(split["val"] * n)
        if mode == "train":
            self.samples = self.samples[:n_train]
        elif mode == "val":
            self.samples = self.samples[n_train:n_train + n_val]
        else:
            self.samples = self.samples[n_train + n_val:]

    def _gather_samples(self, root: Path, domain_id: int):
        images_dir = root / "images"
        labels_dir = root / "labels"
        if not images_dir.exists():
            return
        for img_file in images_dir.glob("*_t1.nii*"):
            sid = img_file.name.replace("_t1.nii", "").replace("_t1.nii.gz", "")
            t1 = img_file
            t1ce = images_dir / f"{sid}_t1ce.nii.gz"
            if not t1ce.exists():
                t1ce = images_dir / f"{sid}_t1ce.nii"
            t2 = images_dir / f"{sid}_t2.nii.gz"
            if not t2.exists():
                t2 = images_dir / f"{sid}_t2.nii"
            flair = images_dir / f"{sid}_flair.nii.gz"
            if not flair.exists():
                flair = images_dir / f"{sid}_flair.nii"
            seg = labels_dir / f"{sid}_seg.nii.gz"
            if not seg.exists():
                seg = labels_dir / f"{sid}_seg.nii"
            if not (t1.exists() and t1ce.exists() and t2.exists() and flair.exists() and seg.exists()):
                continue

            # Classification label placeholder: adapt to your label source.
            # Here we use 0 for LGG and 1 for HGG, 2 for other; in practice, load from metadata.
            cls_label = 0

            self.samples.append(
                {
                    "t1": t1,
                    "t1ce": t1ce,
                    "t2": t2,
                    "flair": flair,
                    "seg": seg,
                    "label": cls_label,
                    "domain": domain_id,
                }
            )

    def __len__(self):
        return len(self.samples)

    def _load_volume(self, path: Path) -> np.ndarray:
        return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)

    def _random_patch_coords(self, shape: Tuple[int, int, int]) -> Tuple[slice, slice, slice]:
        dz, dy, dx = self.patch_size
        z_max = max(shape[2] - dz, 0)
        y_max = max(shape[1] - dy, 0)
        x_max = max(shape[0] - dx, 0)
        z0 = random.randint(0, z_max) if z_max > 0 else 0
        y0 = random.randint(0, y_max) if y_max > 0 else 0
        x0 = random.randint(0, x_max) if x_max > 0 else 0
        return slice(x0, x0 + dx), slice(y0, y0 + dy), slice(z0, z0 + dz)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        t1 = self._load_volume(s["t1"])
        t1ce = self._load_volume(s["t1ce"])
        t2 = self._load_volume(s["t2"])
        flair = self._load_volume(s["flair"])
        seg = self._load_volume(s["seg"])

        # Assumes volumes are aligned and have same shape [H, W, D]
        H, W, D = flair.shape
        xs, ys, zs = self._random_patch_coords((H, W, D))

        img_patch = np.stack(
            [t1[xs, ys, zs], t1ce[xs, ys, zs], t2[xs, ys, zs], flair[xs, ys, zs]], axis=0
        )  # [4, dx, dy, dz]
        seg_patch = seg[xs, ys, zs]  # [dx, dy, dz]

        img_patch = torch.from_numpy(img_patch).float()
        seg_patch = torch.from_numpy(seg_patch).long()

        cls_label = torch.tensor(s["label"]).long()
        domain_id = torch.tensor(s["domain"]).long()

        return {
            "image": img_patch,
            "seg": seg_patch,
            "label": cls_label,
            "domain": domain_id,
        }

def make_dataloaders(
    brats_root: str,
    rembrandt_root: str,
    patch_size,
    batch_size: int,
    num_workers: int,
    split,
):
    train_ds = MultiDomainPatchDataset(brats_root, rembrandt_root, patch_size, mode="train", split=split)
    val_ds = MultiDomainPatchDataset(brats_root, rembrandt_root, patch_size, mode="val", split=split)
    test_ds = MultiDomainPatchDataset(brats_root, rembrandt_root, patch_size, mode="test", split=split)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
