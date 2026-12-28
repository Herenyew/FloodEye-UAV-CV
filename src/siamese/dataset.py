import glob
import cv2
import numpy as np
from PIL import Image
import rasterio
import torch
from torch.utils.data import Dataset


class SiameseChangeDataset(Dataset):
    """Expects pre_dir, post_dir, and mask_dir with matching sorted filenames."""

    def __init__(self, pre_dir: str, post_dir: str, mask_dir: str, img_size: int = 256):
        self.pre_paths = sorted(glob.glob(f"{pre_dir}/*"))
        self.post_paths = sorted(glob.glob(f"{post_dir}/*"))
        self.mask_paths = sorted(glob.glob(f"{mask_dir}/*"))
        self.img_size = img_size

    def __len__(self):
        return len(self.pre_paths)

    def _load_rgb(self, path):
        if path.lower().endswith((".tif", ".tiff")):
            with rasterio.open(path) as src:
                arr = src.read().astype(np.float32)  # (C, H, W)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

            # Normalize band count to 3 channels
            if arr.shape[0] == 1:
                arr = np.repeat(arr, 3, axis=0)
            elif arr.shape[0] == 2:
                arr = np.concatenate([arr, arr[:1]], axis=0)
            elif arr.shape[0] > 3:
                arr = arr[:3]

            # 2nd–98th percentile contrast clipping into [0, 1]
            p2, p98 = np.percentile(arr, (2, 98))
            if p98 > p2:
                arr = np.clip((arr - p2) / (p98 - p2), 0.0, 1.0)
            else:
                arr = np.clip(arr, 0.0, 1.0)

            # Resize (H, W, C) -> transpose back to (3, H, W)
            hwc = np.transpose(arr, (1, 2, 0))
            hwc = cv2.resize(hwc, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            return torch.from_numpy(np.transpose(hwc, (2, 0, 1)).astype(np.float32))

        img = Image.open(path).convert("RGB").resize((self.img_size, self.img_size))
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, idx):
        pre = self._load_rgb(self.pre_paths[idx])
        post = self._load_rgb(self.post_paths[idx])
        mask = Image.open(self.mask_paths[idx]).convert("L").resize(
            (self.img_size, self.img_size), Image.NEAREST
        )
        mask_arr = (np.array(mask) > 0).astype(np.float32)
        return pre, post, torch.from_numpy(mask_arr).unsqueeze(0)
