import glob
import numpy as np
from PIL import Image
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
