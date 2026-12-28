import glob
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

class FloodNetDataset(Dataset):
    def __init__(self, img_dir: str, mask_dir: str, processor, transform=None):
        self.imgs = sorted(glob.glob(f"{img_dir}/*.jpg"))
        self.masks = sorted(glob.glob(f"{mask_dir}/*.png"))
        self.processor = processor
        self.transform = transform

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.imgs[idx]).convert("RGB"))
        mask = np.array(Image.open(self.masks[idx]))

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]

        encoded = self.processor(
            images=image,
            segmentation_maps=mask,
            return_tensors="pt"
        )
        return {k: v.squeeze(0) for k, v in encoded.items()}
