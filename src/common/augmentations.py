import albumentations as A

def get_train_augmentations(img_size: int = 512):
    """Arid-urban UAV augmentation pipeline matching the FloodEye-UAV proposal."""
    return A.Compose([
        A.RandomCrop(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, p=0.5),
        A.RandomShadow(p=0.2),
    ])

def get_val_augmentations(img_size: int = 512):
    return A.Compose([
        A.Resize(img_size, img_size),
    ])
