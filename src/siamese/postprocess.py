import cv2
import numpy as np

def clean_change_mask(binary_mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Applies 3x3 morphological opening and closing to remove salt-and-pepper noise."""
    mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return (closed > 0).astype(np.uint8)
