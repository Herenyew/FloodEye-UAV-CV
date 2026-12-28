# FloodEye-UAV-CV

A three-branch computer vision pipeline for post-flood UAV and satellite scene analysis, combining **semantic flood segmentation**, **drainage-blockage object detection**, and **bi-temporal SAR change detection**.

## Pipeline Architecture & Results

| Branch | Model | Dataset | Best Validation Metrics | Checkpoint (Google Drive) |
| :--- | :--- | :--- | :--- | :--- |
| **Semantic Segmentation** | SegFormer-B4 | FloodNet-Supervised_v1.0 | **Val mIoU:** `0.3384` (Epoch 09) | `checkpoints/segformer/` |
| **Object Detection** | YOLO26-m | Roboflow `wqwdas/drainage-dataset` | **mAP50:** `0.457` (`0.753` on `drainage`) | `checkpoints/yolo26m-2/weights/best.pt` |
| **Change Detection** | Siamese ResNet-50 | Modified Sen1Floods11 (`PRE_S1`, `POST_S1`, `Labels`) | **Raw:** F1 `0.4857`, $\kappa$ `0.4265` <br> **3×3 Filtered:** F1 `0.4859`, $\kappa$ `0.4267` | `checkpoints/siamese/best_siamese_resnet50.pt` |

## Visual Outputs

### 1. SegFormer-B4 (FloodNet Semantic Segmentation)
![SegFormer-B4 Predictions](outputs/segformer_b4_predictions.png)

### 2. YOLO26-m (Drainage & Debris Detection)
![YOLO26-m Validation Detections](outputs/yolo26m_detections.jpg)

### 3. Siamese ResNet-50 (Sen1Floods11 Change Detection — Raw vs. 3×3 Morph Filtered)
![Siamese ResNet-50 Post-Processing Comparison](outputs/siamese_postproc_comparison.png)

## Training & Post-Processing Notes

* **Siamese ResNet-50:** Trained for 20 epochs with an 80/20 split (`seed=42`) on an NVIDIA L4 GPU. Validation F1 peaked at **Epoch 05** (`0.4858`, loss `0.1534`); the best checkpoint was saved automatically.
* **Morphological Post-Processing:** A `3×3` rectangular morphological opening followed by closing (`cv2.MORPH_OPEN` → `cv2.MORPH_CLOSE`) was applied to predicted change-detection masks to suppress isolated pixel noise and fill small holes, improving validation F1 from `0.4857` to **`0.4859`** and Cohen's kappa from `0.4265` to **`0.4267`**.

## Environment & GeoTIFF Patch (`src/siamese/dataset.py`)

Modified Sen1Floods11 imagery is stored as multi-band GeoTIFFs (`.tif`). To load them cleanly into PyTorch `Conv2d` layers without shape or NaN errors, `_load_rgb` in `src/siamese/dataset.py` was patched to:

1. Read bands via `rasterio` as `float32` and replace `NaN`/`Inf` values with `0.0`.
2. Normalize channel counts to 3 channels (repeating 1-band or duplicating the first band for 2-band SAR tiles).
3. Apply 2nd–98th percentile contrast clipping into `[0, 1]`, resize to `img_size × img_size`, and transpose from `(H, W, C)` to PyTorch's expected `(3, H, W)` layout.

> **Note:** `rasterio._env:CPLE_AppDefined` warnings regarding `ExtraSamples` in the TIFF headers are benign metadata warnings and do not affect pixel values or training.

## Repository Structure

```text
FloodEye-UAV-CV/
├── configs/
│   └── siamese_resnet50.yaml
├── data/
│   └── data_links.md
├── notebooks/
├── outputs/
│   ├── segformer_b4_predictions.png
│   ├── siamese_postproc_comparison.png
│   └── yolo26m_detections.jpg
├── src/
│   └── siamese/
│       ├── dataset.py
│       ├── model.py
│       └── train.py
├── .gitignore
├── requirements.txt
└── README.md
