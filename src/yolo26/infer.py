import json
import os
from ultralytics import YOLO

def run_inference(weights_path: str, source_dir: str, out_json: str, conf: float = 0.25):
    model = YOLO(weights_path)
    results = model.predict(source=source_dir, conf=conf, save=True)
    detections = []
    for r in results:
        for box in r.boxes:
            detections.append({
                "image": os.path.basename(r.path),
                "class_id": int(box.cls[0].item()),
                "class_name": r.names[int(box.cls[0].item())],
                "confidence": float(box.conf[0].item()),
                "bbox_xyxy": [float(v) for v in box.xyxy[0].tolist()],
            })
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(detections, f, indent=2)
    print(f"Saved {len(detections)} detections to {out_json}")

if __name__ == "__main__":
    run_inference(
        weights_path="/content/drive/MyDrive/FloodEye-UAV/checkpoints/yolo26m/weights/best.pt",
        source_dir="/content/data/drain_debris/valid/images",
        out_json="/content/drive/MyDrive/FloodEye-UAV/outputs/yolo26_detections.json",
    )
