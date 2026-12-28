import yaml
from ultralytics import YOLO

def main(config_path: str = "configs/yolo26_m.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    model = YOLO(cfg["model_weights"])
    model.train(
        data=cfg["data_yaml"],
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        freeze=cfg["freeze"],
        project=cfg["project"],
        name=cfg["name"],
    )

if __name__ == "__main__":
    main()
