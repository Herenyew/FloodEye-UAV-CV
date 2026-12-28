import os
import yaml
import torch
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
import evaluate

from src.common.augmentations import get_train_augmentations, get_val_augmentations
from src.segformer.dataset import FloodNetDataset

def main(config_path: str = "configs/segformer_b4.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    os.makedirs(cfg["save_dir"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = SegformerImageProcessor(do_resize=False, do_reduce_labels=False)
    train_ds = FloodNetDataset(
        f"{cfg['data_root']}/train/train-org-img",
        f"{cfg['data_root']}/train/train-label-img",
        processor,
        transform=get_train_augmentations(cfg["img_size"]),
    )
    val_ds = FloodNetDataset(
        f"{cfg['data_root']}/val/val-org-img",
        f"{cfg['data_root']}/val/val-label-img",
        processor,
        transform=get_val_augmentations(cfg["img_size"]),
    )

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

    model = SegformerForSemanticSegmentation.from_pretrained(
        cfg["model_name"],
        num_labels=cfg["num_classes"],
        ignore_mismatched_sizes=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda")
    metric = evaluate.load("mean_iou")

    best_miou = 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda"):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                pixel_values = batch["pixel_values"].to(device)
                labels = batch["labels"].numpy()
                logits = model(pixel_values=pixel_values).logits
                upsampled = torch.nn.functional.interpolate(
                    logits,
                    size=(cfg["img_size"], cfg["img_size"]),
                    mode="bilinear",
                    align_corners=False,
                )
                preds = upsampled.argmax(dim=1).cpu().numpy()
                metric.add_batch(predictions=preds, references=labels)

        res = metric.compute(num_labels=cfg["num_classes"], ignore_index=255)
        miou = res["mean_iou"]
        print(f"Epoch {epoch:02d}/{cfg['epochs']} | Loss: {total_loss / len(train_loader):.4f} | Val mIoU: {miou:.4f}")

        if miou > best_miou:
            best_miou = miou
            out_path = os.path.join(cfg["save_dir"], "best_segformer_b4")
            model.save_pretrained(out_path)
            print(f"  -> Saved new best checkpoint to {out_path} (mIoU: {best_miou:.4f})")

if __name__ == "__main__":
    main()
