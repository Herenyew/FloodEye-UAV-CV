import os
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, cohen_kappa_score

from src.siamese.model import SiameseResNet50
from src.siamese.dataset import SiameseChangeDataset
from src.siamese.postprocess import clean_change_mask

def main(config_path: str = "configs/siamese_resnet50.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    os.makedirs(cfg["save_dir"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = SiameseChangeDataset(
        f"{cfg['data_root']}/train/pre",
        f"{cfg['data_root']}/train/post",
        f"{cfg['data_root']}/train/label",
        img_size=cfg["img_size"],
    )
    val_ds = SiameseChangeDataset(
        f"{cfg['data_root']}/val/pre",
        f"{cfg['data_root']}/val/post",
        f"{cfg['data_root']}/val/label",
        img_size=cfg["img_size"],
    )

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=2, pin_memory=True)

    model = SiameseResNet50(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda")

    best_f1 = 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for pre, post, mask in train_loader:
            pre, post, mask = pre.to(device), post.to(device), mask.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                logits = model(pre, post)
                loss = criterion(logits, mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for pre, post, mask in val_loader:
                pre, post = pre.to(device), post.to(device)
                probs = torch.sigmoid(model(pre, post)).cpu().numpy()
                preds = (probs > 0.5).astype(np.uint8)
                for i in range(preds.shape[0]):
                    preds[i, 0] = clean_change_mask(preds[i, 0], cfg["morph_kernel"])
                all_preds.append(preds.reshape(-1))
                all_targets.append(mask.numpy().astype(np.uint8).reshape(-1))

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_targets)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        kappa = cohen_kappa_score(y_true, y_pred)
        print(f"Epoch {epoch:02d}/{cfg['epochs']} | Loss: {total_loss / len(train_loader):.4f} | F1: {f1:.4f} | Kappa: {kappa:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            out_path = os.path.join(cfg["save_dir"], "best_siamese_resnet50.pt")
            torch.save(model.state_dict(), out_path)
            print(f"  -> Saved new best checkpoint to {out_path} (F1: {best_f1:.4f})")

if __name__ == "__main__":
    main()
