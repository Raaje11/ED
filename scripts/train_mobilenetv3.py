"""Fine-tune MobileNetV3-Large on the combined e-waste / non-e-waste dataset.

Saves:
  models/mobilenetv3_ewaste.pt       (checkpoint with weights + class metadata)
  models/mobilenetv3_metrics.json    (test accuracy, macro-F1, binary accept/reject metrics)
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "cls"
MODELS = ROOT / "models"


def build_loaders(data_dir: Path, batch_size: int, num_workers: int):
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tf)

    pin = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
    }
    return train_ds, val_ds, test_ds, loaders


def compute_metrics(y_true: list[int], y_pred: list[int], classes: list[str], ewaste_set: set[str]):
    num_classes = len(classes)
    per_class = {}
    f1s = []
    for c in range(num_classes):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[classes[c]] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in y_true if t == c),
        }
        f1s.append(f1)

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))
    macro_f1 = sum(f1s) / max(1, len(f1s))

    # Binary E-Waste (Accepted) vs Non-E-Waste (Rejected) metrics
    ewaste_ids = {i for i, name in enumerate(classes) if name in ewaste_set}
    bt = [1 if t in ewaste_ids else 0 for t in y_true]
    bp = [1 if p in ewaste_ids else 0 for p in y_pred]
    tp = sum(1 for t, p in zip(bt, bp) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(bt, bp) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(bt, bp) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(bt, bp) if t == 0 and p == 0)
    b_acc = (tp + tn) / max(1, len(bt))
    b_prec = tp / (tp + fp) if (tp + fp) else 0.0
    b_rec = tp / (tp + fn) if (tp + fn) else 0.0
    b_f1 = (2 * b_prec * b_rec / (b_prec + b_rec)) if (b_prec + b_rec) else 0.0

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "binary_ewaste": {
            "accuracy": round(b_acc, 4),
            "precision": round(b_prec, 4),
            "recall": round(b_rec, 4),
            "f1": round(b_f1, 4),
        },
        "per_class": per_class,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().tolist()
        y_true.extend(labels.tolist())
        y_pred.extend(preds)
    return y_true, y_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freeze-epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Epochs: {args.epochs} | Batch: {args.batch}", flush=True)

    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    train_ds, val_ds, test_ds, loaders = build_loaders(args.data, args.batch, args.workers)
    classes = train_ds.classes
    ewaste_classes = [c for c in classes if c in set(meta["ewaste_classes"])]
    non_ewaste_classes = [c for c in classes if c not in set(ewaste_classes)]
    print(f"Classes ({len(classes)}): {classes}", flush=True)
    print(f"Splits: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}", flush=True)

    # Inverse-frequency class weights to handle class imbalance cleanly.
    counts = torch.bincount(torch.tensor(train_ds.targets), minlength=len(classes)).float()
    weights = (counts.sum() / (len(classes) * counts.clamp(min=1))).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(classes))
    model = model.to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    # Stage 1: train classifier head only
    for p in model.features.parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.lr, weight_decay=1e-4)

    best_f1 = -1.0
    best_state = None
    ewaste_set = set(ewaste_classes)

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            print("Unfreezing backbone for full fine-tuning...", flush=True)
            for p in model.features.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.features.parameters(), "lr": args.lr * 0.2},
                    {"params": model.classifier.parameters(), "lr": args.lr},
                ],
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - args.freeze_epochs)
            )
        elif epoch == 1:
            scheduler = None

        t0 = time.time()
        model.train()
        running_loss = 0.0
        for images, labels in loaders["train"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(1, len(train_ds))
        val_true, val_pred = evaluate(model, loaders["val"], device)
        val_m = compute_metrics(val_true, val_pred, classes, ewaste_set)
        dt = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"loss={train_loss:.4f} | val_acc={val_m['accuracy']:.4f} | "
            f"val_f1={val_m['macro_f1']:.4f} | val_bin_acc={val_m['binary_ewaste']['accuracy']:.4f}",
            flush=True,
        )
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_true, test_pred = evaluate(model, loaders["test"], device)
    test_metrics = compute_metrics(test_true, test_pred, classes, ewaste_set)
    print("\n=== TEST RESULTS ===", flush=True)
    print(json.dumps(test_metrics, indent=2), flush=True)

    MODELS.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS / "mobilenetv3_ewaste.pt"
    torch.save(
        {
            "arch": "mobilenet_v3_large",
            "img_size": 224,
            "classes": classes,
            "ewaste_classes": ewaste_classes,
            "non_ewaste_classes": non_ewaste_classes,
            "state_dict": best_state,
            "test_metrics": {
                "accuracy": test_metrics["accuracy"],
                "macro_f1": test_metrics["macro_f1"],
                "binary_ewaste": test_metrics["binary_ewaste"],
            },
        },
        ckpt_path,
    )
    metrics_path = MODELS / "mobilenetv3_metrics.json"
    metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(f"Saved model to {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
