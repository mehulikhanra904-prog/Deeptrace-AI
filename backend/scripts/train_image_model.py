"""Train the DeepTrace EfficientNet-B0 binary image model.

Expected dataset:
  data/image_dataset/
    real/  *.jpg|*.jpeg|*.png|*.webp
    fake/  *.jpg|*.jpeg|*.png|*.webp

Run from backend:
  python scripts/train_image_model.py --data-dir data/image_dataset --epochs 5

This script saves weights only. It does not guarantee generalisation; use
subject-disjoint and source-disjoint splits for meaningful evaluation.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/image_dataset")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", default="models/deeptrace_image_efficientnet_b0.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(args.data_dir, transform=transform)
    if dataset.classes != ["fake", "real"]:
        raise SystemExit(f"Expected class folders fake/ and real/. Found: {dataset.classes}")
    if len(dataset) < 20:
        raise SystemExit("Add at least 20 labelled images before training; more diverse data is strongly recommended.")

    val_size = max(1, int(0.2 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        model.eval()
        correct = total = 0
        with torch.inference_mode():
            for images, labels in val_loader:
                logits = model(images.to(device))
                predictions = logits.argmax(1).cpu()
                correct += int((predictions == labels).sum())
                total += int(labels.numel())
        accuracy = correct / max(total, 1)
        print(f"Epoch {epoch+1}/{args.epochs} | loss={running_loss/max(len(train_loader),1):.4f} | validation_accuracy={accuracy:.4f}")
        if accuracy > best_acc:
            best_acc = accuracy
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.cpu().state_dict(),
                "classes": dataset.classes,
                "validation_accuracy": best_acc,
                "seed": args.seed,
                "architecture": "efficientnet_b0",
            }, output)
            model.to(device)

    print(f"Saved best checkpoint: {args.output}")
    print("Warning: random image-level split can leak near-duplicates/source patterns. Use source- or subject-disjoint evaluation before claiming performance.")


if __name__ == "__main__":
    main()
