"""
Baseline CNN for classifying natural events in satellite images
================================================================

Classes: background, storm, volcano, wildfire  (one folder per class)

Expects the folder layout made by pattern_recognition.py:
    data/images/true/train/<class>/*.jpg
    data/images/true/val/<class>/*.jpg
    data/images/true/test/<class>/*.jpg

Model: 3 x [convolution -> ReLU -> max-pooling], then 2 fully connected layers.
       Hidden layers use ReLU. Output head: softmax (default) or sigmoid (--head sigmoid).

Usage
-----
    pip install torch torchvision scikit-learn matplotlib
    python train_cnn.py                                   # true-colour images in data/images/true
    python train_cnn.py --data data_full/images/true      # if you built the dataset in data_full
    python train_cnn.py --epochs 5                        # quick test
    python train_cnn.py --head sigmoid --name baseline_sigmoid   # old sigmoid version

Output (in runs/<name>/): best_model.pt, metrics.txt, confusion_matrix.png, training_curves.png
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # save plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score, ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ----------------------------------------------------------------------------- 1. data

def make_loaders(data_dir: Path, img_size: int, batch_size: int):
    # Every image is resized to img_size x img_size and turned into numbers in [-1, 1].
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),                                   # pixels 0..255 -> 0..1
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # 0..1 -> -1..1
    ])
    # ImageFolder reads the class from the folder name: .../train/storm/x.jpg -> "storm"
    sets = {split: datasets.ImageFolder(data_dir / split, transform=tf) for split in ["train", "val", "test"]}
    classes = sets["train"].classes
    for split, ds in sets.items():
        if ds.classes != classes:
            raise SystemExit(f"'{split}' has classes {ds.classes}, but 'train' has {classes}. "
                             "Every split needs a folder for every class.")
        counts = np.bincount(ds.targets, minlength=len(classes))
        print(f"  {split:5s}: {len(ds):5d} images  " +
              ", ".join(f"{c}={n}" for c, n in zip(classes, counts)))
    loaders = {split: DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=0)
               for split, ds in sets.items()}
    return loaders, classes


# ----------------------------------------------------------------------------- 2. model

class SimpleCNN(nn.Module):
    """
    Input: a batch of RGB images, shape (batch, 3, 128, 128).

    Feature extractor - each block halves the image size and adds more filters:
        conv 3x3 (3 -> 16 filters)  + ReLU + maxpool 2x2  -> (16, 64, 64)
        conv 3x3 (16 -> 32 filters) + ReLU + maxpool 2x2  -> (32, 32, 32)
        conv 3x3 (32 -> 64 filters) + ReLU + maxpool 2x2  -> (64, 16, 16)
    Classifier:
        flatten -> fully connected 128 + ReLU -> fully connected 4 (one score per class)
    The model outputs raw scores; predict_proba() turns them into probabilities with a
    softmax (the 4 probabilities add up to 1) or a sigmoid (each class 0..1 separately).
    During training the same function is applied inside the loss (CrossEntropyLoss or
    BCEWithLogitsLoss), which is the numerically stable way to do it.
    """

    def __init__(self, n_classes: int, img_size: int = 128, head: str = "softmax"):
        super().__init__()
        self.head = head
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        side = img_size // 8                       # three poolings: 128 -> 64 -> 32 -> 16
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * side * side, 128), nn.ReLU(),
            nn.Linear(128, n_classes),             # output head: raw scores ("logits")
        )

    def forward(self, x):
        return self.classifier(self.features(x))

    def predict_proba(self, x):
        return to_probs(self.forward(x), self.head)


def to_probs(logits, head):
    if head == "softmax":
        return torch.softmax(logits, dim=1)        # probabilities over the 4 classes, sum to 1
    return torch.sigmoid(logits)                   # each class its own 0..1 yes/no probability


def make_loss(head):
    # softmax + cross-entropy for one-label-per-image; sigmoid + binary cross-entropy per class
    return nn.CrossEntropyLoss() if head == "softmax" else nn.BCEWithLogitsLoss()


def compute_loss(loss_fn, logits, labels, head, n_classes):
    if head == "softmax":
        return loss_fn(logits, labels)             # target = class number, e.g. 2 (volcano)
    # sigmoid: one yes/no target per class -> label 2 (volcano) becomes [0, 0, 1, 0]
    return loss_fn(logits, nn.functional.one_hot(labels, n_classes).float())


# ----------------------------------------------------------------------------- 3. train / evaluate

def run_epoch(model, loader, loss_fn, device, n_classes, head, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, y_true, y_pred = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = compute_loss(loss_fn, logits, labels, head, n_classes)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(images)
            probs = to_probs(logits, head)
            y_pred += probs.argmax(dim=1).tolist()  # predicted class = highest probability
            y_true += labels.tolist()
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    return total_loss / len(loader.dataset), macro_f1, y_true, y_pred


def save_plots(history, cm, classes, out: Path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"], label="train"); ax[0].plot(history["val_loss"], label="validation")
    ax[0].set(title="Loss", xlabel="epoch"); ax[0].legend()
    ax[1].plot(history["train_f1"], label="train"); ax[1].plot(history["val_f1"], label="validation")
    ax[1].set(title="Macro-F1", xlabel="epoch", ylim=(0, 1)); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/images/true"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="baseline")
    p.add_argument("--head", choices=["softmax", "sigmoid"], default="softmax",
                   help="output activation; use the same for every model you compare")
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}\nData: {a.data}\nOutput head: {a.head}   Seed: {a.seed}")

    loaders, classes = make_loaders(a.data, a.img_size, a.batch_size)
    model = SimpleCNN(len(classes), a.img_size, a.head).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    loss_fn = make_loss(a.head)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)

    history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}
    best_f1 = -1.0
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        tr_loss, tr_f1, _, _ = run_epoch(model, loaders["train"], loss_fn, device, len(classes), a.head, optimizer)
        va_loss, va_f1, _, _ = run_epoch(model, loaders["val"], loss_fn, device, len(classes), a.head)
        for k, v in zip(history, [tr_loss, va_loss, tr_f1, va_f1]):
            history[k].append(v)
        mark = ""
        if va_f1 > best_f1:                        # keep the epoch that does best on validation
            best_f1 = va_f1
            torch.save(model.state_dict(), out / "best_model.pt")
            mark = "  <- best so far, saved"
        print(f"Epoch {epoch:2d}/{a.epochs}  train loss {tr_loss:.3f}  F1 {tr_f1:.3f} | "
              f"val loss {va_loss:.3f}  F1 {va_f1:.3f}  ({time.time() - t0:.0f}s){mark}")

    # Final evaluation on the test set, using the best model (never used for training or choosing)
    model.load_state_dict(torch.load(out / "best_model.pt", map_location=device))
    _, test_f1, y_true, y_pred = run_epoch(model, loaders["test"], loss_fn, device, len(classes), a.head)
    report = classification_report(y_true, y_pred, target_names=classes, digits=3)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    summary = (f"Head: {a.head}   Seed: {a.seed}\n"
               f"Test macro-F1: {test_f1:.3f}   (best validation macro-F1: {best_f1:.3f})\n\n"
               f"{report}\nConfusion matrix (rows = true class, columns = predicted):\n"
               f"classes: {classes}\n{cm}\n")
    print("\n" + summary)
    (out / "metrics.txt").write_text(summary)
    save_plots(history, cm, classes, out)
    print(f"Saved results to {out}/")


if __name__ == "__main__":
    main()