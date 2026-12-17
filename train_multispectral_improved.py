"""
Multi-spectral CNN for classifying natural events in satellite images (SQ2)
===========================================================================
Based on train_cnn.py (baseline), modified to combine multiple satellite layers
(e.g., true + 721 + so2) while keeping the model architecture and training procedure fixed.

Usage
-----
    python train_multispectral.py --data-root /content/images --layers true 721     --name B_true_721
    python train_multispectral.py --data-root /content/images --layers true 721 so2 --name C_true_721_so2
    add --seed 1 / --seed 2 for repeat runs; --head sigmoid for the old sigmoid output

Improved version (train_multispectral_improved.py):
    - Global average pooling (GAP) instead of flatten -> far fewer parameters
    - --filters sets the number of filters per convolution block
      (default 16 32 64; "GAP-wide" = 32 64 128)

    python train_multispectral_improved.py --data-root /content/images --layers true 721 --name GAP_true_721
    python train_multispectral_improved.py --data-root /content/images --layers true 721 --filters 32 64 128 --name GAPwide_true_721
    - --batchnorm adds batch normalisation after each convolution
    - --lr-schedule cosine | plateau lowers the learning rate during training
    python train_multispectral_improved.py --data-root /content/images --layers true 721 --filters 32 64 128 \
        --epochs 40 --batchnorm --lr-schedule cosine --name GAPwide_bn_cos_true_721

Prints (and saves in metrics.txt) how many images are missing per layer and split;
missing images are filled with zeros.
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
# CHANGE 1: Added PIL (Image) to manually open multiple satellite layer images per event.
from PIL import Image
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score, ConfusionMatrixDisplay
# CHANGE 2: Added Dataset alongside DataLoader to implement a custom multi-spectral dataset class.
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms


# ----------------------------------------------------------------------------- 1. data

# CHANGE 3: Added custom MultiSpectralDataset class.
# The baseline used standard datasets.ImageFolder (which only loads a single directory).
# This class loads the matching image for each event across all selected layers (e.g., true, 721, so2)
# and stacks them along the channel dimension into a single tensor with 6 or 9 channels.
class MultiSpectralDataset(Dataset):
    def __init__(self, base_dir: Path, layers: list[str], split: str, img_size: int):
        self.base_dir = base_dir
        self.layers = layers
        self.split = split
        self.img_size = img_size

        # Use the first layer (e.g., 'true') as the reference index for classes and filenames
        ref_dir = base_dir / layers[0] / split
        ref_dataset = datasets.ImageFolder(ref_dir)
        self.classes = ref_dataset.classes
        self.samples = ref_dataset.samples
        self.targets = ref_dataset.targets

        # Count how many images are missing in each layer (they are filled with zeros below),
        # overall and per class, so this can be reported.
        self.missing = {layer: {c: 0 for c in self.classes} for layer in layers}
        for path_str, label in self.samples:
            p = Path(path_str)
            for layer in layers:
                if not (base_dir / layer / split / p.parent.name / p.name).exists():
                    self.missing[layer][self.classes[label]] += 1

        # Same preprocessing as the baseline
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),                                   # pixels 0..255 -> 0..1
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # 0..1 -> -1..1
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ref_path_str, label = self.samples[idx]
        ref_path = Path(ref_path_str)
        class_name = ref_path.parent.name
        filename = ref_path.name

        tensors = []
        for layer in self.layers:
            img_path = self.base_dir / layer / self.split / class_name / filename
            if img_path.exists():
                with Image.open(img_path) as img:
                    img = img.convert("RGB")
                    tensors.append(self.tf(img))
            else:
                # Safety fallback: if a date is missing in e.g. 'so2', pad with zeros
                tensors.append(torch.zeros(3, self.img_size, self.img_size))

        # Concatenate all layers along the channel dimension (e.g., 3 + 3 + 3 = 9 channels)
        stacked = torch.cat(tensors, dim=0)
        return stacked, label


# CHANGE 4: Updated make_loaders to pass 'layers' to MultiSpectralDataset
# instead of calling datasets.ImageFolder directly.
def make_loaders(base_dir: Path, layers: list[str], img_size: int, batch_size: int):
    sets = {split: MultiSpectralDataset(base_dir, layers, split, img_size) for split in ["train", "val", "test"]}
    classes = sets["train"].classes
    for split, ds in sets.items():
        if ds.classes != classes:
            raise SystemExit(f"'{split}' has classes {ds.classes}, but 'train' has {classes}. "
                             "Every split needs a folder for every class.")
        counts = np.bincount(ds.targets, minlength=len(classes))
        print(f"  {split:5s}: {len(ds):5d} images  " +
              ", ".join(f"{c}={n}" for c, n in zip(classes, counts)))
    print(missing_report(sets))
    loaders = {split: DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=0)
               for split, ds in sets.items()}
    return loaders, classes, missing_report(sets)


def missing_report(sets) -> str:
    """Table of missing (zero-filled) images per layer and split, with a per-class breakdown."""
    lines = ["Missing images per layer (filled with zeros):"]
    layers = sets["train"].layers
    for layer in layers:
        parts = []
        for split, ds in sets.items():
            m = ds.missing[layer]; total = sum(m.values())
            pct = 100 * total / max(len(ds), 1)
            detail = ", ".join(f"{c}={n}" for c, n in m.items() if n)
            parts.append(f"{split} {total} ({pct:.0f}%)" + (f" [{detail}]" if detail else ""))
        lines.append(f"  {layer:5s}: " + " | ".join(parts))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- 2. model

class SimpleCNN(nn.Module):
    # CHANGE 5: Added 'in_channels' parameter to __init__.
    # The baseline hardcoded '3' (for RGB). Now this dynamically accepts 6 (2 layers) or 9 (3 layers).
    # All subsequent layers (16, 32, 64 filters and the Linear layers) are 100% identical to the baseline.
    def __init__(self, in_channels: int, n_classes: int, img_size: int = 128, head: str = "softmax",
                 use_gap: bool = True, filters=(16, 32, 64), batchnorm: bool = False):
        super().__init__()
        self.head = head
        # CHANGE 12: the number of filters per block is configurable ("GAP-wide" = 32, 64, 128).
        # Each block is still conv 3x3 -> ReLU -> max-pool 2x2; with the default (16, 32, 64)
        # the model is identical to the previous version.
        blocks, c_in = [], in_channels
        for c_out in filters:
            blocks.append(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1))
            if batchnorm:
                # CHANGE 13: batch normalisation between convolution and ReLU (conv -> BN -> ReLU -> pool).
                # Normalises each filter's output per batch, which makes training faster and more stable.
                blocks.append(nn.BatchNorm2d(c_out))
            blocks += [nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        # CHANGE 10: Adding Global Average Pooling (GAP) layer to reduce the number of parameters in the classifier
        # Instead of  side = img_size // 8, we use:

        if use_gap:
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
            fc_in = filters[-1]                       # one average per feature map of the last block
        else:
            side = img_size // (2 ** len(filters))    # each block halves the image size
            self.pool = nn.Flatten()
            fc_in = filters[-1] * side * side


        self.classifier = nn.Sequential(
            nn.Linear(fc_in, 128), nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

    def predict_proba(self, x):
        return to_probs(self.forward(x), self.head)


# CHANGE 9: output head can be softmax (default, one class per image) or sigmoid (as before).
def to_probs(logits, head):
    return torch.softmax(logits, dim=1) if head == "softmax" else torch.sigmoid(logits)


def make_loss(head):
    return nn.CrossEntropyLoss() if head == "softmax" else nn.BCEWithLogitsLoss()


def compute_loss(loss_fn, logits, labels, head, n_classes):
    if head == "softmax":
        return loss_fn(logits, labels)
    return loss_fn(logits, nn.functional.one_hot(labels, n_classes).float())


# ----------------------------------------------------------------------------- 3. train / evaluate
# Same as the baseline (both now support the softmax/sigmoid head)

def run_epoch(model, loader, loss_fn, device, n_classes, head, optimizer=None):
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
            y_pred += probs.argmax(dim=1).tolist()
            y_true += labels.tolist()
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    return total_loss / len(loader.dataset), macro_f1, y_true, y_pred


def save_plots(history, cm, classes, out: Path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="validation")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(history["train_f1"], label="train")
    ax[1].plot(history["val_f1"], label="validation")
    ax[1].set(title="Macro-F1", xlabel="epoch", ylim=(0, 1))
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    # CHANGE 6: Replaced '--data' with '--data-root' (pointing to the 'images' parent folder) and added '--layers'
    # so different layer combinations can be specified via CLI (e.g., --layers true 721 so2).
    p.add_argument("--data-root", type=Path, default=Path("data/images"))
    p.add_argument("--layers", nargs="+", default=["true", "721", "so2"])
    p.add_argument("--epochs", type=int, default=25) # CHANGE 11: Increased default epochs from 15 to 25 for better convergence with multiple layers.
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="multispectral_all")
    p.add_argument("--filters", type=int, nargs="+", default=[16, 32, 64],
                   help="filters per convolution block, e.g. 32 64 128 for GAP-wide")
    p.add_argument("--batchnorm", action="store_true",
                   help="add batch normalisation after each convolution")
    p.add_argument("--lr-schedule", choices=["none", "cosine", "plateau"], default="none",
                   help="cosine: smoothly lower the learning rate to ~0 over all epochs; "
                        "plateau: halve it when validation loss has not improved for 3 epochs")
    p.add_argument("--head", choices=["softmax", "sigmoid"], default="softmax",
                   help="output activation; use the same for every model you compare")
    a = p.parse_args()
    use_gap=True  # CHANGE 10: Added option to use GAP (Global Average Pooling) to reduce parameters in the classifier.

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=True)

    # CHANGE 7: Automatically compute input channels (3 channels per layer)
    # and pass it to SimpleCNN. The remainder of main() is identical to the baseline.
    in_channels = 3 * len(a.layers)
    print(f"Device: {device}\nData root: {a.data_root}\nLayers: {a.layers} ({in_channels} channels)\n"
          f"Output head: {a.head}   Seed: {a.seed}   Filters: {a.filters}   Epochs: {a.epochs}\n"
          f"Batch norm: {a.batchnorm}   LR: {a.lr}   LR schedule: {a.lr_schedule}")

    loaders, classes, missing = make_loaders(a.data_root, a.layers, a.img_size, a.batch_size)
    model = SimpleCNN(in_channels, len(classes), a.img_size, a.head, use_gap=use_gap,
                      filters=a.filters, batchnorm=a.batchnorm).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    loss_fn = make_loss(a.head)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)

    # CHANGE 14: optional learning-rate schedule (dynamic learning rate), updated once per epoch.
    if a.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    elif a.lr_schedule == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    else:
        scheduler = None

    history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}
    best_f1 = -1.0
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        tr_loss, tr_f1, _, _ = run_epoch(model, loaders["train"], loss_fn, device, len(classes), a.head, optimizer)
        va_loss, va_f1, _, _ = run_epoch(model, loaders["val"], loss_fn, device, len(classes), a.head)
        for k, v in zip(history, [tr_loss, va_loss, tr_f1, va_f1]):
            history[k].append(v)
        lr_now = optimizer.param_groups[0]["lr"]           # learning rate used in this epoch
        if scheduler is not None:
            if a.lr_schedule == "plateau":
                scheduler.step(va_loss)                    # reacts to validation loss
            else:
                scheduler.step()

        marker = ""
        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save(model.state_dict(), out / "best_model.pt")
            marker = "  <- best so far, saved"
        print(f"Epoch {epoch:2d}/{a.epochs}  train loss {tr_loss:.3f}  F1 {tr_f1:.3f} | "
              f"val loss {va_loss:.3f}  F1 {va_f1:.3f}  lr {lr_now:.1e}  ({time.time()-t0:.0f}s){marker}")

    model.load_state_dict(torch.load(out / "best_model.pt", map_location=device))
    _, test_f1, y_true, y_pred = run_epoch(model, loaders["test"], loss_fn, device, len(classes), a.head)
    report = classification_report(y_true, y_pred, target_names=classes, digits=3)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))

    print(f"\nTest macro-F1: {test_f1:.3f}\n")
    print(report)
    print(cm)

    # CHANGE 8: Automatically save the classification report and confusion matrix to metrics.txt.
    with open(out / "metrics.txt", "w") as f:
        f.write(f"Layers: {a.layers}   Head: {a.head}   Seed: {a.seed}   "
                f"Filters: {a.filters}   Epochs: {a.epochs}   GAP: {use_gap}   "
                f"Batch norm: {a.batchnorm}   LR: {a.lr}   LR schedule: {a.lr_schedule}\n"
                f"Test macro-F1: {test_f1:.3f}   (best validation macro-F1: {best_f1:.3f})\n\n"
                f"{report}\nConfusion matrix (rows = true, columns = predicted):\n"
                f"classes: {classes}\n{cm}\n\n{missing}\n")
    save_plots(history, cm, classes, out)
    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()