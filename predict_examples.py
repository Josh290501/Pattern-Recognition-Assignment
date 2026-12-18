"""
Show example test images that a trained model classified correctly or incorrectly
=================================================================================

Loads best_model.pt from a finished run, predicts the test set, saves all predictions
to predictions.csv, and draws a figure with examples per (true class -> predicted class)
pair. Each example shows the true-colour image (top) and the Bands 7-2-1 image (bottom).

Usage (Colab, from /content/repo):
    python predict_examples.py \
        --run-dir /content/drive/MyDrive/nasa_project/runs/GAPwide_bn_cos_true_721_e40_s0 \
        --data-root /content/images --layers true 721 --filters 32 64 128 --batchnorm

    --pairs volcano:background background:volcano volcano:volcano   (default)
    --n 4               examples per pair
    --pick confident    most confidently predicted examples first (or: random)

Output (in --run-dir): predictions.csv, examples.png, examples.pdf
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_multispectral_improved as T   # same dataset and model code as the training runs


def predict(model, ds, device, head, batch_size=64):
    """Return a list of dicts: one per test image, in dataset order."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    probs_all = []
    with torch.no_grad():
        for images, _ in loader:
            probs_all.append(T.to_probs(model(images.to(device)), head).cpu().numpy())
    probs_all = np.concatenate(probs_all)
    rows = []
    for (path, true_idx), probs in zip(ds.samples, probs_all):
        pred_idx = int(probs.argmax())
        rows.append({"path": path, "file": Path(path).name,
                     "true": ds.classes[true_idx], "pred": ds.classes[pred_idx],
                     "p_pred": float(probs[pred_idx]), "p_true": float(probs[true_idx]),
                     **{f"p_{c}": float(p) for c, p in zip(ds.classes, probs)}})
    return rows


def load_layer_image(data_root: Path, layer: str, ref_path: str):
    p = Path(ref_path)
    f = data_root / layer / "test" / p.parent.name / p.name
    return Image.open(f).convert("RGB") if f.exists() else None


def short_name(file_name: str) -> str:
    # e.g. "volcano_123456_2010-05-26.jpg" -> "2010-05-26"
    stem = Path(file_name).stem
    return stem.rsplit("_", 1)[-1] if "_" in stem else stem


def draw(rows, pairs, n, pick, data_root: Path, layers, out: Path, seed=0):
    show_layers = [l for l in layers if l in ("true", "721")] or layers[:1]
    blocks = []
    for t, p in pairs:
        cand = [r for r in rows if r["true"] == t and r["pred"] == p]
        if pick == "confident":
            cand.sort(key=lambda r: r["p_pred"], reverse=True)
        else:
            random.Random(seed).shuffle(cand)
        blocks.append((t, p, cand[:n], len(cand)))

    n_rows = len(blocks) * len(show_layers)
    fig, axes = plt.subplots(n_rows, n, figsize=(2.2 * n, 2.25 * n_rows + 0.3), squeeze=False)
    layer_name = {"true": "True colour", "721": "Bands 7-2-1"}
    r_i = 0
    for t, p, chosen, total in blocks:
        status = "correct" if t == p else "wrong"
        for li, layer in enumerate(show_layers):
            for c in range(n):
                ax = axes[r_i][c]
                ax.set_xticks([]); ax.set_yticks([])
                if c >= len(chosen):
                    ax.axis("off"); continue
                r = chosen[c]
                img = load_layer_image(data_root, layer, r["path"])
                if img is None:
                    ax.text(0.5, 0.5, "image\nmissing", ha="center", va="center", fontsize=8)
                else:
                    ax.imshow(img)
                if li == 0:
                    ax.set_title(f"{short_name(r['file'])}\nP({p}) = {r['p_pred']:.2f}", fontsize=8)
                if c == 0:
                    ax.set_ylabel(f"{t} \u2192 {p}\n({status}, n={total})\n{layer_name.get(layer, layer)}",
                                  fontsize=8)
            r_i += 1
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / "examples.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run-dir", type=Path, required=True, help="folder with best_model.pt")
    a.add_argument("--data-root", type=Path, default=Path("/content/images"))
    a.add_argument("--layers", nargs="+", default=["true", "721"])
    a.add_argument("--filters", type=int, nargs="+", default=[16, 32, 64])
    a.add_argument("--batchnorm", action="store_true")
    a.add_argument("--img-size", type=int, default=128)
    a.add_argument("--head", choices=["softmax", "sigmoid"], default="softmax")
    a.add_argument("--pairs", nargs="+", default=["volcano:background", "background:volcano", "volcano:volcano"],
                   help="true:predicted pairs to show")
    a.add_argument("--n", type=int, default=4, help="examples per pair")
    a.add_argument("--pick", choices=["confident", "random"], default="confident")
    args = a.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = T.MultiSpectralDataset(args.data_root, args.layers, "test", args.img_size)
    model = T.SimpleCNN(3 * len(args.layers), len(ds.classes), args.img_size, args.head,
                        use_gap=True, filters=args.filters, batchnorm=args.batchnorm).to(device)
    model.load_state_dict(torch.load(args.run_dir / "best_model.pt", map_location=device))

    rows = predict(model, ds, device, args.head)
    with open(args.run_dir / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # Sanity check: this confusion matrix should match metrics.txt of the run
    k = len(ds.classes); cm = np.zeros((k, k), dtype=int)
    for r in rows:
        cm[ds.classes.index(r["true"]), ds.classes.index(r["pred"])] += 1
    acc = np.trace(cm) / cm.sum()
    print(f"Classes: {ds.classes}\nConfusion matrix (rows = true):\n{cm}\nAccuracy: {acc:.3f}")

    pairs = [tuple(p.split(":")) for p in args.pairs]
    for t, p in pairs:
        if t not in ds.classes or p not in ds.classes:
            raise SystemExit(f"Unknown class in pair {t}:{p}. Classes: {ds.classes}")
    draw(rows, pairs, args.n, args.pick, args.data_root, args.layers, args.run_dir)
    print(f"Saved predictions.csv and examples.png/.pdf in {args.run_dir}")


if __name__ == "__main__":
    main()
