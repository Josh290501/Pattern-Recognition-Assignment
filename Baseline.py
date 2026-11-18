from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# First use data, later on use data_full
DATA_DIR = Path("data/images/true")
CLASSES = ["background", "storm", "volcano", "wildfire"]

def extract_features(img_path: Path) -> np.ndarray:
    """Construct a histogram (R, G, B) from the image."""
    img = Image.open(img_path).convert("RGB").resize((128, 128))
    arr = np.asarray(img)
    # [0] uses only the histogram counts, not the bin edges. We use 32 bins for each channel.
    hist_r = np.histogram(arr[:, :, 0], bins=32, range=(0, 256), density=True)[0]
    hist_g = np.histogram(arr[:, :, 1], bins=32, range=(0, 256), density=True)[0]
    hist_b = np.histogram(arr[:, :, 2], bins=32, range=(0, 256), density=True)[0]
    return np.concatenate([hist_r, hist_g, hist_b])

def load_split(split_name: str):
    """Load all images for train, val or test."""
    X, y = [], []
    for label_idx, cls in enumerate(CLASSES):
        folder = DATA_DIR / split_name / cls
        if not folder.exists():
            continue
        for img_path in folder.glob("*.jpg"):
            X.append(extract_features(img_path))
            y.append(label_idx)
    return np.array(X), np.array(y)

if __name__ == "__main__":
    print("Loading images and extracting features...")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    print(f"Loaded: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test images.")

    # Train the Random Forest baseline model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate on the validation set and test set       
    print("\n--- Validation Set Resultaten ---")
    y_val_pred = model.predict(X_val)
    print(classification_report(y_val, y_val_pred, target_names=CLASSES, zero_division=0))

    print("--- Test Set Resultaten (Baseline) ---")
    y_test_pred = model.predict(X_test)
    print(classification_report(y_test, y_test_pred, target_names=CLASSES, zero_division=0))
    print("--- Confusion Matrix (Test Set) ---")
    print(confusion_matrix(y_test, y_test_pred))
