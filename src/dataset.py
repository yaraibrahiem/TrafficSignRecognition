import os
import cv2
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "Train")
SIGNNAMES_PATH = "signnames.csv"
RANDOM_STATE = 42


def check_dataset(root=TRAIN_DIR):
    """Return (total_images, list_of_corrupted_paths)."""
    corrupted = []
    total = 0
    for cls in sorted(os.listdir(root), key=lambda x: int(x) if x.isdigit() else -1):
        cls_path = os.path.join(root, cls)
        if not os.path.isdir(cls_path):
            continue
        for f in os.listdir(cls_path):
            path = os.path.join(cls_path, f)
            total += 1
            img = cv2.imread(path)
            if img is None or img.size == 0:
                corrupted.append(path)
    return total, corrupted


def load_sign_names(path=SIGNNAMES_PATH):
    """Return dict {class_id: sign_name}."""
    df = pd.read_csv(path)
    return dict(zip(df["ClassId"], df["SignName"]))


def load_dataset(root=TRAIN_DIR):
    """Return (image_paths, labels) for every image in Train."""
    paths, labels = [], []
    for cls in sorted(os.listdir(root), key=lambda x: int(x) if x.isdigit() else -1):
        cls_path = os.path.join(root, cls)
        if not os.path.isdir(cls_path):
            continue
        for f in os.listdir(cls_path):
            paths.append(os.path.join(cls_path, f))
            labels.append(int(cls))
    return paths, labels


def split_dataset(paths, labels, val_size=0.2):
    """Stratified Train/Validation split (80/20)."""
    return train_test_split(
        paths, labels,
        test_size=val_size,
        stratify=labels,
        random_state=RANDOM_STATE,
    )


def get_class_counts(labels):
    """Return dict {class_id: number_of_images}."""
    counts = {}
    for l in labels:
        counts[l] = counts.get(l, 0) + 1
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    paths, labels = load_dataset()
    X_train, X_val, y_train, y_val = split_dataset(paths, labels)
    print(f"Total images: {len(paths)}")
    print(f"Classes: {len(set(labels))}")
    print(f"Train: {len(X_train)} | Validation: {len(X_val)}")