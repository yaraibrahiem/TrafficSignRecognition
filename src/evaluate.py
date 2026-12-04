"""Member 6: التقييم. Confusion Matrix + Accuracy / Precision / Recall / F1.

التقييم بيتعمل على صور الـ Validation (20%) اللي الموديل مشافهاش وقت التدريب،
وكمان على Test.csv بتاع Kaggle لو موجود (صور جديدة تماما).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from src.pipeline import ROOT, image_to_features, predict_features, sign_name

REPORTS_DIR = ROOT / "reports"
SEED = 42


# ---------------------------------------------------------------- الداتا (من src/dataset.py بتاع Member 1)
def get_eval_split():
    """(paths, labels) بتوع صور الـ Validation (20%) بنفس تقسيم يارا (random_state=42)."""
    from src.dataset import load_dataset, split_dataset
    paths, labels = load_dataset(str(ROOT / "data" / "Train"))
    _, X_val, _, y_val = split_dataset(paths, labels)
    return [_resolve(p) for p in X_val], [int(y) for y in y_val]


def _resolve(p):
    """المسارات بتاعة load_dataset نسبية (data/Train/...)، فبنثبتها على فولدر الريبو."""
    p = Path(p)
    return str(p if p.is_absolute() else ROOT / p)


def get_kaggle_test():
    """(paths, labels) من Test.csv بتاع Kaggle لو موجود، وإلا None."""
    for d in (ROOT / "data", ROOT / "data" / "raw"):
        csv = d / "Test.csv"
        if csv.exists():
            df = pd.read_csv(csv)
            return [str(d / p) for p in df["Path"]], [int(c) for c in df["ClassId"]]
    return None


def read_image_path(p):
    img = cv2.imread(str(p))
    if img is None:
        raise ValueError(f"مش قادر أقرا الصورة: {p}")
    return img


# ---------------------------------------------------------------- التوقع على مجموعة صور
def predict_paths(paths, labels, max_images=None):
    """بيمرّر الصور في Preprocessing -> Features -> Model. بيتخطى الصور التالفة."""
    if max_images and len(paths) > max_images:
        idx = np.random.RandomState(SEED).choice(len(paths), max_images, replace=False)
        paths = [paths[i] for i in idx]
        labels = [labels[i] for i in idx]
    feats, ys, skipped = [], [], 0
    for p, y in zip(paths, labels):
        try:
            feats.append(image_to_features(read_image_path(p)))
            ys.append(y)
        except Exception:
            skipped += 1
    if not feats:
        raise RuntimeError("مفيش ولا صورة اتقرت. اتأكدي من المسارات.")
    y_pred = predict_features(np.vstack(feats))
    return np.array(ys), np.asarray(y_pred), skipped


# ---------------------------------------------------------------- المقاييس
def compute_metrics(y_true, y_pred):
    labels = sorted(set(map(int, y_true)) | set(map(int, y_pred)))
    acc = accuracy_score(y_true, y_pred)
    out = {"accuracy": float(acc), "n_images": int(len(y_true))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = float(p), float(r), float(f)
    rep = classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True)
    per_class = pd.DataFrame([
        {"class_id": c, "name": sign_name(c), "precision": rep[str(c)]["precision"],
         "recall": rep[str(c)]["recall"], "f1": rep[str(c)]["f1-score"],
         "support": int(rep[str(c)]["support"])} for c in labels])
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return out, per_class, cm, labels


def summary_table(m):
    rows = [("Accuracy", m["accuracy"]),
            ("Precision (macro)", m["precision_macro"]), ("Recall (macro)", m["recall_macro"]),
            ("F1-score (macro)", m["f1_macro"]),
            ("Precision (weighted)", m["precision_weighted"]),
            ("Recall (weighted)", m["recall_weighted"]), ("F1-score (weighted)", m["f1_weighted"])]
    return pd.DataFrame(rows, columns=["Metric", "Value"]).assign(
        Value=lambda d: d["Value"].map(lambda v: f"{v:.4f}"))


def top_confusions(cm, labels, k=10):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], i, j) for i, j in zip(*np.nonzero(off))), reverse=True)[:k]
    return pd.DataFrame([{"true": sign_name(labels[i]), "predicted": sign_name(labels[j]),
                          "count": int(n)} for n, i, j in pairs])


# ---------------------------------------------------------------- الرسومات
def plot_confusion_matrix(cm, labels, normalize=True, title="Confusion Matrix"):
    data = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=6, rotation=90)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("Predicted class id")
    ax.set_ylabel("True class id")
    ax.set_title(title + (" (normalized by row)" if normalize else ""))
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def flowchart_figure():
    steps = ["GTSRB dataset (43 classes)\nsrc/dataset.py", "Preprocessing: resize 64x64, grayscale,\nGaussian blur, enhancement\nsrc/preprocessing.py",
             "Feature extraction: HOG, color histogram,\nedges, shape\nsrc/features.py", "Train SVM / Random Forest / KNN\nsave best with Joblib\nsrc/train.py",
             "Pipeline: image -> features -> prediction\nsrc/pipeline.py", "Streamlit UI: upload image, class + confidence\napp/", "Evaluation: Confusion Matrix, Accuracy,\nPrecision, Recall, F1\nsrc/evaluate.py"]
    fig, ax = plt.subplots(figsize=(6, 11))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(steps) * 3)
    ax.axis("off")
    for i, s in enumerate(steps):
        y = (len(steps) - 1 - i) * 3 + 0.4
        ax.add_patch(plt.Rectangle((0.8, y), 8.4, 1.9, fc="#e8f0fe", ec="#3b6fd4", lw=1.5))
        ax.text(5, y + 0.95, s, ha="center", va="center", fontsize=9)
        if i < len(steps) - 1:
            ax.annotate("", xy=(5, y - 0.6), xytext=(5, y), arrowprops=dict(arrowstyle="->", lw=1.5))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- التشغيل الكامل
def run_evaluation(source="validation", max_images=None, save=True):
    """source: 'validation' (20% من load_dataset) أو 'kaggle_test' (Test.csv)."""
    if source == "kaggle_test":
        data = get_kaggle_test()
        if data is None:
            raise FileNotFoundError("مفيش Test.csv في data/ أو data/raw/")
        paths, labels = data
    else:
        paths, labels = get_eval_split()
    y_true, y_pred, skipped = predict_paths(paths, labels, max_images)
    metrics, per_class, cm, ids = compute_metrics(y_true, y_pred)
    metrics.update(source=source, skipped_images=skipped)
    result = {"metrics": metrics, "per_class": per_class, "cm": cm, "labels": ids,
              "summary": summary_table(metrics), "top_confusions": top_confusions(cm, ids)}
    if save:
        REPORTS_DIR.mkdir(exist_ok=True)
        (REPORTS_DIR / f"metrics_{source}.json").write_text(json.dumps(metrics, indent=2))
        per_class.to_csv(REPORTS_DIR / f"per_class_{source}.csv", index=False)
        fig = plot_confusion_matrix(cm, ids, title=f"Confusion Matrix - {source}")
        fig.savefig(REPORTS_DIR / f"confusion_matrix_{source}.png", dpi=150)
        plt.close(fig)
        fig = flowchart_figure()
        fig.savefig(REPORTS_DIR / "flowchart.png", dpi=150)
        plt.close(fig)
    return result


if __name__ == "__main__":
    import sys
    r = run_evaluation(sys.argv[1] if len(sys.argv) > 1 else "validation")
    print(r["summary"].to_string(index=False))
    print(r["top_confusions"].to_string(index=False))
