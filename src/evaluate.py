"""Member 6: evaluation. Confusion matrix, Accuracy / Precision / Recall / F1."""

import glob
import hashlib
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from src.dataset import load_sign_names
from src.features import ALL_GROUPS, build_feature_matrix
from src.pipeline import FLOWCHART_DOT, MODEL_PATH, load_model

CACHE_DIR = os.path.join("data", "features_cache")
TEST_CSV = os.path.join("data", "Test.csv")
REPORTS_DIR = "reports"
EVAL_CACHE_DIR = os.path.join("data", "eval_cache")
NUM_CLASSES = 43
LABELS = list(range(NUM_CLASSES))


def load_test_paths(limit=None, seed=42):
    """Image paths and labels of the official GTSRB Test set (data/Test.csv)."""
    if not os.path.exists(TEST_CSV):
        raise FileNotFoundError(f"{TEST_CSV} not found.")
    df = pd.read_csv(TEST_CSV)
    if limit is not None and limit < len(df):
        df = df.sample(n=limit, random_state=seed)
    paths = [os.path.join("data", p) for p in df["Path"]]
    return paths, df["ClassId"].astype(int).tolist()


def load_test_features():
    """Test matrix saved by train.py (the same split the model was selected on)."""
    x_path = os.path.join(CACHE_DIR, "X_test.npy")
    y_path = os.path.join(CACHE_DIR, "y_test.npy")
    if os.path.exists(x_path) and os.path.exists(y_path):
        return np.load(x_path), np.load(y_path)
    paths, labels = load_test_paths()
    return build_feature_matrix(paths, groups=ALL_GROUPS), np.asarray(labels)


def compute_metrics(y_true, y_pred):
    """Overall metrics. Weighted follows class sizes, macro treats all classes equally."""
    kwargs = {"zero_division": 0}
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", **kwargs),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", **kwargs),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", **kwargs),
        "precision_macro": precision_score(y_true, y_pred, average="macro", **kwargs),
        "recall_macro": recall_score(y_true, y_pred, average="macro", **kwargs),
        "f1_macro": f1_score(y_true, y_pred, average="macro", **kwargs),
    }


def per_class_report(y_true, y_pred, sign_names=None):
    """One row per class: precision, recall, F1, support."""
    sign_names = load_sign_names() if sign_names is None else sign_names
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    return pd.DataFrame({
        "class_id": LABELS,
        "sign_name": [sign_names.get(i, "") for i in LABELS],
        "precision": precision.round(4),
        "recall": recall.round(4),
        "f1": f1.round(4),
        "support": support,
    })


def get_confusion_matrix(y_true, y_pred, normalize=False):
    """43 x 43 matrix. normalize=True gives the fraction of each true class (rows)."""
    cm = confusion_matrix(y_true, y_pred, labels=LABELS, normalize="true" if normalize else None)
    return np.nan_to_num(cm)


def plot_confusion_matrix(cm, normalize=False, title="Confusion Matrix"):
    """Heatmap figure. Rows are true classes, columns are predicted classes."""
    figure, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    axis.set_xticks(LABELS)
    axis.set_yticks(LABELS)
    axis.set_xticklabels(LABELS, fontsize=6, rotation=90)
    axis.set_yticklabels(LABELS, fontsize=6)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    return figure


def top_confused_pairs(y_true, y_pred, sign_names=None, n=10):
    """The n most frequent mistakes (true class predicted as another class)."""
    sign_names = load_sign_names() if sign_names is None else sign_names
    cm = get_confusion_matrix(y_true, y_pred).astype(int)
    np.fill_diagonal(cm, 0)
    rows = []
    for index in np.argsort(cm, axis=None)[::-1][:n]:
        true_id, pred_id = divmod(int(index), NUM_CLASSES)
        if cm[true_id, pred_id] == 0:
            break
        rows.append({
            "true_class": true_id,
            "true_name": sign_names.get(true_id, ""),
            "predicted_class": pred_id,
            "predicted_name": sign_names.get(pred_id, ""),
            "count": int(cm[true_id, pred_id]),
        })
    return pd.DataFrame(rows, columns=["true_class", "true_name", "predicted_class",
                                       "predicted_name", "count"])


def evaluate_predictions(y_true, y_pred, sign_names=None):
    """Everything the evaluation page needs, from true and predicted labels."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "metrics": compute_metrics(y_true, y_pred),
        "per_class": per_class_report(y_true, y_pred, sign_names),
        "confusion": get_confusion_matrix(y_true, y_pred),
        "confused_pairs": top_confused_pairs(y_true, y_pred, sign_names),
    }


def evaluate_model(model=None, X=None, y=None, sign_names=None):
    """Evaluate the saved model on the Test set."""
    model = load_model() if model is None else model
    if X is None or y is None:
        X, y = load_test_features()
    return evaluate_predictions(y, model.predict(X), sign_names)


def evaluate_paths(paths, labels, model=None, sign_names=None):
    """Evaluate on image files through the full pipeline (read, preprocess, features, model)."""
    model = load_model() if model is None else model
    X = build_feature_matrix(paths, groups=ALL_GROUPS)
    return evaluate_predictions(labels, model.predict(X), sign_names)


def _file_stamp(path):
    stat = os.stat(path)
    return f"{path}:{stat.st_mtime_ns}:{stat.st_size}"


def _cache_file(prefix, parts):
    key = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:12]
    return os.path.join(EVAL_CACHE_DIR, f"{prefix}_{key}.joblib")


def _load_or_compute(prefix, parts, compute, refresh):
    """Return the cached result for this key, or compute it, save it and drop stale files."""
    path = _cache_file(prefix, parts)
    if not refresh and os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            pass
    result = compute()
    os.makedirs(EVAL_CACHE_DIR, exist_ok=True)
    joblib.dump(result, path)
    if prefix == "evaluation":
        for old in glob.glob(os.path.join(EVAL_CACHE_DIR, f"{prefix}_*.joblib")):
            if old != path:
                os.remove(old)
    return result


def cached_evaluation(model=None, refresh=False, model_path=MODEL_PATH):
    """evaluate_model() saved on disk. Recomputed only if the model or the test data changed."""
    test_source = os.path.join(CACHE_DIR, "X_test.npy")
    if not os.path.exists(test_source):
        test_source = TEST_CSV
    parts = [_file_stamp(model_path), _file_stamp(test_source)]
    return _load_or_compute("evaluation", parts, lambda: evaluate_model(model), refresh)


def cached_evaluate_paths(n_images, model=None, sign_names=None, refresh=False,
                          model_path=MODEL_PATH, seed=42):
    """End-to-end check on n_images of Test.csv, saved on disk per (model, data, n_images)."""
    parts = [_file_stamp(model_path), _file_stamp(TEST_CSV), n_images, seed]

    def compute():
        paths, labels = load_test_paths(limit=n_images, seed=seed)
        return evaluate_paths(paths, labels, model, sign_names)

    return _load_or_compute(f"endtoend_{n_images}", parts, compute, refresh)


def save_reports(result, out_dir=REPORTS_DIR):
    """Save the metrics, tables, confusion matrix image and flowchart for the report."""
    os.makedirs(out_dir, exist_ok=True)
    pd.Series(result["metrics"]).round(4).rename("value").to_csv(
        os.path.join(out_dir, "metrics.csv"), index_label="metric"
    )
    result["per_class"].to_csv(os.path.join(out_dir, "per_class_metrics.csv"), index=False)
    result["confused_pairs"].to_csv(os.path.join(out_dir, "top_confused_pairs.csv"), index=False)
    pd.DataFrame(result["confusion"], index=LABELS, columns=LABELS).to_csv(
        os.path.join(out_dir, "confusion_matrix.csv")
    )
    figure = plot_confusion_matrix(result["confusion"])
    figure.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=200, bbox_inches="tight")
    plt.close(figure)
    normalized = get_confusion_matrix(result["y_true"], result["y_pred"], normalize=True)
    figure = plot_confusion_matrix(normalized, normalize=True, title="Confusion Matrix (normalized)")
    figure.savefig(os.path.join(out_dir, "confusion_matrix_normalized.png"), dpi=200,
                   bbox_inches="tight")
    plt.close(figure)
    with open(os.path.join(out_dir, "flowchart.dot"), "w", encoding="utf-8") as f:
        f.write(FLOWCHART_DOT)


if __name__ == "__main__":
    import sys

    result = cached_evaluation(refresh="--refresh" in sys.argv)
    for name, value in result["metrics"].items():
        print(f"{name:20s} {value:.4f}")
    print(result["confused_pairs"].to_string(index=False))
    save_reports(result)
    print(f"Saved to {REPORTS_DIR}/")
