"""Member 6: evaluation of the saved model on the official GTSRB test set.

Everything runs from the repository root:

    python src/evaluate.py

It reads data/Test.csv (columns Path and ClassId), builds the feature matrix
with the same feature builder that src/train.py used, predicts, and reports:

    - accuracy and macro / weighted precision, recall and F1
    - a per-class table (precision, recall, f1, support)
    - the confusion matrix and the most confused class pairs
    - a list of misclassified images

The functions return plain Python structures (dicts, lists, numpy arrays and
one pandas DataFrame) so a Streamlit page can show them without any extra work,
and the save_* helpers write the figures and the CSV used in the report.
"""

import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")  # never needs a display (script, server, Streamlit)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from src.features import ALL_GROUPS, build_feature_matrix  # noqa: E402
from src.pipeline import (  # noqa: E402
    MODEL_PATH,
    load_model,
    load_names,
    predict_features,
    predict_proba_features,
)
from src.preprocessing import read_image, to_rgb  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")
TEST_CSV = os.path.join(DATA_DIR, "Test.csv")
DOCS_DIR = os.path.join(ROOT, "docs")

CONFUSION_MATRIX_PNG = os.path.join(DOCS_DIR, "confusion_matrix.png")
PER_CLASS_METRICS_PNG = os.path.join(DOCS_DIR, "per_class_metrics.png")
MISCLASSIFIED_PNG = os.path.join(DOCS_DIR, "misclassified_examples.png")
REPORT_CSV = os.path.join(DOCS_DIR, "evaluation_report.csv")


# ---------- 1. The official test set ----------
def load_test_set(test_csv=TEST_CSV, data_dir=DATA_DIR):
    """Read data/Test.csv and return (image_paths, true_labels).

    Test.csv holds a relative Path ("Test/00000.png"), so the full path is
    data/ + Path, exactly as src/train.py does it.
    """
    if not os.path.isfile(test_csv):
        raise FileNotFoundError(
            "Test set not found: " + str(test_csv) + "\n"
            "Download GTSRB and put Test.csv and the Test/ folder inside data/."
        )

    table = pd.read_csv(test_csv)
    for column in ("Path", "ClassId"):
        if column not in table.columns:
            raise ValueError(
                str(test_csv) + " must have a '" + column + "' column, found: "
                + ", ".join(table.columns)
            )

    paths = [os.path.join(data_dir, str(p)) for p in table["Path"]]
    labels = table["ClassId"].to_numpy().astype(int)
    return paths, labels


def build_test_features(test_csv=TEST_CSV, data_dir=DATA_DIR, groups=ALL_GROUPS, n_jobs=-1):
    """Feature matrix for the whole test set -> (X, y_true, paths)."""
    paths, labels = load_test_set(test_csv, data_dir)
    X = build_feature_matrix(paths, groups=groups, n_jobs=n_jobs)
    return X, labels, paths


# ---------- 2. Metrics ----------
def evaluate_predictions(y_true, y_pred, paths=None, probabilities=None,
                         sign_names=None, n_misclassified=12):
    """Turn predictions into every number and table the report needs.

    Returns a dict; the important keys are accuracy, macro_*/weighted_*,
    per_class (DataFrame), confusion_matrix (numpy array), most_confused,
    misclassified and class_ids.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred have different lengths")
    names = load_names() if sign_names is None else sign_names
    class_ids = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

    accuracy = float(accuracy_score(y_true, y_pred))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    per_class = pd.DataFrame({
        "class_id": class_ids,
        "sign_name": [names.get(c, "") for c in class_ids],
        "precision": np.round(precision, 4),
        "recall": np.round(recall, 4),
        "f1": np.round(f1, 4),
        "support": support.astype(int),
    })
    worst_classes = per_class.sort_values(
        ["f1", "support"], ascending=[True, False]
    ).head(10).reset_index(drop=True)

    matrix = confusion_matrix(y_true, y_pred, labels=class_ids)

    # Most confused pairs: the biggest numbers outside the diagonal.
    pairs = []
    for i, true_id in enumerate(class_ids):
        for j, predicted_id in enumerate(class_ids):
            if i != j and matrix[i, j] > 0:
                pairs.append({
                    "true_id": int(true_id),
                    "true_name": names.get(true_id, ""),
                    "pred_id": int(predicted_id),
                    "pred_name": names.get(predicted_id, ""),
                    "count": int(matrix[i, j]),
                })
    pairs.sort(key=lambda row: row["count"], reverse=True)

    # Misclassified images: the confident mistakes are the interesting ones.
    wrong = np.flatnonzero(y_true != y_pred)
    rows = []
    for index in wrong:
        confidence = None
        if probabilities is not None:
            confidence = float(np.max(probabilities[index])) * 100.0
        rows.append({
            "index": int(index),
            "path": None if paths is None else str(paths[index]),
            "true_id": int(y_true[index]),
            "true_name": names.get(int(y_true[index]), ""),
            "pred_id": int(y_pred[index]),
            "pred_name": names.get(int(y_pred[index]), ""),
            "confidence": confidence,
        })
    if probabilities is not None:
        rows.sort(key=lambda row: row["confidence"], reverse=True)

    return {
        "n_samples": int(len(y_true)),
        "n_classes": len(class_ids),
        "accuracy": accuracy,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "class_ids": class_ids,
        "per_class": per_class,
        "worst_classes": worst_classes,
        "confusion_matrix": matrix,
        "most_confused": pairs[:10],
        "n_misclassified": int(len(wrong)),
        "misclassified": rows[:n_misclassified],
        "y_true": y_true,
        "y_pred": y_pred,
    }


def run_evaluation(model=None, model_path=MODEL_PATH, test_csv=TEST_CSV, data_dir=DATA_DIR,
                   groups=ALL_GROUPS, n_jobs=-1, n_misclassified=12):
    """Full evaluation: load the model, build the test features, predict, measure."""
    model = load_model(model_path) if model is None else model
    X, y_true, paths = build_test_features(test_csv, data_dir, groups=groups, n_jobs=n_jobs)
    y_pred = predict_features(model, X)
    probabilities = predict_proba_features(model, X)

    result = evaluate_predictions(
        y_true, y_pred, paths=paths, probabilities=probabilities,
        n_misclassified=n_misclassified,
    )
    result["n_features"] = int(X.shape[1])
    result["model_path"] = model_path
    result["test_csv"] = test_csv
    return result


# ---------- 3. Figures (matplotlib, Agg backend) ----------
def plot_confusion_matrix(result, normalize=False, figsize=None):
    """Heatmap of the confusion matrix. Returns the figure."""
    matrix = np.asarray(result["confusion_matrix"])
    class_ids = result["class_ids"]
    n = len(class_ids)
    if figsize is None:
        side = max(7.0, 0.30 * n + 3.0)
        figsize = (side, side - 0.8)

    figure, axis = plt.subplots(figsize=figsize)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        shown = np.divide(matrix.astype(float), row_sums,
                          out=np.zeros(matrix.shape, dtype=float), where=row_sums > 0)
        norm = None
        value_format = ".2f"
        colorbar_label = "Share of the true class"
    else:
        shown = matrix
        # The diagonal is far bigger than the errors, so a log scale keeps
        # the off-diagonal mistakes visible on the heatmap.
        norm = matplotlib.colors.LogNorm(vmin=1, vmax=max(int(matrix.max()), 1))
        value_format = "d"
        colorbar_label = "Images (log scale)"

    sns.heatmap(
        shown,
        ax=axis,
        cmap="Blues",
        norm=norm,
        annot=n <= 20,
        fmt=value_format,
        xticklabels=class_ids,
        yticklabels=class_ids,
        cbar_kws={"label": colorbar_label},
    )
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.tick_params(labelsize=6 if n > 20 else 8)
    axis.set_title(
        "Confusion matrix on the test set (accuracy "
        + format(result["accuracy"], ".4f") + ", n=" + str(result["n_samples"]) + ")"
    )
    figure.tight_layout()
    return figure


def plot_per_class_metrics(result, figsize=(14, 5)):
    """Precision / recall / F1 per class, with the number of images under each class."""
    table = result["per_class"]
    positions = np.arange(len(table))

    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    width = 0.28
    for offset, column, color in zip((-1, 0, 1),
                                     ("precision", "recall", "f1"),
                                     ("tab:blue", "tab:orange", "tab:green")):
        top.bar(positions + offset * width, table[column], width,
                label=column.capitalize(), color=color)
    top.set_ylabel("Score")
    top.set_ylim(0, 1.05)
    top.legend(loc="lower right", fontsize=8)
    top.set_title("Per-class metrics on the test set (macro F1 "
                  + format(result["macro_f1"], ".4f") + ")")

    bottom.bar(positions, table["support"], color="tab:gray")
    bottom.set_ylabel("Images")
    bottom.set_xlabel("Class ID")
    step = max(1, len(table) // 20)
    bottom.set_xticks(positions[::step])
    bottom.set_xticklabels(table["class_id"][::step], fontsize=7)

    figure.tight_layout()
    return figure


def plot_misclassified(result, n=12, columns=4):
    """Grid of misclassified images with the true and the predicted sign."""
    samples = list(result["misclassified"])[:n]
    if not samples:
        figure, axis = plt.subplots(figsize=(6, 2))
        axis.axis("off")
        axis.text(0.5, 0.5, "No misclassified images to show.", ha="center", va="center")
        return figure

    rows = int(np.ceil(len(samples) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.6 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")

    for axis, sample in zip(axes.ravel(), samples):
        true_line = "true: " + str(sample["true_id"]) + " " + sample["true_name"]
        predicted_line = "pred: " + str(sample["pred_id"]) + " " + sample["pred_name"]
        if sample["confidence"] is not None:
            predicted_line += " (" + format(sample["confidence"], ".0f") + "%)"
        # long sign names are wrapped so neighbouring titles do not run into each other
        title = textwrap.fill(true_line, 34) + "\n" + textwrap.fill(predicted_line, 34)
        axis.set_title(title, fontsize=7.5)
        try:
            axis.imshow(to_rgb(read_image(sample["path"])))
        except (FileNotFoundError, TypeError):
            axis.text(0.5, 0.5, "image missing", ha="center", va="center", fontsize=8)

    figure.suptitle("Misclassified test images", fontsize=11)
    figure.tight_layout()
    return figure


# ---------- 4. Saving the report ----------
def save_figure(figure, path, dpi=200):
    """Save a figure and free it. Returns the path."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return path


def save_confusion_matrix(result, path=CONFUSION_MATRIX_PNG, normalize=False):
    return save_figure(plot_confusion_matrix(result, normalize=normalize), path)


def save_per_class_metrics(result, path=PER_CLASS_METRICS_PNG):
    return save_figure(plot_per_class_metrics(result), path)


def save_misclassified(result, path=MISCLASSIFIED_PNG, n=12):
    return save_figure(plot_misclassified(result, n=n), path)


def save_report_csv(result, path=REPORT_CSV):
    """The per-class table as CSV (same columns as the table on the page)."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    result["per_class"].to_csv(path, index=False)
    return path


def save_all(result, out_dir=DOCS_DIR, n_examples=12):
    """Write every figure and the CSV into docs/ and return {name: path}."""
    return {
        "confusion_matrix": save_confusion_matrix(
            result, os.path.join(out_dir, "confusion_matrix.png")),
        "per_class_metrics": save_per_class_metrics(
            result, os.path.join(out_dir, "per_class_metrics.png")),
        "misclassified_examples": save_misclassified(
            result, os.path.join(out_dir, "misclassified_examples.png"), n=n_examples),
        "evaluation_report": save_report_csv(
            result, os.path.join(out_dir, "evaluation_report.csv")),
    }


def format_summary(result):
    """The same numbers as plain text, ready to paste into the report."""
    lines = [
        "Evaluation on the official GTSRB test set",
        "  model    : " + str(result.get("model_path", "?")),
        "  test set : " + str(result.get("test_csv", "?")),
        "  images   : " + str(result["n_samples"])
        + "   classes: " + str(result["n_classes"])
        + "   features: " + str(result.get("n_features", "?")),
        "",
        "  accuracy           : " + format(result["accuracy"], ".4f"),
        "  macro precision    : " + format(result["macro_precision"], ".4f"),
        "  macro recall       : " + format(result["macro_recall"], ".4f"),
        "  macro F1           : " + format(result["macro_f1"], ".4f"),
        "  weighted precision : " + format(result["weighted_precision"], ".4f"),
        "  weighted recall    : " + format(result["weighted_recall"], ".4f"),
        "  weighted F1        : " + format(result["weighted_f1"], ".4f"),
        "  misclassified      : " + str(result["n_misclassified"])
        + " / " + str(result["n_samples"]),
        "",
        "Worst classes (lowest F1):",
    ]
    for _, row in result["worst_classes"].head(5).iterrows():
        lines.append("  " + str(int(row["class_id"])).rjust(2) + "  "
                     + str(row["sign_name"])[:40].ljust(40)
                     + "  f1=" + format(row["f1"], ".3f")
                     + "  support=" + str(int(row["support"])))
    lines.append("Most confused pairs (true -> predicted):")
    for pair in result["most_confused"][:5]:
        lines.append("  " + str(pair["true_id"]) + " " + pair["true_name"][:28]
                     + " -> " + str(pair["pred_id"]) + " " + pair["pred_name"][:28]
                     + "  (" + str(pair["count"]) + ")")
    return "\n".join(lines)


def main():
    """python src/evaluate.py : evaluate, print the numbers, save everything to docs/."""
    result = run_evaluation()
    print(format_summary(result))
    print("\nSaved:")
    for name, path in save_all(result).items():
        print("  " + name + ": " + path)
    return result


if __name__ == "__main__":
    main()
