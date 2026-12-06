"""Member 6: end-to-end pipeline. Preprocessing -> Features -> Model."""

import os

import joblib
import numpy as np

from src.dataset import load_sign_names
from src.features import ALL_GROUPS, extract_features
from src.preprocessing import preprocess_image, read_image

MODEL_PATH = os.path.join("models", "traffic_sign_model.pkl")

FLOWCHART_DOT = """
digraph G {
    rankdir=LR;
    node [shape=box, style="rounded,filled", fillcolor="#E8F0FE", fontname="Helvetica"];
    data [label="GTSRB dataset\\n(data/Train, Test.csv)\\nMember 1"];
    split [label="Stratified split\\n80 / 20, seed 42"];
    pre [label="Preprocessing\\nResize 64x64, Gaussian blur,\\nCLAHE\\nMember 2"];
    feat [label="Feature extraction\\nHOG + Color + Edges\\n+ Shape + GLCM\\nMember 3"];
    train [label="Model training\\nSVM / RF / KNN / LogReg\\nbest F1 saved with Joblib\\nMember 4"];
    model [label="models/\\ntraffic_sign_model.pkl", shape=cylinder, fillcolor="#FFF4CE"];
    upload [label="User uploads image\\nMember 5", fillcolor="#E6F4EA"];
    predict [label="Prediction\\nclass + sign name\\n+ confidence", fillcolor="#E6F4EA"];
    evaluate [label="Evaluation on Test set\\nConfusion matrix, Accuracy,\\nPrecision, Recall, F1\\nMember 6", fillcolor="#FCE8E6"];

    data -> split -> pre -> feat -> train -> model;
    upload -> pre [style=dashed];
    feat -> model [style=dashed, label="same features"];
    model -> predict;
    model -> evaluate;
    feat -> evaluate [style=dashed, label="test features"];
}
"""


def load_model(path=MODEL_PATH):
    """Load the trained scikit-learn pipeline saved by train.py."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}. Run src/train.py first.")
    return joblib.load(path)


def image_to_features(img):
    """BGR image -> 1 x n_features matrix, using the same steps as training."""
    return extract_features(preprocess_image(img), groups=ALL_GROUPS).reshape(1, -1)


def predict_image(img, model=None, sign_names=None, top_k=3):
    """Full pipeline on one BGR image.

    Returns {"class_id", "sign_name", "confidence" (0-100 or None), "top_k" (list)}.
    """
    model = load_model() if model is None else model
    sign_names = load_sign_names() if sign_names is None else sign_names
    features = image_to_features(img)
    class_id = int(model.predict(features)[0])
    result = {
        "class_id": class_id,
        "sign_name": sign_names.get(class_id, f"Unknown ({class_id})"),
        "confidence": None,
        "top_k": [],
    }
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        classes = np.asarray(model.classes_)
        result["confidence"] = float(probs[np.flatnonzero(classes == class_id)[0]]) * 100
        order = np.argsort(probs)[::-1][:top_k]
        result["top_k"] = [
            (int(classes[i]), sign_names.get(int(classes[i]), ""), float(probs[i]) * 100)
            for i in order
        ]
    return result


def predict_path(path, model=None, sign_names=None, top_k=3):
    """Full pipeline on an image file."""
    return predict_image(read_image(path), model, sign_names, top_k)
