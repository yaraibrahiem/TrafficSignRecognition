"""Member 6: the shared inference core.

One place that turns an image (or a feature matrix) into a prediction, so the
Streamlit pages and the evaluation script all use exactly the same steps as
training:

    image -> preprocess_image() -> extract_features() -> model.predict()

The model is the scikit-learn Pipeline saved by src/train.py
(StandardScaler + classifier), so it expects RAW feature vectors and scales
them itself. Nothing here scales the features by hand.
"""

import os
import sys

import numpy as np

# Works both for "python src/evaluate.py" and for "streamlit run app/app.py".
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from src.dataset import load_sign_names  # noqa: E402
from src.features import ALL_GROUPS, extract_features  # noqa: E402
from src.preprocessing import preprocess_image, read_image  # noqa: E402

MODEL_PATH = os.path.join(ROOT, "models", "traffic_sign_model.pkl")
SIGNNAMES_PATH = os.path.join(ROOT, "signnames.csv")


class ModelNotFoundError(FileNotFoundError):
    """Raised when models/traffic_sign_model.pkl is not on disk."""


# ---------- Model ----------
def model_exists(path=MODEL_PATH):
    """True when the trained model file is there."""
    return os.path.isfile(path)


def load_model(path=MODEL_PATH):
    """Load the Pipeline saved by src/train.py. Clear error when the file is missing."""
    if not model_exists(path):
        raise ModelNotFoundError(
            "Model file not found: " + str(path) + "\n"
            "Run 'python src/train.py' first: it trains the models and saves "
            "models/traffic_sign_model.pkl."
        )
    import joblib  # imported here so the message above is shown even without joblib

    return joblib.load(path)


_CACHED_MODELS = {}


def get_model(path=MODEL_PATH):
    """Load the model once and keep it in memory. Returns None when it is missing."""
    if path not in _CACHED_MODELS:
        try:
            _CACHED_MODELS[path] = load_model(path)
        except ModelNotFoundError:
            return None
    return _CACHED_MODELS[path]


def _require(model):
    """Return the model, or raise the clear error when the page had no model."""
    if model is None:
        model = get_model()
    if model is None:
        raise ModelNotFoundError(
            "Model file not found: " + str(MODEL_PATH) + "\n"
            "Run 'python src/train.py' first: it trains the models and saves "
            "models/traffic_sign_model.pkl."
        )
    return model


# ---------- Sign names ----------
_CACHED_NAMES = {}


def load_names(path=SIGNNAMES_PATH):
    """Dict {class_id: sign_name} from signnames.csv (read once, then cached)."""
    if path not in _CACHED_NAMES:
        _CACHED_NAMES[path] = load_sign_names(path)
    return _CACHED_NAMES[path]


def get_sign_name(class_id, names=None):
    """Sign name for a class id, with a readable fallback."""
    names = load_names() if names is None else names
    class_id = int(class_id)
    return names.get(class_id, "Unknown Class (" + str(class_id) + ")")


# ---------- Features ----------
def image_features(image_bgr, groups=ALL_GROUPS):
    """One BGR image -> (1, n_features) matrix, exactly like training and 4_Models.py."""
    processed = preprocess_image(image_bgr)
    return extract_features(processed, groups=groups).reshape(1, -1)


def _as_matrix(features):
    """Accept a single vector or a matrix and always return a 2-D float32 matrix."""
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError("features must be 1-D or 2-D, got shape " + str(matrix.shape))
    return matrix


# ---------- Prediction ----------
def predict_features(model, features):
    """Class ids for a feature matrix (or a single vector). Returns a numpy int array."""
    model = _require(model)
    return np.asarray(model.predict(_as_matrix(features))).astype(int)


def predict_proba_features(model, features):
    """Class probabilities, or None when the model has no predict_proba."""
    model = _require(model)
    if not hasattr(model, "predict_proba"):
        return None
    return np.asarray(model.predict_proba(_as_matrix(features)), dtype=float)


def predict(features, model=None):
    """README convention: predict(features) uses the saved model."""
    return predict_features(_require(model), features)


def predict_proba(features, model=None):
    """README convention: predict_proba(features) uses the saved model."""
    return predict_proba_features(_require(model), features)


def predict_image(model, image_bgr, groups=ALL_GROUPS, names=None):
    """One BGR image -> dict with the class id, the sign name and the confidence."""
    model = _require(model)
    features = image_features(image_bgr, groups=groups)
    class_id = int(predict_features(model, features)[0])
    probabilities = predict_proba_features(model, features)
    confidence = None
    if probabilities is not None:
        confidence = float(np.max(probabilities)) * 100.0
    return {
        "class_id": class_id,
        "sign_name": get_sign_name(class_id, names),
        "confidence": confidence,
        "probabilities": None if probabilities is None else probabilities[0],
    }


def predict_path(model, image_path, groups=ALL_GROUPS, names=None):
    """Same as predict_image, but reads the image from disk first."""
    return predict_image(model, read_image(image_path), groups=groups, names=names)


def run_pipeline(image_bgr, groups=ALL_GROUPS, names=None, model=None):
    """README convention: image in, prediction dict out, using the saved model."""
    return predict_image(_require(model), image_bgr, groups=groups, names=names)
