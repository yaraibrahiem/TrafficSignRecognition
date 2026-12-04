"""Member 6: الربط. Preprocessing -> Features -> Model في function واحدة.

بتعتمد على (من زمايلك):
    src.preprocessing.preprocess_image(img)   # Member 2
    src.features.extract_features(img)        # Member 3
    src.train.load_model / predict / predict_proba   # Member 4
    src.dataset.load_sign_names()              # Member 1 (signnames.csv)
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NUM_CLASSES = 43

_model = None
_names = None


# ---------------------------------------------------------------- أسماء الإشارات
def load_sign_names():
    """dict: class_id -> اسم الإشارة. بتستخدم load_sign_names بتاعة Member 1 (signnames.csv في الفولدر الرئيسي)."""
    global _names
    if _names is None:
        from src.dataset import load_sign_names as _load
        try:
            _names = {int(k): str(v) for k, v in _load(str(ROOT / "signnames.csv")).items()}
        except Exception:
            _names = {}  # لو الملف مش موجود هنعرض Class N
    return _names


def sign_name(class_id):
    return load_sign_names().get(int(class_id), f"Class {int(class_id)}")


# ---------------------------------------------------------------- الموديل
def get_model():
    global _model
    if _model is None:
        from src.train import load_model
        _model = load_model()
    return _model


# ---------------------------------------------------------------- الـ pipeline
def image_to_features(img):
    """صورة (BGR من cv2.imread) -> feature vector. ده الربط بين Member 2 و3."""
    from src.preprocessing import preprocess_image
    from src.features import extract_features
    return np.asarray(extract_features(preprocess_image(img))).ravel()


def predict_features(features_2d):
    """مصفوفة features (n, d) -> labels (n,). Member 3 -> Member 4."""
    from src.train import predict
    X = np.asarray(features_2d)
    try:
        out = np.asarray(predict(X)).ravel()
        if len(out) == len(X):
            return out.astype(int)
    except Exception:
        pass
    # لو predict مكتوبة لصورة واحدة بس
    return np.array([int(np.asarray(predict(x)).ravel()[0]) for x in X])


def _probabilities(features):
    """احتمالات الكلاسات لو الموديل بيوفرها، وإلا None"""
    try:
        from src.train import predict_proba
    except ImportError:
        return None
    try:
        p = np.asarray(predict_proba(np.asarray(features).reshape(1, -1)), dtype=float)
    except Exception:
        return None
    p = p.ravel()
    return p if p.size > 1 else None


def predict_image(img, top_k=3):
    """الدالة الرئيسية. صورة BGR -> {'class_id', 'name', 'confidence', 'top'}.
    confidence = None لو الموديل مبيدّيش احتمالات."""
    feats = image_to_features(img)
    pred = int(predict_features(feats.reshape(1, -1))[0])
    result = {"class_id": pred, "name": sign_name(pred), "confidence": None, "top": []}
    proba = _probabilities(feats)
    if proba is not None:
        try:
            classes = np.asarray(get_model().classes_)
        except Exception:
            classes = np.arange(len(proba))
        order = np.argsort(proba)[::-1][:top_k]
        result["top"] = [{"class_id": int(classes[i]), "name": sign_name(classes[i]),
                          "confidence": float(proba[i])} for i in order]
        hit = [t for t in result["top"] if t["class_id"] == pred]
        result["confidence"] = hit[0]["confidence"] if hit else float(proba.max())
    return result


def predict_path(path, top_k=3):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"مش قادر أقرا الصورة: {path}")
    return predict_image(img, top_k)


def predict_bytes(data, top_k=3):
    """للواجهة: bytes الصورة المرفوعة -> نتيجة"""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("الملف مش صورة صالحة")
    return predict_image(img, top_k)


def end_to_end_check(n=5):
    """اختبار سريع إن كل الحلقات متوصلة: بياخد n صور من الداتا ويمرّرهم في الـ pipeline."""
    from src.evaluate import get_eval_split, read_image_path
    paths, labels = get_eval_split()
    ok = 0
    for p, y in list(zip(paths, labels))[:n]:
        r = predict_image(read_image_path(p))
        print(f"{Path(p).name}: true={y} pred={r['class_id']} ({r['name']}) conf={r['confidence']}")
        ok += 1
    print(f"الـ pipeline اشتغل على {ok} صور من غير أخطاء")
    return ok


if __name__ == "__main__":
    end_to_end_check()
