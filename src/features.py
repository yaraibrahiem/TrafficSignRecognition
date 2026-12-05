"""Member 3: Feature Extraction.

Input to every function: a BGR image (normally the output of
preprocess_image, 64 x 64). The final vector always has a fixed length for a
given `groups` choice, whatever the image looks like.

Groups and default sizes:
    hog    1764   HOG on grayscale (9 orientations, 8x8 cell, 2x2 block)
    color    32   HSV histogram (16 H + 8 S + 8 V), normalized
    edges    20   Sobel statistics + Canny density on a 4x4 grid
    shape    12   Chain-code direction histogram + solidity/circularity/...
    glcm     20   5 texture measures x 4 directions (distance 1)
"""

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog

IMAGE_SIZE = 64
ALL_GROUPS = ("hog", "color", "edges", "shape", "glcm")

# ---- Parameters (change them in the notebook "Practice" section) ----
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
)
H_BINS, S_BINS, V_BINS = 16, 8, 8
EDGE_GRID = 4
CANNY_LOW, CANNY_HIGH = 100, 200
GLCM_LEVELS = 8
GLCM_DISTANCES = (1,)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation", "entropy")
MIN_CONTOUR_AREA = 0.05  # fraction of the image; smaller contours are ignored

# Freeman 8-direction chain code. Key = (dx, dy), image coordinates (y goes down).
#   3 2 1
#   4 . 0
#   5 6 7
FREEMAN = {
    (1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3,
    (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7,
}
_FREEMAN_LUT = np.full(9, -1, dtype=np.int8)  # index = (dx + 1) * 3 + (dy + 1)
for (_dx, _dy), _code in FREEMAN.items():
    _FREEMAN_LUT[(_dx + 1) * 3 + (_dy + 1)] = _code


# ---------- Helpers ----------
def _prepare(img, size=IMAGE_SIZE):
    """Return a uint8 BGR size x size image."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.shape[:2] != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ---------- 1. HOG ----------
def extract_hog(img, **params):
    """HOG vector of the grayscale image (1764 values with the default params)."""
    options = {**HOG_PARAMS, **params}
    return hog(_gray(_prepare(img)), feature_vector=True, **options).astype(np.float32)


def get_hog_image(img, **params):
    """Return (hog_vector, hog_visualization) for display."""
    options = {**HOG_PARAMS, **params}
    vector, image = hog(_gray(_prepare(img)), visualize=True, feature_vector=True, **options)
    return vector.astype(np.float32), image


# ---------- 2. Color histogram ----------
def color_histograms(img):
    """Return the three normalized HSV histograms (H, S, V)."""
    hsv = cv2.cvtColor(_prepare(img), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0], None, [H_BINS], [0, 180]).ravel()
    s = cv2.calcHist([hsv], [1], None, [S_BINS], [0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [V_BINS], [0, 256]).ravel()
    return tuple(x / (x.sum() + 1e-8) for x in (h, s, v))


def extract_color_hist(img):
    """HSV color histogram, each channel normalized to sum 1 (32 values)."""
    return np.concatenate(color_histograms(img)).astype(np.float32)


# ---------- 3. Edge features ----------
def sobel_magnitude(img):
    gray = _gray(_prepare(img)).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2), gx, gy


def canny_edges(img, low=CANNY_LOW, high=CANNY_HIGH):
    return cv2.Canny(_gray(_prepare(img)), low, high)


def extract_edge_features(img, canny_low=CANNY_LOW, canny_high=CANNY_HIGH):
    """Sobel mean/std/horizontal ratio, global Canny density, Canny density per grid cell."""
    magnitude, gx, gy = sobel_magnitude(img)
    mean_gx, mean_gy = np.abs(gx).mean(), np.abs(gy).mean()
    sobel_stats = [
        magnitude.mean() / 255.0,
        magnitude.std() / 255.0,
        mean_gx / (mean_gx + mean_gy + 1e-8),
    ]
    edges = canny_edges(img, canny_low, canny_high) > 0
    n = edges.shape[0] // EDGE_GRID
    grid = edges[: n * EDGE_GRID, : n * EDGE_GRID].reshape(EDGE_GRID, n, EDGE_GRID, n)
    cell_density = grid.mean(axis=(1, 3)).ravel()
    return np.concatenate([sobel_stats, [edges.mean()], cell_density]).astype(np.float32)


# ---------- 4. Shape (Chain Code) ----------
def get_sign_mask(img):
    """Binary mask (0/255) of the sign: Otsu on grayscale, polarity fixed by the border.

    The result depends on the background. A cluttered background gives a weak mask,
    and the shape features then become weak too (report it as a result, not a failure).
    """
    gray = cv2.GaussianBlur(_gray(_prepare(img)), (3, 3), 0)
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 127:  # background is white, so the sign is the black part
        mask = 255 - mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def find_main_contour(mask):
    """Largest external contour with CHAIN_APPROX_NONE, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < MIN_CONTOUR_AREA * mask.shape[0] * mask.shape[1]:
        return None
    return contour


def chain_code(contour):
    """Freeman 8-direction chain code of a closed contour (variable length)."""
    points = contour[:, 0, :]
    step = np.sign(np.roll(points, -1, axis=0) - points)
    codes = _FREEMAN_LUT[(step[:, 0] + 1) * 3 + (step[:, 1] + 1)]
    return codes[codes >= 0].astype(int).tolist()


def normalize_start_point(code):
    """Smallest cyclic shift of the code (removes the dependence on the start point)."""
    if not code:
        return code
    return min(code[i:] + code[:i] for i in range(len(code)))


def differential_code(code):
    """Difference between consecutive directions (mod 8): rotation invariant."""
    if not code:
        return code
    return [(code[(i + 1) % len(code)] - code[i]) % 8 for i in range(len(code))]


def shape_number(code):
    """Smallest cyclic shift of the differential code."""
    return normalize_start_point(differential_code(code))


def extract_shape_features(img, mask=None):
    """8 direction-histogram values + solidity, circularity, n_vertices, extent (12 values)."""
    mask = get_sign_mask(img) if mask is None else mask
    contour = find_main_contour(mask)
    if contour is None or len(contour) < 5:
        return np.zeros(12, dtype=np.float32)

    code = chain_code(contour)
    histogram = np.bincount(code, minlength=8)[:8] / max(len(code), 1)

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    x, y, w, h = cv2.boundingRect(contour)
    solidity = area / (hull_area + 1e-8)
    circularity = min(4 * np.pi * area / (perimeter ** 2 + 1e-8), 1.5)
    n_vertices = len(cv2.approxPolyDP(contour, 0.02 * perimeter, True))
    extent = area / (w * h + 1e-8)
    return np.concatenate([histogram, [solidity, circularity, n_vertices, extent]]).astype(np.float32)


# ---------- 5. Texture (GLCM) ----------
def glcm_matrix(img, distances=GLCM_DISTANCES, levels=GLCM_LEVELS):
    """Symmetric, normalized GLCM after quantizing the gray levels to `levels`."""
    gray = _gray(_prepare(img))
    quantized = (gray // (256 // levels)).astype(np.uint8)
    return graycomatrix(quantized, distances=list(distances), angles=list(GLCM_ANGLES),
                        levels=levels, symmetric=True, normed=True)


def glcm_table(img, distances=GLCM_DISTANCES):
    """Dict {property: array (n_distances, n_angles)}. Entropy is computed manually."""
    glcm = glcm_matrix(img, distances)
    table = {p: graycoprops(glcm, p) for p in GLCM_PROPS if p != "entropy"}
    table["entropy"] = -np.sum(glcm * np.log2(glcm + 1e-12), axis=(0, 1))
    return {p: np.nan_to_num(table[p]) for p in GLCM_PROPS}  # correlation is NaN on flat images


def extract_glcm_features(img, distances=GLCM_DISTANCES):
    """5 properties x len(distances) x 4 angles (20 values for one distance)."""
    table = glcm_table(img, distances)
    return np.concatenate([table[p].ravel() for p in GLCM_PROPS]).astype(np.float32)


# ---------- Main function ----------
_EXTRACTORS = {
    "hog": extract_hog,
    "color": extract_color_hist,
    "edges": extract_edge_features,
    "shape": extract_shape_features,
    "glcm": extract_glcm_features,
}


def _check_groups(groups):
    groups = (groups,) if isinstance(groups, str) else tuple(groups)
    unknown = [g for g in groups if g not in _EXTRACTORS]
    if unknown:
        raise ValueError(f"Unknown feature group(s): {unknown}. Choose from {ALL_GROUPS}")
    return tuple(g for g in ALL_GROUPS if g in groups)  # fixed order, whatever the input order


def extract_features(img, groups=ALL_GROUPS):
    """Main function used by Members 4, 5 and 6. Returns a 1-D float32 vector.

    The groups are always concatenated in the order of ALL_GROUPS, so the same
    `groups` always gives the same column layout.
    """
    img = _prepare(img)
    vector = np.concatenate([_EXTRACTORS[g](img) for g in _check_groups(groups)])
    return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ---------- Names and group positions (for importance plots) ----------
def _hog_length():
    cells = IMAGE_SIZE // HOG_PARAMS["pixels_per_cell"][0]
    blocks = cells - HOG_PARAMS["cells_per_block"][0] + 1
    return blocks * blocks * HOG_PARAMS["cells_per_block"][0] ** 2 * HOG_PARAMS["orientations"]


def get_feature_names(groups=ALL_GROUPS):
    """Column names, in the same order as extract_features(img, groups)."""
    angles = [0, 45, 90, 135]
    names = {
        "hog": [f"hog_{i}" for i in range(_hog_length())],
        "color": ([f"color_h_{i}" for i in range(H_BINS)]
                  + [f"color_s_{i}" for i in range(S_BINS)]
                  + [f"color_v_{i}" for i in range(V_BINS)]),
        "edges": (["sobel_mean", "sobel_std", "sobel_horizontal_ratio", "canny_density"]
                  + [f"canny_cell_{r}_{c}" for r in range(EDGE_GRID) for c in range(EDGE_GRID)]),
        "shape": ([f"chain_dir_{i}" for i in range(8)]
                  + ["solidity", "circularity", "n_vertices", "extent"]),
        "glcm": [f"glcm_{p}_d{d}_a{a}" for p in GLCM_PROPS for d in GLCM_DISTANCES for a in angles],
    }
    return [n for g in _check_groups(groups) for n in names[g]]


def group_slices(groups=ALL_GROUPS):
    """Dict {group: slice} giving where each group sits inside the feature vector."""
    slices, start = {}, 0
    for g in _check_groups(groups):
        size = len(get_feature_names(g))
        slices[g] = slice(start, start + size)
        start += size
    return slices


# ---------- Feature importance study ----------
def _extract_from_path(path, groups):
    from src.preprocessing import preprocess_image, read_image

    return extract_features(preprocess_image(read_image(path)), groups)


def build_feature_matrix(paths, groups=ALL_GROUPS, n_jobs=-1):
    """Read, preprocess and extract features for a list of image paths."""
    from joblib import Parallel, delayed

    rows = Parallel(n_jobs=n_jobs)(delayed(_extract_from_path)(p, groups) for p in paths)
    return np.vstack(rows)


def _make_model(kind):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    if kind == "rf":
        return RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                      n_jobs=-1, random_state=42)
    # StandardScaler matters here: HOG is much larger than the other groups.
    return make_pipeline(StandardScaler(),
                         LinearSVC(class_weight="balanced", dual=False, max_iter=2000))


def _score(model, X_train, y_train, X_val, y_val):
    from sklearn.metrics import accuracy_score, f1_score

    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    return accuracy_score(y_val, pred), f1_score(y_val, pred, average="macro")


def compare_feature_groups(X_train, y_train, X_val, y_val, groups=ALL_GROUPS, model="linear_svm"):
    """Train the same model on: each group alone, growing combinations, and ablations.

    X_* must have been built with `groups` (all columns). Returns a DataFrame with
    accuracy and macro-F1 on the validation set. model: "linear_svm" or "rf".
    """
    import pandas as pd

    groups = _check_groups(groups)
    slices = group_slices(groups)

    def columns(selected):
        return np.r_[tuple(np.arange(slices[g].start, slices[g].stop) for g in selected)]

    experiments = [("single", g, (g,)) for g in groups]
    experiments += [("combination", "+".join(groups[:k]), groups[:k]) for k in range(2, len(groups) + 1)]
    if len(groups) > 2:
        experiments += [("ablation", "all - " + g, tuple(x for x in groups if x != g)) for g in groups]

    rows = []
    for kind, label, selected in experiments:
        cols = columns(selected)
        acc, f1 = _score(_make_model(model), X_train[:, cols], y_train, X_val[:, cols], y_val)
        rows.append({"experiment": kind, "groups": label, "n_features": len(cols),
                     "accuracy": round(acc, 4), "macro_f1": round(f1, 4)})
    return pd.DataFrame(rows)


def rf_importance_by_group(X_train, y_train, groups=ALL_GROUPS):
    """Random Forest feature_importances_ summed per group (sums to 1)."""
    import pandas as pd

    groups = _check_groups(groups)
    forest = _make_model("rf").fit(X_train, y_train)
    importances = forest.feature_importances_
    rows = []
    for g, sl in group_slices(groups).items():
        total = float(importances[sl].sum())
        rows.append({"group": g, "n_features": sl.stop - sl.start, "importance": total,
                     "importance_per_feature": total / (sl.stop - sl.start)})
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


def run_importance_study(paths, labels, n_samples=4000, groups=ALL_GROUPS, model="linear_svm",
                         out_dir="reports", seed=42):
    """Full study on a stratified sample. Saves two CSV files and returns both tables.

    Note: GTSRB images come in sequences, so a random split is optimistic. Use the
    numbers to rank the groups, not as final accuracy (the final result is on Test).
    """
    import os

    from sklearn.model_selection import train_test_split

    groups = _check_groups(groups)
    if n_samples < len(paths):
        paths, _, labels, _ = train_test_split(paths, labels, train_size=n_samples,
                                               stratify=labels, random_state=seed)
    X = build_feature_matrix(paths, groups)
    y = np.asarray(labels)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y,
                                                      random_state=seed)
    comparison = compare_feature_groups(X_train, y_train, X_val, y_val, groups, model)
    importance = rf_importance_by_group(X_train, y_train, groups)

    os.makedirs(out_dir, exist_ok=True)
    comparison.to_csv(os.path.join(out_dir, "feature_comparison.csv"), index=False)
    importance.to_csv(os.path.join(out_dir, "feature_importance_by_group.csv"), index=False)
    return comparison, importance


if __name__ == "__main__":
    demo = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    for g in ALL_GROUPS:
        print(g, extract_features(demo, (g,)).shape)
    print("all", extract_features(demo).shape)
