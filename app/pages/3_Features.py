"""Member 3: Features page. All processing is done in src/features.py."""

import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.features import (  # noqa: E402
    ALL_GROUPS,
    GLCM_PROPS,
    canny_edges,
    chain_code,
    color_histograms,
    differential_code,
    extract_edge_features,
    extract_features,
    extract_shape_features,
    find_main_contour,
    get_feature_names,
    get_hog_image,
    get_sign_mask,
    glcm_table,
    group_slices,
    normalize_start_point,
    run_importance_study,
    shape_number,
    sobel_magnitude,
)
from src.preprocessing import preprocess_image, to_rgb  # noqa: E402

REPORTS = ROOT / "reports"

st.title("Feature Extraction")

uploaded_file = st.file_uploader("Upload a traffic sign image", type=["png", "jpg", "jpeg", "ppm"])
if uploaded_file is None:
    st.info("Upload an image to see its features.")
    st.stop()

# PIL reads RGB; the project functions expect BGR.
original = np.array(Image.open(uploaded_file).convert("RGB"))[:, :, ::-1].copy()
image = preprocess_image(original)

col1, col2 = st.columns(2)
col1.image(to_rgb(original), caption="Original", width="stretch")
col2.image(to_rgb(image), caption="After preprocessing (64x64)", width="stretch")

# ---------- Feature vector summary ----------
selected = st.multiselect("Feature groups", ALL_GROUPS, default=list(ALL_GROUPS))
if not selected:
    st.warning("Choose at least one group.")
    st.stop()
vector = extract_features(image, selected)
st.write(f"Feature vector length: **{len(vector)}**")
st.dataframe(
    pd.DataFrame([{"group": g, "length": s.stop - s.start} for g, s in group_slices(selected).items()]),
    hide_index=True,
)

hog_tab, color_tab, edge_tab, shape_tab, glcm_tab, importance_tab = st.tabs(
    ["HOG", "Color", "Edges", "Shape", "GLCM", "Importance"]
)

# ---------- HOG ----------
with hog_tab:
    c1, c2 = st.columns(2)
    ppc = c1.select_slider("Pixels per cell", options=[4, 8, 16], value=8)
    orientations = c2.slider("Orientations", 6, 12, 9)
    hog_vector, hog_image = get_hog_image(image, pixels_per_cell=(ppc, ppc), orientations=orientations)
    hog_image = hog_image / (hog_image.max() + 1e-8)
    a, b = st.columns(2)
    a.image(to_rgb(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)), caption="Grayscale input", width="stretch")
    b.image(hog_image, caption="HOG", width="stretch", clamp=True)
    st.caption(f"HOG vector length with these settings: {len(hog_vector)}")

# ---------- Color ----------
with color_tab:
    h, s, v = color_histograms(image)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3))
    for axis, values, name, color in zip(axes, (h, s, v), ("Hue", "Saturation", "Value"),
                                         ("tab:red", "tab:green", "tab:blue")):
        axis.bar(range(len(values)), values, color=color)
        axis.set_title(name)
        axis.set_xlabel("Bin")
        axis.set_ylabel("Fraction of pixels")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

# ---------- Edges ----------
with edge_tab:
    c1, c2 = st.columns(2)
    low = c1.slider("Canny low threshold", 0, 255, 100)
    high = c2.slider("Canny high threshold", 0, 255, 200)
    magnitude, _, _ = sobel_magnitude(image)
    a, b = st.columns(2)
    a.image(np.clip(magnitude / (magnitude.max() + 1e-8), 0, 1), caption="Sobel magnitude",
            width="stretch", clamp=True)
    b.image(canny_edges(image, low, high), caption="Canny", width="stretch")
    names = get_feature_names("edges")
    values = extract_edge_features(image, low, high)
    st.dataframe(pd.DataFrame({"feature": names, "value": values}), hide_index=True)

# ---------- Shape ----------
with shape_tab:
    mask = get_sign_mask(image)
    contour = find_main_contour(mask)
    a, b = st.columns(2)
    a.image(mask, caption="Mask", width="stretch")
    if contour is None:
        b.warning("No clear contour found (weak mask, usually a cluttered background).")
    else:
        drawn = image.copy()
        cv2.drawContours(drawn, [contour], -1, (0, 255, 0), 1)
        b.image(to_rgb(drawn), caption="Largest contour", width="stretch")

        code = chain_code(contour)
        st.write(f"Chain code length: **{len(code)}** (changes from image to image, so the model gets "
                 "the direction histogram, which always has length 8).")
        kind = st.radio("Show code as", ["Absolute", "Absolute (normalized start)", "Differential",
                                         "Shape number"], horizontal=True)
        shown = {"Absolute": code, "Absolute (normalized start)": normalize_start_point(code),
                 "Differential": differential_code(code), "Shape number": shape_number(code)}[kind]
        st.code("".join(map(str, shown[:120])) + (" ..." if len(shown) > 120 else ""))

        figure, axis = plt.subplots(figsize=(5, 2.5))
        axis.bar(range(8), np.bincount(code, minlength=8)[:8] / len(code))
        axis.set_xlabel("Direction")
        axis.set_ylabel("Fraction")
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

    shape_values = extract_shape_features(image, mask)
    st.dataframe(pd.DataFrame({"feature": get_feature_names("shape"), "value": shape_values}),
                 hide_index=True)

# ---------- GLCM ----------
with glcm_tab:
    distance = st.selectbox("Distance", [1, 3, 5])
    table = glcm_table(image, distances=(distance,))
    st.dataframe(
        pd.DataFrame({p: table[p][0] for p in GLCM_PROPS}, index=["0°", "45°", "90°", "135°"]).T
    )

# ---------- Importance ----------
with importance_tab:
    st.write("Same model trained on each group alone, on combinations, and with one group removed. "
             "Random Forest importances are summed per group.")
    comparison_path = REPORTS / "feature_comparison.csv"
    importance_path = REPORTS / "feature_importance_by_group.csv"

    with st.expander("Run the study (needs data/Train)"):
        n_samples = st.slider("Images used", 1000, 10000, 4000, step=1000)
        model_kind = st.selectbox("Model", ["linear_svm", "rf"])
        if st.button("Run"):
            from src.dataset import load_dataset

            os.chdir(ROOT)
            with st.spinner("Extracting features and training..."):
                paths, labels = load_dataset()
                run_importance_study(paths, labels, n_samples=n_samples, model=model_kind,
                                     out_dir=str(REPORTS))

    if comparison_path.exists() and importance_path.exists():
        comparison = pd.read_csv(comparison_path)
        importance = pd.read_csv(importance_path)

        st.subheader("Accuracy per feature set")
        st.dataframe(comparison, hide_index=True)
        figure, axis = plt.subplots(figsize=(10, 4))
        axis.barh(comparison["groups"], comparison["macro_f1"])
        axis.invert_yaxis()
        axis.set_xlabel("Macro-F1 (validation)")
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

        st.subheader("Random Forest importance per group")
        st.dataframe(importance, hide_index=True)
        figure, axes = plt.subplots(1, 2, figsize=(10, 3))
        axes[0].bar(importance["group"], importance["importance"])
        axes[0].set_title("Total")
        axes[1].bar(importance["group"], importance["importance_per_feature"])
        axes[1].set_title("Per feature")
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)
        st.caption("GTSRB images come in sequences, so this split is optimistic. "
                   "Use it to rank the groups; the final accuracy is measured on Test.")
    else:
        st.info("No results yet. Run the study above.")
