"""Member 2: Preprocessing page. All processing is done in src/preprocessing.py."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.preprocessing import (  # noqa: E402
    clean_mask,
    get_binary_mask,
    lightness_histogram,
    preprocess_stages,
    to_rgb,
)

st.title("Image Preprocessing")

uploaded_file = st.file_uploader("Upload a traffic sign image", type=["png", "jpg", "jpeg", "ppm"])
if uploaded_file is None:
    st.info("Upload an image to see the preprocessing stages.")
    st.stop()

# PIL reads RGB; the project functions expect BGR.
image = np.array(Image.open(uploaded_file).convert("RGB"))[:, :, ::-1].copy()

pipeline_tab, mask_tab = st.tabs(["Pipeline", "Thresholding and Morphology"])

# ---------- Tab 1: main pipeline ----------
with pipeline_tab:
    method = st.selectbox("Filter type", ["gaussian", "average", "median", "sharpen", "none"])
    ksize = st.slider("Kernel size", min_value=3, max_value=7, value=3, step=2,
                      disabled=method in ("sharpen", "none"))
    stages = preprocess_stages(image, ksize=ksize, method=method)

    for column, (name, stage) in zip(st.columns(len(stages)), stages.items()):
        column.image(to_rgb(stage), caption=name, width="stretch")

    st.subheader("Lightness histogram: before and after CLAHE")
    figure, axes = plt.subplots(1, 2, figsize=(10, 3))
    for axis, name in zip(axes, ["Blur", "Enhanced"]):
        axis.plot(lightness_histogram(stages[name]), color="black")
        axis.set_title("Before" if name == "Blur" else "After")
        axis.set_xlabel("Lightness level")
        axis.set_ylabel("Pixel count")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

# ---------- Tab 2: experimental steps ----------
with mask_tab:
    resized = preprocess_stages(image)["Resized"]

    st.subheader("Thresholding")
    threshold = st.slider("Fixed threshold", 0, 255, 120)
    block_size = st.select_slider("Adaptive block size", options=[11, 35, 101], value=11)
    methods = ["fixed", "otsu", "adaptive_mean", "adaptive_gaussian"]
    for column, name in zip(st.columns(len(methods)), methods):
        mask = get_binary_mask(resized, name, block_size=block_size, threshold=threshold)
        column.image(mask, caption=name, width="stretch")

    st.subheader("Morphology")
    source = st.selectbox("Mask source", methods, index=1)
    shape = st.selectbox("Kernel shape", ["rect", "cross", "ellipse"])
    morph_size = st.slider("Morphology kernel size", min_value=3, max_value=7, value=3, step=2)
    mask = get_binary_mask(resized, source, block_size=block_size, threshold=threshold)
    results = {"Mask": mask}
    for op in ["opening", "closing", "gradient", "fill"]:
        results[op] = clean_mask(mask, op, morph_size, shape)
    for column, (name, result) in zip(st.columns(len(results)), results.items()):
        column.image(result, caption=name, width="stretch")