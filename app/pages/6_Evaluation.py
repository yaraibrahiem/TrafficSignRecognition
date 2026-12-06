"""Member 6: Evaluation page. All processing is done in src/evaluate.py and src/pipeline.py."""

import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
os.chdir(ROOT)

from src.dataset import load_sign_names  # noqa: E402
from src.evaluate import (  # noqa: E402
    TEST_CSV,
    cached_evaluate_paths,
    cached_evaluation,
    get_confusion_matrix,
    plot_confusion_matrix,
)
from src.pipeline import FLOWCHART_DOT, MODEL_PATH, load_model, predict_image  # noqa: E402
from src.preprocessing import to_rgb  # noqa: E402

st.title("Evaluation")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model not found at `{MODEL_PATH}`. Run `python -m src.train` first.")
    st.stop()

model_stamp = os.path.getmtime(MODEL_PATH)


@st.cache_resource
def get_model(stamp):
    return load_model()


@st.cache_data
def get_sign_names():
    return load_sign_names()


@st.cache_data(show_spinner="Evaluating on the Test set (first run only)...")
def get_evaluation(stamp):
    return cached_evaluation(get_model(stamp))


model = get_model(model_stamp)
sign_names = get_sign_names()

if st.sidebar.button("Re-evaluate", help="Ignore the saved results and evaluate again"):
    cached_evaluation(model, refresh=True)
    get_evaluation.clear()
    st.rerun()
result = get_evaluation(model_stamp)
metrics = result["metrics"]

metrics_tab, matrix_tab, class_tab, new_tab, flow_tab = st.tabs(
    ["Metrics", "Confusion Matrix", "Per class", "New images", "Flowchart"]
)

# ---------- Metrics ----------
with metrics_tab:
    st.write(f"Model: **{type(model.steps[-1][1]).__name__}** | Test images: **{len(result['y_true'])}**")
    columns = st.columns(4)
    columns[0].metric("Accuracy", f"{metrics['accuracy']:.2%}")
    columns[1].metric("Precision (weighted)", f"{metrics['precision_weighted']:.2%}")
    columns[2].metric("Recall (weighted)", f"{metrics['recall_weighted']:.2%}")
    columns[3].metric("F1 (weighted)", f"{metrics['f1_weighted']:.2%}")

    table = pd.DataFrame(
        {
            "Precision": [metrics["precision_weighted"], metrics["precision_macro"]],
            "Recall": [metrics["recall_weighted"], metrics["recall_macro"]],
            "F1-score": [metrics["f1_weighted"], metrics["f1_macro"]],
        },
        index=["Weighted", "Macro"],
    ).round(4)
    table.insert(0, "Accuracy", [metrics["accuracy"]] * 2)
    st.dataframe(table.round(4))
    st.caption(
        "Weighted averages follow the class sizes. Macro averages treat all 43 classes equally, "
        "so they show how the model does on the rare classes."
    )
    if not Path(TEST_CSV).exists():
        st.warning(
            "data/Test.csv was not found, so this Test set is a split from the Train folder. "
            "GTSRB images come in sequences, so the numbers are optimistic."
        )

# ---------- Confusion matrix ----------
with matrix_tab:
    normalize = st.toggle("Normalize by true class", value=False)
    matrix = (
        get_confusion_matrix(result["y_true"], result["y_pred"], normalize=True)
        if normalize
        else result["confusion"]
    )
    figure = plot_confusion_matrix(matrix, normalize=normalize)
    st.pyplot(figure)
    plt.close(figure)

    st.subheader("Most frequent mistakes")
    if result["confused_pairs"].empty:
        st.success("No mistakes on this set.")
    else:
        st.dataframe(result["confused_pairs"], hide_index=True)

# ---------- Per class ----------
with class_tab:
    per_class = result["per_class"]
    st.dataframe(per_class, hide_index=True)
    worst = per_class[per_class["support"] > 0].nsmallest(10, "f1")
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.barh([f"{i} - {n[:28]}" for i, n in zip(worst["class_id"], worst["sign_name"])], worst["f1"])
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xlabel("F1-score")
    axis.set_title("10 weakest classes")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

# ---------- New images ----------
with new_tab:
    st.subheader("Upload new images")
    files = st.file_uploader(
        "Images the model has never seen", type=["png", "jpg", "jpeg", "ppm"],
        accept_multiple_files=True,
    )
    if files:
        rows, images = [], []
        for f in files:
            img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                st.warning(f"Could not read {f.name}")
                continue
            prediction = predict_image(img, model, sign_names)
            images.append(img)
            rows.append({
                "file": f.name,
                "predicted_class": prediction["class_id"],
                "sign_name": prediction["sign_name"],
                "confidence_%": round(prediction["confidence"], 2)
                if prediction["confidence"] is not None else None,
                "true_class": None,
            })
        for column, img, row in zip(st.columns(min(len(images), 6) or 1), images, rows):
            column.image(to_rgb(img), caption=f"{row['predicted_class']}: {row['sign_name']}",
                         width="stretch")
        st.write("Fill `true_class` if you know it, to get the accuracy on these images.")
        edited = st.data_editor(
            pd.DataFrame(rows), hide_index=True, disabled=["file", "predicted_class", "sign_name",
                                                           "confidence_%"],
            column_config={"true_class": st.column_config.NumberColumn(min_value=0, max_value=42, step=1)},
        )
        known = edited.dropna(subset=["true_class"])
        if len(known):
            accuracy = (known["true_class"].astype(int) == known["predicted_class"]).mean()
            st.metric(f"Accuracy on {len(known)} labeled images", f"{accuracy:.2%}")

    st.subheader("End-to-end check on Test.csv")
    if Path(TEST_CSV).exists():
        n_images = st.slider("Images", 100, 2000, 500, step=100)
        ignore_cache = st.checkbox("Ignore saved results")
        if st.button("Run through the full pipeline"):
            with st.spinner("Reading images, preprocessing, extracting features, predicting..."):
                check = cached_evaluate_paths(n_images, model, sign_names, refresh=ignore_cache)
            st.metric("Accuracy", f"{check['metrics']['accuracy']:.2%}")
            st.metric("F1 (weighted)", f"{check['metrics']['f1_weighted']:.2%}")
            st.caption("Starts from the image files, so it also checks that preprocessing, features "
                       "and the model agree with each other.")
    else:
        st.info("data/Test.csv is needed for this check.")

# ---------- Flowchart ----------
with flow_tab:
    st.graphviz_chart(FLOWCHART_DOT)
