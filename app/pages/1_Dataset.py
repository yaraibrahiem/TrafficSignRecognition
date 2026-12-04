import os
import sys

import cv2
import matplotlib.pyplot as plt
import streamlit as st

# Allow importing from src/ when running: streamlit run app/app.py
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT)

from src.dataset import (
    TRAIN_DIR,
    load_dataset,
    load_sign_names,
    split_dataset,
    get_class_counts,
)

os.chdir(ROOT)

st.set_page_config(page_title="Dataset", layout="wide")
st.title("Dataset: GTSRB")


@st.cache_data
def get_data():
    paths, labels = load_dataset()
    X_train, X_val, y_train, y_val = split_dataset(paths, labels)
    return paths, labels, len(X_train), len(X_val)


paths, labels, n_train, n_val = get_data()
names = load_sign_names()
counts = get_class_counts(labels)

# ---- Summary ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total images", len(paths))
c2.metric("Classes", len(counts))
c3.metric("Train (80%)", n_train)
c4.metric("Validation (20%)", n_val)

# ---- Class distribution ----
st.subheader("Class distribution")
fig, ax = plt.subplots(figsize=(14, 4))
ax.bar(list(counts.keys()), list(counts.values()))
ax.set_xlabel("Class ID")
ax.set_ylabel("Number of images")
st.pyplot(fig)
st.caption("The dataset is imbalanced: some classes have far fewer images than others.")

# ---- Sample images ----
st.subheader("Sample images")
class_id = st.selectbox(
    "Choose a class",
    options=sorted(counts.keys()),
    format_func=lambda i: f"{i} - {names.get(i, '')}",
)

class_dir = os.path.join(TRAIN_DIR, str(class_id))
files = sorted(os.listdir(class_dir))[:10]

cols = st.columns(5)
for i, f in enumerate(files):
    img = cv2.cvtColor(cv2.imread(os.path.join(class_dir, f)), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (96, 96))
    cols[i % 5].image(img)

st.caption(f"{counts[class_id]} images in class {class_id}")