import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.local_features import RATIO, compare_methods  # noqa: E402
from src.shared_image import shared_uploader  # noqa: E402

st.title("Bonus: ORB vs SIFT")
st.write(
    "Both detect keypoints and describe them so the same point can be found in "
    "another image. The second image is the first one rotated and scaled."
)

uploaded_file = shared_uploader(key="up_orb")
if uploaded_file is None:
    st.info("Upload a traffic sign image to compare ORB and SIFT.")
    st.stop()

image = cv2.imdecode(np.frombuffer(uploaded_file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
if image is None:
    st.error("Invalid image. Please upload another file.")
    st.stop()

left, middle, right = st.columns(3)
angle = left.slider("Rotation (degrees)", -90, 90, 25)
scale = middle.slider("Scale", 0.5, 1.5, 0.8, 0.05)
ratio = right.slider("Ratio test threshold", 0.5, 0.95, RATIO, 0.05)

first, second, results = compare_methods(image, angle, scale, ratio)

col_first, col_second = st.columns(2)
col_first.image(first, caption="Original (grayscale, 192x192)", width="stretch")
col_second.image(second, caption="Rotated and scaled copy", width="stretch")

st.subheader("Comparison")
table = pd.DataFrame(
    [
        {
            "Method": method.upper(),
            "Keypoints (first / second)": f"{r['keypoints_first']} / {r['keypoints_second']}",
            "Descriptor shape": str(r["descriptor_shape"]),
            "Bytes per descriptor": r["bytes_per_descriptor"],
            "Matches kept (ratio test)": r["kept_matches"],
            "Time (ms)": round(r["time_ms"], 1),
        }
        for method, r in results.items()
    ]
)
st.dataframe(table, hide_index=True)

tab_sift, tab_orb = st.tabs(["SIFT matches", "ORB matches"])
tab_sift.image(results["sift"]["drawing"], width="stretch")
tab_orb.image(results["orb"]["drawing"], width="stretch")

st.subheader("Why they are not used as the project features")
st.write(
    "Each image produces a different number of keypoints, so the descriptors "
    "cannot be stacked into one fixed-length vector for SVM or Random Forest. "
    "HOG, the color histogram and GLCM always give the same length for every image."
)
