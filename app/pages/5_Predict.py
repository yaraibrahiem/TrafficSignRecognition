

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline import load_model, predict_image
from src.dataset import load_sign_names

CONFIDENCE_THRESHOLD = 20.0

st.title("Traffic Sign Recognition")
st.caption("Member 5 - User Interface & Prediction")

st.markdown(
    "Upload a traffic sign image and let the trained "
    "machine learning model identify it."
)

st.divider()


@st.cache_resource
def get_model():
    return load_model(
        str(ROOT / "models" / "traffic_sign_model.pkl")
    )


uploaded_file = st.file_uploader(
    "Upload a traffic sign image",
    type=["jpg", "jpeg", "png", "bmp", "ppm"]
)

if uploaded_file is None:
    st.info("Please upload an image to start prediction.")

else:
    try:
        file_bytes = np.frombuffer(
            uploaded_file.getvalue(), dtype=np.uint8
        )

        image = (
            cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if file_bytes.size > 0 else None
        )

    except cv2.error:
        image = None

    if image is None:
        st.error("Invalid image. Please upload another file.")

    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Image")

            st.image(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                caption=uploaded_file.name,
                use_container_width=True
            )

        with col2:
            st.subheader("Prediction Result")

            if st.button(
                "Predict Traffic Sign",
                type="primary",
                use_container_width=True
            ):
                try:
                    with st.spinner("Analyzing image..."):
                        model = get_model()

                        result = predict_image(
                            image,
                            model=model,
                            sign_names=load_sign_names(),
                            top_k=3
                        )

                    confidence = result["confidence"]

                    if confidence is None:
                        st.warning(
                            "Confidence is unavailable. "
                            "Prediction cannot be verified."
                        )

                    elif confidence < CONFIDENCE_THRESHOLD:
                        st.warning(
                            "Low confidence! The uploaded image "
                            "may not contain a recognizable "
                            "traffic sign."
                        )

                        st.subheader("Unknown / Uncertain")

                        st.metric(
                            "Confidence",
                            f"{confidence:.2f}%"
                        )

                        st.progress(
                            min(1.0, max(0.0, confidence / 100))
                        )

                        st.info(
                            "Please upload a clear traffic sign "
                            "image and try again."
                        )

                    else:
                        st.success("Prediction completed!")

                        st.markdown("### Predicted Traffic Sign")
                        st.subheader(result["sign_name"])

                        st.metric(
                            "Class ID",
                            result["class_id"]
                        )

                        st.metric(
                            "Confidence",
                            f"{confidence:.2f}%"
                        )

                        st.progress(
                            min(1.0, max(0.0, confidence / 100))
                        )

                        if result["top_k"]:
                            st.subheader("Top 3 Predictions")

                            predictions = pd.DataFrame(
                                result["top_k"],
                                columns=[
                                    "Class ID",
                                    "Traffic Sign",
                                    "Confidence (%)"
                                ]
                            )

                            predictions = predictions.sort_values(
                                by="Confidence (%)",
                                ascending=False
                            ).reset_index(drop=True)

                            st.dataframe(
                                predictions,
                                hide_index=True,
                                use_container_width=True
                            )

                            st.bar_chart(
                                predictions.set_index(
                                    "Traffic Sign"
                                )["Confidence (%)"]
                            )

                            if str(predictions.iloc[0]["Class ID"]) != str(result["class_id"]):
                                st.caption(
                                    "Note: The SVC predicted class "
                                    "may differ from the class with "
                                    "the highest estimated probability."
                                )

                except Exception as e:
                    st.error(f"Prediction failed: {e}")

st.divider()

st.caption(
    "Developed by Haneen Mohamed | Member 5"
)

