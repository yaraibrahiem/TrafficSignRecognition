import streamlit as st

st.set_page_config(page_title="Traffic Sign Recognition", layout="wide")

st.title("Traffic Sign Recognition")
st.write(
    "Classification of traffic signs using OpenCV, HOG features and "
    "classical machine learning (no deep learning)."
)
st.info("Use the sidebar to open each stage of the project.")