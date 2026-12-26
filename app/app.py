import streamlit as st

st.set_page_config(page_title="Traffic Sign Recognition", layout="wide")

st.title("Traffic Sign Recognition")
st.write(
    "Classification of traffic signs using OpenCV, HOG features and "
    "classical machine learning (no deep learning)."
)
st.info("Use the sidebar to open each stage of the project.")

st.subheader("Project pipeline")
st.write("Dataset → Preprocessing → Feature Extraction → ML Models → Prediction → Evaluation")

st.subheader("Team")
st.table(
    {
        "Member": [1, 2, 3, 4, 5, 6],
        "Role": [
            "Dataset Collection",
            "Image Preprocessing",
            "Feature Extraction",
            "Machine Learning Models",
            "User Interface , Prediction ",
            "Evaluation & Integration",
        ],
        "Name": ["Yara Ibrahim", "Eman Omar", "Mariem Atef", "Alaa Ashraf", "Haneen Mohamed", "Naira Sherif"],
    }
)
