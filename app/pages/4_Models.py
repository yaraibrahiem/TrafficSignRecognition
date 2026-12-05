import os
import sys
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Add the project root directory to sys.path to allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.features import ALL_GROUPS, extract_features
from src.preprocessing import preprocess_image, preprocess_stages, to_rgb

# Page configuration
st.set_page_config(
    page_title='Traffic Sign Classifier', page_icon='🚦', layout='wide'
)

# File paths
MODEL_PATH = 'models/traffic_sign_model.pkl'
SIGNNAMES_PATH = 'signnames.csv'


@st.cache_resource
def load_model_and_labels():
  """Load the trained model and traffic sign class names once."""
  if not os.path.exists(MODEL_PATH):
    return None, None
  model = joblib.load(MODEL_PATH)

  df = pd.read_csv(SIGNNAMES_PATH)
  sign_names = dict(zip(df['ClassId'], df['SignName']))
  return model, sign_names


model, sign_names = load_model_and_labels()

# --- User Interface ---
st.title('🚦 Traffic Sign Classification System')
st.markdown(
    'An interactive application for classifying traffic signs using'
    ' **Traditional Computer Vision** and **Machine Learning**.'
)
st.divider()

if model is None:
  st.error(
      f'❌ Model file not found at `{MODEL_PATH}`. Please ensure the trained'
      ' `.pkl` model is placed inside the `models/` directory.'
  )
  st.stop()

# Sidebar for image upload
with st.sidebar:
  st.header('📤 Upload Image')
  uploaded_file = st.file_uploader(
      'Choose a traffic sign image (JPG, PNG, PPM)...',
      type=['jpg', 'jpeg', 'png', 'ppm'],
  )
  st.info(
      '💡 Tip: For best accuracy, upload a clear, cropped image of a single'
      ' traffic sign (such as images from the GTSRB dataset).'
  )

if uploaded_file is not None:
  # Read image bytes and decode into OpenCV BGR format
  file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
  img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

  if img_bgr is None:
    st.error('Error reading the uploaded image. Please try another file.')
  else:
    col1, col2 = st.columns([1, 1.5])

    with col1:
      st.subheader('🖼️ Uploaded Image')
      st.image(
          to_rgb(img_bgr),
          use_container_width=True,
          caption='Original Uploaded Image',
      )
      predict_btn = st.button(
          '🔍 Classify Traffic Sign', type='primary', use_container_width=True
      )

    with col2:
      st.subheader('📊 Prediction Results')
      if predict_btn:
        with st.spinner('Preprocessing image and extracting features...'):
          # 1. Image Preprocessing (same pipeline used during training)
          processed_img = preprocess_image(img_bgr)

          # 2. Feature Extraction (HOG + Color + Edges + Shape + GLCM)
          features_vec = extract_features(
              processed_img, groups=ALL_GROUPS
          ).reshape(1, -1)

          # 3. Model Prediction and Confidence Score
          pred_class = int(model.predict(features_vec)[0])
          sign_label = sign_names.get(
              pred_class, f'Unknown Class ({pred_class})'
          )

          confidence = None
          if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(features_vec)[0]
            confidence = float(np.max(probs)) * 100

        # Display results
        st.success(f'### 🛑 Predicted Sign: **{sign_label}**')
        st.write(f'**Class ID:** `{pred_class}`')

        if confidence is not None:
          st.write(f'**Confidence Score:** `{confidence:.2f}%`')
          st.progress(int(confidence))

        # Display intermediate preprocessing stages
        with st.expander('🔬 View Image Preprocessing Stages'):
          stages = preprocess_stages(img_bgr)
          s_cols = st.columns(4)
          for idx, (stage_name, stage_img) in enumerate(
              list(stages.items())[1:]
          ):
            with s_cols[idx]:
              st.image(
                  to_rgb(stage_img),
                  caption=stage_name,
                  use_container_width=True,
              )
      else:
        st.info('Click **Classify Traffic Sign** to run the prediction.')
else:
  st.warning('👈 Please upload a traffic sign image from the sidebar to start.')