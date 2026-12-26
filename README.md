# Traffic Sign Recognition

Traffic sign classification on the GTSRB dataset using OpenCV, hand-crafted features (HOG, color, edges, shape, GLCM) and classical machine learning. **No CNN / no deep learning.**

## Team
| Member | Name | Role |
|---|---|---|
| 1 (Team Leader) | Yara Ibrahim | Team leadership, GitHub repository and project setup, dataset collection and analysis, dataset Streamlit page, shared image across pages, ORB vs SIFT bonus, documentation |
| 2 | Eman Omar | Image preprocessing and its Streamlit page |
| 3 | Mariem Atef | Feature extraction and its Streamlit page |
| 4 | Alaa Ashraf | Machine learning models and their Streamlit page |
| 5 | Haneen Mohamed | User interface, prediction page, and review of the other pages |
| 6 | Naira Sherif | Evaluation, integration, and its Streamlit page |

## Contributions

**Member 1 - Yara Ibrahim (Team Leader)**
- Led the team, divided the work into stages, and defined the shared function names and the 64x64 image size.
- Created the GitHub repository and the project structure (`src/`, `app/pages/`, `models/`, `docs/`), and wrote the Git workflow for the team.
- Selected the GTSRB dataset, organized the images, and checked for corrupted files (0 found).
- Built the 80/20 stratified train/validation split (`random_state=42`) shared by all members.
- Analyzed the class distribution and identified the class imbalance.
- Created `signnames.csv` (class id to sign name) used by the interface.
- Wrote `src/dataset.py` and the dataset Streamlit page (`1_Dataset.py`).
- Added the **shared image** feature (`src/shared_image.py`): an image uploaded on one page stays available on every other page until the user uploads a different one, so it does not have to be uploaded again on each page.
- Completed the **self-study bonus** of Week 11A: ORB compared with SIFT on traffic sign images (`src/local_features.py`, `app/pages/7_ORB_vs_SIFT.py`, `notebooks/07_orb_selfstudy.ipynb`).
- Wrote the project README and prepared the final submission.

**Member 2 - Eman Omar**
- Wrote `src/preprocessing.py`: image reading, resize to 64x64, grayscale conversion, Gaussian denoising, and CLAHE contrast enhancement.
- Implemented binary masks (Otsu and adaptive thresholding) and morphological cleaning (opening and closing).
- Built the preprocessing Streamlit page (`2_Preprocessing.py`) showing every stage side by side.

**Member 3 - Mariem Atef**
- Wrote `src/features.py` with five feature groups: HOG, HSV color histogram, edge features (Sobel and Canny), shape features (contour, chain code, shape number), and GLCM texture features.
- Combined the groups into one feature vector, with the option to select any subset of groups.
- Built the features Streamlit page (`3_Features.py`).

**Member 4 - Alaa Ashraf**
- Wrote `src/train.py`: feature caching, training of SVM (RBF), Random Forest, KNN and Logistic Regression, each inside a `StandardScaler` pipeline.
- Compared the models with Accuracy, Precision, Recall and F1, saved the comparison table and chart in `docs/`, and saved the best model with Joblib.
- Built the models Streamlit page (`4_Models.py`).

**Member 5 - Haneen Mohamed**
- Built the prediction page (`5_Predict.py`): image upload, validation of invalid files, predicted sign name, confidence score with a low-confidence warning, and the top predictions.
- Updated the main page (`app.py`) and reviewed the other members' pages.

**Member 6 - Naira Sherif**
- Wrote `src/pipeline.py`, which connects preprocessing, feature extraction and the trained model, and defines the project flowchart.
- Wrote `src/evaluate.py`: Accuracy, Precision, Recall, F1, per-class report, Confusion Matrix, and the most confused class pairs, evaluated on the independent Test set.
- Built the evaluation Streamlit page (`6_Evaluation.py`), including testing on newly uploaded images.

## Pipeline
Dataset -> Preprocessing -> Feature Extraction -> Classification -> Prediction (GUI) -> Evaluation

## Dataset
**GTSRB** (German Traffic Sign Recognition Benchmark), 43 classes.

- 39,209 training images, 0 corrupted.
- Train / Validation split: 31,367 / 7,842 (80/20, stratified, `random_state=42`).
- The official `Test/` folder and `Test.csv` are used only for the final evaluation.
- Class imbalance: about 210 to 2250 images per class.

### How to get the data
1. Download GTSRB from Kaggle ("GTSRB - German Traffic Sign Recognition Benchmark").
2. Extract it into `data/` so that the structure is:

```
data/
  Train/   (folders 0 to 42)
  Test/
  Meta/
  Train.csv
  Test.csv
  Meta.csv
```

`data/` is in `.gitignore` (about 626 MB), so it is not uploaded to GitHub.

## Setup
```
pip install -r requirements.txt
```

## Train the model
Extracts features and trains 4 models, then saves the best one to `models/traffic_sign_model.pkl`:
```
python src/train.py
```
Feature matrices are cached in `data/features_cache/`, so later runs are faster.

## Run the GUI
```
python -m streamlit run app/app.py
```
Use the sidebar to open each stage: Dataset, Preprocessing, Features, Models, Predict, Evaluation, ORB vs SIFT.

The image uploaded on any page is kept for all the other pages. Upload another image on any page to replace it, or press "Remove image" to clear it.

## Bonus: ORB vs SIFT (self study)
ORB (FAST corners, intensity-centroid orientation, BRIEF binary descriptors, Hamming distance) is compared with SIFT on a traffic sign image and a rotated and scaled copy of it, using the same ratio test for both.

- Code: `src/local_features.py`
- Streamlit page: `app/pages/7_ORB_vs_SIFT.py`
- Notebook: `notebooks/07_orb_selfstudy.ipynb`

To open the notebook:
```
pip install notebook
python -m notebook
```

These keypoint descriptors are not used as classifier features because each image gives a different number of keypoints, while SVM, Random Forest and KNN need a fixed-length vector. HOG, the color histogram and GLCM always give the same length.

## Methods
- **Preprocessing:** resize to 64x64, Gaussian blur, CLAHE contrast enhancement on the lightness channel.
- **Features:** HOG (shape), HSV color histogram, edge features, shape features (contour and chain code), GLCM texture.
- **Models:** SVM (RBF), Random Forest, KNN, Logistic Regression. Each is a pipeline of `StandardScaler` + classifier.
- **Metrics:** Accuracy, Precision, Recall, F1-score (weighted), Confusion Matrix.

## Results (validation set)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| SVM (RBF) | 0.9939 | 0.9939 | 0.9939 | 0.9939 |
| KNN | 0.9853 | 0.9855 | 0.9853 | 0.9854 |
| Logistic Regression | 0.9755 | 0.9756 | 0.9755 | 0.9755 |
| Random Forest | 0.9725 | 0.9729 | 0.9725 | 0.9724 |

Validation accuracy is optimistic because GTSRB images come in sequences of the same physical sign. The final, more reliable number is the accuracy on the independent Test set (printed by `train.py` and shown on the Evaluation page).

## Project structure
```
src/
  dataset.py         Member 1: loading, split, class counts
  shared_image.py    Member 1: image shared between pages
  local_features.py  Member 1: ORB vs SIFT (bonus)
  preprocessing.py   Member 2: preprocessing pipeline
  features.py        Member 3: feature extraction
  train.py           Member 4: model training and comparison
  pipeline.py        Member 6: end-to-end pipeline
  evaluate.py        Member 6: metrics and confusion matrix
app/
  app.py             Member 5: main page
  pages/             one Streamlit page per stage (1 to 7)
notebooks/           07_orb_selfstudy.ipynb (bonus)
models/              saved model (not tracked by git)
docs/                model comparison table and chart
signnames.csv        class id -> sign name
```

## Rules
- No CNN or pre-trained deep learning models.