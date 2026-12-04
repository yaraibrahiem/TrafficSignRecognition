# Traffic Sign Recognition

Traffic sign classification using OpenCV, HOG features and classical machine learning (**no CNN / no deep learning**).

## Dataset
**GTSRB** (German Traffic Sign Recognition Benchmark): 43 classes.

- Total Train images: 39,209 (0 corrupted)
- Train / Validation split: 31,367 / 7,842 (80/20, stratified, `random_state=42`)
- Class imbalance: from ~210 to ~2250 images per class. Use `class_weight='balanced'` when training.
- The `Test/` folder and `Test.csv` are kept untouched for final evaluation only.

### How to get the data
1. Download GTSRB from Kaggle (search: "GTSRB - German Traffic Sign Recognition Benchmark").
2. Extract it so that the structure is:

```
data/
├── Train/ (folders 0 to 42)
├── Test/
├── Meta/
├── Train.csv
├── Test.csv
└── Meta.csv
```

`data/` is in `.gitignore`, so it is NOT uploaded to GitHub.

## Setup


## Run the app

## Shared functions (from `src/dataset.py`)
- `load_dataset()`: returns image paths and labels
- `split_dataset(paths, labels)`: returns X_train, X_val, y_train, y_val
- `load_sign_names()`: returns {class_id: sign_name}
- `get_class_counts(labels)`: returns {class_id: count}

## Agreed conventions
- Unified image size: 64x64
- `preprocess_image(img)` (Member 2)
- `extract_features(img)` (Member 3)
- `load_model()` / `predict(features)` / `predict_proba(features)` (Member 4)
- `run_pipeline(img)` (Member 6)

## Project Structure
- `src/dataset.py` + `app/pages/1_Dataset.py`: Member 1
- `src/preprocessing.py` + `app/pages/2_Preprocessing.py`: Member 2
- `src/features.py` + `app/pages/3_Features.py`: Member 3
- `src/train.py` + `app/pages/4_Models.py`: Member 4
- `app/app.py` + `app/pages/5_Predict.py`: Member 5
- `src/evaluate.py` + `src/pipeline.py` + `app/pages/6_Evaluation.py`: Member 6

## Rules
- Each member works on their own branch and edits their own files only.
- No CNN / pre-trained deep learning models.