import os
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Ensure the project root directory is visible when running from any working directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import dataset utilities (Member 1) and feature extraction functions (Member 3)
from src.dataset import load_dataset, split_dataset
from src.features import ALL_GROUPS, build_feature_matrix


def get_prepared_features(use_cache=True):
  """Load image splits from dataset.py, extract features via features.py,

  and cache the resulting matrices to speed up subsequent training runs.
  """
  cache_dir = 'data/features_cache'
  files = [
      'X_train.npy',
      'y_train.npy',
      'X_val.npy',
      'y_val.npy',
      'X_test.npy',
      'y_test.npy',
  ]

  if use_cache and all(os.path.exists(os.path.join(cache_dir, f)) for f in files):
    print('Loading cached feature matrices...')
    return [np.load(os.path.join(cache_dir, f)) for f in files]

  print('1. Loading and splitting dataset paths from dataset.py...')
  paths, labels = load_dataset()

  # Check if the official GTSRB Test.csv exists in the data folder
  test_csv_path = os.path.join('data', 'Test.csv')
  if os.path.exists(test_csv_path):
    train_paths, val_paths, y_train, y_val = split_dataset(
        paths, labels, val_size=0.2
    )
    test_df = pd.read_csv(test_csv_path)
    test_paths = [os.path.join('data', p) for p in test_df['Path']]
    y_test = test_df['ClassId'].tolist()
  else:
    # Fallback stratified split: 70% Train, 15% Validation, 15% Test
    train_paths, temp_paths, y_train, temp_labels = split_dataset(
        paths, labels, val_size=0.3
    )
    val_paths, test_paths, y_val, y_test = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.5,
        stratify=temp_labels,
        random_state=42,
    )

  print(
      f'Dataset split -> Train: {len(train_paths)} | Validation:'
      f' {len(val_paths)} | Test: {len(test_paths)}'
  )
  print(
      '2. Preprocessing images and extracting features (HOG + Color + Edges +'
      ' Shape + GLCM)...'
  )
  print('(This step may take a few minutes on the first run)')

  X_train = build_feature_matrix(train_paths, groups=ALL_GROUPS)
  X_val = build_feature_matrix(val_paths, groups=ALL_GROUPS)
  X_test = build_feature_matrix(test_paths, groups=ALL_GROUPS)

  y_train = np.asarray(y_train)
  y_val = np.asarray(y_val)
  y_test = np.asarray(y_test)

  # Save feature matrices to cache for faster future experiments
  os.makedirs(cache_dir, exist_ok=True)
  for name, arr in zip(files, [X_train, y_train, X_val, y_val, X_test, y_test]):
    np.save(os.path.join(cache_dir, name), arr)

  return X_train, y_train, X_val, y_val, X_test, y_test


def train_and_evaluate():
  X_train, y_train, X_val, y_val, X_test, y_test = get_prepared_features(
      use_cache=True
  )
  print(f'\nFeature matrix shape (samples, features): {X_train.shape}')

  # Define traditional ML models inside Pipelines with StandardScaler
  models = {
      'SVM (RBF)': Pipeline([
          ('scaler', StandardScaler()),
          ('clf', SVC(kernel='rbf', C=10, probability=True, random_state=42)),
      ]),
      'Random Forest': Pipeline([
          ('scaler', StandardScaler()),
          (
              'clf',
              RandomForestClassifier(
                  n_estimators=150,
                  class_weight='balanced',
                  n_jobs=-1,
                  random_state=42,
              ),
          ),
      ]),
      'KNN': Pipeline([
          ('scaler', StandardScaler()),
          ('clf', KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
      ]),
      'Logistic Regression': Pipeline([
          ('scaler', StandardScaler()),
          ('clf', LogisticRegression(max_iter=1000, random_state=42)),
      ]),
  }

  results = []
  best_model = None
  best_f1 = -1.0
  best_model_name = ''

  for name, model in models.items():
    print(f'Training model: {name}...')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)

    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_val, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_val, y_pred, average='weighted', zero_division=0)

    results.append({
        'Model': name,
        'Accuracy': round(acc, 4),
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'F1-Score': round(f1, 4),
    })

    if f1 > best_f1:
      best_f1 = f1
      best_model = model
      best_model_name = name

  results_df = pd.DataFrame(results).sort_values(by='F1-Score', ascending=False)
  print('\n--- Model Comparison Table (Validation Set) ---')
  print(results_df.to_string(index=False))

  # Save comparison table as CSV for the project report
  os.makedirs('docs', exist_ok=True)
  results_df.to_csv('docs/models_comparison.csv', index=False)

  # Final evaluation of the best model on the unseen Test Set
  test_preds = best_model.predict(X_test)
  test_acc = accuracy_score(y_test, test_preds)
  print(
      f'\nBest Model: {best_model_name} | Final Test Accuracy: {test_acc:.4f}'
  )

  # Save the final trained pipeline for Members 5 and 6
  os.makedirs('models', exist_ok=True)
  model_path = 'models/traffic_sign_model.pkl'
  joblib.dump(best_model, model_path)
  print(f'Final model saved successfully to: {model_path}')

  # Plot and save model comparison bar chart
  plt.figure(figsize=(8, 4))
  sns.barplot(data=results_df, x='Model', y='F1-Score')
  plt.title('Comparison of ML Models (Validation F1-Score)')
  plt.ylim(0, 1.0)
  plt.savefig('docs/models_comparison.png', dpi=300, bbox_inches='tight')
  print('Comparison chart saved to: docs/models_comparison.png')


if __name__ == '__main__':
  train_and_evaluate()