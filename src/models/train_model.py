"""
train_model.py
--------------
Trains a habitat quality classifier using acoustic features.

Inputs:
    data/features/features.csv

Outputs:
    models/model.pkl
    models/scaler.pkl
    models/imputer.pkl
    models/feature_names.json
    outputs/plots/confusion_matrix.png
"""

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Config & Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "features" / "features.csv"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "outputs" / "plots"

NON_FEATURE_COLS = ["xc_id", "ndvi", "tier", "lat", "lon", "date"]

def main() -> None:
    # -----------------------------------------------------------------------
    # Setup
    # -----------------------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Load Data & 2. Drop NaNs in target columns
    # -----------------------------------------------------------------------
    print(f"Loading data from {DATA_PATH.name}...")
    df = pd.read_csv(DATA_PATH)
    initial_len = len(df)
    
    df = df.dropna(subset=["tier", "ndvi"])
    if len(df) < initial_len:
        print(f"Dropped {initial_len - len(df)} rows with missing tier or ndvi.")

    # -----------------------------------------------------------------------
    # 3. & 4. Define Features (X) and Target (y)
    # -----------------------------------------------------------------------
    feature_cols = [col for col in df.columns if col not in NON_FEATURE_COLS]
    
    X = df[feature_cols]
    y = df["tier"]

    # -----------------------------------------------------------------------
    # 5. Class distribution
    # -----------------------------------------------------------------------
    print("\nClass Distribution:")
    print(y.value_counts().sort_index())

    # -----------------------------------------------------------------------
    # 7. Train/Test Split (before imputation/scaling)
    # -----------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test set:  {X_test.shape[0]} samples")

    # -----------------------------------------------------------------------
    # 6. & 8. Impute and Scale
    # -----------------------------------------------------------------------
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train_scl = scaler.fit_transform(X_train_imp)
    X_test_scl = scaler.transform(X_test_imp)

    # -----------------------------------------------------------------------
    # 9. Train Baseline Model
    # -----------------------------------------------------------------------
    print("\nTraining RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train_scl, y_train)

    # -----------------------------------------------------------------------
    # 10. Evaluate
    # -----------------------------------------------------------------------
    y_pred = model.predict(X_test_scl)

    print("\n" + "=" * 50)
    print("                EVALUATION")
    print("=" * 50)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # -----------------------------------------------------------------------
    # 11. Plot Confusion Matrix
    # -----------------------------------------------------------------------
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    cm_path = PLOTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved confusion matrix plot to {cm_path}")

    # -----------------------------------------------------------------------
    # 12. Save Artifacts
    # -----------------------------------------------------------------------
    with open(MODELS_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(MODELS_DIR / "imputer.pkl", "wb") as f:
        pickle.dump(imputer, f)
    with open(MODELS_DIR / "feature_names.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    print(f"Saved model and preprocessors to {MODELS_DIR}")

    # -----------------------------------------------------------------------
    # 13. Top 10 Feature Importances
    # -----------------------------------------------------------------------
    print("\nTop 10 Feature Importances:")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    for i in range(10):
        if i < len(indices):
            idx = indices[i]
            print(f"  {i+1:>2}. {feature_cols[idx]:<25} {importances[idx]:.4f}")

if __name__ == "__main__":
    main()
