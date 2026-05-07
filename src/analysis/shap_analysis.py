"""
shap_analysis.py
----------------
Runs SHAP analysis on the trained Random Forest model to identify
which acoustic features contribute most to habitat quality prediction.

Inputs:
    models/model.pkl
    models/scaler.pkl
    models/imputer.pkl
    models/feature_names.json
    data/features/features.csv

Outputs:
    outputs/plots/shap_summary.png
    outputs/shap_top_features.csv
"""

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

# ---------------------------------------------------------------------------
# Config & Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "data" / "features" / "features.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

def main() -> None:
    # Ensure output directories exist
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Load Preprocessors & Model
    # -----------------------------------------------------------------------
    print("Loading models and preprocessors...")
    with open(MODELS_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    
    with open(MODELS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
        
    with open(MODELS_DIR / "imputer.pkl", "rb") as f:
        imputer = pickle.load(f)
        
    with open(MODELS_DIR / "feature_names.json", "r") as f:
        feature_cols = json.load(f)

    # -----------------------------------------------------------------------
    # 2. Load Data & 3. Build X
    # -----------------------------------------------------------------------
    print(f"Loading features from {DATA_PATH.name}...")
    df = pd.read_csv(DATA_PATH)
    
    # Drop rows missing tier or ndvi just in case they slipped through
    df = df.dropna(subset=["tier", "ndvi"])
    
    X = df[feature_cols]

    # -----------------------------------------------------------------------
    # 4. Apply Imputation and Scaling
    # -----------------------------------------------------------------------
    print("Preprocessing data...")
    X_imp = imputer.transform(X)
    X_scaled = scaler.transform(X_imp)

    # -----------------------------------------------------------------------
    # 5. Run SHAP TreeExplainer
    # -----------------------------------------------------------------------
    print("Running SHAP TreeExplainer (this may take a moment)...")
    explainer = shap.TreeExplainer(model)

    # -----------------------------------------------------------------------
    # 6. Compute SHAP values
    # -----------------------------------------------------------------------
    shap_values = explainer.shap_values(X_scaled)
    # Note: For RandomForest multiclass, shap_values is a list of arrays, one per class

    # -----------------------------------------------------------------------
    # 7. & 8. Create & Save SHAP summary plot
    # -----------------------------------------------------------------------
    print("Generating SHAP summary plot...")
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_scaled,
        feature_names=feature_cols,
        show=False
    )
    
    plot_path = PLOTS_DIR / "shap_summary.png"
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP summary plot to {plot_path}")

    # -----------------------------------------------------------------------
    # 8b. Create & Save SHAP beeswarm plot
    # -----------------------------------------------------------------------
    print("Generating SHAP beeswarm plot...")
    plt.figure()
    
    # SHAP beeswarm plots require 2D arrays (one class). We'll plot the highest tier (class index 2)
    # or handle list/array shapes safely.
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        beeswarm_vals = shap_values[:, :, 2] if shap_values.shape[2] > 2 else shap_values[:, :, -1]
    elif isinstance(shap_values, list):
        beeswarm_vals = shap_values[2] if len(shap_values) > 2 else shap_values[-1]
    else:
        beeswarm_vals = shap_values

    shap.summary_plot(
        beeswarm_vals,
        X_scaled,
        feature_names=feature_cols,
        show=False
    )
    
    beeswarm_path = PLOTS_DIR / "shap_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP beeswarm plot to {beeswarm_path}")

    # -----------------------------------------------------------------------
    # 9. Compute mean absolute SHAP values across classes
    # -----------------------------------------------------------------------
    # average across samples (axis=0) and classes (axis=2)
    # shap_values shape: (num_samples, num_features, num_classes)
    shap_values_arr = np.array(shap_values)
    if shap_values_arr.ndim == 3:
        mean_abs_shap = np.mean(np.abs(shap_values_arr), axis=(0, 2))
    else:
        mean_abs_shap = np.mean(np.abs(shap_values_arr), axis=0)

    # -----------------------------------------------------------------------
    # 10. & 11. Top Features: print and save
    # -----------------------------------------------------------------------
    shap_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap
    }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 50)
    print("          TOP 10 FEATURES BY SHAP")
    print("=" * 50)
    for i, row in shap_df.head(10).iterrows():
        print(f"{i+1:>2}. {row['feature']:<25} {row['mean_abs_shap']:.4f}")
    
    csv_path = OUTPUTS_DIR / "shap_top_features.csv"
    shap_df.to_csv(csv_path, index=False)
    print("\n" + "=" * 50)
    print(f"Saved complete SHAP feature rankings to {csv_path}")

if __name__ == "__main__":
    main()
