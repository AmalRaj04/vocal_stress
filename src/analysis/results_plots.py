"""
results_plots.py
----------------
Generates publication-quality result plots for ecological interpretation,
including boxplots of top SHAP features grouped by habitat quality tier,
and a correlation heatmap of acoustic features.

Inputs:
    data/features/features.csv
    outputs/shap_top_features.csv

Outputs:
    outputs/plots/boxplot_*.png
    outputs/plots/correlation_heatmap.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Config & Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "features" / "features.csv"
SHAP_CSV = BASE_DIR / "outputs" / "shap_top_features.csv"
PLOTS_DIR = BASE_DIR / "outputs" / "plots"

# Metadata columns to exclude from acoustic features list
NON_FEATURE_COLS = ["xc_id", "ndvi", "tier", "lat", "lon", "date"]

# Tier mapping for ecological interpretation
TIER_LABELS = {
    0: "Degraded",
    1: "Moderate",
    2: "Intact"
}

def main() -> None:
    # Ensure plots directory exists
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Load Data
    # -----------------------------------------------------------------------
    print(f"Loading feature data from {DATA_PATH.name}...")
    df = pd.read_csv(DATA_PATH)
    
    print(f"Loading SHAP rankings from {SHAP_CSV.name}...")
    shap_df = pd.read_csv(SHAP_CSV)

    # Handle NaNs safely: drop rows where tier is NaN for the boxplots
    df = df.dropna(subset=["tier"])

    # Map tier integers to descriptive labels
    df["tier_label"] = df["tier"].map(TIER_LABELS)

    # Set publication-quality seaborn theme
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

    # -----------------------------------------------------------------------
    # 2. & 3. Boxplots for Top 3 SHAP Features
    # -----------------------------------------------------------------------
    top_3_features = shap_df["feature"].head(3).tolist()
    print(f"\nGenerating boxplots for top 3 features: {top_3_features}")

    tier_order = ["Degraded", "Moderate", "Intact"]

    for feature in top_3_features:
        plt.figure(figsize=(10, 6))
        
        # We drop NaNs specifically for this feature to avoid plotting errors
        plot_df = df.dropna(subset=[feature, "tier_label"])
        
        sns.boxplot(
            data=plot_df, 
            x="tier_label", 
            y=feature, 
            order=tier_order,
            palette="viridis"
        )
        
        # Add a swarmplot for individual data points
        sns.stripplot(
            data=plot_df, 
            x="tier_label", 
            y=feature, 
            order=tier_order,
            color=".2",
            alpha=0.5,
            jitter=True
        )
        
        plt.title(f"{feature} across Habitat Quality Tiers", pad=15, fontweight="bold")
        plt.xlabel("Habitat Quality Tier (NDVI)", fontweight="bold")
        plt.ylabel(feature, fontweight="bold")
        
        out_path = PLOTS_DIR / f"boxplot_{feature}.png"
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  Saved {out_path.name}")

    # -----------------------------------------------------------------------
    # 6. & 7. Correlation Heatmap (Acoustic Features + NDVI)
    # -----------------------------------------------------------------------
    print("\nGenerating correlation heatmap...")
    
    # Identify acoustic feature columns
    acoustic_features = [col for col in df.columns if col not in NON_FEATURE_COLS and col != "tier_label"]
    
    # Include ndvi in the correlation matrix
    corr_cols = acoustic_features + ["ndvi"]
    
    # Drop NaNs before computing correlation
    corr_df = df[corr_cols].dropna()
    corr_matrix = corr_df.corr()

    plt.figure(figsize=(12, 10))
    
    # Generate a mask for the upper triangle
    import numpy as np
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    # Draw the heatmap
    sns.heatmap(
        corr_matrix, 
        mask=mask, 
        cmap="coolwarm", 
        vmax=1.0, 
        vmin=-1.0, 
        center=0,
        square=True, 
        linewidths=.5, 
        cbar_kws={"shrink": .5}
    )
    
    plt.title("Correlation Heatmap: Acoustic Features & NDVI", pad=20, fontweight="bold")
    
    corr_path = PLOTS_DIR / "correlation_heatmap.png"
    plt.savefig(corr_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved {corr_path.name}")

    print("\nAll plots generated successfully!")

if __name__ == "__main__":
    main()
