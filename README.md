# Vocal Stress Analysis Pipeline: House Sparrow (*Passer domesticus*)

This repository contains an end-to-end data processing and machine learning pipeline designed to research vocal stress in House Sparrows. The pipeline connects acoustic features of bird songs with environmental habitat quality data (NDVI) extracted via Google Earth Engine.

## Project Overview

The objective is to identify acoustic indicators that correlate with habitat degradation. The pipeline automates:
1. **Data Collection**: Downloading validated recordings from Xeno-Canto.
2. **Environmental Labeling**: Extracting NDVI habitat scores using Google Earth Engine.
3. **Audio Preprocessing**: Rigorous cleaning based on adaptive SNR estimation.
4. **Feature Extraction**: Computing biologically relevant acoustic features (MFCCs, spectral centroid, bout timing).
5. **Machine Learning**: Training a Random Forest classifier to predict habitat quality "tiers".
6. **Acoustic Analysis**: SHAP-based feature importance and ecological interpretation plots.

---

## Directory Structure

```text
.
├── data/
│   ├── raw/                # Original Xeno-Canto MP3s
│   ├── metadata/           # JSON metadata for each recording
│   ├── labels/             # NDVI labels and temporal metadata
│   ├── clean/              # Filtered and bandpass-cleaned WAVs
│   └── features/           # Final CSV dataset for modeling
├── models/                 # Saved model weights (Random Forest) and scalers
├── outputs/
│   ├── logs/               # Cleaning and extraction audit trails
│   └── plots/              # SHAP visualizations and ecological boxplots
└── src/
    ├── data_collection/    # XC downloader and Earth Engine scripts
    ├── preprocessing/      # Audio cleaning pipeline
    ├── features/           # Acoustic feature extraction logic
    ├── models/             # Training and evaluation scripts
    └── analysis/           # SHAP and result plotting
```

---

## Installation

### Prerequisites
- Python 3.8+
- [Google Earth Engine](https://earthengine.google.com/) account and project.
- Xeno-Canto API Key.

### Dependencies
Install the required packages using pip:
```bash
pip install librosa scipy soundfile earthengine-api pandas numpy scikit-learn shap matplotlib seaborn tqdm python-dotenv
```

### Environment Setup
Create a `.env` file in the root directory:
```env
XC_API_KEY=your_xeno_canto_key
GEE_PROJECT=your_google_earth_engine_project_id
```

---

## Pipeline Workflow

Follow these steps in order to process the data from scratch:

### 1. Data Collection
Download song recordings and extract environmental labels:
```bash
python src/data_collection/download_xc.py
python src/data_collection/get_ndvi.py
```

### 2. Audio Preprocessing
Clean the raw MP3s (rejects low SNR, clipped, or short recordings) and convert to WAV:
```bash
python src/preprocessing/clean_audio.py
```

### 3. Feature Extraction & Dataset Construction
Extract acoustic features and join them with the NDVI labels:
```bash
python src/features/build_dataset.py
```

### 4. Modeling & Analysis
Train the classifier and generate interpretability plots:
```bash
python src/models/train_model.py
python src/analysis/shap_analysis.py
python src/analysis/results_plots.py
```

---

## Key Features

- **Adaptive SNR Estimation**: Uses a frame-based approach to calculate Signal-to-Noise Ratio, handling recordings that start with vocalizations.
- **Bout Detection**: Automatically segments songs into bouts based on energy thresholds, filtering for biologically realistic durations.
- **Ecological Tiers**: Classifies habitat quality into three tiers: *Degraded*, *Moderate*, and *Intact* based on NDVI thresholds.
- **SHAP Interpretability**: Identifies which specific acoustic components (e.g., specific MFCCs or bandwidth) are most predictive of environmental stress.
