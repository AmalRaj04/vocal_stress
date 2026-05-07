"""
build_dataset.py
----------------
Combines cleaned House Sparrow acoustic features with NDVI habitat
labels to produce a single, analysis-ready CSV dataset.

Inputs:
    data/clean/*.wav             – cleaned audio files
    data/labels/ndvi_labels_clean.csv  – NDVI + tier labels
    data/final_ids.txt           – allowlist of valid xc_ids

Output:
    data/features/features.csv

Each row contains:
    xc_id, acoustic features (19 columns), ndvi, tier, lat, lon, date

Only recordings that pass all three gates are included:
    ✔ xc_id is in final_ids.txt  (cleaned audio + valid NDVI)
    ✔ Feature extraction succeeds (extract_features returns a dict)
    ✔ Matching NDVI row found in ndvi_labels_clean.csv
"""

import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths  (resolved relative to repo root, not this file)
# ---------------------------------------------------------------------------
BASE_DIR    = Path(__file__).resolve().parents[2]
CLEAN_DIR   = BASE_DIR / "data" / "clean"
LABELS_CSV  = BASE_DIR / "data" / "labels" / "ndvi_labels_clean.csv"
FINAL_IDS   = BASE_DIR / "data" / "final_ids.txt"
OUT_DIR     = BASE_DIR / "data" / "features"
OUT_CSV     = OUT_DIR / "features.csv"

# ---------------------------------------------------------------------------
# Allow importing extract_features from sibling package
# ---------------------------------------------------------------------------
sys.path.insert(0, str(BASE_DIR))
from src.features.extract_features import extract_features  # noqa: E402

# ---------------------------------------------------------------------------
# Label columns to attach to each row
# ---------------------------------------------------------------------------
LABEL_COLS = ["ndvi", "tier", "lat", "lon", "date"]


def load_labels(csv_path: Path) -> pd.DataFrame:
    """Load NDVI labels and index by xc_id for fast lookup."""
    df = pd.read_csv(csv_path, dtype={"xc_id": str})
    df = df.set_index("xc_id")
    return df


def load_final_ids(txt_path: Path) -> set[str]:
    """Load the allowlist of xc_ids from a plain-text file."""
    with open(txt_path, encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


def build_row(xc_id: str, features: dict, label_row: pd.Series) -> dict:
    """Merge acoustic features and label columns into one flat dict."""
    row: dict = {"xc_id": xc_id}
    row.update(features)
    for col in LABEL_COLS:
        row[col] = label_row.get(col, None)
    return row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Load labels
    # -----------------------------------------------------------------------
    if not LABELS_CSV.exists():
        sys.exit(f"✗  Labels file not found: {LABELS_CSV}")
    labels = load_labels(LABELS_CSV)
    print(f"Loaded {len(labels)} NDVI label rows from {LABELS_CSV.name}")

    # -----------------------------------------------------------------------
    # 2. Load final allowlist
    # -----------------------------------------------------------------------
    if not FINAL_IDS.exists():
        sys.exit(f"✗  final_ids.txt not found: {FINAL_IDS}")
    final_ids = load_final_ids(FINAL_IDS)
    print(f"Loaded {len(final_ids)} final IDs from {FINAL_IDS.name}")

    # -----------------------------------------------------------------------
    # 3. Enumerate WAV files
    # -----------------------------------------------------------------------
    wav_files = sorted(CLEAN_DIR.glob("XC*.wav"))
    if not wav_files:
        sys.exit(f"✗  No WAV files found in {CLEAN_DIR}")
    print(f"Found {len(wav_files)} WAV files in {CLEAN_DIR.name}/\n")

    # -----------------------------------------------------------------------
    # 4–9. Extract features + merge labels
    # -----------------------------------------------------------------------
    rows: list[dict] = []

    skipped_allowlist  = 0
    skipped_extraction = 0
    skipped_no_label   = 0

    for wav_path in tqdm(wav_files, desc="Building dataset", unit="file"):
        xc_id = wav_path.stem                     # e.g. "XC35493"

        # Gate 1: must be in the final allowlist
        if xc_id not in final_ids:
            skipped_allowlist += 1
            continue

        # Gate 2: feature extraction must succeed
        features = extract_features(wav_path)
        if features is None:
            skipped_extraction += 1
            continue

        # Gate 3: must have a matching NDVI label row
        if xc_id not in labels.index:
            skipped_no_label += 1
            continue

        label_row = labels.loc[xc_id]

        # Merge into one flat dict
        rows.append(build_row(xc_id, features, label_row))

    # -----------------------------------------------------------------------
    # 10. Assemble DataFrame and save
    # -----------------------------------------------------------------------
    if not rows:
        sys.exit("✗  No rows collected — check inputs.")

    df = pd.DataFrame(rows)

    # Move label columns to the right-hand side for readability
    front_cols = ["xc_id"] + [c for c in df.columns
                               if c not in ["xc_id"] + LABEL_COLS]
    df = df[front_cols + LABEL_COLS]

    df.to_csv(OUT_CSV, index=False, float_format="%.6f")

    # -----------------------------------------------------------------------
    # 11. Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 55)
    print("             DATASET BUILD SUMMARY")
    print("=" * 55)
    print(f"  ✔  Rows in final dataset       : {len(df)}")
    print(f"  ↩  Skipped (not in allowlist)  : {skipped_allowlist}")
    print(f"  ✗  Skipped (extraction failed) : {skipped_extraction}")
    print(f"  ✗  Skipped (no NDVI label)     : {skipped_no_label}")
    print(f"  📐 Dataset shape               : {df.shape}")
    print(f"  📄 Saved to                    : {OUT_CSV}")
    print("=" * 55)

    # Quick sanity check: any columns still NaN?
    nan_cols = df.columns[df.isna().any()].tolist()
    if nan_cols:
        print(f"\n  ⚠  Columns with NaN values: {nan_cols}")
    else:
        print("\n  ✔  No NaN values in dataset")


if __name__ == "__main__":
    main()
