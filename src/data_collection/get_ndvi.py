"""
get_ndvi.py
-----------
Reads metadata JSON files produced by download_xc.py and extracts
NDVI habitat scores for each recording location using Google Earth Engine.

Dataset : MODIS/006/MOD13Q1  (250 m, 16-day composite)
Window  : ±30 days around the recording date
Buffer  : 1 000 m radius around the lat/lon point
Scale   : raw_ndvi × 0.0001  →  result in [-1, +1]

Output:
    data/labels/ndvi_labels.csv
    Columns: xc_id, lat, lon, date, ndvi
"""

import csv
import json
import os
import sys
from pathlib import Path

import ee
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()

GEE_PROJECT = os.getenv("GEE_PROJECT", "YOUR_PROJECT_ID")

BASE_DIR  = Path(__file__).resolve().parents[2]   # repo root
META_DIR  = BASE_DIR / "data" / "metadata"
LABEL_DIR = BASE_DIR / "data" / "labels"
OUT_CSV   = LABEL_DIR / "ndvi_labels.csv"

MODIS_COLLECTION = "MODIS/006/MOD13Q1"
NDVI_BAND        = "NDVI"
NDVI_SCALE_FACTOR = 0.0001
BUFFER_METERS    = 1_000
TEMPORAL_DAYS    = 30
REDUCE_SCALE_M   = 250      # native MODIS resolution

CSV_COLUMNS = ["xc_id", "lat", "lon", "date", "ndvi"]

# ---------------------------------------------------------------------------
# Earth Engine helpers
# ---------------------------------------------------------------------------

def init_ee() -> None:
    """Authenticate and initialise the Earth Engine API."""
    try:
        ee.Initialize(project=GEE_PROJECT)
        print(f"✔  Earth Engine initialised  (project: {GEE_PROJECT})\n")
    except Exception as exc:
        sys.exit(
            f"✗  Could not initialise Earth Engine: {exc}\n"
            "   Run  `earthengine authenticate`  and check GEE_PROJECT in .env"
        )


def get_ndvi(lat: float, lon: float, date_str: str) -> float | None:
    """
    Return the mean NDVI (scaled to [-1, +1]) within a 1 km buffer around
    (lat, lon) using a ±30-day window around *date_str* ('YYYY-MM-DD').

    Returns None if no imagery is available or the region is masked.
    """
    point  = ee.Geometry.Point([lon, lat])
    buffer = point.buffer(BUFFER_METERS)

    start = ee.Date(date_str).advance(-TEMPORAL_DAYS, "day")
    end   = ee.Date(date_str).advance( TEMPORAL_DAYS, "day")

    collection = (
        ee.ImageCollection(MODIS_COLLECTION)
        .filterDate(start, end)
        .select(NDVI_BAND)
    )

    mean_image = collection.mean()

    result = mean_image.reduceRegion(
        reducer  = ee.Reducer.mean(),
        geometry = buffer,
        scale    = REDUCE_SCALE_M,
        maxPixels= 1e9,
    ).getInfo()

    raw = result.get(NDVI_BAND)
    if raw is None:
        return None

    ndvi = raw * NDVI_SCALE_FACTOR

    # Sanity-check: NDVI must be in [-1, +1] after scaling
    if not (-1.0 <= ndvi <= 1.0):
        print(f"  ⚠  Unexpected NDVI value {ndvi:.4f} — returning None")
        return None

    return round(ndvi, 6)


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def load_existing_ids(csv_path: Path) -> set[str]:
    """Return the set of xc_ids already saved in the CSV."""
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return {row["xc_id"] for row in reader}


def append_row(csv_path: Path, row: dict) -> None:
    """Append a single row to the CSV; writes header if file is new."""
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    init_ee()

    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    # Collect all metadata files
    meta_files = sorted(META_DIR.glob("XC*.json"))
    if not meta_files:
        sys.exit(f"✗  No metadata files found in {META_DIR}")

    print(f"Found {len(meta_files)} metadata files in {META_DIR}")

    # Load already-processed IDs so we can resume safely
    done_ids = load_existing_ids(OUT_CSV)
    print(f"Already processed: {len(done_ids)} recordings  →  resuming from where we left off\n")

    # Counters
    processed  = 0
    skipped    = 0
    missing    = 0
    errors     = 0

    for idx, meta_file in enumerate(meta_files, start=1):
        # --- Load JSON ---
        try:
            with open(meta_file, encoding="utf-8") as fh:
                meta = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  ✗  Could not read {meta_file.name}: {exc}")
            errors += 1
            continue

        xc_id    = meta.get("id", meta_file.stem)
        lat      = float(meta["lat"])
        lon      = float(meta["lon"])
        date_str = meta.get("date", "")

        # --- Skip if already in CSV ---
        if xc_id in done_ids:
            skipped += 1
            continue

        if not date_str:
            print(f"  ⚠  {xc_id}: missing date — skipping")
            missing += 1
            continue
        if date_str >= "2025-01-01":
            skipped += 1
            continue
        # --- Query GEE ---
        try:
            ndvi = get_ndvi(lat, lon, date_str)
        except Exception as exc:
            print(f"  ✗  {xc_id}: GEE error — {exc}")
            errors += 1
            continue

        if ndvi is None:
            print(f"  ⚠  {xc_id}: no NDVI data for {date_str} at ({lat:.4f}, {lon:.4f})")
            missing += 1
            # Still write a row with empty ndvi so we don't retry endlessly
            ndvi_value = ""
        else:
            ndvi_value = ndvi

        # --- Save immediately ---
        row = {
            "xc_id": xc_id,
            "lat"  : lat,
            "lon"  : lon,
            "date" : date_str,
            "ndvi" : ndvi_value,
        }
        append_row(OUT_CSV, row)
        done_ids.add(xc_id)
        processed += 1

        # --- Progress every 10 recordings ---
        if processed % 10 == 0:
            print(
                f"  [{processed:>4} processed]  last: {xc_id}  NDVI={ndvi_value}"
            )

    # ---------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 52)
    print("              NDVI EXTRACTION SUMMARY")
    print("=" * 52)
    print(f"  ✔  Processed (new rows)    : {processed}")
    print(f"  ↩  Skipped (already done)  : {skipped}")
    print(f"  ⚠  Missing NDVI / no date  : {missing}")
    print(f"  ✗  Errors                  : {errors}")
    print(f"  📄 Output                  : {OUT_CSV}")
    print("=" * 52)


if __name__ == "__main__":
    main()
