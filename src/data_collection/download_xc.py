"""
download_xc.py
--------------
Downloads House Sparrow (Passer domesticus) SONG recordings from the
Xeno-Canto API v3, filtering for:
  - quality A or B
  - valid GPS coordinates (lat/lon present and non-zero)
  - recording type containing the word "song"

All valid recordings are collected first, shuffled randomly, then the
first 450 are downloaded.

Saves:
    data/raw/XC{id}.mp3       – audio file
    data/metadata/XC{id}.json – recording metadata
"""

import json
import os
import random
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()
API_KEY: str | None = os.getenv("XC_API_KEY")

API_URL = "https://xeno-canto.org/api/3/recordings"
SPECIES_QUERY = 'sp:"Passer domesticus"'
PER_PAGE = 100
MAX_RECORDINGS = 450
MAX_API_RETRIES = 3
DELAY_BETWEEN_PAGES = 0.5  # seconds

BASE_DIR = Path(__file__).resolve().parents[2]  # repo root
RAW_DIR = BASE_DIR / "data" / "raw"
META_DIR = BASE_DIR / "data" / "metadata"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fetch_page(session: requests.Session, page: int) -> dict:
    """Fetch a single page of results from the XC API with retries."""
    params = {
        "query": SPECIES_QUERY,
        "per_page": PER_PAGE,
        "page": page,
        "key": API_KEY,
    }
    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            resp = session.get(API_URL, params=params, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            if attempt == MAX_API_RETRIES:
                raise RuntimeError(
                    f"API request failed after {MAX_API_RETRIES} attempts: {exc}"
                ) from exc
            wait = attempt * 2
            print(f"\n  ⚠  Page {page} attempt {attempt} failed ({exc}). Retrying in {wait}s…")
            time.sleep(wait)


def is_valid(rec: dict) -> tuple[bool, str]:
    """
    Return (True, '') if the recording passes all filters, otherwise
    (False, reason) where reason is one of:
      'low_quality' | 'no_gps' | 'not_song'
    """
    quality = rec.get("q", "")
    if quality not in ("A", "B"):
        return False, "low_quality"

    lat = rec.get("lat", "")
    lon = rec.get("lon", "")
    for coord in (lat, lon):
        if not coord or str(coord).strip() in ("", "0", "0.0"):
            return False, "no_gps"

    rec_type = rec.get("type", "").lower()
    if "song" not in rec_type:
        return False, "not_song"

    date_str = str(rec.get("date", "")).strip()
    if not date_str:
        return False, "missing_date"
    if date_str >= "2025-01-01":
        return False, "too_recent"

    return True, ""


def build_file_url(recording: dict) -> str:
    """Ensure the file URL is absolute (prepend 'https:' if needed)."""
    url = recording.get("file", "")
    if url and not url.startswith("http"):
        url = "https:" + url
    return url


def download_mp3(
    session: requests.Session, url: str, dest: Path
) -> bool:
    """Download an MP3 to *dest*. Returns True on success, False on error."""
    try:
        resp = session.get(url, timeout=60, stream=True)
        resp.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=8192):
                fh.write(chunk)
        return True
    except requests.RequestException as exc:
        print(f"\n  ✗  Download failed for {url}: {exc}")
        return False


def save_metadata(meta: dict, dest: Path) -> None:
    """Write metadata dict as JSON."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not API_KEY:
        raise EnvironmentError(
            "XC_API_KEY is not set. Add it to your .env file or environment."
        )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()

    # --- Counters ---
    downloaded = 0
    skipped_quality = 0
    skipped_gps = 0
    skipped_not_song = 0
    already_exists = 0
    errors = 0

    print(f"Querying Xeno-Canto for: {SPECIES_QUERY} (song recordings only)")
    print(f"Target: {MAX_RECORDINGS} recordings (quality A/B · GPS present · type=song)\n")

    # -----------------------------------------------------------------------
    # Phase 1: Collect all valid recordings across every page
    # -----------------------------------------------------------------------
    try:
        first_page = fetch_page(session, 1)
    except RuntimeError as exc:
        print(f"Fatal: {exc}")
        return

    num_pages = int(first_page.get("numPages", 1))
    num_recordings_total = first_page.get("numRecordings", "?")
    print(f"Total XC recordings for species : {num_recordings_total}")
    print(f"Pages to scan                   : {num_pages}\n")

    valid_recordings: list[dict] = []  # accumulate passing records here

    print("Phase 1 — scanning pages for valid song recordings…")
    for page in range(1, num_pages + 1):
        if page == 1:
            data = first_page
        else:
            time.sleep(DELAY_BETWEEN_PAGES)
            try:
                data = fetch_page(session, page)
            except RuntimeError as exc:
                print(f"\n  ✗  Skipping page {page}: {exc}")
                errors += 1
                continue

        for rec in data.get("recordings", []):
            valid, reason = is_valid(rec)
            if not valid:
                if reason == "low_quality":
                    skipped_quality += 1
                elif reason == "no_gps":
                    skipped_gps += 1
                else:  # not_song
                    skipped_not_song += 1
                continue
            valid_recordings.append(rec)

        print(
            f"  Page {page:>3}/{num_pages} — valid so far: {len(valid_recordings)}",
            end="\r",
        )

    print(f"\nFound {len(valid_recordings)} valid song recordings total.")

    # -----------------------------------------------------------------------
    # Phase 2: Shuffle, then download up to MAX_RECORDINGS
    # -----------------------------------------------------------------------
    random.shuffle(valid_recordings)
    to_download = valid_recordings[:MAX_RECORDINGS]

    print(f"Phase 2 — downloading {len(to_download)} recordings (shuffled)…\n")

    with tqdm(total=len(to_download), desc="Downloading", unit="rec") as pbar:
        for rec in to_download:
            rec_id = rec.get("id", "unknown")
            xc_id = f"XC{rec_id}"

            mp3_path = RAW_DIR / f"{xc_id}.mp3"
            meta_path = META_DIR / f"{xc_id}.json"

            # Skip if already on disk
            if mp3_path.exists() and meta_path.exists():
                already_exists += 1
                pbar.update(1)
                continue

            file_url = build_file_url(rec)
            if not file_url:
                print(f"\n  ✗  No file URL for {xc_id}. Skipping.")
                errors += 1
                pbar.update(1)
                continue

            # Build metadata
            metadata = {
                "id": xc_id,
                "lat": float(rec["lat"]),
                "lon": float(rec["lon"]),
                "date": rec.get("date", ""),
                "quality": rec.get("q", ""),
                "type": rec.get("type", ""),
                "country": rec.get("cnt", ""),
                "locality": rec.get("loc", ""),
                "file_url": file_url,
            }

            # Download MP3
            success = download_mp3(session, file_url, mp3_path)
            if not success:
                errors += 1
                pbar.update(1)
                continue

            # Save metadata
            save_metadata(metadata, meta_path)
            downloaded += 1
            pbar.update(1)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 52)
    print("            DOWNLOAD SUMMARY")
    print("=" * 52)
    print(f"  ✔  Downloaded            : {downloaded}")
    print(f"  ↩  Already existed       : {already_exists}")
    print(f"  ✗  Skipped (quality)     : {skipped_quality}")
    print(f"  ✗  Skipped (no GPS)      : {skipped_gps}")
    print(f"  ✗  Skipped (not song)    : {skipped_not_song}")
    print(f"  ⚠  Errors               : {errors}")
    print("=" * 52)


if __name__ == "__main__":
    main()