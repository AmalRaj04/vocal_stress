"""
clean_audio.py
--------------
Cleans House Sparrow (Passer domesticus) song recordings for acoustic analysis.

Pipeline per file:
  1. Load MP3 (sr=22050, mono)
  2. Trim leading/trailing silence (top_db=20)
  3. Reject if duration < 2 s
  4. Reject if > 0.5 % samples are clipped (|y| > 0.99)
  5. Compute adaptive frame-based SNR; reject if SNR < 5 dB
     - Split into RMS frames (frame_length=2048, hop_length=512)
     - noise_rms  = median of quietest 10 % of frames
     - signal_rms = median of loudest  10 % of frames
  6. Apply 4th-order Butterworth bandpass filter (1 000 – 10 000 Hz)
  7. Save cleaned WAV to data/clean/
  8. Append row to outputs/logs/cleaning_log.csv

Status values: kept | borderline | too_short | clipped | low_snr | error
"""

import csv
import math
import warnings
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR  = Path(__file__).resolve().parents[2]   # repo root
RAW_DIR   = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
LOG_PATH  = BASE_DIR / "outputs" / "logs" / "cleaning_log.csv"

SAMPLE_RATE      = 22_050   # Hz
TRIM_TOP_DB      = 20       # dB below peak → silence threshold
MIN_DURATION_S   = 2.0      # seconds
CLIP_THRESHOLD   = 0.99     # abs(y) above this = clipped sample
CLIP_MAX_FRAC    = 0.005    # 0.5 % clipped samples allowed
# Frame-based adaptive SNR
RMS_FRAME_LEN    = 2048     # samples per RMS frame
RMS_HOP_LEN      = 512      # hop between frames
NOISE_PERCENTILE = 10       # quietest N % of frames → noise floor
SIGNAL_PERCENTILE= 90       # loudest  N % of frames → signal level
MIN_SNR_DB       = 5.0      # dB  — below this → rejected
BORDERLINE_SNR_DB= 8.0      # dB  — [MIN_SNR_DB, BORDERLINE_SNR_DB) → "borderline"
BP_LOW_HZ        = 1_000    # bandpass lower cut-off
BP_HIGH_HZ       = 10_000   # bandpass upper cut-off
BP_ORDER         = 4        # Butterworth filter order

CSV_COLUMNS = ["xc_id", "status", "duration_sec", "noise_rms", "signal_rms", "snr_db"]

# ---------------------------------------------------------------------------
# Audio processing helpers
# ---------------------------------------------------------------------------

def load_audio(path: Path) -> np.ndarray:
    """Load an MP3 file as a mono float32 array at SAMPLE_RATE."""
    y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return y


def trim_silence(y: np.ndarray) -> np.ndarray:
    """Trim leading/trailing silence using top_db=TRIM_TOP_DB."""
    y_trimmed, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    return y_trimmed


def duration(y: np.ndarray) -> float:
    """Return duration in seconds."""
    return len(y) / SAMPLE_RATE


def clipping_fraction(y: np.ndarray) -> float:
    """Return the fraction of samples that are clipped."""
    return float(np.mean(np.abs(y) > CLIP_THRESHOLD))


def compute_snr(y: np.ndarray) -> tuple[float, float, float]:
    """
    Adaptive frame-based SNR estimate.

    1. Compute per-frame RMS (frame_length=RMS_FRAME_LEN, hop_length=RMS_HOP_LEN).
    2. noise_rms  = median RMS of the quietest NOISE_PERCENTILE % of frames.
    3. signal_rms = median RMS of the loudest  SIGNAL_PERCENTILE % of frames.
    4. snr_db     = 20 * log10(signal_rms / (noise_rms + 1e-10))

    Returns (noise_rms, signal_rms, snr_db).
    """
    rms_frames = librosa.feature.rms(
        y=y,
        frame_length=RMS_FRAME_LEN,
        hop_length=RMS_HOP_LEN,
    ).flatten()          # shape: (n_frames,)

    n_frames = len(rms_frames)
    n_noise  = max(1, int(np.ceil(n_frames * NOISE_PERCENTILE  / 100)))
    n_signal = max(1, int(np.ceil(n_frames * (100 - SIGNAL_PERCENTILE) / 100)))

    sorted_frames = np.sort(rms_frames)
    noise_rms  = float(np.median(sorted_frames[:n_noise]))
    signal_rms = float(np.median(sorted_frames[-n_signal:]))

    snr_db = 20.0 * math.log10(signal_rms / (noise_rms + 1e-10))

    return noise_rms, signal_rms, snr_db


def bandpass_filter(y: np.ndarray) -> np.ndarray:
    """Apply a 4th-order Butterworth bandpass filter [BP_LOW_HZ, BP_HIGH_HZ]."""
    nyq = SAMPLE_RATE / 2.0
    sos = butter(
        BP_ORDER,
        [BP_LOW_HZ / nyq, BP_HIGH_HZ / nyq],
        btype="band",
        output="sos",
    )
    return sosfilt(sos, y).astype(np.float32)


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def load_logged_ids(log_path: Path) -> set[str]:
    """Return xc_ids already present in the log CSV."""
    if not log_path.exists():
        return set()
    with open(log_path, newline="", encoding="utf-8") as fh:
        return {row["xc_id"] for row in csv.DictReader(fh)}


def append_log(log_path: Path, row: dict) -> None:
    """Append one row to the cleaning log; writes header when file is new."""
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    mp3_files = sorted(RAW_DIR.glob("XC*.mp3"))
    if not mp3_files:
        print(f"✗  No MP3 files found in {RAW_DIR}")
        return

    print(f"Found {len(mp3_files)} MP3 files in {RAW_DIR}")

    done_ids = load_logged_ids(LOG_PATH)
    print(f"Already processed: {len(done_ids)}  →  resuming\n")

    # Counters
    counts = {"kept": 0, "borderline": 0, "too_short": 0, "clipped": 0, "low_snr": 0, "error": 0}

    for mp3_path in tqdm(mp3_files, desc="Cleaning audio", unit="file"):
        xc_id = mp3_path.stem          # e.g. "XC35493"

        # Skip if already logged
        if xc_id in done_ids:
            continue

        status       = "error"
        duration_sec = 0.0
        noise_rms    = 0.0
        signal_rms   = 0.0
        snr_db       = 0.0

        try:
            # 1. Load
            y = load_audio(mp3_path)

            # 2. Trim silence
            y = trim_silence(y)

            # 3. Duration check
            duration_sec = duration(y)
            if duration_sec < MIN_DURATION_S:
                status = "too_short"
                counts["too_short"] += 1
                append_log(LOG_PATH, {"xc_id": xc_id, "status": status,
                                      "duration_sec": round(duration_sec, 3),
                                      "noise_rms": "", "signal_rms": "",
                                      "snr_db": ""})
                done_ids.add(xc_id)
                continue

            # 4. Clipping check
            if clipping_fraction(y) > CLIP_MAX_FRAC:
                status = "clipped"
                counts["clipped"] += 1
                append_log(LOG_PATH, {"xc_id": xc_id, "status": status,
                                      "duration_sec": round(duration_sec, 3),
                                      "noise_rms": "", "signal_rms": "",
                                      "snr_db": ""})
                done_ids.add(xc_id)
                continue

            # 5. Adaptive SNR check
            noise_rms, signal_rms, snr_db = compute_snr(y)

            if snr_db < MIN_SNR_DB:
                # Hard reject — too noisy
                status = "low_snr"
                counts["low_snr"] += 1
                append_log(LOG_PATH, {"xc_id": xc_id, "status": status,
                                      "duration_sec": round(duration_sec, 3),
                                      "noise_rms": round(noise_rms, 6),
                                      "signal_rms": round(signal_rms, 6),
                                      "snr_db": round(snr_db, 2)})
                done_ids.add(xc_id)
                continue

            # 6. Bandpass filter  (applied to both kept and borderline)
            y_filtered = bandpass_filter(y)

            # 7. Save WAV
            out_path = CLEAN_DIR / f"{xc_id}.wav"
            sf.write(str(out_path), y_filtered, SAMPLE_RATE, subtype="PCM_16")

            # 8. Assign final status
            if snr_db < BORDERLINE_SNR_DB:
                status = "borderline"   # 5 ≤ SNR < 8 dB
                counts["borderline"] += 1
            else:
                status = "kept"         # SNR ≥ 8 dB
                counts["kept"] += 1

            append_log(LOG_PATH, {"xc_id": xc_id, "status": status,
                                  "duration_sec": round(duration_sec, 3),
                                  "noise_rms": round(noise_rms, 6),
                                  "signal_rms": round(signal_rms, 6),
                                  "snr_db": round(snr_db, 2)})
            done_ids.add(xc_id)

        except Exception as exc:  # noqa: BLE001
            tqdm.write(f"\n  ✗  {xc_id}: {exc}")
            counts["error"] += 1
            append_log(LOG_PATH, {"xc_id": xc_id, "status": "error",
                                  "duration_sec": round(duration_sec, 3),
                                  "noise_rms": "", "signal_rms": "",
                                  "snr_db": ""})
            done_ids.add(xc_id)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    total = sum(counts.values())
    print("\n" + "=" * 50)
    print("          CLEANING SUMMARY")
    print("=" * 50)
    print(f"  ✔  Kept           : {counts['kept']}")
    print(f"  〜  Borderline     : {counts['borderline']}")
    print(f"  ✗  Too short      : {counts['too_short']}")
    print(f"  ✗  Clipped        : {counts['clipped']}")
    print(f"  ✗  Low SNR        : {counts['low_snr']}")
    print(f"  ⚠  Errors         : {counts['error']}")
    print(f"  ─  Total seen     : {total}")
    print(f"  📄 Log            : {LOG_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    main()
