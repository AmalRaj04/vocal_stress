"""
extract_features.py
-------------------
Extracts a flat dictionary of acoustic features from a single cleaned
House Sparrow song recording (.wav).

Public API:
    extract_features(wav_path) -> dict | None

Features returned:
    min_freq                  – lowest active frequency bin (Hz)
    bandwidth                 – 80 % power-weighted bandwidth  f90-f10 (Hz)
    mean_call_duration        – mean duration of detected song bouts (s)
    mean_inter_call_interval  – mean gap between consecutive bouts (s)
    spectral_centroid_mean    – mean spectral centroid across frames (Hz)
    spectral_centroid_std     – std  spectral centroid across frames (Hz)
    mfcc_1 … mfcc_13         – per-coefficient mean across time

Notes:
  * librosa.effects.split returns sample indices; all durations are
    converted to seconds using sr.
  * NaN values in intermediate calculations are caught and replaced.
  * Returns None if loading fails, audio is empty, or any exception occurs.
"""

import warnings

import librosa
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SR             = 22_050   # target sample rate (Hz)
N_FFT          = 2048     # STFT window size
HOP_LENGTH     = 512      # STFT hop
N_MFCC         = 13       # number of MFCC coefficients

SPLIT_TOP_DB   = 35       # silence threshold for bout detection (raised from 25 → finer splits)
MIN_BOUT_S     = 0.05     # discard bouts shorter than this (seconds)
MAX_BOUT_S     = 2.0      # discard bouts longer  than this (seconds)
MIN_FREQ_FLOOR_HZ = 500   # ignore bins below this before computing min_freq
MIN_FREQ_PCT   = 25       # percentile threshold for active bin detection (raised from 10)
BW_LOW_PCT     = 10       # lower percentile for bandwidth (f10)
BW_HIGH_PCT    = 90       # upper percentile for bandwidth (f90)


# ---------------------------------------------------------------------------
# Sub-routines (each operates on pre-computed STFT magnitude)
# ---------------------------------------------------------------------------

def _min_frequency(freqs: np.ndarray, power_db: np.ndarray) -> float:
    """
    Estimate the lowest biologically active frequency bin.

    Strategy:
      1. Ignore all frequency bins below MIN_FREQ_FLOOR_HZ (500 Hz) to
         avoid numerical noise in the DC / sub-sonic bins.
      2. Mean power (linear) per bin across time, within the valid range.
      3. Threshold = MIN_FREQ_PCT-th percentile (25th) of those mean powers.
      4. min_freq = frequency of the lowest bin above the threshold.
      5. Returns np.nan if no bin passes the threshold.

    Parameters
    ----------
    freqs    : (n_bins,)   frequency values in Hz
    power_db : (n_bins, T) power spectrogram in dB

    Returns
    -------
    float  – minimum active frequency in Hz, or np.nan
    """
    # Step 1: mask out sub-500 Hz bins
    valid = freqs >= MIN_FREQ_FLOOR_HZ                  # boolean mask
    freqs_v     = freqs[valid]                          # (n_valid,)
    power_db_v  = power_db[valid, :]                    # (n_valid, T)

    if len(freqs_v) == 0:
        return np.nan

    # Step 2 & 3: mean linear power per bin, then 25th-percentile threshold
    power_lin  = librosa.db_to_power(power_db_v)        # (n_valid, T)
    mean_power = np.mean(power_lin, axis=1)             # (n_valid,)
    threshold  = np.percentile(mean_power, MIN_FREQ_PCT)

    # Step 4: lowest bin above threshold
    active = np.where(mean_power > threshold)[0]

    if len(active) == 0:
        return np.nan

    return float(freqs_v[active[0]])


def _bandwidth(freqs: np.ndarray, power_db: np.ndarray) -> float:
    """
    Compute power-weighted 80 % bandwidth (f90 – f10) in Hz.

    Strategy:
      1. Sum power across time per frequency bin.
      2. Normalise to get a probability distribution over frequencies.
      3. Compute cumulative distribution and read off BW_LOW_PCT and
         BW_HIGH_PCT frequency percentiles.

    Parameters
    ----------
    freqs    : (n_bins,)   frequency values in Hz
    power_db : (n_bins, T) power spectrogram in dB

    Returns
    -------
    float  – bandwidth in Hz (or np.nan on failure)
    """
    power_lin = librosa.db_to_power(power_db)
    total_power = np.sum(power_lin, axis=1)            # (n_bins,)

    total_sum = total_power.sum()
    if total_sum == 0:
        return np.nan

    pdf = total_power / total_sum
    cdf = np.cumsum(pdf)

    lo_idx = np.searchsorted(cdf, BW_LOW_PCT  / 100.0)
    hi_idx = np.searchsorted(cdf, BW_HIGH_PCT / 100.0)

    # Clamp to valid index range
    lo_idx = min(lo_idx, len(freqs) - 1)
    hi_idx = min(hi_idx, len(freqs) - 1)

    return float(freqs[hi_idx] - freqs[lo_idx])


def _bout_stats(y: np.ndarray, sr: int) -> tuple[float | None, float | None]:
    """
    Detect song bouts using librosa.effects.split, filter by duration,
    then return (mean_call_duration_s, mean_inter_call_interval_s).

    Filtering:
      - Bouts shorter than MIN_BOUT_S (0.05 s) are discarded as noise artefacts.
      - Bouts longer  than MAX_BOUT_S (2.0  s) are discarded as merged regions.

    Parameters
    ----------
    y  : audio waveform
    sr : sample rate

    Returns
    -------
    (mean_call_duration, mean_inter_call_interval)
        Values are None when no valid bouts survive filtering.
    """
    # Raw split — sample index intervals shape (n_bouts, 2)
    raw_intervals = librosa.effects.split(
        y,
        top_db=SPLIT_TOP_DB,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH,
    )

    if len(raw_intervals) == 0:
        return None, None

    # Convert sample indices → seconds and apply duration filters
    valid_intervals = []
    for start_s, end_s in raw_intervals:
        dur = (end_s - start_s) / sr
        if MIN_BOUT_S <= dur <= MAX_BOUT_S:
            valid_intervals.append((start_s, end_s, dur))

    # If no bout survives filtering, signal failure to the caller
    if len(valid_intervals) == 0:
        return None, None

    # Mean call duration
    durations = [dur for _, _, dur in valid_intervals]
    mean_call_duration = float(np.mean(durations))

    # Mean inter-call interval (gap between consecutive valid bouts)
    if len(valid_intervals) < 2:
        mean_ici = np.nan
    else:
        gaps = [
            (valid_intervals[i + 1][0] - valid_intervals[i][1]) / sr
            for i in range(len(valid_intervals) - 1)
        ]
        mean_ici = float(np.mean(gaps))

    return mean_call_duration, mean_ici


def _spectral_centroid_stats(y: np.ndarray, sr: int) -> tuple[float, float]:
    """
    Compute mean and std of the spectral centroid across time frames.

    Returns
    -------
    (mean_Hz, std_Hz)
    """
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    ).flatten()                                         # (T,)

    return float(np.mean(centroid)), float(np.std(centroid))


def _mfcc_means(y: np.ndarray, sr: int) -> dict[str, float]:
    """
    Compute N_MFCC MFCCs and return their time-averaged values as a
    flat dict {mfcc_1: …, mfcc_2: …, …, mfcc_13: …}.
    """
    mfccs = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )                                                   # (n_mfcc, T)

    return {f"mfcc_{i + 1}": float(np.mean(mfccs[i])) for i in range(N_MFCC)}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_features(wav_path) -> dict | None:
    """
    Extract a flat dictionary of acoustic features from *wav_path*.

    Parameters
    ----------
    wav_path : str or Path
        Path to a cleaned mono WAV file.

    Returns
    -------
    dict
        Flat feature dictionary (see module docstring for keys).
    None
        If loading fails, audio is empty, or any exception occurs.
    """
    try:
        # ------------------------------------------------------------------
        # 1. Load audio
        # ------------------------------------------------------------------
        y, sr = librosa.load(str(wav_path), sr=SR, mono=True)

        if len(y) == 0:
            return None                         # empty audio — skip

        # ------------------------------------------------------------------
        # 2. Compute STFT power spectrogram (dB)
        # ------------------------------------------------------------------
        stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
        power_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
        # shape: (n_fft//2 + 1, T)

        # ------------------------------------------------------------------
        # 3. Frequency axis
        # ------------------------------------------------------------------
        freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
        # shape: (n_fft//2 + 1,)

        # ------------------------------------------------------------------
        # 4. Minimum active frequency
        # ------------------------------------------------------------------
        min_freq = _min_frequency(freqs, power_db)

        # ------------------------------------------------------------------
        # 5. Power-weighted bandwidth  (f90 – f10)
        # ------------------------------------------------------------------
        bandwidth = _bandwidth(freqs, power_db)

        # ------------------------------------------------------------------
        # 6 & 7. Detect bouts → mean call duration + mean ICI
        # ------------------------------------------------------------------
        mean_call_duration, mean_inter_call_interval = _bout_stats(y, sr)

        # ------------------------------------------------------------------
        # 8. Spectral centroid
        # ------------------------------------------------------------------
        spectral_centroid_mean, spectral_centroid_std = _spectral_centroid_stats(y, sr)

        # ------------------------------------------------------------------
        # 9 & 10. MFCCs (13 coefficients, time-averaged)
        # ------------------------------------------------------------------
        mfcc_dict = _mfcc_means(y, sr)

        # ------------------------------------------------------------------
        # 11. Assemble flat feature dict
        # ------------------------------------------------------------------
        features: dict = {
            "min_freq"                 : min_freq,
            "bandwidth"                : bandwidth,
            "mean_call_duration"       : mean_call_duration,
            "mean_inter_call_interval" : mean_inter_call_interval,
            "spectral_centroid_mean"   : spectral_centroid_mean,
            "spectral_centroid_std"    : spectral_centroid_std,
        }
        features.update(mfcc_dict)

        # ------------------------------------------------------------------
        # 12. Sanitise: replace any remaining NaN / Inf with None
        # ------------------------------------------------------------------
        features = {
            k: (None if (v is None or (isinstance(v, float) and not np.isfinite(v))) else v)
            for k, v in features.items()
        }

        return features

    except Exception:   # noqa: BLE001
        # 13. Return None on any failure so the caller can skip cleanly
        return None
