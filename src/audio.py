"""Signal construction, resampling, normalization, and metrics."""

from __future__ import annotations

import numpy as np
from scipy import signal


def resample_audio(x: np.ndarray, source_fs: int, target_fs: int = 8000) -> np.ndarray:
    """Resample audio with a polyphase anti-aliasing filter."""
    x = np.asarray(x, dtype=np.float64)
    if source_fs <= 0 or target_fs <= 0:
        raise ValueError("sample rates must be positive")
    if source_fs == target_fs:
        return x.copy()
    return signal.resample_poly(x, target_fs, source_fs)


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x)))


def normalize(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    maximum = np.max(np.abs(x)) if x.size else 0.0
    if maximum == 0:
        return x.copy()
    return x * (peak / maximum)


def set_noise_level(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale noise to achieve the requested signal-to-noise ratio."""
    clean = np.asarray(clean, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    clean_rms = rms(clean)
    noise_rms = rms(noise)
    if noise_rms == 0:
        raise ValueError("noise has no energy")
    target_noise_rms = clean_rms / (10 ** (snr_db / 20))
    return noise * (target_noise_rms / noise_rms)


def snr(clean: np.ndarray, estimate: np.ndarray) -> float:
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if clean.shape != estimate.shape:
        raise ValueError("arrays must have the same shape")
    noise = clean - estimate
    signal_power = float(np.sum(clean * clean))
    noise_power = float(np.sum(noise * noise))
    if noise_power == 0:
        return float("inf")
    return 10 * np.log10(signal_power / noise_power)


def input_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Calculate input SNR when clean speech is known."""
    clean = np.asarray(clean, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    return snr(clean, noisy)


def mse(clean: np.ndarray, estimate: np.ndarray) -> float:
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if clean.shape != estimate.shape:
        raise ValueError("arrays must have the same shape")
    return float(np.mean((clean - estimate) ** 2))


def correlation_coefficient(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError("arrays must have the same length")
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def correlation_diagnostics(
    signal_a: np.ndarray,
    signal_b: np.ndarray,
    fs: int,
    max_lag_samples: int = 64,
) -> dict[str, float | int]:
    """Measure RMS and normalized correlation over a bounded range of lags.

    A positive best lag means signal_b is delayed relative to signal_a.
    """
    signal_a = np.asarray(signal_a, dtype=np.float64)
    signal_b = np.asarray(signal_b, dtype=np.float64)
    if signal_a.ndim != 1 or signal_b.ndim != 1:
        raise ValueError("signals must be mono")
    if signal_a.size != signal_b.size or signal_a.size < 2:
        raise ValueError("signals must have the same length of at least two samples")
    if fs <= 0:
        raise ValueError("sample rate must be positive")
    if (
        isinstance(max_lag_samples, bool)
        or not isinstance(max_lag_samples, (int, np.integer))
        or max_lag_samples < 0
    ):
        raise ValueError("maximum lag must be a non-negative integer")
    if not np.all(np.isfinite(signal_a)) or not np.all(np.isfinite(signal_b)):
        raise ValueError("signals must contain only finite samples")

    lag_limit = min(max_lag_samples, signal_a.size - 2)

    def normalized_correlation(a: np.ndarray, b: np.ndarray) -> float:
        a = a - np.mean(a)
        b = b - np.mean(b)
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denominator <= np.finfo(np.float64).tiny:
            return 0.0
        return float(np.dot(a, b) / denominator)

    correlations: dict[int, float] = {}
    for lag in range(-lag_limit, lag_limit + 1):
        if lag > 0:
            a = signal_a[:-lag]
            b = signal_b[lag:]
        elif lag < 0:
            a = signal_a[-lag:]
            b = signal_b[:lag]
        else:
            a = signal_a
            b = signal_b
        correlations[lag] = normalized_correlation(a, b)

    best_lag = max(
        correlations,
        key=lambda lag: (abs(correlations[lag]), -abs(lag)),
    )
    best_correlation = correlations[best_lag]
    return {
        "signal_a_rms": rms(signal_a),
        "signal_b_rms": rms(signal_b),
        "zero_lag_correlation": correlations[0],
        "max_lagged_correlation": abs(best_correlation),
        "correlation_at_best_lag": best_correlation,
        "best_lag_samples": best_lag,
        "best_lag_ms": best_lag * 1000.0 / fs,
    }


def magnitude_squared_coherence(a: np.ndarray, b: np.ndarray, fs: int):
    """Compute MSC and return frequency bins and coherence values."""
    frequencies, coherence = signal.coherence(a, b, fs=fs, nperseg=256)
    return frequencies, coherence


def butterworth_bandpass(noisy: np.ndarray, fs: int, order: int,
                         lowcut: float, highcut: float):
    """Design and apply a stable Butterworth bandpass filter."""
    if not 0 < lowcut < highcut < fs / 2:
        raise ValueError("cutoffs must be inside the Nyquist interval")
    sos = signal.butter(order, [lowcut, highcut], btype="bandpass",
                        fs=fs, output="sos")
    filtered = signal.sosfilt(sos, noisy)
    return filtered, sos
