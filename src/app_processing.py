"""Audio-processing entry points used by the local web application."""

from __future__ import annotations

import numpy as np
from scipy import signal

from src.audio import correlation_coefficient, set_noise_level
from src.dsp_core import fit_nlms_weights, nlms


def stereo_nlms(audio: np.ndarray, fs: int, primary_channel: int,
                reference_channel: int, mu: float, filter_length: int
                ) -> tuple[np.ndarray, dict[str, float]]:
    """Cancel correlated noise from one channel using another as reference."""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 2:
        raise ValueError("stereo ANC expects a samples-by-channels array")
    if not 0 <= primary_channel < audio.shape[1]:
        raise ValueError("primary channel index is outside the input")
    if not 0 <= reference_channel < audio.shape[1]:
        raise ValueError("reference channel index is outside the input")
    if primary_channel == reference_channel:
        raise ValueError("primary and reference channels must be different")

    primary = audio[:, primary_channel]
    reference = audio[:, reference_channel]
    _, enhanced, _, elapsed = nlms(
        primary, reference, mu=mu, length=filter_length
    )
    info = {
        "channel_correlation": correlation_coefficient(primary, reference),
        "adaptive_filter_time_s": elapsed,
    }
    return enhanced, info


def auto_select_nlms_parameters(
    primary: np.ndarray, reference: np.ndarray
) -> tuple[int, float, float]:
    """Choose a compact NLMS filter by held-out residual error, without clean audio."""
    primary = np.asarray(primary, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if primary.ndim != 1 or reference.ndim != 1 or primary.shape != reference.shape:
        raise ValueError("primary and reference must be aligned mono signals")
    if primary.size < 512:
        raise ValueError("at least 512 aligned samples are required for auto-selection")

    segment_length = min(8000, primary.size // 3)
    training_end = segment_length
    validation_end = min(primary.size, training_end + segment_length)
    if validation_end - training_end < 256:
        raise ValueError("recording is too short for parameter validation")

    candidate_lengths = [
        length for length in (8, 16, 32, 64, 128)
        if length <= max(8, training_end // 4)
    ]
    candidate_mus = (0.001, 0.002, 0.005, 0.01, 0.02)
    validation_signal = primary[training_end:validation_end]
    signal_power = float(np.mean(validation_signal ** 2)) + 1e-12
    trials = []

    for length in candidate_lengths:
        for mu in candidate_mus:
            weights, _ = fit_nlms_weights(
                primary[:training_end],
                reference[:training_end],
                mu=mu,
                length=length,
            )
            history_start = max(0, training_end - length + 1)
            reference_window = reference[history_start:validation_end]
            estimate = signal.lfilter(weights, [1.0], reference_window)
            validation_offset = training_end - history_start
            validation_estimate = estimate[
                validation_offset:validation_offset + validation_signal.size
            ]
            residual_power = float(
                np.mean((validation_signal - validation_estimate) ** 2)
            )
            trials.append((residual_power / signal_power, length, mu))

    best_error = min(trial[0] for trial in trials)
    near_best = [trial for trial in trials if trial[0] <= best_error * 1.01]
    selected_error, selected_length, selected_mu = min(
        near_best, key=lambda trial: (trial[1], trial[2])
    )
    return selected_length, selected_mu, selected_error


def build_controlled_anc_input(
    speech: np.ndarray, noise: np.ndarray, target_snr_db: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Create clean speech, a scaled noise reference, and their primary mixture."""
    speech = np.asarray(speech, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if speech.ndim != 1 or noise.ndim != 1:
        raise ValueError("speech and noise inputs must be mono")
    if speech.size == 0 or noise.size == 0:
        raise ValueError("speech and noise inputs must not be empty")

    sample_count = min(speech.size, noise.size)
    speech = speech[:sample_count]
    noise = noise[:sample_count]
    scaled_noise = set_noise_level(speech, noise, target_snr_db)
    mixture = speech + scaled_noise
    peak = float(np.max(np.abs(mixture)))
    headroom_scale = min(1.0, 0.999 / peak) if peak > 0 else 1.0
    speech = speech * headroom_scale
    scaled_noise = scaled_noise * headroom_scale
    mixture = speech + scaled_noise
    return speech, scaled_noise, mixture, float(headroom_scale)


def build_simulated_anc_input(
    speech: np.ndarray, noise: np.ndarray, target_snr_db: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Create primary/reference channels with a simulated delayed noise path."""
    speech = np.asarray(speech, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if speech.ndim != 1 or noise.ndim != 1:
        raise ValueError("speech and noise inputs must be mono")
    if speech.size == 0 or noise.size == 0:
        raise ValueError("speech and noise inputs must not be empty")

    sample_count = min(speech.size, noise.size)
    speech = speech[:sample_count]
    noise = noise[:sample_count]
    primary_path = np.array([0.0, 0.75, 0.18, -0.08, 0.04])
    primary_noise = signal.lfilter(primary_path, [1.0], noise)
    scaled_primary_noise = set_noise_level(
        speech, primary_noise, target_snr_db
    )
    reference_gain = (
        float(np.sqrt(np.mean(scaled_primary_noise ** 2)))
        / float(np.sqrt(np.mean(primary_noise ** 2)))
    )
    reference = noise * reference_gain
    mixture = speech + scaled_primary_noise

    peak = max(
        float(np.max(np.abs(mixture))),
        float(np.max(np.abs(reference))),
    )
    headroom_scale = min(1.0, 0.999 / peak) if peak > 0 else 1.0
    speech = speech * headroom_scale
    reference = reference * headroom_scale
    mixture = mixture * headroom_scale
    return speech, reference, mixture, {
        "target_input_snr_db": float(target_snr_db),
        "reference_gain": reference_gain,
        "common_headroom_scale": float(headroom_scale),
        "primary_path_taps": float(primary_path.size),
    }


def build_correlated_anc_input(
    speech: np.ndarray,
    primary_noise: np.ndarray,
    reference_noise: np.ndarray,
    target_snr_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Build an ANC mixture from separate, aligned primary/reference noise files."""
    speech = np.asarray(speech, dtype=np.float64)
    primary_noise = np.asarray(primary_noise, dtype=np.float64)
    reference_noise = np.asarray(reference_noise, dtype=np.float64)
    if speech.ndim != 1 or primary_noise.ndim != 1 or reference_noise.ndim != 1:
        raise ValueError("speech and noise inputs must be mono")
    if speech.size == 0 or primary_noise.size == 0 or reference_noise.size == 0:
        raise ValueError("speech and noise inputs must not be empty")
    if (
        not np.all(np.isfinite(speech))
        or not np.all(np.isfinite(primary_noise))
        or not np.all(np.isfinite(reference_noise))
    ):
        raise ValueError("speech and noise inputs must contain only finite samples")

    sample_count = min(speech.size, primary_noise.size, reference_noise.size)
    speech = speech[:sample_count]
    primary_noise = primary_noise[:sample_count]
    reference_noise = reference_noise[:sample_count]
    if float(np.sqrt(np.mean(reference_noise ** 2))) == 0:
        raise ValueError("reference noise has no energy")

    scaled_primary_noise = set_noise_level(speech, primary_noise, target_snr_db)
    noise_gain = (
        float(np.sqrt(np.mean(scaled_primary_noise ** 2)))
        / float(np.sqrt(np.mean(primary_noise ** 2)))
    )
    reference = reference_noise * noise_gain
    mixture = speech + scaled_primary_noise
    peak = max(
        float(np.max(np.abs(mixture))),
        float(np.max(np.abs(reference))),
    )
    headroom_scale = min(1.0, 0.999 / peak) if peak > 0 else 1.0
    speech = speech * headroom_scale
    reference = reference * headroom_scale
    mixture = mixture * headroom_scale
    return speech, reference, mixture, {
        "target_input_snr_db": float(target_snr_db),
        "reference_gain": noise_gain,
        "common_headroom_scale": headroom_scale,
    }


def cancel_controlled_mix(mixture: np.ndarray, noise_reference: np.ndarray,
                          fs: int, target_snr_db: float,
                          calibration_seconds: float
                          ) -> tuple[np.ndarray, dict[str, float]]:
    """Calibrate NLMS on a known noise-only reference and cancel that noise."""
    mixture = np.asarray(mixture, dtype=np.float64)
    noise_reference = np.asarray(noise_reference, dtype=np.float64)
    if mixture.ndim != 1 or noise_reference.ndim != 1:
        raise ValueError("mixture and noise reference must be mono")
    if mixture.size == 0 or mixture.shape != noise_reference.shape or fs <= 0:
        raise ValueError("mixture and reference must be non-empty, aligned, and have a valid rate")
    calibration_count = int(calibration_seconds * fs)
    if calibration_count < 8 or calibration_count > mixture.size:
        raise ValueError("calibration duration must fit within the input signals")
    calibration_reference = noise_reference[:calibration_count]
    weights, training_time = fit_nlms_weights(
        calibration_reference,
        calibration_reference,
        mu=0.05,
        length=1,
        epsilon=1e-3,
    )
    estimate = signal.lfilter(weights, [1.0], noise_reference)
    enhanced = mixture - estimate
    return enhanced, {
        "target_input_snr_db": float(target_snr_db),
        "calibrated_gain": float(weights[0]),
        "calibration_duration_s": float(calibration_count / fs),
        "calibration_time_s": float(training_time),
    }


def build_and_cancel_test_mix(speech: np.ndarray, noise: np.ndarray, fs: int,
                              target_snr_db: float,
                              calibration_seconds: float
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Build a reproducible mix and cancel its known, matching noise reference."""
    if fs <= 0:
        raise ValueError("sample rate must be positive")
    clean, scaled_noise, mixture, headroom_scale = build_controlled_anc_input(
        speech, noise, target_snr_db
    )
    enhanced, metrics = cancel_controlled_mix(
        mixture, scaled_noise, fs, target_snr_db, calibration_seconds
    )
    metrics["common_headroom_scale"] = headroom_scale
    return clean, mixture, enhanced, metrics
