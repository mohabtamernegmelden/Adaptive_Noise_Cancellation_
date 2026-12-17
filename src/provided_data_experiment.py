"""Run an explicitly controlled NLMS ANC test with the supplied recordings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

from src.app_processing import build_and_cancel_test_mix
from src.audio import mse, snr


def _read_mono(path: Path) -> tuple[np.ndarray, int]:
    values, sample_rate = sf.read(path, dtype="float64", always_2d=False)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2:
        values = np.mean(values, axis=1)
    return values, sample_rate


def _align_signals(*signals: np.ndarray) -> list[np.ndarray]:
    length = min(values.size for values in signals)
    return [values[:length] for values in signals]


def run_experiment(project_dir: Path | None = None) -> dict:
    root = project_dir or Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    output_dir = root / "results" / "user_audio"
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_path = data_dir / "1000_clean.wav"
    reference_path = data_dir / "1000_noise.wav"
    actual_noisy_path = data_dir / "1-noise_speech.wav"
    for path in (clean_path, reference_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required ANC input is missing: {path}")

    clean, sample_rate = _read_mono(clean_path)
    reference, reference_rate = _read_mono(reference_path)
    if sample_rate != reference_rate:
        raise ValueError("Clean speech and noise reference must use the same sample rate")
    clean, reference = _align_signals(clean, reference)
    if clean.size == 0:
        raise ValueError("Clean speech and noise reference must not be empty")

    clean, mixed, cancelled, metrics = build_and_cancel_test_mix(
        clean,
        reference,
        sample_rate,
        target_snr_db=5.0,
        calibration_seconds=0.5,
    )
    mixture_path = output_dir / "1000_anc_controlled_mix.wav"
    output_path = output_dir / "1000_anc_nlms.wav"
    stereo_input_path = output_dir / "1000_anc_stereo_input.wav"
    sf.write(mixture_path, mixed, sample_rate)
    sf.write(output_path, cancelled, sample_rate)
    stereo_input = np.column_stack((mixed, mixed - clean))
    sf.write(stereo_input_path, stereo_input, sample_rate)

    # The supplied noisy-speech recording is kept out of the ANC demonstration:
    # the separate reference must be coherent with its noise for cancellation.
    actual_recording = None
    coherence_mean = None
    if actual_noisy_path.is_file():
        actual_noisy, actual_rate = _read_mono(actual_noisy_path)
        if actual_rate == sample_rate:
            clean_aligned, actual_noisy = _align_signals(clean, actual_noisy)
            actual_recording = {
                "path": str(actual_noisy_path),
                "used_for_cancellation": False,
                "reason": (
                    "The 1000_noise.wav synthetic reference is not known to be "
                    "correlated with the noise in this separate recording."
                ),
            }
            residual = actual_noisy - clean_aligned
            segment = min(4096, max(256, residual.size // 4))
            _, coherence = signal.coherence(
                residual, reference[:residual.size], fs=sample_rate,
                nperseg=segment,
            )
            coherence_mean = float(np.mean(coherence))
        else:
            actual_recording = {
                "path": str(actual_noisy_path),
                "used_for_cancellation": False,
                "reason": "Its sample rate differs from the clean/reference inputs.",
            }

    input_snr = snr(clean, mixed)
    output_snr = snr(clean, cancelled)
    output_mse = mse(clean, cancelled)
    precision_limited = output_mse <= (
        np.finfo(np.float64).eps ** 2 * max(1.0, float(np.mean(clean ** 2)))
    )
    summary = {
        "experiment": "controlled_known_reference_nlms_anc",
        "sample_rate_hz": sample_rate,
        "duration_s": clean.size / sample_rate,
        "target_input_snr_db": 5.0,
        "measured_input_snr_db": input_snr,
        "measured_output_snr_db": (
            None if precision_limited else (
                output_snr if np.isfinite(output_snr) else None
            )
        ),
        "output_snr_interpretation": (
            "Precision-limited residual; numeric SNR is not meaningful."
            if precision_limited else "Measured against the supplied clean signal."
        ),
        "mse": output_mse,
        "anc_metrics": metrics,
        "clean_input": str(clean_path),
        "noise_reference": str(reference_path),
        "controlled_mixture": str(mixture_path),
        "nlms_output": str(output_path),
        "stereo_anc_input": str(stereo_input_path),
        "actual_noisy_recording": actual_recording,
        "actual_recording_residual_reference_mean_coherence": coherence_mean,
        "caveat": (
            "This is an idealized controlled ANC demonstration: the mixture is "
            "created from the clean speech plus the supplied noise, and that "
            "same noise is used as the reference. It does not claim to cancel "
            "the separately recorded 1-noise_speech.wav."
        ),
    }
    (output_dir / "1000_anc_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    pd.DataFrame([{
        "Method": "NLMS adaptive noise cancellation",
        "Input SNR (dB)": input_snr,
        "Output SNR (dB)": (
            "Precision-limited (not meaningful)"
            if precision_limited else (
                output_snr if np.isfinite(output_snr) else "Infinity"
            )
        ),
        "MSE": summary["mse"],
    }]).to_csv(output_dir / "1000_anc_metrics.csv", index=False)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    run_experiment()
