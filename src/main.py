"""Run the complete adaptive noise cancellation experiment."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

from src.audio import (
    butterworth_bandpass,
    correlation_coefficient,
    correlation_diagnostics,
    input_snr,
    magnitude_squared_coherence,
    mse,
    normalize,
    rms,
    set_noise_level,
    snr,
)
from src.dsp_core import fit_nlms_weights, lms, nlms, scratch_fir


def synthetic_speech(fs: int, duration: float = 4.0, seed: int = 42) -> np.ndarray:
    """Create a reproducible speech-like test signal."""
    rng = np.random.default_rng(seed)
    time_axis = np.arange(int(duration * fs), dtype=np.float64) / fs
    signal_data = np.zeros_like(time_axis)
    for fundamental, amplitude in [(110, 0.20), (140, 0.13), (180, 0.09), (220, 0.07)]:
        signal_data += amplitude * np.sin(2 * np.pi * fundamental * time_axis)
    signal_data += 0.04 * np.sin(2 * np.pi * 420 * time_axis)
    signal_data += 0.02 * rng.standard_normal(time_axis.size)

    envelope = np.zeros_like(time_axis)
    syllable_length = int(0.18 * fs)
    pause_length = int(0.09 * fs)
    position = 0
    active = True
    while position < time_axis.size:
        length = syllable_length if active else pause_length
        envelope[position:min(position + length, time_axis.size)] = 1.0
        active = not active
        position += length
    return normalize(signal_data * envelope)


def colored_noise(n: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n)
    b = np.array([0.20, -0.12, 0.08, 0.05])
    return signal.lfilter(b, [1.0, -0.72, 0.26], white)


def load_real_dataset(project_dir: Path, fs: int = 8000) -> dict[str, np.ndarray | str | float]:
    """Load NOIZEUS clean speech with synchronized DEMAND multichannel noise."""
    if fs <= 0:
        raise ValueError("target sample rate must be positive")
    clean_directory = project_dir / "data" / "noizeus_clean" / "clean"
    noise_directory = project_dir / "data" / "demand_dliving" / "DLIVING"
    clean_files = sorted(clean_directory.glob("*.wav"))
    if not clean_files:
        raise FileNotFoundError(f"No NOIZEUS clean WAV files found in {clean_directory}")

    primary_path = noise_directory / "ch08.wav"
    reference_path = noise_directory / "ch04.wav"
    if not primary_path.is_file() or not reference_path.is_file():
        raise FileNotFoundError(
            "DEMAND DLIVING channels ch08.wav and ch04.wav are required"
        )

    clean, clean_fs = sf.read(clean_files[0], dtype="float64", always_2d=False)
    clean = np.asarray(clean, dtype=np.float64)
    if clean.ndim == 2:
        clean = np.mean(clean, axis=1)
    if clean.ndim != 1 or clean.size == 0:
        raise ValueError("NOIZEUS clean speech must be a non-empty mono recording")
    if clean_fs <= 0 or not np.all(np.isfinite(clean)):
        raise ValueError("NOIZEUS clean speech has an invalid rate or non-finite samples")
    if clean_fs != fs:
        clean = signal.resample_poly(clean, fs, clean_fs)

    primary_noise, primary_fs = sf.read(primary_path, dtype="float64", always_2d=False)
    reference_noise, reference_fs = sf.read(reference_path, dtype="float64", always_2d=False)
    primary_noise = np.asarray(primary_noise, dtype=np.float64)
    reference_noise = np.asarray(reference_noise, dtype=np.float64)
    if primary_fs <= 0 or reference_fs <= 0 or primary_fs != reference_fs:
        raise ValueError("DEMAND primary and reference channels must share a valid sample rate")
    if (
        primary_noise.ndim != 1
        or reference_noise.ndim != 1
        or primary_noise.shape != reference_noise.shape
        or primary_noise.size == 0
    ):
        raise ValueError(
            "DEMAND primary and reference channels must be non-empty, "
            "mono, and sample-aligned"
        )
    if (
        not np.all(np.isfinite(primary_noise))
        or not np.all(np.isfinite(reference_noise))
    ):
        raise ValueError("DEMAND channels contain non-finite samples")
    if primary_fs != fs:
        primary_noise = signal.resample_poly(primary_noise, fs, primary_fs)
        reference_noise = signal.resample_poly(reference_noise, fs, reference_fs)

    train_end = 30 * fs
    test_start = 60 * fs
    test_end = test_start + clean.size
    if min(primary_noise.size, reference_noise.size) < test_end:
        raise ValueError("DEMAND recording is too short for calibration and test segments")

    clean = normalize(clean)
    training_primary = primary_noise[:train_end]
    training_reference = reference_noise[:train_end]
    primary_noise = primary_noise[test_start:test_end]
    reference_noise = reference_noise[test_start:test_end]
    if primary_noise.size != clean.size or reference_noise.size != clean.size:
        raise ValueError("Selected DEMAND test segment does not align with clean speech")

    channel_correlation = correlation_coefficient(primary_noise, reference_noise)
    return {
        "clean": clean,
        "primary_noise": primary_noise,
        "reference_noise": reference_noise,
        "training_primary_noise": training_primary,
        "training_reference_noise": training_reference,
        "clean_file": str(clean_files[0]),
        "primary_file": str(primary_path),
        "reference_file": str(reference_path),
        "channel_correlation": channel_correlation,
        "dataset_mode": "NOIZEUS_clean_AND_DEMAND_DLIVING",
        "training_interval_s": [0, 30],
        "test_interval_s": [60, 60 + clean.size / fs],
    }


def moving_mse(errors: np.ndarray, block: int = 128) -> np.ndarray:
    square = errors * errors
    kernel = np.ones(block, dtype=np.float64) / block
    return np.convolve(square, kernel, mode="same")


def residual_rms(clean: np.ndarray, output: np.ndarray) -> float:
    """Measure output-minus-clean RMS, including any speech distortion."""
    return rms(np.asarray(output, dtype=np.float64) - np.asarray(clean, dtype=np.float64))


def run_parameter_sweep(
    clean: np.ndarray,
    primary_noise: np.ndarray,
    reference_noise: np.ndarray,
    fs: int,
    tables_dir: Path,
    plot_dir: Path,
) -> pd.DataFrame:
    """Evaluate LMS/NLMS across input SNR, step size, and filter length."""
    filter_lengths = (64, 128, 256)
    step_sizes = {
        "LMS": (0.001, 0.003, 0.01),
        "NLMS": (0.005, 0.02, 0.1),
    }
    rows = []

    for target_snr_db in (0.0, 5.0, 10.0):
        scaled_noise = set_noise_level(clean, primary_noise, target_snr_db)
        noisy = clean + scaled_noise
        scale = rms(scaled_noise) / rms(primary_noise)
        reference = reference_noise * scale
        measured_input_snr = snr(clean, noisy)

        for method, method_step_sizes in step_sizes.items():
            for length in filter_lengths:
                for mu in method_step_sizes:
                    if method == "LMS":
                        _, output, error_power, elapsed = lms(
                            noisy, reference, mu, length
                        )
                    else:
                        _, output, error_power, elapsed = nlms(
                            noisy, reference, mu, length
                        )
                    convergence_window = max(1, output.size // 5)
                    initial_power = float(np.mean(error_power[:convergence_window]))
                    final_power = float(np.mean(error_power[-convergence_window:]))
                    rows.append({
                        "Method": method,
                        "Target Input SNR (dB)": target_snr_db,
                        "Measured Input SNR (dB)": measured_input_snr,
                        "Duration (s)": clean.size / fs,
                        "Filter Length (taps)": length,
                        "Step Size": mu,
                        "Output SNR (dB)": snr(clean, output),
                        "SNR Improvement (dB)": snr(clean, output) - measured_input_snr,
                        "Residual Noise RMS (FS)": residual_rms(clean, output),
                        "MSE": mse(clean, output),
                        "Convergence Final/Initial MSE": (
                            final_power / max(initial_power, 1e-12)
                        ),
                        "Execution Time (s)": elapsed,
                    })

    sweep = pd.DataFrame(rows)
    sweep.to_csv(tables_dir / "parameter_sweep.csv", index=False)
    for target_snr_db in (0.0, 5.0, 10.0):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        for ax, method in zip(axes, ("LMS", "NLMS")):
            method_data = sweep[
                (sweep["Method"] == method)
                & (sweep["Target Input SNR (dB)"] == target_snr_db)
            ]
            pivot = method_data.pivot(
                index="Filter Length (taps)",
                columns="Step Size",
                values="Output SNR (dB)",
            )
            image = ax.imshow(pivot.values, aspect="auto", origin="lower", cmap="viridis")
            ax.set_xticks(np.arange(len(pivot.columns)), [f"{value:g}" for value in pivot.columns])
            ax.set_yticks(np.arange(len(pivot.index)), [str(value) for value in pivot.index])
            ax.set_title(f"{method} at {target_snr_db:g} dB Input SNR")
            ax.set_xlabel("Step size (unitless)")
            ax.set_ylabel("Adaptive filter length (taps)")
            fig.colorbar(image, ax=ax, label="Output SNR (dB)")
        fig.savefig(plot_dir / f"10_parameter_sweep_{int(target_snr_db)}db.png", dpi=160)
        plt.close(fig)
    return sweep


def plot_spectral_before_after(
    plot_dir: Path,
    noisy: np.ndarray,
    outputs: dict[str, np.ndarray],
    fs: int,
) -> None:
    """Plot one-sided amplitude spectra for the input and ANC outputs."""
    window = np.hanning(noisy.size)
    normalization = max(float(np.sum(window) / 2), 1e-12)
    frequencies = np.fft.rfftfreq(noisy.size, d=1.0 / fs)
    fig, axis = plt.subplots(figsize=(12, 5), constrained_layout=True)
    for label, values in [("Noisy input", noisy), *outputs.items()]:
        magnitude = np.abs(np.fft.rfft(values * window)) / normalization
        axis.plot(
            frequencies,
            20 * np.log10(np.maximum(magnitude, 1e-12)),
            label=label,
            linewidth=1.0,
        )
    axis.set_title("One-Sided Amplitude Spectrum Before and After ANC")
    axis.set_xlabel("Frequency (Hz)")
    axis.set_ylabel("Amplitude (dBFS)")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.savefig(plot_dir / "10_spectral_before_after.png", dpi=160)
    plt.close(fig)


def save_waveforms(directory: Path, clean: np.ndarray, noisy: np.ndarray,
                   outputs: dict[str, np.ndarray], fs: int) -> None:
    sf.write(directory / "clean_noizeus.wav", clean, fs)
    sf.write(directory / "noisy_noizeus_demand.wav", noisy, fs)
    for name, values in outputs.items():
        sf.write(directory / f"{name}.wav", values, fs)


def make_plots(output_dir: Path, clean: np.ndarray, noise: np.ndarray,
               noisy: np.ndarray, y_lms: np.ndarray, e_lms: np.ndarray,
               y_nlms: np.ndarray, e_nlms: np.ndarray,
               calibrated_output: np.ndarray, mse_lms: np.ndarray,
               mse_nlms: np.ndarray, sos: np.ndarray, fs: int,
               performance: pd.DataFrame) -> None:
    time_axis = np.arange(clean.size) / fs

    def configure(ax, title, xlabel, ylabel):
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), constrained_layout=True)
    axes[0].plot(time_axis, clean)
    configure(axes[0], "NOIZEUS Clean Speech", "Time (s)", "Amplitude (FS)")
    axes[1].plot(time_axis, noise)
    configure(axes[1], "Environmental Noise", "Time (s)", "Amplitude (FS)")
    axes[2].plot(time_axis, noisy)
    configure(axes[2], "Speech + DEMAND Noise", "Time (s)", "Amplitude (FS)")
    fig.savefig(output_dir / "01_waveforms.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    for ax, values, title in [
        (axes[0], clean, "Clean Speech FFT"),
        (axes[1], noisy, "Noisy Speech FFT"),
    ]:
        bins = np.fft.rfft(values * np.hanning(values.size))
        frequencies = np.fft.rfftfreq(values.size, 1 / fs)
        ax.plot(frequencies, 20 * np.log10(np.abs(bins) + 1e-12))
        configure(ax, title, "Frequency (Hz)", "Magnitude (dB)")
    fig.savefig(output_dir / "02_fft_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    _, _, _, image = ax.specgram(
        noise, NFFT=256, Fs=fs, noverlap=128, cmap="viridis"
    )
    configure(ax, "Environmental Noise Spectrogram", "Time (s)", "Frequency (Hz)")
    fig.colorbar(image, ax=ax, label="Power spectral density (dB/Hz)")
    fig.savefig(output_dir / "03_noise_spectrogram.png", dpi=160)
    plt.close(fig)

    w, h = signal.sosfreqz(sos, worN=4096, fs=fs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    axes[0].plot(w, 20 * np.log10(np.abs(h) + 1e-12))
    configure(axes[0], "Butterworth Magnitude Response", "Frequency (Hz)", "Magnitude (dB)")
    axes[1].plot(w, np.unwrap(np.angle(h)))
    configure(axes[1], "Butterworth Phase Response", "Frequency (Hz)", "Phase (rad)")
    fig.savefig(output_dir / "04_butterworth_response.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    zeros, poles, _ = signal.sos2zpk(sos)
    unit_circle = np.exp(1j * np.linspace(0, 2 * np.pi, 1000))
    ax.plot(unit_circle.real, unit_circle.imag, "k--", label="Unit circle")
    ax.scatter(poles.real, poles.imag, marker="x", s=80, label="Poles", zorder=4)
    ax.scatter(
        zeros.real,
        zeros.imag,
        marker="o",
        s=180,
        facecolors="none",
        edgecolors="red",
        linewidths=2,
        label="Zeros",
        zorder=5,
    )
    ax.set_aspect("equal")
    ax.set_title("Butterworth Pole-Zero Plot")
    ax.set_xlabel("Real part (unitless)")
    ax.set_ylabel("Imaginary part (unitless)")
    ax.grid(True)
    ax.legend()
    fig.savefig(output_dir / "05_pole_zero.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)
    for ax, values, title in [
        (axes[0], e_lms, "LMS Enhanced Output"),
        (axes[1], e_nlms, "NLMS Enhanced Output"),
        (axes[2], calibrated_output, "Noise-Calibrated NLMS Output"),
    ]:
        ax.plot(time_axis, values)
        configure(ax, title, "Time (s)", "Amplitude (FS)")
    fig.savefig(output_dir / "06_adaptive_outputs.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    for ax, estimate, title in [
        (axes[0], y_lms, "LMS Estimated Noise"),
        (axes[1], y_nlms, "NLMS Estimated Noise"),
    ]:
        ax.plot(time_axis, noise, alpha=0.65, label="Primary noise")
        ax.plot(time_axis, estimate, alpha=0.8, label="Adaptive estimate")
        configure(ax, title, "Time (s)", "Amplitude (FS)")
        ax.legend()
    fig.savefig(output_dir / "10_noise_estimates.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    axes[0].plot(time_axis, 10 * np.log10(mse_lms + 1e-12))
    configure(
        axes[0],
        "LMS Instantaneous Error Power",
        "Time (s)",
        "Error power (dB re FS^2)",
    )
    axes[1].plot(time_axis, 10 * np.log10(mse_nlms + 1e-12))
    configure(
        axes[1],
        "NLMS Instantaneous Error Power",
        "Time (s)",
        "Error power (dB re FS^2)",
    )
    fig.savefig(output_dir / "07_convergence.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    for ax, values, title in [
        (axes[0], e_lms, "LMS Output Spectrogram"),
        (axes[1], e_nlms, "NLMS Output Spectrogram"),
    ]:
        _, _, _, image = ax.specgram(
            values, NFFT=256, Fs=fs, noverlap=128, cmap="viridis"
        )
        configure(ax, title, "Time (s)", "Frequency (Hz)")
        fig.colorbar(image, ax=ax, label="Power spectral density (dB/Hz)")
    fig.savefig(output_dir / "08_output_spectrograms.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    axes[0].bar(performance["Method"], performance["Output SNR (dB)"])
    configure(axes[0], "Method Output SNR", "Method", "Output SNR (dB)")
    axes[1].bar(performance["Method"], performance["MSE"])
    configure(axes[1], "Method MSE", "Method", "MSE (FS^2)")
    fig.savefig(output_dir / "09_performance_comparison.png", dpi=160)
    plt.close(fig)


def run_experiment() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    output_dir = project_dir / "results"
    plot_dir = output_dir / "plots"
    audio_dir = output_dir / "audio"
    tables_dir = output_dir / "tables"
    for directory in [plot_dir, audio_dir, tables_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    fs = 8000
    real_data = load_real_dataset(project_dir, fs)
    clean = real_data["clean"]
    primary_noise = real_data["primary_noise"]
    reference = real_data["reference_noise"]
    scaled_noise = set_noise_level(clean, primary_noise, snr_db=5.0)
    noisy = clean + scaled_noise
    noise_scale = rms(scaled_noise) / rms(primary_noise)
    reference_scaled = reference * noise_scale

    input_diagnostics = correlation_diagnostics(
        scaled_noise,
        reference_scaled,
        fs,
        max_lag_samples=64,
    )
    correlation = float(input_diagnostics["zero_lag_correlation"])
    coherence_frequencies, coherence = magnitude_squared_coherence(
        scaled_noise, reference_scaled, fs
    )

    no_processing_start = time.perf_counter()
    no_processing_output = noisy.copy()
    no_processing_time = time.perf_counter() - no_processing_start
    butter_start = time.perf_counter()
    butter_output, sos = butterworth_bandpass(noisy, fs, 8, 80, 3800)
    butter_time = time.perf_counter() - butter_start
    y_lms, e_lms, mse_lms, lms_time = lms(noisy, reference_scaled, 0.003, 256)
    y_nlms, e_nlms, mse_nlms, nlms_time = nlms(noisy, reference_scaled, 0.02, 256, 1e-8)

    calibrated_start = time.perf_counter()
    calibration_weights, _ = fit_nlms_weights(
        real_data["training_primary_noise"],
        real_data["training_reference_noise"],
        mu=0.02,
        length=64,
    )
    calibrated_estimate = signal.lfilter(
        calibration_weights, [1.0], reference_scaled
    )
    calibrated_output = noisy - calibrated_estimate
    calibrated_time = time.perf_counter() - calibrated_start
    input_db = input_snr(clean, noisy)
    noise_estimates = {
        "LMS": y_lms,
        "NLMS": y_nlms,
        "Calibrated NLMS": calibrated_estimate,
    }
    convergence_ratios = {}
    for name, error_power in (("LMS", mse_lms), ("NLMS", mse_nlms)):
        window = max(1, error_power.size // 5)
        initial_power = float(np.mean(error_power[:window]))
        final_power = float(np.mean(error_power[-window:]))
        convergence_ratios[name] = final_power / max(initial_power, 1e-12)

    methods = {
        "No processing": no_processing_output,
        "Butterworth": butter_output,
        "LMS": e_lms,
        "NLMS": e_nlms,
        "Calibrated NLMS": calibrated_output,
    }
    rows = []
    for name, output in methods.items():
        output_db = snr(clean, output)
        improvement = output_db - input_db
        noise_estimate = noise_estimates.get(name)
        rows.append({
            "Method": name,
            "Input SNR (dB)": round(input_db, 3),
            "Output SNR (dB)": round(output_db, 3),
            "SNR Improvement (dB)": round(improvement, 3),
            "MSE": mse(clean, output),
            "Residual Noise RMS (FS)": residual_rms(clean, output),
            "Noise Estimation Error RMS (FS)": (
                rms(scaled_noise - noise_estimate)
                if noise_estimate is not None else None
            ),
            "Convergence Final/Initial MSE": convergence_ratios.get(name),
            "Execution Time (s)": (
                lms_time if name == "LMS"
                else nlms_time if name == "NLMS"
                else calibrated_time if name == "Calibrated NLMS"
                else butter_time if name == "Butterworth"
                else no_processing_time
            ),
        })
    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "performance.csv", index=False)
    sweep = run_parameter_sweep(
        clean, primary_noise, reference, fs, tables_dir, plot_dir
    )
    pd.DataFrame({
        "Frequency (Hz)": coherence_frequencies,
        "Magnitude-Squared Coherence": coherence,
    }).to_csv(tables_dir / "reference_coherence.csv", index=False)

    kernel = np.array([1.0, 0.0, -0.5, 0.25])
    scratch = scratch_fir(clean, kernel)
    scipy_verification = signal.convolve(clean, kernel, mode="full")
    fir_verification = {
        "Maximum Absolute Error": float(np.max(np.abs(scratch - scipy_verification))),
        "Mean Absolute Error": float(np.mean(np.abs(scratch - scipy_verification))),
    }

    save_waveforms(
        audio_dir,
        clean,
        noisy,
        {
            "butterworth": butter_output,
            "lms": e_lms,
            "nlms": e_nlms,
            "nlms_calibrated": calibrated_output,
            "lms_noise_estimate": y_lms,
            "nlms_noise_estimate": y_nlms,
            "calibrated_noise_estimate": calibrated_estimate,
        },
        fs,
    )
    make_plots(
        plot_dir, clean, scaled_noise, noisy, y_lms, e_lms,
        y_nlms, e_nlms, calibrated_output, mse_lms, mse_nlms, sos, fs, table,
    )
    plot_spectral_before_after(
        plot_dir,
        noisy,
        {
            "LMS output": e_lms,
            "NLMS output": e_nlms,
            "Noise-calibrated NLMS": calibrated_output,
        },
        fs,
    )

    summary = {
        "sampling_frequency_hz": fs,
        "sampling_frequency_justification": (
            "NOIZEUS speech is natively sampled at 8 kHz; the 4 kHz Nyquist "
            "frequency covers the dataset's speech band through 3.8 kHz. "
            "DEMAND audio is anti-aliased and resampled from 16 kHz."
        ),
        "duration_s": clean.size / fs,
        "correlation_primary_reference": correlation,
        "input_diagnostics": {
            "sample_rate_hz": fs,
            "sample_count": int(clean.size),
            "duration_s": clean.size / fs,
            "primary_noise_rms_fs": input_diagnostics["signal_a_rms"],
            "reference_noise_rms_fs": input_diagnostics["signal_b_rms"],
            "primary_noise_peak_fs": float(np.max(np.abs(scaled_noise))),
            "reference_noise_peak_fs": float(np.max(np.abs(reference_scaled))),
            "primary_mixture_peak_fs": float(np.max(np.abs(noisy))),
            "below_full_scale": bool(
                max(
                    float(np.max(np.abs(noisy))),
                    float(np.max(np.abs(reference_scaled))),
                ) < 1.0
            ),
            "zero_lag_correlation": input_diagnostics["zero_lag_correlation"],
            "max_lagged_correlation": input_diagnostics[
                "max_lagged_correlation"
            ],
            "correlation_at_best_lag": input_diagnostics[
                "correlation_at_best_lag"
            ],
            "best_lag_samples": input_diagnostics["best_lag_samples"],
            "best_lag_ms": input_diagnostics["best_lag_ms"],
            "lag_convention": (
                "Positive lag means the reference signal is delayed relative "
                "to the primary-noise signal."
            ),
            "lag_search_limit_samples": 64,
            "input_snr_db": input_db,
            "reference_speech_content": (
                "DEMAND environmental-noise channel; speech is absent by "
                "dataset design."
            ),
            "alignment": (
                "Primary and reference noise use the same synchronized DEMAND "
                "recording interval; no correlation-based time shift was applied."
            ),
        },
        "mean_magnitude_squared_coherence": float(np.mean(coherence)),
        "fir_verification": fir_verification,
        "performance": (
            table.astype(object)
            .where(pd.notna(table), None)
            .to_dict(orient="records")
        ),
        "parameter_sweep": {
            "csv": str(tables_dir / "parameter_sweep.csv"),
            "input_snr_levels_db": [0.0, 5.0, 10.0],
            "lms_step_sizes": [0.001, 0.003, 0.01],
            "nlms_step_sizes": [0.005, 0.02, 0.1],
            "filter_lengths_taps": [64, 128, 256],
            "trial_count": int(len(sweep)),
        },
        "residual_rms_definition": (
            "RMS(output-clean reference), so it includes residual noise and any "
            "speech distortion."
        ),
        "designed_filter": {
            "type": "Butterworth IIR bandpass",
            "implementation": "second-order sections",
            "order": 8,
            "low_cutoff_hz": 80,
            "high_cutoff_hz": 3800,
            "sampling_frequency_hz": fs,
        },
        "configuration": {
            "random_seed": 42,
            "filter_length": 256,
            "lms_mu": 0.003,
            "nlms_mu": 0.02,
            "nlms_epsilon": 1e-8,
            "calibrated_nlms_filter_length": 64,
            "calibrated_nlms_mu": 0.02,
            "butterworth_order": 8,
            "butterworth_lowcut_hz": 80,
            "butterworth_highcut_hz": 3800,
        },
        "dataset_mode": real_data["dataset_mode"],
        "clean_source": real_data["clean_file"],
        "primary_noise_source": real_data["primary_file"],
        "reference_noise_source": real_data["reference_file"],
        "demand_channel_correlation": real_data["channel_correlation"],
        "calibration_interval_s": real_data["training_interval_s"],
        "evaluation_interval_s": real_data["test_interval_s"],
        "limitations": [
            "This run uses official NOIZEUS clean speech and DEMAND DLIVING multichannel noise.",
            "The experiment is an offline mix; it is not a physical microphone recording.",
            "NOIZEUS clean speech and DEMAND noise are separate datasets.",
            "The reference and primary noise have finite coherence, so residual noise is expected.",
            "Butterworth bandpass filtering removes out-of-band components but does not estimate correlated noise.",
            "A physical microphone experiment requires separate synchronization and calibration.",
        ],
    }
    (output_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )

    print(table.to_string(index=False))
    print("\nCorrelation:", round(correlation, 6))
    print("Mean magnitude-squared coherence:", round(float(np.mean(coherence)), 6))
    print("Scratch FIR max absolute error:", fir_verification["Maximum Absolute Error"])
    print("Scratch FIR mean absolute error:", fir_verification["Mean Absolute Error"])
    print("\nOutputs:", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive noise cancellation experiment")
    parser.parse_args()
    run_experiment()


if __name__ == "__main__":
    main()
