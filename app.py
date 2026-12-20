"""Local Streamlit interface for simulated ANC."""

from __future__ import annotations

import hashlib
import io

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

from src.app_processing import (
    auto_select_nlms_parameters,
    build_correlated_anc_input,
    build_simulated_anc_input,
)
from src.audio import correlation_diagnostics, resample_audio, rms, snr
from src.dsp_core import lms, nlms


TARGET_FS = 8000
SIMULATION_TARGET_SNR_DB = 5.0
LMS_STEP_SIZE = 0.003
PERFORMANCE_SNR_LEVELS_DB = (0.0, 5.0, 10.0)
PERFORMANCE_SEGMENT_SECONDS = 10
SPECTROGRAM_SECONDS = 30
FFT_SECONDS = 8
MAX_PLOT_POINTS = 50000
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_DURATION_SECONDS = 300
AUDIO_TYPES = ["wav", "flac", "ogg", "aiff", "aif"]


def wav_bytes(audio: np.ndarray, fs: int) -> bytes:
    audio = np.asarray(audio, dtype=np.float64)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.999:
        audio = audio * (0.999 / peak)
    buffer = io.BytesIO()
    sf.write(buffer, audio, fs, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def read_uploaded_audio(uploaded) -> tuple[np.ndarray, int]:
    return sf.read(
        io.BytesIO(uploaded.getvalue()), dtype="float64", always_2d=True
    )


@st.cache_data(show_spinner=False)
def recommended_nlms_parameters(
    primary: np.ndarray, reference: np.ndarray
) -> tuple[int, float, float]:
    return auto_select_nlms_parameters(primary, reference)


def signal_signature(*signals: np.ndarray) -> str:
    digest = hashlib.sha256()
    for values in signals:
        digest.update(np.ascontiguousarray(values).view(np.uint8))
    return digest.hexdigest()[:12]


def display_figure(figure: plt.Figure) -> None:
    st.pyplot(figure)
    plt.close(figure)


def plot_time_series(
    title: str,
    series: list[tuple[str, np.ndarray]],
    fs: int,
) -> None:
    sample_count = min(values.size for _, values in series)
    stride = max(1, sample_count // MAX_PLOT_POINTS)
    times = np.arange(0, sample_count, stride) / fs
    figure, axis = plt.subplots(figsize=(11, 3.5), constrained_layout=True)
    for label, values in series:
        axis.plot(times, values[:sample_count:stride], label=label, linewidth=0.9)
    axis.set(title=title, xlabel="Time (s)", ylabel="Amplitude (FS)")
    axis.grid(True, alpha=0.25)
    axis.legend()
    display_figure(figure)


def plot_spectrogram(
    title: str,
    series: list[tuple[str, np.ndarray]],
    fs: int,
) -> None:
    sample_count = min(values.size for _, values in series)
    sample_count = min(sample_count, SPECTROGRAM_SECONDS * fs)
    column_count = min(2, len(series))
    row_count = (len(series) + column_count - 1) // column_count
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(12, 4 * row_count),
        squeeze=False,
        constrained_layout=True,
    )
    for axis, (label, values) in zip(axes.flat, series):
        _, _, _, image = axis.specgram(
            values[:sample_count],
            NFFT=512,
            Fs=fs,
            noverlap=384,
            cmap="viridis",
        )
        axis.set(title=label, xlabel="Time (s)", ylabel="Frequency (Hz)")
        figure.colorbar(image, ax=axis, label="Power spectral density (dB/Hz)")
    for axis in axes.flat[len(series):]:
        axis.set_visible(False)
    figure.suptitle(f"{title} (first {sample_count / fs:g} s)")
    display_figure(figure)


def plot_fft_spectrum(
    clean: np.ndarray,
    noisy: np.ndarray,
    lms_output: np.ndarray,
    nlms_output: np.ndarray,
    fs: int,
) -> None:
    sample_count = min(
        clean.size,
        noisy.size,
        lms_output.size,
        nlms_output.size,
        FFT_SECONDS * fs,
    )
    window = np.hanning(sample_count)
    normalization = max(float(np.sum(window) / 2.0), 1e-12)
    frequencies = np.fft.rfftfreq(sample_count, d=1.0 / fs)
    figure, axis = plt.subplots(figsize=(11, 4), constrained_layout=True)
    for label, values in (
        ("Clean", clean),
        ("Noisy input", noisy),
        ("LMS output", lms_output),
        ("NLMS output", nlms_output),
    ):
        magnitude = np.abs(np.fft.rfft(values[:sample_count] * window))
        axis.plot(
            frequencies,
            20 * np.log10(np.maximum(magnitude / normalization, 1e-12)),
            label=label,
            linewidth=0.9,
        )
    axis.set(
        title=f"FFT Magnitude Spectrum (first {sample_count / fs:g} s)",
        xlabel="Frequency (Hz)",
        ylabel="Magnitude (dBFS)",
    )
    axis.grid(True, alpha=0.25)
    axis.legend()
    display_figure(figure)


def plot_convergence(
    lms_error_power: np.ndarray,
    nlms_error_power: np.ndarray,
    fs: int,
) -> None:
    figure, axis = plt.subplots(figsize=(11, 4), constrained_layout=True)
    for label, error_power in (
        ("LMS", lms_error_power),
        ("NLMS", nlms_error_power),
    ):
        block_size = max(1, fs // 100)
        usable_size = error_power.size - error_power.size % block_size
        block_power = error_power[:usable_size].reshape(-1, block_size).mean(axis=1)
        times = (np.arange(block_power.size) + 0.5) * block_size / fs
        axis.plot(
            times,
            10 * np.log10(np.maximum(block_power, 1e-12)),
            label=label,
        )
    axis.set(
        title="LMS and NLMS Convergence Curves",
        xlabel="Time (s)",
        ylabel="Error power (dB re FS^2)",
    )
    axis.grid(True, alpha=0.25)
    axis.legend()
    display_figure(figure)


def plot_snr_comparison(
    clean: np.ndarray,
    noisy: np.ndarray,
    lms_output: np.ndarray,
    nlms_output: np.ndarray,
) -> None:
    labels = ("Noisy input", "LMS output", "NLMS output")
    values = (
        snr(clean, noisy),
        snr(clean, lms_output),
        snr(clean, nlms_output),
    )
    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    bars = axis.bar(labels, values, color=("#888888", "#4C78A8", "#F58518"))
    axis.set(
        title="Output SNR Comparison",
        xlabel="Signal",
        ylabel="SNR (dB)",
    )
    axis.grid(True, axis="y", alpha=0.25)
    axis.bar_label(bars, fmt="%.2f dB")
    display_figure(figure)


def plot_performance_vs_input_snr(
    clean: np.ndarray,
    source_noise: np.ndarray,
    fs: int,
    filter_length: int,
    nlms_mu: float,
    reference_noise: np.ndarray | None = None,
) -> None:
    sample_count = min(
        clean.size,
        source_noise.size,
        reference_noise.size if reference_noise is not None else source_noise.size,
        PERFORMANCE_SEGMENT_SECONDS * fs,
    )
    sweep_clean = clean[:sample_count]
    sweep_noise = source_noise[:sample_count]
    sweep_reference_noise = (
        reference_noise[:sample_count] if reference_noise is not None else None
    )
    lms_snr_values = []
    nlms_snr_values = []

    for target_snr_db in PERFORMANCE_SNR_LEVELS_DB:
        if sweep_reference_noise is None:
            trial_clean, reference, mixture, _ = build_simulated_anc_input(
                sweep_clean,
                sweep_noise,
                target_snr_db,
            )
        else:
            trial_clean, reference, mixture, _ = build_correlated_anc_input(
                sweep_clean,
                sweep_noise,
                sweep_reference_noise,
                target_snr_db,
            )
        _, lms_output, _, _ = lms(
            mixture,
            reference,
            mu=LMS_STEP_SIZE,
            length=filter_length,
        )
        _, nlms_output, _, _ = nlms(
            mixture,
            reference,
            mu=nlms_mu,
            length=filter_length,
        )
        lms_snr_values.append(snr(trial_clean, lms_output))
        nlms_snr_values.append(snr(trial_clean, nlms_output))

    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    axis.plot(
        PERFORMANCE_SNR_LEVELS_DB,
        PERFORMANCE_SNR_LEVELS_DB,
        "k--",
        label="No processing",
    )
    axis.plot(
        PERFORMANCE_SNR_LEVELS_DB,
        lms_snr_values,
        "o-",
        label=f"LMS (mu={LMS_STEP_SIZE:g})",
    )
    axis.plot(
        PERFORMANCE_SNR_LEVELS_DB,
        nlms_snr_values,
        "o-",
        label=f"NLMS (mu={nlms_mu:g})",
    )
    axis.set(
        title=(
            f"Performance vs. Input SNR "
            f"(first {sample_count / fs:g} s)"
        ),
        xlabel="Input SNR (dB)",
        ylabel="Output SNR (dB)",
    )
    axis.set_xticks(PERFORMANCE_SNR_LEVELS_DB)
    axis.grid(True, alpha=0.25)
    axis.legend()
    display_figure(figure)


def render_anc_graphs(
    clean: np.ndarray,
    noisy: np.ndarray,
    reference: np.ndarray,
    primary_noise: np.ndarray,
    lms_output: np.ndarray,
    nlms_output: np.ndarray,
    lms_estimate: np.ndarray,
    nlms_estimate: np.ndarray,
    lms_error_power: np.ndarray,
    nlms_error_power: np.ndarray,
    fs: int,
    source_noise: np.ndarray,
    filter_length: int,
    nlms_mu: float,
    paired_reference_noise: np.ndarray | None = None,
) -> None:
    plot_time_series(
        "1. Clean Speech vs. Noisy Speech — Time Domain",
        [("Clean speech", clean), ("Noisy speech", noisy)],
        fs,
    )
    plot_time_series(
        "2. Reference Noise vs. Actual Primary Noise",
        [("Reference noise", reference), ("Actual primary noise", primary_noise)],
        fs,
    )
    plot_spectrogram("3. Input Signal Spectrogram", [("Noisy input", noisy)], fs)
    plot_time_series(
        "4. LMS Output — Time Domain",
        [("LMS output", lms_output)],
        fs,
    )
    plot_time_series(
        "5. NLMS Output — Time Domain",
        [("NLMS output", nlms_output)],
        fs,
    )
    plot_time_series(
        "6. Clean vs. Noisy vs. LMS vs. NLMS",
        [
            ("Clean speech", clean),
            ("Noisy input", noisy),
            ("LMS output", lms_output),
            ("NLMS output", nlms_output),
        ],
        fs,
    )
    plot_convergence(lms_error_power, nlms_error_power, fs)
    plot_time_series(
        "8. Actual Noise vs. Estimated Noise",
        [
            ("Actual primary noise", primary_noise),
            ("LMS noise estimate", lms_estimate),
            ("NLMS noise estimate", nlms_estimate),
        ],
        fs,
    )
    plot_fft_spectrum(clean, noisy, lms_output, nlms_output, fs)
    plot_spectrogram(
        "10. Spectrogram Comparison — Before and After ANC",
        [
            ("Noisy input", noisy),
            ("LMS output", lms_output),
            ("NLMS output", nlms_output),
            ("Clean speech", clean),
        ],
        fs,
    )
    plot_snr_comparison(clean, noisy, lms_output, nlms_output)
    plot_performance_vs_input_snr(
        clean,
        source_noise,
        fs,
        filter_length,
        nlms_mu,
        reference_noise=paired_reference_noise,
    )


def run_reference_anc(
    primary: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    key_prefix: str,
    clean_reference: np.ndarray,
    source_noise: np.ndarray,
    paired_reference_noise: np.ndarray | None = None,
) -> None:
    """Render recommended controls and adaptively cancel aligned mono inputs."""
    process_input = np.column_stack((primary, reference))
    if sample_rate != TARGET_FS:
        process_input = resample_audio(process_input, sample_rate, TARGET_FS)
    primary_processed = process_input[:, 0]
    reference_processed = process_input[:, 1]
    clean_processed = resample_audio(clean_reference, sample_rate, TARGET_FS)
    source_noise_processed = resample_audio(source_noise, sample_rate, TARGET_FS)
    paired_reference_processed = (
        resample_audio(paired_reference_noise, sample_rate, TARGET_FS)
        if paired_reference_noise is not None
        else None
    )
    if (
        primary_processed.shape != clean_processed.shape
        or primary_processed.shape != source_noise_processed.shape
        or (
            paired_reference_processed is not None
            and primary_processed.shape != paired_reference_processed.shape
        )
    ):
        st.error(
            "Clean speech, primary noise, reference noise, and primary input "
            "must be aligned."
        )
        return
    try:
        diagnostics = correlation_diagnostics(
            primary_processed - clean_processed,
            reference_processed,
            TARGET_FS,
            max_lag_samples=64,
        )
    except ValueError as error:
        st.error(f"Could not inspect the uploaded signals: {error}")
        return

    st.caption(
        "Correlation is measured between the known primary noise "
        "(primary mixture minus clean speech) and the reference. It is a "
        "diagnostic, not a guarantee of cancellation."
    )
    diagnostic_columns = st.columns(4)
    diagnostic_columns[0].metric(
        "Primary RMS (FS)", f"{diagnostics['signal_a_rms']:.5f}"
    )
    diagnostic_columns[1].metric(
        "Reference RMS (FS)", f"{diagnostics['signal_b_rms']:.5f}"
    )
    diagnostic_columns[2].metric(
        "Zero-lag correlation",
        f"{diagnostics['zero_lag_correlation']:.3f}",
    )
    diagnostic_columns[3].metric(
        "Peak |correlation| (lag)",
        f"{diagnostics['max_lagged_correlation']:.3f} "
        f"({diagnostics['best_lag_samples']:+d} samples, "
        f"{diagnostics['best_lag_ms']:+.3f} ms)",
    )
    if diagnostics["max_lagged_correlation"] < 0.2:
        st.warning(
            "The raw primary/reference correlation is weak. Check that the "
            "reference captures the same noise; speech in the primary can also "
            "lower this screening value."
        )
    if diagnostics["best_lag_samples"] > 0:
        st.warning(
            "The reference appears delayed relative to the primary. A causal "
            "adaptive filter cannot use a delayed reference to predict earlier "
            "primary noise. Check synchronization and microphone placement; "
            "the app will not shift the recordings automatically."
        )

    try:
        with st.spinner("Finding recommended NLMS settings..."):
            recommended_length, recommended_mu, validation_error = (
                recommended_nlms_parameters(primary_processed, reference_processed)
            )
    except ValueError as error:
        st.error(f"Could not auto-select NLMS settings: {error}")
        return

    st.caption(
        f"Recommended starting values: {recommended_length} taps, "
        f"step size {recommended_mu:.3f} "
        f"(held-out residual ratio {validation_error:.4f})."
    )
    setting_key = signal_signature(primary_processed, reference_processed)
    filter_length = st.slider(
        "NLMS filter length (taps)",
        min_value=8,
        max_value=512,
        value=recommended_length,
        step=8,
        key=f"{key_prefix}_filter_length_{setting_key}",
    )
    mu = st.slider(
        "NLMS step size",
        min_value=0.001,
        max_value=0.1,
        value=recommended_mu,
        step=0.001,
        help="Starts at the recommended value; adjust if needed.",
        key=f"{key_prefix}_mu_{setting_key}",
    )

    if st.button("Run adaptive cancellation", type="primary", key=f"{key_prefix}_run"):
        try:
            with st.spinner("Updating NLMS weights over the recording..."):
                lms_estimate, lms_output, lms_error_power, lms_elapsed = lms(
                    primary_processed,
                    reference_processed,
                    mu=LMS_STEP_SIZE,
                    length=int(filter_length),
                )
                nlms_estimate, nlms_output, nlms_error_power, nlms_elapsed = nlms(
                    primary_processed,
                    reference_processed,
                    mu=float(mu),
                    length=int(filter_length),
                )
            input_snr_db = snr(clean_processed, primary_processed)
            lms_snr_db = snr(clean_processed, lms_output)
            nlms_snr_db = snr(clean_processed, nlms_output)
            st.success("LMS and NLMS adaptive cancellation complete.")
            snr_columns = st.columns(3)
            snr_columns[0].metric("Input SNR", f"{input_snr_db:.2f} dB")
            snr_columns[1].metric(
                "LMS output SNR",
                f"{lms_snr_db:.2f} dB",
                delta=f"{lms_snr_db - input_snr_db:+.2f} dB",
            )
            snr_columns[2].metric(
                "NLMS output SNR",
                f"{nlms_snr_db:.2f} dB",
                delta=f"{nlms_snr_db - input_snr_db:+.2f} dB",
            )
            st.caption(
                f"Settings: {filter_length} taps; LMS step size "
                f"{LMS_STEP_SIZE:g}; NLMS step size {mu:.3f}. "
                f"Execution time: LMS {lms_elapsed:.3f} s, "
                f"NLMS {nlms_elapsed:.3f} s."
            )
            lms_download = (
                resample_audio(lms_output, TARGET_FS, sample_rate)
                if sample_rate != TARGET_FS else lms_output
            )
            nlms_download = (
                resample_audio(nlms_output, TARGET_FS, sample_rate)
                if sample_rate != TARGET_FS else nlms_output
            )
            output_columns = st.columns(2)
            with output_columns[0]:
                st.write("LMS output")
                st.audio(wav_bytes(lms_download, sample_rate), format="audio/wav")
            with output_columns[1]:
                st.write("NLMS output")
                st.audio(wav_bytes(nlms_download, sample_rate), format="audio/wav")
            st.download_button(
                "Download LMS output",
                data=wav_bytes(lms_download, sample_rate),
                file_name="lms_anc_output.wav",
                mime="audio/wav",
                key=f"{key_prefix}_lms_download",
            )
            st.download_button(
                "Download NLMS output",
                data=wav_bytes(nlms_download, sample_rate),
                file_name="nlms_anc_output.wav",
                mime="audio/wav",
                key=f"{key_prefix}_nlms_download",
            )
            st.caption(
                f"Primary RMS: {rms(primary):.5f} · "
                f"NLMS output RMS: {rms(nlms_download):.5f} · {sample_rate} Hz"
            )
            render_anc_graphs(
                clean_processed,
                primary_processed,
                reference_processed,
                primary_processed - clean_processed,
                lms_output,
                nlms_output,
                lms_estimate,
                nlms_estimate,
                lms_error_power,
                nlms_error_power,
                TARGET_FS,
                source_noise_processed,
                int(filter_length),
                float(mu),
                paired_reference_processed,
            )
            st.caption(
                "Waveform and convergence plots use the full recording; "
                "spectrograms show the first 30 seconds, FFT shows the first "
                "8 seconds, and the SNR sweep uses the first 10 seconds. "
                "The sweep uses LMS mu=0.003 and the selected NLMS settings."
            )
        except (ValueError, FloatingPointError) as error:
            st.error(f"Could not process the uploaded signals: {error}")


def valid_upload(uploaded, label: str) -> bool:
    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error(f"{label} exceeds the 100 MB upload limit.")
        return False
    return True


def validate_duration(samples: int, sample_rate: int, label: str) -> bool:
    duration = samples / sample_rate
    if duration <= 0 or duration > MAX_DURATION_SECONDS:
        st.error(f"{label} duration must be between 0 and 300 seconds.")
        return False
    return True


st.set_page_config(page_title="Adaptive Noise Cancellation", page_icon="🔊")
st.title("Adaptive Noise Cancellation")
st.write(
    "Upload clean speech and primary-channel noise. You may also upload a "
    "separate correlated reference-noise recording for the adaptive filter."
)
st.info(
    "With a reference-noise upload, the primary mixture is clean speech plus "
    "the primary-noise recording, and the uploaded reference is passed to LMS/"
    "NLMS. The recordings should be noise-only, synchronized, and captured "
    "from the same noise scene. Without that upload, the app uses its existing "
    "simulated acoustic path to create a reference from the primary-noise file."
)
clean_upload = st.file_uploader(
    "Upload clean speech",
    type=AUDIO_TYPES,
    key="clean_speech_upload",
)
noise_upload = st.file_uploader(
    "Upload primary-channel noise",
    type=AUDIO_TYPES,
    key="primary_noise_upload",
    help="Noise used to construct the noisy primary together with clean speech.",
)
reference_noise_upload = st.file_uploader(
    "Upload correlated reference noise (optional)",
    type=AUDIO_TYPES,
    key="reference_noise_upload",
    help=(
        "A separate noise-only recording from the same scene, synchronized "
        "with the primary-channel noise. Speech should not be present."
    ),
)
target_snr = st.slider(
    "Target mixture SNR (dB)",
    min_value=-5.0,
    max_value=30.0,
    value=SIMULATION_TARGET_SNR_DB,
    step=1.0,
)
if clean_upload is not None and noise_upload is not None:
    if not valid_upload(clean_upload, "Clean file") or not valid_upload(
        noise_upload, "Noise file"
    ):
        st.stop()
    if reference_noise_upload is not None and not valid_upload(
        reference_noise_upload, "Reference noise file"
    ):
        st.stop()
    try:
        clean_channels, clean_fs = read_uploaded_audio(clean_upload)
        noise_channels, noise_fs = read_uploaded_audio(noise_upload)
        if reference_noise_upload is not None:
            reference_noise_channels, reference_noise_fs = read_uploaded_audio(
                reference_noise_upload
            )
        else:
            reference_noise_channels, reference_noise_fs = None, None
    except (RuntimeError, ValueError) as error:
        st.error(f"Could not decode an uploaded audio file: {error}")
        st.stop()
    if not validate_duration(clean_channels.shape[0], clean_fs, "Clean audio"):
        st.stop()
    if not validate_duration(noise_channels.shape[0], noise_fs, "Noise"):
        st.stop()
    if reference_noise_channels is not None and not validate_duration(
        reference_noise_channels.shape[0],
        reference_noise_fs,
        "Reference noise",
    ):
        st.stop()

    clean = np.mean(clean_channels, axis=1)
    noise = np.mean(noise_channels, axis=1)
    if noise_fs != clean_fs:
        noise = resample_audio(noise, noise_fs, clean_fs)
    reference_noise = None
    if reference_noise_channels is not None:
        reference_noise = np.mean(reference_noise_channels, axis=1)
        if reference_noise_fs != clean_fs:
            reference_noise = resample_audio(
                reference_noise, reference_noise_fs, clean_fs
            )
    sample_count = min(
        clean.size,
        noise.size,
        reference_noise.size if reference_noise is not None else noise.size,
    )
    if sample_count < 512:
        st.error("The overlapping audio must contain at least 512 samples.")
        st.stop()
    clean, noise = clean[:sample_count], noise[:sample_count]
    try:
        if reference_noise is None:
            clean, noise_reference, mixture, input_info = (
                build_simulated_anc_input(clean, noise, float(target_snr))
            )
        else:
            reference_noise = reference_noise[:sample_count]
            clean, noise_reference, mixture, input_info = (
                build_correlated_anc_input(
                    clean,
                    noise,
                    reference_noise,
                    float(target_snr),
                )
            )
    except ValueError as error:
        st.error(f"Could not prepare the ANC inputs: {error}")
        st.stop()

    st.subheader("Preview before ANC")
    preview_columns = st.columns(4 if reference_noise is not None else 3)
    with preview_columns[0]:
        st.write("Clean speech")
        st.audio(wav_bytes(clean, clean_fs), format="audio/wav")
    with preview_columns[1]:
        st.write("Primary-channel noise")
        primary_noise_scaled = mixture - clean
        st.audio(wav_bytes(primary_noise_scaled, clean_fs), format="audio/wav")
    if reference_noise is not None:
        with preview_columns[2]:
            st.write("Uploaded reference noise")
            st.audio(wav_bytes(noise_reference, clean_fs), format="audio/wav")
        mixture_column = preview_columns[3]
    else:
        mixture_column = preview_columns[2]
    with mixture_column:
        st.write("Primary mixture")
        st.audio(wav_bytes(mixture, clean_fs), format="audio/wav")
    if reference_noise is None:
        st.caption(
            f"Simulation mode: primary noise uses a "
            f"{int(input_info['primary_path_taps'])}-tap delayed/echoed path; "
            "reference is generated from the same uploaded noise."
        )
    else:
        st.caption(
            "Three-input mode: the uploaded primary noise is mixed with clean "
            "speech, and the separate uploaded reference noise is used directly "
            "as the adaptive filter input. The app does not time-shift it."
        )
    run_reference_anc(
        mixture,
        noise_reference,
        clean_fs,
        key_prefix="simulation",
        clean_reference=clean,
        source_noise=noise,
        paired_reference_noise=reference_noise,
    )

st.divider()
st.caption(
    "ANC needs a reference correlated with noise in the primary input. This app "
    "processes recordings offline; real-time speaker anti-noise requires "
    "additional hardware and a different controller."
)
