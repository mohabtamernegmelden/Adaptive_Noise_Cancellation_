# Presentation Brief: Adaptive Noise Cancellation with LMS and NLMS

Use this as the factual source for an instructor-facing presentation. Explain
that this project is specifically about adaptive noise cancellation (ANC), not
general-purpose single-channel denoising. Do not claim that any output is
perfectly clean or that the supplied actual noisy recording was cancelled.

## Project Overview

**Goal:** Estimate noise in a primary speech signal from a correlated reference
signal, then subtract that estimate.

**Implementation:** Python, NumPy, SciPy, SoundFile, Pandas, Matplotlib, and
Streamlit. The project implements FIR convolution, LMS, NLMS, signal metrics,
an offline dataset experiment, and a local clean-speech/noise upload app.

## ANC Signal Model

\[
d(n)=s(n)+v_1(n), \qquad x(n)=v_2(n)
\]
\[
y(n)=\mathbf{w}^{T}(n)\mathbf{x}(n), \qquad e(n)=d(n)-y(n)
\]

Here, \(d(n)\) is the noisy primary input, \(s(n)\) is desired speech, \(x(n)\)
is the reference, \(y(n)\) is estimated noise, and \(e(n)\) is the ANC output.
The primary and reference noise must share predictable components. Uncorrelated
noise remains. A mono recording or an unrelated noise recording is not enough
to cancel noise with reference-channel ANC.

LMS update:
\[
\mathbf{w}(n+1)=\mathbf{w}(n)+\mu e(n)\mathbf{x}(n)
\]

NLMS update:
\[
\mathbf{w}(n+1)=\mathbf{w}(n)+
\frac{\mu e(n)\mathbf{x}(n)}
{\epsilon+\|\mathbf{x}(n)\|^2}
\]

## Public Dataset Experiment

The default experiment combines NOIZEUS clean speech (`sp01.wav`, mono, 8 kHz)
with DEMAND DLIVING environmental noise (channels 8 and 4, resampled from
16 kHz). The selected evaluation segment begins at 60 seconds in DEMAND and is
mixed to 5 dB input SNR. These are separate datasets, so this is an offline
simulation, not a physical microphone recording.

The experiment uses 8 kHz because NOIZEUS speech is natively sampled at this
rate and the 4 kHz Nyquist frequency covers the analyzed speech band through
3.8 kHz. DEMAND is anti-aliased and resampled from 16 kHz.

| Method | Input SNR (dB) | Output SNR (dB) | Improvement (dB) | Residual RMS (FS) |
|---|---:|---:|---:|---:|
| No processing | 5.000 | 5.000 | 0.000 | 0.05415 |
| Butterworth baseline | 5.000 | 0.275 | -4.725 | 0.09330 |
| LMS | 5.000 | 9.738 | 4.738 | 0.03138 |
| NLMS | 5.000 | 12.408 | 7.408 | 0.02308 |
| Noise-calibrated NLMS | 5.000 | 13.594 | 8.594 | 0.02013 |

These are the values from the current `results/tables/performance.csv`.
The fixed Butterworth bandpass is a comparison baseline, not an adaptive noise
canceller. The DEMAND reference channels have measured correlation 0.9285 and
mean magnitude-squared coherence 0.547986 for this evaluation; incomplete
coherence explains why residual noise remains. The noise-calibrated NLMS result
uses an independent noise-only calibration interval and is still an ANC filter,
not a spectral denoising postfilter.

The designed baseline filter is an order-8 Butterworth IIR bandpass implemented
as second-order sections, with 80 Hz and 3800 Hz cutoff frequencies at 8 kHz.
Its magnitude/phase response and z-plane poles/zeros are plotted. The manual
FIR convolution is verified against SciPy; the current maximum absolute error
is approximately \(1.11\times10^{-16}\).

The parameter sweep tests 0, 5, and 10 dB input SNR; LMS step sizes 0.001,
0.003, and 0.01; NLMS step sizes 0.005, 0.02, and 0.1; and 64, 128, and 256
tap filters (54 trials total). Results, convergence ratios, residual RMS, and
execution times are in `results/tables/parameter_sweep.csv`; heatmaps are in
`results/plots/`.

Residual RMS is calculated as `RMS(output - clean reference)`, so it includes
both remaining noise and any speech distortion.

The evaluation SNR is computed against known clean speech. The causal
Butterworth filter changes phase, which affects unaligned clean-reference
comparison. Treat all reported results as specific to this offline setup.

## User-Provided Recordings

The supplied clean `data/1000_clean.wav` and noise `data/1000_noise.wav` are
used to create a controlled 5 dB test mixture. NLMS calibration uses the exact
noise injected into this mixture. The generated output is
`results/user_audio/1000_anc_nlms.wav`.

This controlled example is idealized by construction; its residual is at
floating-point precision, so an extremely high calculated output SNR is not a
meaningful real-world performance claim. It must not be used to claim that
`data/1-noise_speech.wav` was cleaned.

The generated `results/user_audio/1000_anc_stereo_input.wav` contains the
controlled mixture in the left channel and the exact noise reference in the
right channel for inspection or use in external stereo-audio tools. The web app
does not accept prebuilt primary/reference recordings.

This controlled pair does not demonstrate cancellation of the separate
`data/1-noise_speech.wav` recording. A synchronized microphone channel capturing
the same noise is needed to apply ANC to that recording.

## App and Artifacts

The Streamlit app has one input mode: a controlled simulation created from
separate clean-speech and noise uploads. A short delayed/echoed path is applied
to the noise entering the primary channel; the reference captures the source
noise. NLMS sees only the primary and reference channels and updates online,
without receiving the clean target. This is a simulation, not physical active
noise control.
The simulation defaults target SNR to 5 dB and automatically recommends filter
length and step size from a held-out residual-error check on the
primary/reference channels; users can change these values. For the included
1000 recordings, it selected 8 taps and step size 0.001; measured SNR improved
from 4.89 dB to 21.05 dB. The clean file was used only to calculate this
offline evaluation metric, not by NLMS or the selector.
After cancellation, the app plots clean/noisy/filtered waveforms, actual and
estimated noise, convergence, input/output spectra, SNR comparison, and
performance at 0/5/10 dB input SNR. The SNR sweep uses the first 10 seconds,
LMS step size 0.003, and the selected NLMS settings.

Useful current artifacts:

- `results/audio/clean_noizeus.wav`
- `results/audio/noisy_noizeus_demand.wav`
- `results/audio/lms.wav`
- `results/audio/nlms.wav`
- `results/audio/nlms_calibrated.wav`
- `results/tables/performance.csv`
- `results/tables/parameter_sweep.csv`
- `results/tables/reference_coherence.csv`
- `results/experiment_summary.json`
- `results/plots/`
- `results/user_audio/1000_anc_controlled_mix.wav`
- `results/user_audio/1000_anc_stereo_input.wav`
- `results/user_audio/1000_anc_nlms.wav`
- `results/user_audio/1000_anc_summary.json`

Dataset references:

- NOIZEUS: <https://ecs.utdallas.edu/loizou/speech/noizeus/>
- DEMAND: <https://zenodo.org/records/1227121>

Verify licensing and citation requirements before submission.

## Suggested Slide Outline

1. Project goal and why ANC requires a correlated reference.
2. Primary/reference block diagram and signal model.
3. LMS and NLMS update equations.
4. Public datasets, 8 kHz rationale, and offline experiment setup.
5. Implementation, Butterworth filter response, and FIR verification.
6. Results table, parameter sweep, convergence, and before/after spectrum.
7. Controlled supplied-data demonstration and why its result is idealized.
8. Why the actual noisy recording cannot be cancelled with the available
   uncorrelated reference.
9. Limitations, conclusion, citations, and AI-assistance disclosure.

## Prompt for a Presentation-Generation AI

> Create a concise instructor-facing PDF presentation from this brief for a
> third-year Computer and Systems Engineering student. Explain LMS/NLMS and
> the reference-channel requirement accurately. Use only the exact results
> listed here. Clearly distinguish the offline NOIZEUS/DEMAND simulation and
> idealized controlled test from a physical microphone experiment. Do not
> claim that `1-noise_speech.wav` was cleaned, do not report the controlled
> test's precision-limited SNR as practical performance, and do not claim
> perfect real-world cancellation. Include an ANC block diagram, a readable
> results chart, limitations, dataset citations, and a short AI-assistance
> disclosure.
