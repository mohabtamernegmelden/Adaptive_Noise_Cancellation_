# Technical Report Template

## Abstract

This report evaluates a fixed Butterworth filter and LMS/NLMS adaptive FIR filters
for two-channel noise cancellation using NOIZEUS clean speech and DEMAND DLIVING
environmental recordings.

## 1. Introduction

State the engineering problem, desired enhancement, and limitations of offline
simulation.

## 2. Theoretical Background

### Primary and Reference Inputs

\[
d(n)=s(n)+v_1(n), \qquad x(n)=v_2(n)
\]

Explain correlation, FIR filtering, LMS, and NLMS.

## 3. Dataset Description

- NOIZEUS clean speech: official source and exact license/version
- DEMAND environmental noise: official source and exact license/version
- Sampling frequency
- Channel count
- Recording durations
- Selected synchronized channels
- NOIZEUS recording `sp01.wav` and DEMAND channels 8 and 4
- Rejected recordings and reasons

### Official Dataset Sources

- NOIZEUS clean speech: <https://ecs.utdallas.edu/loizou/speech/noizeus/>
- DEMAND: <https://zenodo.org/records/1227121>
- NOIZEUS citation: Hu and Loizou (2007), Speech Communication 49, 588-601.
- DEMAND license: Creative Commons Attribution-ShareAlike 3.0 Unported.

## 4. Experimental Setup

Explain the target 8 kHz rate: NOIZEUS speech is natively sampled at 8 kHz and
the 4 kHz Nyquist limit covers the analyzed speech band through 3.8 kHz. DEMAND
noise is anti-aliased and resampled from 16 kHz. List the Butterworth
specifications, adaptive filter lengths, LMS/NLMS step sizes, epsilon, SNR
levels, and random seed. The primary is the clean NOIZEUS speech plus scaled
DEMAND channel 8 noise; the reference is scaled channel 4 from the same
synchronized, noise-only recording. The experiment uses 0-30 seconds for
calibration and the 60-second segment aligned with the speech clip for
evaluation. It reports RMS, zero-lag correlation, peak absolute lagged
correlation, lag in samples/ms, and input SNR. Positive lag means the reference
is delayed relative to the primary noise. Channel timestamps are retained; no
correlation-based shift is applied. State that the Butterworth baseline is not
an adaptive noise canceller and that residual noise is expected because the
reference is not perfectly coherent.

## 5. Implementation

Explain manual convolution and manual LMS/NLMS updates. The noise-calibrated
NLMS result trains the adaptive FIR filter on a DEMAND noise-only interval,
then applies that filter to the evaluation primary/reference channels. This
remains an ANC method; it does not apply a spectral denoising postfilter.

The local application accepts clean speech and primary-channel noise, plus an
optional separate reference-noise upload. In three-input mode the primary
noise is scaled to the target SNR and mixed with clean speech; the uploaded
reference is scaled by the same gain and used as the adaptive input. For valid
ANC, primary and reference noise recordings should be synchronized, noise-only,
and correlated. The app displays noise-only correlation/lag diagnostics and
does not shift recordings automatically. Without the third upload, the
two-input controlled simulation remains available: primary noise passes
through a short delayed/echoed path and the reference is derived from the same
source noise.

LMS/NLMS receive only the noisy primary and reference, not the clean target.
The app recommends filter length and step size from a held-out residual check
and lets the user adjust them. It plots the primary inputs, LMS/NLMS outputs
and estimates, convergence, FFT and spectrogram comparisons, SNR comparison,
and performance over 0/5/10 dB input SNR. The sweep uses the first 10 seconds,
LMS step size 0.003, and the selected NLMS settings. Both input modes are
offline simulations, not physical microphone ANC.

The app automatically selects filter length and step size by training candidate
NLMS filters on an initial segment and comparing residual error on a separate
validation segment. Selection uses only primary/reference data. The simulated
mode defaults to a 5 dB target SNR. The app exposes the recommended filter
length, step size, and target SNR for user adjustment. Its clean file is not
provided to NLMS or the parameter selector. Reference leakage or a changing
acoustic path can still make automatically selected settings suboptimal.

The supplied-data demonstration constructs a controlled mixture from
`1000_clean.wav` and `1000_noise.wav`, then calibrates NLMS using that exact
injected noise. This is an idealized test, not a claim about cancellation of
`1-noise_speech.wav`. The latter requires its own synchronized, correlated
reference to be processed with ANC.

## 6. Results

Include `results/tables/performance.csv` and `results/tables/parameter_sweep.csv`.
The sweep tests input SNR levels of 0, 5, and 10 dB; LMS step sizes 0.001, 0.003,
and 0.01; NLMS step sizes 0.005, 0.02, and 0.1; and filter lengths 64, 128, and
256 taps. It records output SNR, SNR improvement, residual RMS, MSE,
noise-estimation error RMS, final/initial error power, and execution time. In
the recorded 5 dB run, LMS produced 9.738 dB output SNR (+4.738 dB), 0.03138 FS
noise-estimation error RMS, and a 0.111 final/initial MSE ratio in 0.078 s.
NLMS produced 12.408 dB (+7.408 dB), 0.02308 FS, and a 0.091 ratio in 0.108 s.
The primary/reference noise RMS values were 0.05415/0.05612 FS; maximum
absolute lagged correlation was 0.92850 at zero samples (0 ms). Include the
machine-dependent execution times as measured rather than guaranteed values.

Use the before/after spectrum, convergence, filter-response, pole-zero, noise
estimate, and parameter-sweep plots under `results/plots/`. Residual RMS is
computed as `RMS(output - clean reference)` and therefore includes both
remaining noise and speech distortion. Do not alter or hide poor results.

## 7. Discussion

Discuss correlation, coherence, convergence, stability, speech distortion, and
runtime. Explain that results from the controlled supplied-data demonstration
are precision-limited by construction and must not be interpreted as practical
real-world SNR improvement.

## 8. Limitations

Distinguish offline correlated-noise simulation from physical microphone ANC.
State explicitly that the supplied actual noisy recording was not cancelled
because the available separate noise recording is not a suitable reference.

## 9. AI-Assistance Disclosure

This project used AI-assisted programming and documentation support. The
developer reviewed, executed, and validated the implementation and checked the
reported measurements before submission.

## 10. References

Add the exact NOIZEUS and DEMAND references, licensing pages, and scientific
references used.
