# 3-5 Minute Demonstration Script

## 0:00-0:30 - Problem

Explain that environmental noise contaminates a primary speech signal and that a
correlated reference signal can estimate the unwanted noise.

## 0:30-1:00 - System

Show the block diagram and distinguish an offline two-channel simulation from a
real physical microphone experiment.

## 1:00-1:30 - Theory

Explain FIR filtering, the LMS update, and why NLMS normalizes by reference energy.

## 1:30-2:15 - Execution

Run `py -m src.main`. Play the clean, noisy, Butterworth, LMS, NLMS, and
noise-calibrated NLMS WAV files. Explain 8 kHz sampling (native NOIZEUS rate,
speech-band analysis through 3.8 kHz), then show the performance table and
primary/reference correlation.

## 2:15-3:15 - Results

Explain SNR improvement, residual RMS, MSE, convergence plots, before/after
spectra, FIR numerical verification, and any poor result honestly. Show the
parameter sweep over 0/5/10 dB input SNR, three step sizes for each algorithm,
and 64/128/256 taps. The Butterworth bandpass is a baseline, not an ANC method.
Noise-calibrated NLMS uses a separate noise-only training interval, and residual
noise remains because reference coherence is limited.

## 3:15-4:00 - Limitations

State that the default run mixes separate NOIZEUS/DEMAND sources offline. Explain
the dataset metadata, licensing, synchronization, and correlation limitations.
For an interactive demonstration, upload clean speech and standalone noise in
the web app, explain the simulated delayed/echoed path, and show its waveform,
spectrogram, FFT, convergence, noise-estimate, and SNR graphs. This app mode is
not a physical microphone test. Do not claim it processes `1-noise_speech.wav`:
that file has no suitable reference among the provided recordings.

## 4:00-4:30 - Conclusion

Summarize the tested components, reproducibility steps, and future improvements.
