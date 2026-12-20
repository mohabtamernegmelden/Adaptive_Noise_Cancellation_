# Adaptive Noise Cancellation with LMS and NLMS

A Python project demonstrating adaptive noise cancellation (ANC) with manually
implemented FIR, LMS, and NLMS algorithms. The project includes an offline
dataset experiment, a local Streamlit app, plots, metrics, and tests.

## How ANC Works

The primary input contains speech and noise, while a second, synchronized
reference input captures noise correlated with the primary noise:

```text
primary:   d(n) = s(n) + v1(n)
reference: x(n) = v2(n)
estimate:  y(n) = adaptive_FIR(x(n))
output:    e(n) = d(n) - y(n)
```

ANC cannot cancel noise that is not represented in the reference. A mono
recording, or an unrelated noise recording, is not enough to perform real
reference-channel ANC.

## Features

- From-scratch FIR convolution, LMS, and NLMS
- Butterworth bandpass baseline (not an ANC method)
- SNR, MSE, correlation, and coherence metrics
- Local clean-speech/noise upload app with NLMS and WAV downloads
- Controlled test using supplied clean speech and noise reference
- Experiment CSV/JSON records, plots, and automated tests

## Dataset Experiment

The default experiment combines NOIZEUS clean speech with DEMAND DLIVING
environmental noise. It adds clean NOIZEUS speech to DEMAND channel 8 and uses
channel 4 from the same synchronized, noise-only 16-channel recording as the
reference. This is a controlled digital mix from real recordings, not a
physical synchronized speech-and-noise microphone recording. The two DEMAND
channels have finite coherence, so residual noise is expected.

NOIZEUS is sampled at 8 kHz, so the project keeps that rate: its 4 kHz Nyquist
limit covers the speech band analyzed here (up to 3.8 kHz). DEMAND is sampled at
16 kHz and is anti-aliased/resampled to 8 kHz before mixing. The loader checks
that the DEMAND channels are mono, have the same sample rate and length, contain
finite samples, and cover both the calibration and test intervals. They are
selected from the same recording time interval; the project reports lagged
correlation but does not shift signals to maximize it.

Download and prepare the datasets with `scripts/download_datasets.py`, then run:

```powershell
py -m src.main
```

The run compares no processing, an order-8 80–3800 Hz Butterworth IIR bandpass,
LMS, NLMS, and noise-calibrated NLMS at a 5 dB input SNR. It also sweeps LMS and
NLMS step sizes and 64/128/256-tap filters at 0/5/10 dB input SNR.

Results are written under `results/`:

- `results/tables/performance.csv`: method, input/output SNR, improvement,
  residual RMS, noise-estimation error RMS, convergence ratio, MSE, and
  processing time
- `results/tables/parameter_sweep.csv`: 54 LMS/NLMS parameter trials including
  convergence ratio and execution time
- `results/plots/`: waveforms, spectra before/after, filter response and
  pole-zero plot, estimated noise, convergence, and parameter-sweep heatmaps
- `results/experiment_summary.json`: sampling rationale, filter specifications,
  dataset provenance, primary/reference RMS, zero-lag and peak lagged
  correlation, best lag in samples/ms, input SNR, method metrics, and FIR
  verification against SciPy

The residual RMS metric is `RMS(output - clean reference)` and therefore
includes any speech distortion as well as leftover noise.

For the run performed after the input-pipeline update, the primary/reference
noise RMS values were 0.05415/0.05612 FS. Both the zero-lag and maximum
absolute lagged correlation were 0.92850, with the best lag at 0 samples
(0 ms). The primary mixture peak was 0.91218 FS, below full scale. LMS and
NLMS results at the 5 dB input SNR were:

| Method | Output SNR | Improvement | Noise-estimation error RMS | Final/initial MSE | Time |
|---|---:|---:|---:|---:|---:|
| LMS | 9.738 dB | 4.738 dB | 0.03138 FS | 0.111 | 0.078 s |
| NLMS | 12.408 dB | 7.408 dB | 0.02308 FS | 0.091 | 0.108 s |

Noise-estimation error is `RMS(primary noise - estimated noise)`. Execution
times are measurements from this run and will vary with the machine and load.

## Supplied Recordings and Controlled ANC Test

The project includes `data/1000_clean.wav` and `data/1000_noise.wav`. To run
their controlled ANC test:

```powershell
py -m src.provided_data_experiment
```

This creates a controlled 5 dB mixture from the clean speech plus the supplied
noise, then runs NLMS using that exact noise as the reference. The output is
`results/user_audio/1000_anc_nlms.wav`; the input mixture, metrics, and summary
are saved beside it. Since the same noise is used to create the mixture and as
the ANC reference, this is an idealized demonstration and should not be
presented as real-world cancellation performance.
The experiment also saves `results/user_audio/1000_anc_stereo_input.wav`, with
the controlled mixture on the left channel and the exact noise reference on
the right, for inspection or use in external stereo-audio tools.

The controlled demo does not process `data/1-noise_speech.wav`. To cancel noise
in that separate recording, provide a synchronized reference microphone
recording that captures the same noise.

## Local Audio App

Install dependencies and launch the app:

```powershell
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

The app accepts clean speech, primary-channel noise, and an optional separate
correlated reference-noise recording. With three files, it mixes the clean
speech with scaled primary noise and uses the uploaded reference directly;
the noise recordings should be synchronized, noise-only, and captured from
the same noise scene. The app reports correlation and lag diagnostics but
does not shift recordings automatically. If no reference-noise file is
provided, it retains the two-file simulation: a delayed/echoed primary path
is generated from the uploaded noise, with a related reference derived from
that source. LMS/NLMS receive only the primary mixture and reference; clean
speech is used only for evaluation. This remains offline processing, not
physical microphone ANC.

The app shows RMS and zero-lag/peak lagged correlation for the generated
primary/reference pair. Positive lag means the reference is delayed relative
to the primary; the app does not automatically time-shift signals.

Ready-to-upload sample files are in `data/app_demo/`; three longer,
approximately 27–29 second sets are in `data/app_demo/long_demos/`. Each demo
folder contains one clean-speech file and its synchronized DEMAND primary and
reference noise pair. See `data/app_demo/README.md` for file mapping and
dataset attribution.

After processing, the app displays the requested time-domain, spectrogram, FFT,
convergence, noise-estimate, SNR-comparison, and input-SNR-sweep graphs. The
waveform and convergence plots use the full recording; spectrograms use up to
30 seconds, the FFT uses up to 8 seconds, and the 0/5/10 dB input-SNR sweep uses
up to 10 seconds. The sweep uses LMS step size 0.003 and the selected NLMS
settings.

The app automatically recommends NLMS filter length and step size using a
held-out residual-error check on the primary and reference channels; you can
adjust these recommendations. With the included 1000 recordings, it selected
8 taps and step size 0.001, improving measured SNR from 4.89 dB to 21.05 dB.
The clean recording was used only to calculate this evaluation metric; it was
not given to NLMS or the parameter selector. Results depend on the recordings
and simulated path.

An existing mono noisy recording cannot be processed with reference-based ANC
because it has no separate synchronized reference.

The app previews the generated signals, recommends NLMS settings from the
primary/reference data, shows the result, and provides a WAV download.

## Installation

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
py -m pip install -r requirements.txt
```

## Tests

```powershell
py -m unittest discover -s tests -v
```

## Dataset Sources

- NOIZEUS: <https://ecs.utdallas.edu/loizou/speech/noizeus/>
- DEMAND: <https://zenodo.org/records/1227121>
- LibriSpeech (clean-speech alternative): <https://www.openslr.org/12/>
- DNS Challenge (synthetic clean/noise/room-response resources): <https://github.com/microsoft/DNS-Challenge>
- WHAM! paper (noisy speech-separation benchmark): <https://arxiv.org/abs/1907.01160>
- CHiME-6 (multichannel conversational speech): <https://www.chimechallenge.org/challenges/chime6/index>

DEMAND is distributed under CC BY-SA 3.0. NOIZEUS is available free of charge
to researchers and asks users to cite its paper; check its terms for uses beyond
research. Other datasets retain their own component-data terms. Verify the
applicable license and include citations when presenting results. Do not assume
arbitrary multichannel or speech-enhancement recordings provide a speech-free
ANC reference.
