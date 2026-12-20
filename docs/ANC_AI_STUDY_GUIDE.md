# ANC Project Study Guide for an AI Tutor

Use this guide as the project-specific source of truth when studying the
Adaptive Noise Cancellation (ANC) project. It describes the code and measured
results in this workspace; distinguish those facts from general ANC theory.

## Copy-and-Paste Prompt for an AI Tutor

> You are my patient DSP tutor. Teach me this ANC project using the attached
> study guide as the project-specific reference. Explain one concept at a time:
> first in plain language, then with the equation, then by connecting it to the
> exact project code. Do not invent results or claim the offline simulation is
> physical microphone ANC. Ask me short questions, wait for my answer, correct
> misunderstandings, and use small numerical examples. Start by asking what I
> already understand about the primary and reference signals.

## 1. Project in One Minute

ANC uses a reference microphone/signal to predict noise contaminating a
primary microphone/signal. An adaptive FIR filter transforms the reference
into an estimate of the primary-channel noise. Subtracting that estimate from
the primary produces the error/output:

```text
desired speech s[n] + primary noise v1[n] = primary d[n]
reference noise                         = reference x[n]
adaptive FIR(x[n])                      = estimated noise y[n]
d[n] - y[n]                             = error/output e[n]
```

Ideally, `e[n]` is close to the desired speech. The reference must contain
noise correlated with the primary noise, must not contain much desired speech,
and must arrive early enough for a causal filter to use it.

This project has two distinct experiments:

1. **Dataset experiment:** real clean NOIZEUS speech is mixed digitally with
   real DEMAND environmental noise. Two channels from the same synchronized
   DEMAND noise-only recording supply correlated primary and reference noise.
2. **Web-app simulation:** uploaded clean speech and noise are used to make a
   simulated primary/reference pair with a short delayed/echoed primary-noise
   path. The app runs LMS and NLMS and displays comparisons.

Neither is a physical microphone-and-speaker ANC system. The app currently
accepts clean speech plus standalone noise only.

## 2. ANC Architecture and Signal Flow

### Signal definitions

- `s[n]`: desired clean speech.
- `v1[n]`: unwanted noise at the primary microphone.
- `d[n] = s[n] + v1[n]`: primary input.
- `x[n]`: reference microphone signal, intended to contain correlated noise
  but little or no desired speech.
- `y[n]`: adaptive filter's estimate of `v1[n]`.
- `e[n] = d[n] - y[n]`: residual, also called the error signal or enhanced
  output.

The adaptation minimizes the average squared error `E{e[n]^2}`. It does not
receive the clean speech as a training target during normal ANC adaptation.
Clean speech is available in this project's simulation so that SNR and other
evaluation metrics can be calculated afterward.

### Why the reference matters

The filter can only estimate noise represented in `x[n]`. If the two channels
are unrelated, the filter cannot predict the primary noise. If speech leaks
into the reference, the filter may learn to subtract some desired speech too.
Correlation is useful evidence, but correlation of the full primary can be
lowered or obscured by speech.

Real-time feedforward ANC also has a causality requirement: the reference
microphone should detect the unwanted sound before, or early enough relative
to, the primary microphone. A reference arriving after the primary noise
cannot be used to predict the past.

## 3. The Project's Two Input Pipelines

### Dataset experiment: `src/main.py`

`load_real_dataset()` in [src/main.py](../src/main.py) loads:

- The first sorted clean NOIZEUS WAV file, currently `sp01.wav`, at its native
  8 kHz.
- DEMAND DLIVING `ch08.wav` as the primary environmental-noise channel and
  `ch04.wav` as the reference environmental-noise channel. Both are from the
  same 16-channel, noise-only recording at 16 kHz.
- DEMAND is resampled to 8 kHz with SciPy's polyphase resampler. The experiment
  uses 0-30 seconds for its noise-only calibration interval and the interval
  beginning at 60 seconds for evaluation, trimmed to the clean speech length.

The experiment creates:

```text
scaled_noise = scale(DEMAND ch08, to target SNR)
primary d[n] = clean NOIZEUS speech + scaled_noise
reference x[n] = DEMAND ch04 scaled by the same primary-noise gain
```

The primary and reference noise therefore come from synchronized microphones
in the same scene. The desired speech is absent from the DEMAND channels by
dataset design. The speech was digitally added, however, so this is a
controlled mix, not speech and noise recorded together.

This pairing is intentional: [DEMAND](https://zenodo.org/records/1227121)
provides multichannel environmental-noise recordings, while
[NOIZEUS](https://ecs.utdallas.edu/loizou/speech/noizeus/) supplies clean
speech. DEMAND is released under CC BY-SA 3.0; follow NOIZEUS's research-use
and citation terms. LibriSpeech is another clean-speech source, but it does
not provide a noise reference. DNS Challenge and WHAM! are useful for speech
enhancement/training, but their mixtures do not automatically provide a
separate, speech-free microphone channel correlated with the primary noise.
CHiME-6 is multichannel, but its channels can contain desired speakers, so a
valid ANC reference must be selected and checked rather than assumed.

The loader checks that the DEMAND files exist, are mono, have equal sample
rates and lengths, contain finite samples, and cover the required intervals.
The pair's recorded timing is retained; the pipeline measures lag but does not
shift the channels to maximize correlation.

### Web app inputs: `app.py`

The app accepts clean speech and primary-channel noise, with an optional third
upload for a separate, synchronized, correlated reference-noise recording.
When the third input is present, it calls `build_correlated_anc_input()` in
[src/app_processing.py](../src/app_processing.py): the clean speech is mixed
with scaled primary-channel noise and the uploaded reference is passed to the
adaptive filter. Both noise recordings should be noise-only and from the same
scene. The app shows correlation/lag diagnostics and does not automatically
shift the reference.

If only clean speech and primary noise are uploaded, the app retains its
controlled simulation and calls `build_simulated_anc_input()` instead.

That function uses the simulated primary path:

```text
h_primary = [0, 0.75, 0.18, -0.08, 0.04]
v1[n] = h_primary * noise[n]
d[n]  = s[n] + scaled_v1[n]
x[n]  = scaled_source_noise[n]
```

The leading zero gives the primary noise a one-sample delay; later taps model
short echoes. The source reference is scaled to the primary-noise level, and a
common gain is applied for headroom. The app uses `d[n]` and `x[n]` for
adaptation. It uses the known clean speech only for previews and evaluation.

For the uploaded-reference mode, the app derives primary noise as
`mixture - clean speech` and measures correlation/lag against the reference.
This is a noise-only diagnostic because the clean signal is known in the
controlled mix, but correlation still does not guarantee ANC performance.

### A third, separate controlled script

`py -m src.provided_data_experiment` creates a controlled mixture from
`data/1000_clean.wav` and `data/1000_noise.wav`. It uses the exact injected
noise as its reference, so it is an idealized test. Do not confuse its
near-perfect-reference conditions with the DEMAND experiment or claim that it
represents real-world ANC performance.

## 4. FIR Adaptive Filtering

An FIR filter has a finite set of tap weights. For a filter of length `L`, the
reference vector at sample `n` is:

```text
x_vec[n] = [x[n], x[n-1], ..., x[n-L+1]]^T
y[n]     = w[n]^T x_vec[n]
e[n]     = d[n] - y[n]
```

`w[n]` contains the weights currently learned by the adaptive algorithm. The
weights are updated after the current output and error are calculated. At the
start of a signal, unavailable past samples are zero-padded.

The FIR taps approximate the acoustic path from the reference microphone to
the primary microphone. The path can include propagation delay, reflections,
and frequency-dependent attenuation. A path with a longer delay or more
reverberation may require more taps.

Increasing `L` gives the filter more ability to model the path, but increases
per-sample computation and the number of weights to learn. Too few taps cannot
model the path; many taps may converge more slowly and cost more CPU.

## 5. LMS and NLMS Equations

### LMS

The Least Mean Squares update is:

```text
y[n]       = w[n]^T x_vec[n]
e[n]       = d[n] - y[n]
w[n+1]     = w[n] + mu * e[n] * x_vec[n]
```

LMS moves the weights in the direction that reduces the instantaneous squared
error. `mu` (the step size) controls how large each update is.

### NLMS

Normalized LMS divides the update by the current reference-vector energy:

```text
y[n]       = w[n]^T x_vec[n]
e[n]       = d[n] - y[n]
w[n+1]     = w[n] + mu * e[n] * x_vec[n]
                         / (epsilon + x_vec[n]^T x_vec[n])
```

The normalization makes the update less sensitive to changes in reference
amplitude. `epsilon` prevents division by zero or a very small energy value.
Under ideal assumptions, NLMS commonly uses `0 < mu < 2`; practical values
depend on the signal, filter length, and desired speed/stability.

### What the Python functions return

In [src/dsp_core.py](../src/dsp_core.py), `lms()` and `nlms()` return:

1. `y`: estimated primary noise.
2. `e`: `d - y`, the output/error signal.
3. Per-sample squared error `e[n] ** 2`, used for convergence plots.
4. Elapsed adaptive-filter time in seconds.

Both functions initialize weights to zero unless weights are provided. They
check signal shapes and basic parameter validity, build the causal reference
vector at every sample, calculate output/error, and update weights. They are
implemented in Python/NumPy in this project rather than delegated to an
adaptive-filter package.

`fit_nlms_weights()` uses the same normalized update to learn weights on a
noise-only calibration interval. The dataset experiment later applies those
fixed weights to its evaluation reference using `scipy.signal.lfilter`.

## 6. Step Size, Filter Length, and Convergence

### Step size

- Too large: weights can oscillate or diverge; the output may get worse.
- Too small: weights adapt slowly and may not track a changing acoustic path.
- LMS depends directly on reference energy, so one step size may behave
  differently when signal amplitude changes.
- NLMS normalizes for reference energy, which helps explain its more robust
  behavior across amplitude changes in this experiment. It does not guarantee
  NLMS will always outperform LMS.

For LMS, a common theoretical mean-convergence condition is expressed using
the largest eigenvalue of the reference autocorrelation matrix:

```text
0 < mu < 2 / lambda_max(R_x)
```

This is a guide, not a universal setting rule for every finite, correlated,
time-varying input.

### Filter length

The filter length must cover the relevant causal delay and acoustic response.
At 8 kHz, one sample is 0.125 ms; 256 taps span about 32 ms of sample history.
More taps increase model capacity and computation.

### How this project chooses parameters

The dataset baseline uses 256 taps, LMS `mu=0.003`, and NLMS `mu=0.02`.
The app's `auto_select_nlms_parameters()` tests candidate lengths
8/16/32/64/128 and NLMS step sizes 0.001/0.002/0.005/0.01/0.02. It trains on
an initial segment and compares residual power on a separate validation
segment, using only primary/reference data. Among results within 1% of the
lowest validation error, it prefers the smaller filter and step size. The app
still lets the user adjust the NLMS settings.

The app compares against LMS with fixed `mu=0.003`; its performance-vs-input
SNR graph tests 0, 5, and 10 dB on up to the first 10 seconds, using that LMS
step size and the selected NLMS settings.

## 7. Metrics You Must Explain

### RMS

For samples `x[n]`:

```text
RMS(x) = sqrt(mean(x[n]^2))
```

RMS measures signal level. This project reports RMS in full-scale units (`FS`)
for audio amplitudes.

### SNR and SNR improvement

When clean speech `s[n]` is known and an estimate/output is `z[n]`:

```text
error[n] = s[n] - z[n]
SNR      = 10 log10(sum(s[n]^2) / sum(error[n]^2)) dB
```

For an input mixture, the error is the injected noise. For an ANC output, it
also includes any speech distortion. SNR improvement is:

```text
SNR improvement = output SNR - input SNR
```

Positive improvement means the output is closer to clean speech by this
metric. Output SNR is available here because the experiment retains the clean
reference; a real deployment usually does not have clean speech for live
scoring.

### MSE

```text
MSE = mean((clean speech - output)^2)
```

Lower MSE means lower average squared error against the clean target. MSE is
linear-power units (`FS^2` here), unlike SNR, which is logarithmic and in dB.

### Noise-estimation error and residual RMS

The estimated noise is `y[n]`. With known primary noise `v1[n]`, its
estimation error is:

```text
RMS(v1[n] - y[n])
```

This reveals how much primary noise the adaptive filter failed to estimate.
The project's residual RMS, `RMS(output - clean)`, also includes speech
distortion. In the controlled additive mixture, these values coincide because
`output - clean = primary_noise - estimated_noise`.

### Correlation and coherence

Correlation measures linear similarity. The dataset pair in the recorded
evaluation segment has zero-lag correlation about `0.92850`; its maximum
absolute lagged correlation within +/-64 samples is also about `0.92850`, at
zero lag. The convention in the diagnostics is that a positive lag means the
reference is delayed relative to the primary-noise signal.

Magnitude-squared coherence measures frequency-by-frequency linear
relationship, rather than one broadband correlation number. The experiment's
mean magnitude-squared coherence is about `0.54799`. Finite coherence means
the reference does not perfectly predict the primary noise, so perfect
cancellation is not expected.

## 8. FFT and Spectrograms

### FFT

The Discrete Fourier Transform expresses a finite signal as frequency
components. The FFT is an efficient way to calculate it. A one-sided
magnitude spectrum shows which frequencies contain strong components.
Windowing (the app uses a Hann window) reduces spectral leakage caused by
analyzing a finite segment. The app's FFT plot uses up to the first 8 seconds
and labels magnitude in dBFS.

### Spectrogram / STFT

The Short-Time Fourier Transform (STFT) applies the FFT to overlapping frames.
A spectrogram shows how frequency content changes over time. In the app, the
input spectrogram and four-way before/after comparison show up to the first
30 seconds; color represents power spectral density in dB/Hz.

Use the FFT to compare overall frequency content and the spectrogram to locate
when particular frequency bands change. Neither plot alone proves speech
quality improved; listen and check SNR/MSE when clean ground truth exists.

## 9. Sampling and the Other Filter in the Project

### Sampling theorem

To represent frequencies up to bandwidth `B`, the sampling frequency must be
at least twice that bandwidth:

```text
fs >= 2B
```

At 8 kHz, the Nyquist frequency is 4 kHz. NOIZEUS is native 8 kHz and the
analysis retains speech content up to 3.8 kHz. DEMAND is resampled from 16 kHz
to 8 kHz with anti-alias filtering. This is a narrowband speech experiment,
not full-band audio ANC.

### Butterworth bandpass baseline

`src/main.py` compares ANC with a fixed, order-8 Butterworth IIR bandpass,
implemented as second-order sections, with 80 Hz and 3800 Hz cutoffs at 8 kHz.
This filter attenuates out-of-band frequencies; it does not estimate
correlated noise and is not an ANC algorithm.

The magnitude/phase response plot shows the filter's frequency behavior. The
pole-zero plot shows its zeros and poles in the z-plane; stable IIR poles lie
inside the unit circle. This pole-zero plot belongs to the Butterworth IIR,
not to the adaptive LMS/NLMS FIR weights.

## 10. Actual Experiment Results

The most recent recorded dataset run uses a 5 dB input SNR, 256-tap online
filters, LMS `mu=0.003`, and NLMS `mu=0.02`.

For the 2.816-second, 8 kHz evaluation clip, the primary-noise RMS is
0.05415 FS and reference-noise RMS is 0.05612 FS. Zero-lag and maximum
absolute lagged correlation are both 0.92850 at 0 samples (0 ms), within a
searched +/-64-sample window. Mean magnitude-squared coherence is 0.54799.
The primary mixture peak is 0.91218 FS, below full scale.

| Method | Output SNR | Improvement | Residual RMS | Final/initial MSE | Time |
|---|---:|---:|---:|---:|---:|
| No processing | 5.000 dB | 0.000 dB | 0.05415 FS | - | - |
| Butterworth | 0.275 dB | -4.725 dB | 0.09330 FS | - | - |
| LMS | 9.738 dB | 4.738 dB | 0.03138 FS | 0.11069 | 0.070 s |
| NLMS | 12.408 dB | 7.408 dB | 0.02308 FS | 0.09072 | 0.102 s |
| Calibrated NLMS | 13.594 dB | 8.594 dB | 0.02013 FS | - | 0.874 s |

Times are measurements from one run and vary by computer/load. The convergence
ratio compares average instantaneous error power over the last 20% of the
signal with the first 20%; below 1 means error power fell.

In this run, NLMS beat LMS by 2.670 dB output SNR and had lower residual RMS.
Normalization lets NLMS scale its update by reference energy; LMS uses an
unnormalized fixed step size. Both algorithms and parameters interact with
this particular noise pair and path, so this is not proof that NLMS always
wins. For LMS and NLMS in this controlled additive mixture, residual RMS also
equals the noise-estimation error RMS; the Butterworth row has no adaptive
noise estimate.

Calibrated NLMS first learns a 64-tap filter with `mu=0.02` on the separate
DEMAND noise-only interval, then applies those fixed weights to the evaluation
segment. It is a separate comparison method, not the same online update used
by the direct LMS/NLMS tests.

The Butterworth result is worse because filtering the speech frequency band is
not the same as predicting and subtracting correlated noise; its response can
also distort speech. The calibrated NLMS result is strongest here because its
training noise segment allows it to estimate a path before the evaluation
segment, but it is still an offline dataset result.

The dataset experiment also sweeps 0/5/10 dB input SNR, LMS step sizes
0.001/0.003/0.01, NLMS step sizes 0.005/0.02/0.1, and filter lengths
64/128/256 taps (54 trials). See
[parameter_sweep.csv](../results/tables/parameter_sweep.csv) and
[experiment_summary.json](../results/experiment_summary.json) for the actual
run data.

## 11. Python Files and Libraries

| File | What to study |
|---|---|
| [src/dsp_core.py](../src/dsp_core.py) | From-scratch FIR convolution, LMS, NLMS, and NLMS calibration |
| [src/app_processing.py](../src/app_processing.py) | Simulated acoustic path and automatic NLMS parameter selection |
| [src/audio.py](../src/audio.py) | Resampling, scaling, RMS, SNR, MSE, correlation, coherence, Butterworth filter |
| [src/main.py](../src/main.py) | NOIZEUS/DEMAND loading, experiment, sweeps, plots, and metrics |
| [app.py](../app.py) | Streamlit upload/simulation UI and the 12 analysis plots |
| [tests/](../tests/) | Regression tests for DSP, input preparation, experiment, and app |

The main libraries are:

- **NumPy:** sample arrays, arithmetic, dot products, FFTs, RMS/error powers.
- **SciPy:** polyphase resampling, FIR/IIR operations, frequency response,
  coherence, and reference implementations for checking DSP.
- **SoundFile:** read/write WAV audio.
- **Matplotlib:** time, spectrum, spectrogram, convergence, and comparison
  figures.
- **Pandas:** experiment tables and CSV output.
- **Streamlit:** local web interface.
- **Librosa:** listed as a dependency, but not central to the current
  experiment/app processing path.

## 12. Applications and Limitations

ANC is useful when a reference sensor can hear predictable environmental
noise, for example fans, engines, HVAC systems, or headphones. It is usually
more effective for low-frequency or repetitive noise. Higher frequencies
change quickly over short distances and are harder to cancel because of
acoustic delay and wavelength.

This project is offline software processing. It does not drive a loudspeaker
to emit anti-noise. A physical system needs synchronized microphones,
low-latency audio hardware, a speaker/secondary acoustic path, stable control,
and often an algorithm such as Filtered-x LMS (FxLMS) that models the
speaker-to-error-microphone path.

Other limitations:

- The default research mixture combines separate speech and noise datasets;
  it is not a captured speech-plus-noise scene.
- Cancellation is limited by the correlation/coherence of primary and
  reference noise.
- A reference with speech leakage can cause speech distortion.
- A reference arriving too late cannot causally predict primary noise.
- A changing acoustic path can invalidate learned weights.
- A clean target is available for this experiment's evaluation, but usually
  not in a deployed ANC device.
- This is reference-based ANC, not general-purpose single-channel speech
  denoising.

## 13. Suggested Study Order and Self-Test

Study in this order:

1. Draw `d[n] = s[n] + v1[n]`, `x[n]`, `y[n]`, and `e[n]`; explain each.
2. Trace one sample through `lms()` and `nlms()` in `src/dsp_core.py`.
3. Explain how `mu`, `epsilon`, and filter length affect learning.
4. Define RMS, MSE, input/output SNR, improvement, correlation, and coherence.
5. Explain what each time, FFT, spectrogram, convergence, and SNR graph shows.
6. Interpret the measured LMS/NLMS comparison without claiming universal
   superiority or physical ANC.
7. Explain why the Butterworth baseline is not an ANC filter and what a
   real-time FxLMS system would still require.

Questions to practice:

1. Why does the algorithm need a separate reference input?
2. Why is `e[n]`, rather than `y[n]`, the desired output?
3. What happens when LMS `mu` is too small or too large?
4. How does NLMS change the LMS update?
5. Why can increasing filter length improve path modeling but slow adaptation?
6. Why can a high zero-lag correlation be helpful, and why is it not the only
   relevant measure?
7. What does an output SNR improvement of 7.408 dB mean in this experiment?
8. Why did the Butterworth filter underperform NLMS?
9. Why is the app simulation not evidence of physical active noise control?
10. Which parts of the result depend on the exact dataset, path, step size,
    and filter length?

## 14. How to Run and Verify

From the project directory in the VS Code terminal:

```powershell
py -m unittest discover -s tests -v
py -m src.main
py -m streamlit run app.py
```

The app's clean-speech-plus-noise simulation is the interactive demonstration.
The dataset experiment is a separate command-line run. Keep those two input
pipelines distinct when explaining or reporting results.
