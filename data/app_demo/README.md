# Three-Upload ANC Demo Audio

Upload these three WAV files into the app:

1. `clean_speech.wav` — clean NOIZEUS speech (`sp01.wav`).
2. `primary_noise.wav` — DEMAND DLIVING channel 8 noise.
3. `reference_noise.wav` — DEMAND DLIVING channel 4 reference noise.

The two DEMAND files are synchronized channels from the same noise-only
recording, cut from the same 60-second offset and resampled from 16 kHz to
8 kHz. Each file is 8 kHz mono and 2.816125 seconds long. The app mixes the
clean speech with primary noise at its default 5 dB SNR, then uses the
separate reference-noise upload for LMS/NLMS.

This is a controlled digital mixture using real speech and real environmental
noise recordings. It is not a physical recording of speech and noise together.

Sources:

- NOIZEUS: https://ecs.utdallas.edu/loizou/speech/noizeus/
- DEMAND: https://zenodo.org/records/1227121

Follow the datasets' respective use, attribution, and licensing terms.

## Longer demo sets

Each folder below contains the same three upload roles as above. Pick one
folder and upload its `clean_speech.wav`, `primary_noise.wav`, and
`reference_noise.wav` together:

- `long_demos/long_demo_1/` — 26.867 seconds; NOIZEUS utterances `sp01`–`sp10`,
  with DEMAND channels 8/4 from the interval starting at 60 seconds.
- `long_demos/long_demo_2/` — 27.421 seconds; utterances `sp11`–`sp20`,
  with DEMAND channels 8/4 from the interval starting at 110 seconds.
- `long_demos/long_demo_3/` — 28.992 seconds; utterances `sp21`–`sp30`,
  with DEMAND channels 8/4 from the interval starting at 160 seconds.

The clean speech clips are concatenated with 120 ms of silence between
utterances to make longer test inputs. Each primary/reference noise pair is
cut from the same synchronized DEMAND channels and interval. The measured
maximum lagged correlations are approximately 0.911, 0.910, and 0.937,
respectively, at zero samples. The app scales the primary noise to its
selected input SNR and runs LMS/NLMS against the paired reference.

These are longer controlled digital mixtures, not continuous speech recordings
or physical speech-plus-noise microphone captures.
