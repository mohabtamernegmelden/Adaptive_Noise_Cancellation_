import io
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest


def _wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


class AppSimulationUploadTests(unittest.TestCase):
    def test_clean_and_noise_uploads_create_anc_output(self):
        sample_rate = 8000
        time_axis = np.arange(sample_rate) / sample_rate
        clean = 0.2 * np.sin(2 * np.pi * 440 * time_axis)
        rng = np.random.default_rng(11)
        noise = 0.1 * rng.standard_normal(sample_rate)

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run()
        self.assertEqual(len(app.radio), 0)
        sliders = app.get("slider")
        self.assertEqual([slider.label for slider in sliders], ["Target mixture SNR (dB)"])
        self.assertEqual(sliders[0].value, 5.0)
        self.assertEqual(len(app.file_uploader), 2)
        app.file_uploader[0].upload(
            "clean.wav", _wav_bytes(clean, sample_rate), "audio/wav"
        ).run()
        app.file_uploader[1].upload(
            "noise.wav", _wav_bytes(noise, sample_rate), "audio/wav"
        ).run()
        self.assertEqual(
            [slider.label for slider in app.get("slider")],
            [
                "Target mixture SNR (dB)",
                "NLMS filter length (taps)",
                "NLMS step size",
            ],
        )
        self.assertIn("Preview before ANC", [item.value for item in app.subheader])
        self.assertEqual(len(app.get("audio")), 3)
        self.assertIn(
            "Zero-lag correlation",
            [metric.label for metric in app.get("metric")],
        )
        app.button[0].click().run(timeout=30)

        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertEqual(len(app.get("audio")), 5)
        download_labels = [button.label for button in app.get("download_button")]
        self.assertIn("Download LMS output", download_labels)
        self.assertIn("Download NLMS output", download_labels)


if __name__ == "__main__":
    unittest.main()
