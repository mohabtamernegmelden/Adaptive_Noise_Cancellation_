import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio import correlation_diagnostics
from src.main import load_real_dataset


class CorrelationDiagnosticsTests(unittest.TestCase):
    def test_detects_reference_delay_and_advance(self):
        rng = np.random.default_rng(31)
        primary = rng.normal(size=2048)
        delayed_reference = np.concatenate(
            (np.zeros(7), primary[:-7])
        )
        advanced_reference = np.concatenate(
            (primary[5:], np.zeros(5))
        )

        delayed = correlation_diagnostics(
            primary, delayed_reference, fs=8000, max_lag_samples=16
        )
        advanced = correlation_diagnostics(
            primary, advanced_reference, fs=8000, max_lag_samples=16
        )

        self.assertEqual(delayed["best_lag_samples"], 7)
        self.assertAlmostEqual(delayed["best_lag_ms"], 0.875)
        self.assertAlmostEqual(delayed["max_lagged_correlation"], 1.0)
        self.assertEqual(advanced["best_lag_samples"], -5)
        self.assertAlmostEqual(advanced["max_lagged_correlation"], 1.0)

    def test_constant_signals_have_zero_correlation(self):
        diagnostics = correlation_diagnostics(
            np.ones(32), np.ones(32), fs=8000
        )

        self.assertEqual(diagnostics["zero_lag_correlation"], 0.0)
        self.assertEqual(diagnostics["max_lagged_correlation"], 0.0)
        self.assertEqual(diagnostics["best_lag_samples"], 0)

    def test_rejects_misaligned_or_non_finite_signals(self):
        with self.assertRaises(ValueError):
            correlation_diagnostics(np.ones(8), np.ones(7), fs=8000)
        with self.assertRaises(ValueError):
            correlation_diagnostics(
                np.array([0.0, np.nan]), np.ones(2), fs=8000
            )
        with self.assertRaises(ValueError):
            correlation_diagnostics(np.ones(2), np.ones(2), fs=0)


class DatasetInputTests(unittest.TestCase):
    def test_loads_aligned_noise_only_demand_channels(self):
        target_fs = 1000
        source_fs = 2000
        clean = 0.2 * np.sin(
            2 * np.pi * 120 * np.arange(1200) / target_fs
        )
        rng = np.random.default_rng(32)
        reference = 0.1 * rng.normal(size=2 * (60 * target_fs + clean.size))
        primary = 0.8 * reference

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            clean_directory = root / "data" / "noizeus_clean" / "clean"
            noise_directory = root / "data" / "demand_dliving" / "DLIVING"
            clean_directory.mkdir(parents=True)
            noise_directory.mkdir(parents=True)
            sf.write(clean_directory / "sp01.wav", clean, target_fs)
            sf.write(noise_directory / "ch08.wav", primary, source_fs)
            sf.write(noise_directory / "ch04.wav", reference, source_fs)

            data = load_real_dataset(root, fs=target_fs)

        self.assertEqual(data["clean"].size, clean.size)
        self.assertEqual(data["primary_noise"].size, clean.size)
        self.assertEqual(data["reference_noise"].size, clean.size)
        self.assertEqual(data["training_primary_noise"].size, 30 * target_fs)
        self.assertAlmostEqual(data["channel_correlation"], 1.0, places=4)

    def test_rejects_demand_channels_with_different_lengths(self):
        target_fs = 1000
        source_fs = 2000
        clean = np.ones(1200) * 0.1
        noise = np.ones(2 * (60 * target_fs + clean.size)) * 0.1

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            clean_directory = root / "data" / "noizeus_clean" / "clean"
            noise_directory = root / "data" / "demand_dliving" / "DLIVING"
            clean_directory.mkdir(parents=True)
            noise_directory.mkdir(parents=True)
            sf.write(clean_directory / "sp01.wav", clean, target_fs)
            sf.write(noise_directory / "ch08.wav", noise, source_fs)
            sf.write(noise_directory / "ch04.wav", noise[:-1], source_fs)

            with self.assertRaisesRegex(ValueError, "sample-aligned"):
                load_real_dataset(root, fs=target_fs)


if __name__ == "__main__":
    unittest.main()
