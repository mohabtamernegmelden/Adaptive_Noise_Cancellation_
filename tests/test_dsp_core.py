import unittest

import numpy as np
from scipy import signal

from src.audio import (
    butterworth_bandpass,
    correlation_coefficient,
    correlation_diagnostics,
    mse,
    snr,
)
from src.app_processing import (
    auto_select_nlms_parameters,
    build_and_cancel_test_mix,
    build_correlated_anc_input,
    build_simulated_anc_input,
    stereo_nlms,
)
from src.dsp_core import fit_nlms_weights, lms, nlms, scratch_fir


class DSPCoreTests(unittest.TestCase):
    def test_scratch_fir_matches_scipy(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=200)
        b = np.array([0.2, -0.4, 0.7])
        actual = scratch_fir(x, b)
        expected = signal.convolve(x, b, mode="full")
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_lms_reduces_correlated_noise_error(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=400)
        d = 0.75 * x + rng.normal(scale=0.05, size=x.size)
        _, error, _, _ = lms(d, x, mu=0.02, length=16)
        self.assertLess(np.mean(error[200:] ** 2), np.mean(d[200:] ** 2))

    def test_nlms_reduces_correlated_noise_error(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=400)
        d = 0.75 * x + rng.normal(scale=0.05, size=x.size)
        _, error, _, _ = nlms(d, x, mu=0.2, length=16)
        self.assertLess(np.mean(error[200:] ** 2), np.mean(d[200:] ** 2))

    def test_butterworth_returns_stable_shape(self):
        fs = 8000
        time_axis = np.arange(fs) / fs
        x = np.sin(2 * np.pi * 1000 * time_axis)
        filtered, sos = butterworth_bandpass(x, fs, 4, 80, 3800)
        self.assertEqual(filtered.shape, x.shape)
        self.assertGreater(sos.shape[0], 0)

    def test_metrics_and_correlation(self):
        clean = np.array([1.0, -1.0, 0.5])
        estimate = np.array([0.9, -0.8, 0.4])
        self.assertGreater(snr(clean, estimate), 0)
        self.assertGreater(mse(clean, np.zeros_like(clean)), 0)
        self.assertAlmostEqual(correlation_coefficient(clean, clean), 1.0)

    def test_noise_only_nlms_calibration_learns_gain(self):
        rng = np.random.default_rng(4)
        reference = rng.normal(size=1000)
        desired = 0.6 * reference
        weights, _ = fit_nlms_weights(desired, reference, mu=0.2, length=1)
        self.assertAlmostEqual(weights[0], 0.6, places=2)

    def test_stereo_app_processing_rejects_same_primary_and_reference(self):
        audio = np.zeros((100, 2))
        with self.assertRaises(ValueError):
            stereo_nlms(audio, 8000, 0, 0, mu=0.1, filter_length=16)

    def test_matched_noise_reference_cancels_controlled_mix(self):
        rng = np.random.default_rng(6)
        speech = 0.2 * rng.normal(size=8000)
        noise = 0.1 * rng.normal(size=8000)
        clean, mixture, enhanced, _ = build_and_cancel_test_mix(
            speech, noise, 8000, target_snr_db=0, calibration_seconds=0.5
        )
        self.assertAlmostEqual(snr(clean, mixture), 0.0, places=1)
        self.assertGreater(snr(clean, enhanced), 25.0)

    def test_simulated_anc_auto_selects_online_nlms_parameters(self):
        sample_rate = 8000
        time_axis = np.arange(3 * sample_rate) / sample_rate
        speech = 0.2 * np.sin(2 * np.pi * 220 * time_axis)
        noise = 0.1 * np.random.default_rng(42).standard_normal(speech.size)
        clean, reference, primary, _ = build_simulated_anc_input(
            speech, noise, target_snr_db=5.0
        )

        self.assertAlmostEqual(snr(clean, primary), 5.0, places=1)
        self.assertFalse(np.allclose(primary - clean, reference))
        filter_length, mu, validation_error = auto_select_nlms_parameters(
            primary, reference
        )
        self.assertGreater(filter_length, 0)
        self.assertGreater(mu, 0.0)
        self.assertGreaterEqual(validation_error, 0.0)
        enhanced, _ = stereo_nlms(
            np.column_stack((primary, reference)),
            sample_rate,
            0,
            1,
            mu=mu,
            filter_length=filter_length,
        )
        self.assertGreater(snr(clean, enhanced), snr(clean, primary) + 6.0)
        self.assertFalse(np.allclose(enhanced, clean, atol=1e-4))

    def test_uploaded_reference_noise_is_used_for_separate_noise_pair(self):
        rng = np.random.default_rng(42)
        speech = 0.2 * rng.standard_normal(8000)
        primary_noise = rng.standard_normal(8000)
        reference_noise = signal.lfilter([0.0, 0.8, 0.2], [1.0], primary_noise)

        clean, reference, primary, _ = build_correlated_anc_input(
            speech, primary_noise, reference_noise, target_snr_db=5.0
        )

        self.assertAlmostEqual(snr(clean, primary), 5.0, places=1)
        self.assertEqual(reference.shape, primary.shape)
        self.assertGreater(
            correlation_diagnostics(
                primary - clean, reference, 8000, max_lag_samples=8
            )["max_lagged_correlation"],
            0.95,
        )

    def test_correlated_input_rejects_silent_reference(self):
        speech = np.ones(512)
        noise = np.random.default_rng(43).standard_normal(512)
        with self.assertRaisesRegex(ValueError, "reference noise has no energy"):
            build_correlated_anc_input(speech, noise, np.zeros(512), 5.0)


if __name__ == "__main__":
    unittest.main()
