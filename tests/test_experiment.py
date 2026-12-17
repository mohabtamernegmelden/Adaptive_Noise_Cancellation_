import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.main import run_parameter_sweep


class ExperimentSweepTests(unittest.TestCase):
    def test_sweep_covers_snr_step_size_and_filter_length(self):
        sample_rate = 8000
        time_axis = np.arange(2048) / sample_rate
        clean = 0.2 * np.sin(2 * np.pi * 220 * time_axis)
        rng = np.random.default_rng(23)
        primary_noise = rng.normal(size=clean.size)
        reference_noise = primary_noise + 0.2 * rng.normal(size=clean.size)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            table = run_parameter_sweep(
                clean,
                primary_noise,
                reference_noise,
                sample_rate,
                output_dir,
                output_dir,
            )

            self.assertEqual(len(table), 54)
            self.assertEqual(set(table["Method"]), {"LMS", "NLMS"})
            self.assertEqual(
                set(table["Target Input SNR (dB)"]), {0.0, 5.0, 10.0}
            )
            self.assertEqual(
                set(table["Filter Length (taps)"]), {64, 128, 256}
            )
            self.assertTrue(table["Residual Noise RMS (FS)"].gt(0).all())
            self.assertTrue(table["Execution Time (s)"].ge(0).all())
            self.assertTrue((output_dir / "parameter_sweep.csv").is_file())
            for snr_db in (0, 5, 10):
                self.assertTrue(
                    (output_dir / f"10_parameter_sweep_{snr_db}db.png").is_file()
                )


if __name__ == "__main__":
    unittest.main()
