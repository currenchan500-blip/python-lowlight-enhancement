"""指标与诊断测试。"""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pylight import diagnose, metrics  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_psnr_identical(self):
        x = np.random.default_rng(0).random((10, 10, 3))
        self.assertGreater(metrics.psnr(x, x), 50)

    def test_psnr_known_value(self):
        a = np.zeros((4, 4, 3))
        b = np.full((4, 4, 3), 0.1)
        # mse = 0.01 → PSNR = 20 dB
        self.assertAlmostEqual(metrics.psnr(a, b), 20.0, places=6)

    def test_ssim_identical(self):
        x = np.random.default_rng(1).random((32, 32, 3))
        self.assertAlmostEqual(metrics.ssim(x, x), 1.0, places=6)

    def test_ssim_range(self):
        rng = np.random.default_rng(2)
        a = rng.random((24, 24, 3))
        b = rng.random((24, 24, 3))
        value = metrics.ssim(a, b)
        self.assertGreaterEqual(value, -1.0)
        self.assertLessEqual(value, 1.0)

    def test_ssim_monotonic_in_noise(self):
        rng = np.random.default_rng(3)
        base = rng.random((32, 32, 3))
        noisy_small = np.clip(base + rng.normal(0, 0.02, base.shape), 0, 1)
        noisy_big = np.clip(base + rng.normal(0, 0.10, base.shape), 0, 1)
        self.assertGreater(metrics.ssim(base, noisy_small), metrics.ssim(base, noisy_big))

    def test_gaussian_kernel_sums_to_one(self):
        self.assertAlmostEqual(float(metrics.gaussian_kernel(11, 1.5).sum()), 1.0, places=12)


class TestDiagnose(unittest.TestCase):
    def test_over_exposure_detected(self):
        bright = np.ones((20, 20, 3))
        self.assertGreater(diagnose.over_exposure(bright), 0.9)

    def test_under_exposure_detected(self):
        dark = np.zeros((20, 20, 3))
        self.assertGreater(diagnose.under_exposure(dark), 0.9)

    def test_noise_increases_with_noise(self):
        rng = np.random.default_rng(4)
        clean = np.full((64, 64, 3), 0.5)
        noisy = np.clip(clean + rng.normal(0, 0.08, clean.shape), 0, 1)
        self.assertGreater(diagnose.noise_level(noisy), diagnose.noise_level(clean) * 5)

    def test_color_cast_detected(self):
        img = np.zeros((20, 20, 3))
        img[..., 0] = 0.6
        img[..., 1] = 0.3
        img[..., 2] = 0.3
        self.assertGreater(diagnose.color_cast(img), 0.2)

    def test_no_cast_for_gray(self):
        img = np.full((20, 20, 3), 0.4)
        self.assertLess(diagnose.color_cast(img), 1e-6)

    def test_diagnose_returns_all_fields(self):
        img = np.random.default_rng(5).random((32, 32, 3))
        d = diagnose.diagnose(img)
        for key in ("score", "over", "under", "noise", "cast", "contrast", "mean"):
            self.assertIn(key, d)
        self.assertGreaterEqual(d["score"], 0)
        self.assertLessEqual(d["score"], 100)

    def test_describe_mentions_problems(self):
        dark = np.zeros((20, 20, 3))
        notes = diagnose.describe(diagnose.diagnose(dark))
        self.assertTrue(any("欠曝" in n for n in notes))


if __name__ == "__main__":
    unittest.main()
