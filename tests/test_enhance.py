"""端到端测试：BIMEF 主方法、四个基线、工具函数、评测台、复现性。

核心承诺：
  1. 只有一条增强路径，不依赖任何可选依赖（numpy + Pillow）；
  2. 结果确定（同一张图两次逐像素相同），且有 PSNR 基准断言；
  3. 主方法在测试集上明显优于全部基线。
"""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pylight import config, evaluate, gallery, methods, metrics, traditional  # noqa: E402

LOW = pathlib.Path(config.EVAL_DIR) / "low" / "1.png"
HIGH = pathlib.Path(config.EVAL_DIR) / "high" / "1.png"


class TestUtils(unittest.TestCase):
    def test_box_preserves_constant(self):
        img = np.full((20, 20), 0.3)
        np.testing.assert_allclose(traditional.box(img, 3), img, atol=1e-9)

    def test_box_matches_naive(self):
        rng = np.random.default_rng(0)
        img = rng.random((12, 12))
        r = 2
        got = traditional.box(img, r)
        p = np.pad(img, r, mode="edge")
        want = np.array(
            [[p[i:i + 2 * r + 1, j:j + 2 * r + 1].mean()
              for j in range(img.shape[1])] for i in range(img.shape[0])]
        )
        np.testing.assert_allclose(got, want, atol=1e-9)

    def test_guided_preserves_edges(self):
        img = np.zeros((40, 40))
        img[:, 20:] = 1.0
        out = traditional.guided(img, img, 3, 1e-4)
        self.assertLess(out[:, 15].mean(), 0.2)
        self.assertGreater(out[:, 25].mean(), 0.8)

    def test_soft_shoulder_monotonic(self):
        x = np.linspace(0, 1, 512).reshape(16, 32)
        y = traditional.soft_shoulder(x, 0.9)
        self.assertTrue(np.all(np.diff(y.reshape(-1)) >= -1e-12))
        self.assertLessEqual(y.max(), 1.0)

    def test_noise_estimate_clean_vs_noisy(self):
        rng = np.random.default_rng(1)
        flat = np.full((64, 64, 3), 0.5)
        noisy = np.clip(flat + rng.normal(0, 0.05, flat.shape), 0, 1)
        self.assertLess(traditional.estimate_noise(flat), traditional.estimate_noise(noisy))


class TestBIMEF(unittest.TestCase):
    def test_brightens_dark_image(self):
        img = np.full((24, 24, 3), 0.05)
        out = methods.enhance(img)
        self.assertGreater(float(out.mean()), 5 * float(img.mean()))

    def test_output_range(self):
        rng = np.random.default_rng(2)
        img = rng.random((32, 32, 3)) * 0.2
        out = methods.enhance(img)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)

    def test_target_slider_changes_brightness(self):
        rng = np.random.default_rng(3)
        img = np.clip(rng.random((32, 32, 3)) * 0.15, 0, 1)
        dark = methods.enhance(img, methods.Params(target=0.30))
        bright = methods.enhance(img, methods.Params(target=0.50))
        self.assertGreater(float(bright.mean()), float(dark.mean()))

    def test_deterministic(self):
        rng = np.random.default_rng(4)
        img = rng.random((40, 40, 3)) * 0.2
        np.testing.assert_allclose(methods.enhance(img), methods.enhance(img), atol=1e-12)

    def test_highlight_not_clipped_hard(self):
        """软肩部应让高光保留层次，而不是整片压成 1.0。"""
        rng = np.random.default_rng(5)
        img = np.clip(rng.random((48, 48, 3)) * 0.3 + 0.6, 0, 1)
        out = methods.enhance(img, methods.Params(target=0.55))
        self.assertLess(float((out > 0.999).mean()), 0.25)


class TestBaselines(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6)
        self.img = np.clip(rng.random((32, 32, 3)) * 0.25, 0, 1)

    def test_all_baselines_run(self):
        for name, (_label, fn) in methods.METHODS.items():
            out = fn(self.img)
            self.assertEqual(out.shape, self.img.shape, name)
            self.assertGreaterEqual(float(out.min()), 0.0, name)
            self.assertLessEqual(float(out.max()), 1.0, name)

    def test_bimef_beats_all_baselines(self):
        from pylight import io

        low = io.load(LOW)
        high = io.load(HIGH)
        ours = metrics.psnr(methods.enhance(low), high)
        for name, (_label, fn) in methods.METHODS.items():
            if name == "bimef":
                continue
            self.assertGreater(ours, metrics.psnr(fn(low), high), name)


class TestAnalyze(unittest.TestCase):
    def test_scene_labels(self):
        self.assertEqual(methods.analyze(np.full((8, 8, 3), 0.02))["scene"], "极暗")
        self.assertEqual(methods.analyze(np.full((8, 8, 3), 0.5))["scene"], "正常曝光")

    def test_returns_required_keys(self):
        info = methods.analyze(np.full((8, 8, 3), 0.1))
        for k in ("scene", "reason", "geo", "p50", "noise"):
            self.assertIn(k, info)


class TestEvaluate(unittest.TestCase):
    def test_small_run(self):
        res = evaluate.evaluate_all(config.EVAL_DIR, out_dir=None, limit=2)
        self.assertEqual(res["images"], 2)
        names = {row["name"] for row in res["summary"]}
        self.assertIn("bimef", names)
        self.assertIn("gamma", names)

    def test_list_pairs(self):
        self.assertEqual(len(evaluate.list_pairs(config.EVAL_DIR)), 15)


class TestReproducibility(unittest.TestCase):
    """换台机器跑，这几个数必须一样（允许 0.05 dB 的浮点误差）。"""

    def test_single_image_psnr(self):
        from pylight import io

        out = methods.enhance(io.load(LOW))
        value = metrics.psnr(out, io.load(HIGH))
        self.assertAlmostEqual(value, 23.99, delta=0.05)

    def test_dataset_average(self):
        from pylight import io

        ps = [
            metrics.psnr(methods.enhance(io.load(lp)), io.load(hp))
            for _, lp, hp in evaluate.list_pairs(config.EVAL_DIR)
        ]
        self.assertAlmostEqual(float(np.mean(ps)), 18.39, delta=0.1)


class TestAutoRadius(unittest.TestCase):
    """引导滤波半径随图片尺寸走。

    评测图是 600×400，半径必须仍然是 2——否则 18.39 dB 那个基准会变。
    同时保证大图上半径确实变大了（否则"预览好看、下载难看"）。
    """

    def test_eval_size_keeps_radius_2(self):
        self.assertEqual(traditional.auto_radius(400, 600), 2)

    def test_large_image_gets_bigger_radius(self):
        self.assertGreater(traditional.auto_radius(1769, 2369), 4)

    def test_never_below_minimum(self):
        self.assertEqual(traditional.auto_radius(60, 80), 2)


class TestRecommendation(unittest.TestCase):
    """「帮我挑亮度」的推荐规则。

    回归：修理前，四档全部过曝时会退化成"挑最亮的"，也就是过曝最严重的那档。
    """

    def _opts(self, pairs):
        return [{"label": f"o{i}", "target": t, "over": o} for i, (t, o) in enumerate(pairs)]

    def test_picks_brightest_safe_option(self):
        opts = self._opts([(0.30, 0.000), (0.36, 0.010), (0.42, 0.050), (0.50, 0.090)])
        self.assertEqual(gallery.pick_recommended(opts)["target"], 0.36)

    def test_falls_back_to_least_over_exposed(self):
        """没有安全选项时，必须挑过曝最少的，而不是最亮的。"""
        opts = self._opts([(0.30, 0.029), (0.36, 0.053), (0.42, 0.075), (0.50, 0.105)])
        picked = gallery.pick_recommended(opts)
        self.assertEqual(picked["target"], 0.30)
        self.assertEqual(picked["over"], 0.029)

    def test_threshold_is_respected(self):
        opts = self._opts([(0.30, 0.019), (0.50, 0.021)])
        self.assertEqual(gallery.pick_recommended(opts)["target"], 0.30)


if __name__ == "__main__":
    unittest.main()
