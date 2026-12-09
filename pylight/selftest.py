"""给人看的测试运行器：把 49 个测试逐条列出来，而不是只打一串点。

`python -m unittest discover` 的输出是 `...........` 加一个 `OK`，
外人看不出测了什么。这个模块换成逐条打印「做什么 → 通过/失败 → 耗时」，
按功能分组，最后给一行总计。
"""

from __future__ import annotations

import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 每个测试用一句人话说明它在验证什么
DESCRIPTIONS = {
    # ---- 算法：基础算子 ----
    "tests.test_enhance.TestUtils.test_box_preserves_constant": "积分图：常数图滤波后应保持不变",
    "tests.test_enhance.TestUtils.test_box_matches_naive": "积分图结果与逐像素暴力计算一致",
    "tests.test_enhance.TestUtils.test_guided_preserves_edges": "引导滤波能保住边缘（左黑右白不变灰）",
    "tests.test_enhance.TestUtils.test_soft_shoulder_monotonic": "软肩部单调不减，且不超 1.0",
    "tests.test_enhance.TestUtils.test_noise_estimate_clean_vs_noisy": "噪声估计能区分干净图与噪声图",
    # ---- 算法：主方法 ----
    "tests.test_enhance.TestBIMEF.test_brightens_dark_image": "纯暗图必须被明显提亮（>5 倍）",
    "tests.test_enhance.TestBIMEF.test_output_range": "输出严格落在 [0,1]，不越界",
    "tests.test_enhance.TestBIMEF.test_target_slider_changes_brightness": "目标亮度滑块真的有效（0.50 比 0.30 亮）",
    "tests.test_enhance.TestBIMEF.test_deterministic": "同一输入跑两次，逐像素完全相同",
    "tests.test_enhance.TestBIMEF.test_highlight_not_clipped_hard": "高光不被整片压成 1.0（软肩部生效）",
    # ---- 算法：基线 ----
    "tests.test_enhance.TestBaselines.test_all_baselines_run": "六个方法都能跑通，输出形状与范围正确",
    "tests.test_enhance.TestBaselines.test_bimef_beats_all_baselines": "本方法 PSNR 必须高于全部五个基线",
    # ---- 算法：场景判定 ----
    "tests.test_enhance.TestAnalyze.test_scene_labels": "极暗/正常曝光的场景标签判定正确",
    "tests.test_enhance.TestAnalyze.test_returns_required_keys": "场景判定返回全部必需字段",
    # ---- 算法：评测台 ----
    "tests.test_enhance.TestEvaluate.test_small_run": "评测台能正确跑指定张数并汇总",
    "tests.test_enhance.TestEvaluate.test_list_pairs": "能找到 15 组成对的测试图",
    # ---- 算法：复现性（关键） ----
    "tests.test_enhance.TestReproducibility.test_single_image_psnr": "1.png 的 PSNR 必须是 23.99±0.05 dB",
    "tests.test_enhance.TestReproducibility.test_dataset_average": "15 张平均 PSNR 必须是 18.39±0.1 dB",
    # ---- 算法：滤波半径 ----
    "tests.test_enhance.TestAutoRadius.test_eval_size_keeps_radius_2": "评测图（600×400）的滤波半径必须仍是 2",
    "tests.test_enhance.TestAutoRadius.test_large_image_gets_bigger_radius": "大图自动用更大的滤波半径",
    "tests.test_enhance.TestAutoRadius.test_never_below_minimum": "小图半径不低于下限 2",
    # ---- 指标：PSNR / SSIM ----
    "tests.test_metrics.TestMetrics.test_psnr_identical": "相同两张图 PSNR 应为无穷大（返回 99）",
    "tests.test_metrics.TestMetrics.test_psnr_known_value": "PSNR 公式正确（手算 20 dB 对得上）",
    "tests.test_metrics.TestMetrics.test_ssim_identical": "相同两张图 SSIM 应为 1.0",
    "tests.test_metrics.TestMetrics.test_ssim_range": "SSIM 落在 [-1, 1] 区间",
    "tests.test_metrics.TestMetrics.test_ssim_monotonic_in_noise": "噪声越大 SSIM 越低（指标对噪声敏感）",
    "tests.test_metrics.TestMetrics.test_gaussian_kernel_sums_to_one": "高斯核已归一化（和为 1）",
    # ---- 指标：无参考诊断 ----
    "tests.test_metrics.TestDiagnose.test_over_exposure_detected": "全白图被判为过曝",
    "tests.test_metrics.TestDiagnose.test_under_exposure_detected": "全黑图被判为欠曝",
    "tests.test_metrics.TestDiagnose.test_noise_increases_with_noise": "加噪后噪声估计明显上升",
    "tests.test_metrics.TestDiagnose.test_color_cast_detected": "偏红图能检出色偏",
    "tests.test_metrics.TestDiagnose.test_no_cast_for_gray": "纯灰图没有色偏",
    "tests.test_metrics.TestDiagnose.test_diagnose_returns_all_fields": "诊断返回全部字段，综合分在 0~100",
    "tests.test_metrics.TestDiagnose.test_describe_mentions_problems": "问题描述里会点出「欠曝」",
    # ---- 网页 ----
    "tests.test_web.WebServerCase.test_homepage_renders": "首页 200，关键元素都在",
    "tests.test_web.WebServerCase.test_render_returns_jpeg": "/render 返回真正的 JPEG（魔数 FF D8）",
    "tests.test_web.WebServerCase.test_info_endpoint": "/api/info 场景标签合法、几何均值 > 0",
    "tests.test_web.WebServerCase.test_metrics_endpoint_has_histogram": "/api/metrics 返回 24 桶直方图与四项指标",
    "tests.test_web.WebServerCase.test_thumbnail": "/thumb 返回 JPEG 缩略图",
    "tests.test_web.WebServerCase.test_missing_image_returns_404": "不存在的图返回 404，不是 500",
    "tests.test_web.WebServerCase.test_health": "/health 返回 ok",
    "tests.test_web.WebServerCase.test_upload_then_render_then_download": "上传 → 渲染 → 下载 PNG 全链路",
    "tests.test_web.WebServerCase.test_batch_endpoint": "/api/batch 批量返回 2 条结果",
    "tests.test_web.WebServerCase.test_batch_skips_missing_id": "批量时单张失效不拖垮整批（回归测试）",
    "tests.test_web.WebServerCase.test_batch_all_missing_returns_message": "全部失效时返回友好错误",
    "tests.test_web.WebServerCase.test_options_endpoint": "「帮我挑亮度」返回 4 档且恰好 1 个推荐",
    "tests.test_web.WebServerCase.test_download_all_returns_zip": "打包下载返回真正的 zip（魔数 PK）",
    "tests.test_web.WebServerCase.test_batch_page_renders": "批量页面能打开",
    "tests.test_web.WebServerCase.test_verify_page_renders": "自检页面能打开",
    "tests.test_web.WebServerCase.test_verify_endpoint_runs_checks": "/api/verify 六条检查全部通过",
    "tests.test_web.WebServerCase.test_assets_served": "/assets 静态图片能正确返回",
    "tests.test_web.WebServerCase.test_upload_rejects_garbage": "上传非图片数据返回 400",
}

GROUPS = {
    "test_enhance.TestUtils": "算法 · 基础算子",
    "test_enhance.TestBIMEF": "算法 · 主方法行为",
    "test_enhance.TestBaselines": "算法 · 与基线对比",
    "test_enhance.TestAnalyze": "算法 · 场景判定",
    "test_enhance.TestEvaluate": "算法 · 评测台",
    "test_enhance.TestReproducibility": "算法 · 复现性（最关键）",
    "test_enhance.TestAutoRadius": "算法 · 滤波半径自适应",
    "test_enhance.TestRecommendation": "算法 · 亮度推荐规则",
    "test_metrics.TestMetrics": "指标 · PSNR / SSIM",
    "test_metrics.TestDiagnose": "指标 · 无参考诊断",
    "test_web.WebServerCase": "网页 · 真实 HTTP 接口",
}


def _flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _flatten(item)
        else:
            yield item


def _group_of(test_id: str) -> str:
    for key, label in GROUPS.items():
        if key in test_id:
            return label
    return "其他"


def run(verbose: bool = True) -> int:
    """运行全部测试并打印人话报告，返回进程退出码（0 = 全过）。"""
    import sys

    sys.path.insert(0, str(ROOT))
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    tests = list(_flatten(suite))

    from .progress import Progress

    bar = Progress(total=len(tests), label="测试")
    name_of = {t.id(): DESCRIPTIONS.get(t.id(), t.id().rsplit(".", 1)[-1]) for t in tests}

    passed: set[str] = set()
    failed: dict[str, str] = {}
    timings: dict[str, float] = {}

    class _Result(unittest.TextTestResult):
        def startTest(self, test):
            self._t0 = time.perf_counter()
            super().startTest(test)

        def stopTest(self, test):
            timings[test.id()] = (time.perf_counter() - self._t0) * 1000
            super().stopTest(test)
            bar.update(1, suffix=name_of.get(test.id(), ""))

        def addSuccess(self, test):
            super().addSuccess(test)
            passed.add(test.id())

        def addFailure(self, test, err):
            super().addFailure(test, err)
            failed[test.id()] = self._exc_info_to_string(err, test).strip().splitlines()[-1]

        def addError(self, test, err):
            super().addError(test, err)
            failed[test.id()] = self._exc_info_to_string(err, test).strip().splitlines()[-1]

    t0 = time.perf_counter()
    runner = unittest.TextTestRunner(stream=open("nul", "w"), verbosity=0, resultclass=_Result)
    runner.run(suite)
    total = time.perf_counter() - t0
    bar.close("")

    # 按 GROUPS 里定义的顺序输出，而不是按类名的字母序
    order = {label: i for i, label in enumerate(GROUPS.values())}
    tests.sort(key=lambda t: (order.get(_group_of(t.id()), 99), t.id()))

    current = None
    for test in tests:
        tid = test.id()
        group = _group_of(tid)
        if group != current:
            current = group
            print(f"\n【{group}】")
        mark = "✓" if tid in passed else "✗"
        desc = DESCRIPTIONS.get(tid, tid.rsplit(".", 1)[-1])
        ms = timings.get(tid, 0.0)
        print(f"  {mark} {desc:<46s} {ms:6.1f} ms")
        if tid in failed:
            print(f"      └─ {failed[tid]}")

    ok = len(passed)
    n = len(tests)
    print("\n" + "─" * 62)
    if failed:
        print(f"  {ok} / {n} 通过，{len(failed)} 个失败，用时 {total:.1f} 秒")
    else:
        print(f"  全部通过：{ok} / {n}，用时 {total:.1f} 秒")
    print("─" * 62)
    return 0 if not failed else 1
