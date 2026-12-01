"""网页版自检：在浏览器里现场跑几条关键检查，把结果画出来。

为什么单独做一份：
    `python -m unittest` 要把整个测试套件跑一遍（9 秒），适合开发；
    但演示时需要"点一下就看到对错"。所以这里挑了 6 条最关键的、
    总共一两秒能跑完的检查——本质上是把测试里的核心断言搬到页面上。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import config, evaluate, methods, metrics, traditional

# 与 tests/test_enhance.py 里的复现性断言保持同一组基准值
REFERENCE_PSNR = 23.99
TOLERANCE = 0.05


def _low_high(index: int = 0):
    pairs = evaluate.list_pairs(config.EVAL_DIR)
    _, lp, hp = pairs[index]
    from . import io

    return io.load(lp), io.load(hp)


def check_dependencies() -> tuple[bool, str]:
    import PIL
    import numpy

    return True, f"numpy {numpy.__version__} · Pillow {PIL.__version__}"


def check_dataset() -> tuple[bool, str]:
    pairs = evaluate.list_pairs(config.EVAL_DIR)
    return len(pairs) == 15, f"找到 {len(pairs)} 对测试图（应为 15）"


def check_deterministic() -> tuple[bool, str]:
    low, _ = _low_high()
    a = methods.enhance(low)
    b = methods.enhance(low)
    diff = float(np.abs(a - b).max())
    return diff == 0.0, f"两次运行最大像素差 = {diff:.1e}"


def check_reference_psnr() -> tuple[bool, str]:
    low, high = _low_high()
    value = metrics.psnr(methods.enhance(low), high)
    ok = abs(value - REFERENCE_PSNR) <= TOLERANCE
    return ok, f"1.png 的 PSNR = {value:.2f} dB（应为 {REFERENCE_PSNR}±{TOLERANCE}）"


def check_beats_baseline() -> tuple[bool, str]:
    low, high = _low_high()
    ours = metrics.psnr(methods.enhance(low), high)
    base = metrics.psnr(traditional.enhance_gamma(low, 0.4), high)
    return ours > base, f"本方法 {ours:.2f} dB vs Gamma 基线 {base:.2f} dB"


def check_speed() -> tuple[bool, str]:
    low, _ = _low_high()
    t0 = time.perf_counter()
    methods.enhance(low)
    ms = (time.perf_counter() - t0) * 1000
    return ms < 1000, f"600×400 单张耗时 {ms:.0f} ms"


CHECKS = (
    ("依赖安装", check_dependencies),
    ("示例数据", check_dataset),
    ("结果确定性", check_deterministic),
    ("复现性基准", check_reference_psnr),
    ("优于基线", check_beats_baseline),
    ("运行速度", check_speed),
)


def run_checks() -> dict:
    """依次跑全部检查，返回结构化结果（可直接 json 化）。"""
    results = []
    for name, fn in CHECKS:
        t0 = time.perf_counter()
        try:
            ok, detail = fn()
        except Exception as exc:  # 任何异常都算失败，但要让人看见原因
            ok, detail = False, f"异常：{type(exc).__name__}: {exc}"
        results.append(
            {
                "name": name,
                "ok": bool(ok),
                "detail": detail,
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        )
    passed = sum(1 for r in results if r["ok"])
    return {
        "passed": passed,
        "total": len(results),
        "ok": passed == len(results),
        "results": results,
    }
