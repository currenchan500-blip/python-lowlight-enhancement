"""无参考质量诊断：不看真值，也能说出增强结果好在哪、坏在哪。

为什么需要它：
    真实照片没有"正常曝光的真值图"，所以 PSNR/SSIM 用不了。
    但我们可以直接测量结果本身有没有毛病——过曝、欠曝、噪声、色偏、发灰。

这几个指标也用来判断一张处理完的图有没有毛病。
"""

from __future__ import annotations

import math

import numpy as np

OVER_THRESHOLD = 0.98
UNDER_THRESHOLD = 0.02


def over_exposure(img: np.ndarray, thr: float = OVER_THRESHOLD) -> float:
    """过曝比例：有多少像素被推到接近纯白（信息被切掉了）。"""
    return float(np.mean(img > thr))


def under_exposure(img: np.ndarray, thr: float = UNDER_THRESHOLD) -> float:
    """欠曝比例：有多少像素还是接近纯黑（没救回来）。"""
    return float(np.mean(img < thr))


def noise_level(img: np.ndarray) -> float:
    """Immerkær 快速噪声估计。

    思路：用拉普拉斯核 [[1,-2,1],[-2,4,-2],[1,-2,1]] 卷积，噪声在核上的响应
    远大于平滑区域，取绝对值均值再乘一个常数就能估计噪声标准差。
    这个方法不需要知道噪声模型，一行卷积就能算，是经典做法。
    """
    gray = img.mean(axis=2) if img.ndim == 3 else img
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    k = (
        gray[:-2, :-2] - 2 * gray[:-2, 1:-1] + gray[:-2, 2:]
        - 2 * gray[1:-1, :-2] + 4 * gray[1:-1, 1:-1] - 2 * gray[1:-1, 2:]
        + gray[2:, :-2] - 2 * gray[2:, 1:-1] + gray[2:, 2:]
    )
    return float(np.mean(np.abs(k)) * math.sqrt(math.pi / 2.0) / 6.0)


def color_cast(img: np.ndarray) -> float:
    """色偏程度：三通道均值的最大相对偏差（灰度世界假设）。"""
    means = img.reshape(-1, 3).mean(axis=0)
    avg = float(means.mean())
    if avg < 1e-6:
        return 0.0
    return float(np.max(np.abs(means - avg)) / avg)


def contrast(img: np.ndarray) -> float:
    """RMS 对比度 = 标准差 / 均值。太低说明画面发灰。"""
    gray = img.mean(axis=2) if img.ndim == 3 else img
    m = float(gray.mean())
    if m < 1e-6:
        return 0.0
    return float(gray.std() / m)


def diagnose(img: np.ndarray) -> dict:
    """一次性算全部指标，并给出 0~100 的综合分。

    综合分的权重是人为定的（可解释优先），用来做参数搜索的排序依据。
    """
    over = over_exposure(img)
    under = under_exposure(img)
    noise = noise_level(img)
    cast = color_cast(img)
    con = contrast(img)

    # 各项归一到 [0,1]，1 表示最好
    s_over = float(np.clip(1.0 - over / 0.05, 0.0, 1.0))      # 过曝 5% 就判 0 分
    s_under = float(np.clip(1.0 - under / 0.10, 0.0, 1.0))    # 欠曝 10% 判 0 分
    s_noise = float(np.clip(1.0 - noise / 0.05, 0.0, 1.0))    # 噪声 0.05 判 0 分
    s_cast = float(np.clip(1.0 - cast / 0.15, 0.0, 1.0))      # 色偏 15% 判 0 分
    s_con = float(np.clip(con / 0.6, 0.0, 1.0))               # 对比度 0.6 满分

    score = 100.0 * (
        0.30 * s_con + 0.25 * s_over + 0.20 * s_under + 0.15 * s_noise + 0.10 * s_cast
    )
    return {
        "score": round(score, 2),
        "over": round(over, 5),
        "under": round(under, 5),
        "noise": round(noise, 5),
        "cast": round(cast, 5),
        "contrast": round(con, 5),
        "mean": round(float(img.mean()), 5),
    }


def describe(d: dict) -> list[str]:
    """把诊断结果翻译成人话，用于报告和界面。"""
    notes: list[str] = []
    if d["over"] > 0.02:
        notes.append(f"有 {d['over'] * 100:.1f}% 的像素过曝（高光被切掉）")
    if d["under"] > 0.05:
        notes.append(f"欠曝：还有 {d['under'] * 100:.1f}% 的像素接近纯黑")
    if d["noise"] > 0.02:
        notes.append(f"噪声偏高（估计 σ≈{d['noise']:.3f}），暗部可能被放大")
    if d["cast"] > 0.08:
        notes.append(f"存在色偏（通道均值偏差 {d['cast'] * 100:.1f}%）")
    if d["contrast"] < 0.25:
        notes.append("对比度偏低，画面发灰")
    if not notes:
        notes.append("未发现明显缺陷")
    return notes
