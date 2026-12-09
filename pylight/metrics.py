"""质量指标：PSNR / SSIM，自己实现，不依赖 scikit-image。

SSIM 的公式和窗口参数与论文一致（11×11 高斯窗，σ=1.5，C1=0.01²，C2=0.03²），
和原项目 metrics.py 的设定相同，所以数字可以直接对比。
"""

from __future__ import annotations

import numpy as np


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """峰值信噪比（单位 dB），输入范围 0~1。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(-10.0 * np.log10(mse))


def gaussian_kernel(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(size) - size // 2
    k = np.exp(-(x**2) / (2.0 * sigma**2))
    return k / k.sum()


def _conv1d_same(x: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """沿一条轴做 "same" 卷积，不引入 scipy。

    实现方式是"移位相加"：把输入沿该轴平移 i 个位置、乘上 kernel[i] 再累加。
    比构建滑动窗口更方便也更省内存（窗口法要物化 N×11 的大数组）。
    """
    r = len(kernel) // 2
    pad = [(r, r) if a == axis else (0, 0) for a in range(x.ndim)]
    xp = np.pad(x, pad, mode="reflect")
    out = np.zeros_like(x)
    n = x.shape[axis]
    for i, k in enumerate(kernel):
        sl = [slice(None)] * x.ndim
        sl[axis] = slice(i, i + n)
        out += k * xp[tuple(sl)]
    return out


def _gaussian_blur(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return _conv1d_same(_conv1d_same(x, kernel, axis=0), kernel, axis=1)


def ssim(a: np.ndarray, b: np.ndarray, size: int = 11, sigma: float = 1.5) -> float:
    """结构相似度。彩色图逐通道计算后取平均（与原项目一致）。"""
    a = np.clip(np.asarray(a, dtype=np.float64), 0.0, 1.0)
    b = np.clip(np.asarray(b, dtype=np.float64), 0.0, 1.0)
    if a.ndim == 2:
        a = a[..., None]
        b = b[..., None]

    kernel = gaussian_kernel(size, sigma)
    c1 = 0.01**2
    c2 = 0.03**2
    scores = []
    for c in range(a.shape[2]):
        x = a[..., c]
        y = b[..., c]
        mu_x = _gaussian_blur(x, kernel)
        mu_y = _gaussian_blur(y, kernel)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x2 = _gaussian_blur(x * x, kernel) - mu_x2
        sig_y2 = _gaussian_blur(y * y, kernel) - mu_y2
        sig_xy = _gaussian_blur(x * y, kernel) - mu_xy
        num = (2 * mu_xy + c1) * (2 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        scores.append(float(np.mean(num / den)))
    return float(np.mean(scores))
