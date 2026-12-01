"""统一入口：主方法 BIMEF + 四个对照基线。

整个项目只有一条增强路径——没有模型、没有可选依赖、没有降级分支。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import traditional


@dataclass
class Params:
    """界面上只暴露一个滑块：目标亮度。其余是方法常量。"""

    target: float = traditional.BIMEF_TARGET
    exposure: float = traditional.BIMEF_EXPOSURE
    denoise_k: float = traditional.BIMEF_DENOISE

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def enhance(img: np.ndarray, params: Params | None = None) -> np.ndarray:
    """主入口。"""
    p = params or Params()
    return traditional.bimef(
        img, target=p.target, exposure=p.exposure, denoise_k=p.denoise_k
    )


def analyze(img: np.ndarray) -> dict:
    """给界面用的一句话诊断，不做任何路由（只有一条路径）。"""
    gray = np.clip(img.mean(axis=2) if img.ndim == 3 else img, 1e-4, 1.0)
    geo = float(np.exp(np.log(gray).mean()))
    if geo < 0.08:
        scene = "极暗"
        reason = f"几何均值 {geo:.3f}，会合成两路曝光，暗部按权重取更亮的那一路"
    elif geo < 0.20:
        scene = "偏暗"
        reason = f"几何均值 {geo:.3f}，融合后整体提亮，高光由更暗的那一路守住"
    elif geo < 0.35:
        scene = "略暗"
        reason = f"几何均值 {geo:.3f}，提亮幅度较小，主要做局部对比度恢复"
    else:
        scene = "正常曝光"
        reason = f"几何均值 {geo:.3f}，这张图本来就不暗，提升会很轻微"
    return {
        "scene": scene,
        "reason": reason,
        "geo": round(geo, 4),
        "p50": round(float(np.percentile(gray, 50)), 4),
        "noise": round(traditional.estimate_noise(np.asarray(img, dtype=np.float64)), 6),
    }


METHODS = {
    "gamma": ("Gamma 基线", lambda img: traditional.enhance_gamma(img, 0.4)),
    "clahe": ("CLAHE 分块均衡", traditional.clahe),
    "lime": ("LIME 光照图估计", traditional.lime),
    "dong": ("Dong 倒置暗通道", traditional.dong_invert),
    "varretinex": ("变分 Retinex（L1 先验）", traditional.variational_retinex),
    "bimef": ("BIMEF 多曝光融合（本方法）", lambda img: enhance(img)),
}
