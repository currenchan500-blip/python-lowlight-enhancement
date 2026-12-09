"""图像读写：统一成 float64、0~1、H×W×3 的数组。

整个项目只在这一处依赖 Pillow。如果没装，报错信息会直接告诉你装什么。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    from PIL import Image

    _HAS_PIL = True
except Exception:  # pragma: no cover
    _HAS_PIL = False


def _require_pil() -> None:
    if not _HAS_PIL:
        raise RuntimeError(
            "需要 Pillow 才能读写图片，请先执行：pip install -r requirements.txt"
        )


def load(path: str | Path) -> np.ndarray:
    """读一张图，返回 (H, W, 3) 的 float64，范围 [0, 1]。"""
    _require_pil()
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    return arr


def save(arr: np.ndarray, path: str | Path) -> None:
    """保存 [0,1] 的浮点数组为 PNG。"""
    _require_pil()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(to_uint8(arr))
    img.save(path)


def save_gray(arr: np.ndarray, path: str | Path) -> None:
    """保存单通道（照度图 / 反射率）为 PNG，会自动归一化到 0~255。"""
    _require_pil()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(arr, dtype=np.float64)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-12:
        a = np.zeros_like(a)
    else:
        a = (a - lo) / (hi - lo)
    Image.fromarray((a * 255.0).round().astype(np.uint8)).save(path)


def resize(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """双线性缩放（用 Pillow，它在依赖列表里）。float 数组进、float 数组出。"""
    _require_pil()
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        img = Image.fromarray(a.astype(np.float32), mode="F").resize(
            (width, height), Image.BILINEAR
        )
        return np.asarray(img, dtype=np.float64)
    channels = [
        np.asarray(
            Image.fromarray(a[..., c].astype(np.float32), mode="F").resize(
                (width, height), Image.BILINEAR
            ),
            dtype=np.float64,
        )
        for c in range(a.shape[2])
    ]
    return np.stack(channels, axis=2)


def resize_to_long_edge(arr: np.ndarray, long_edge: int) -> np.ndarray:
    """按长边等比缩放；已经比目标小就原样返回。"""
    h, w = arr.shape[:2]
    if max(h, w) <= long_edge:
        return arr
    scale = long_edge / float(max(h, w))
    return resize(arr, max(1, int(round(w * scale))), max(1, int(round(h * scale))))


def to_uint8(arr: np.ndarray) -> np.ndarray:
    return (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def save_side_by_side(images: list[np.ndarray], path: str | Path, gap: int = 6) -> None:
    """把几张图横向拼起来（用于论文式的前后对比图）。"""
    _require_pil()
    arrays = [np.clip(np.asarray(im, dtype=np.float64), 0, 1) for im in images]
    h = max(a.shape[0] for a in arrays)
    total_w = sum(a.shape[1] for a in arrays) + gap * (len(arrays) - 1)
    canvas = np.ones((h, total_w, 3), dtype=np.float64)
    x = 0
    for a in arrays:
        hh, ww = a.shape[:2]
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=2)
        canvas[:hh, x : x + ww] = a
        x += ww + gap
    save(canvas, path)
