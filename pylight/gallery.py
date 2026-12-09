"""网页里的两个扩展功能：批量处理、亮度试选。

为什么单独一个模块：web.py 已经够长了，这两块是"给普通人用"的逻辑，
和底层算法无关，分开放更好维护。
"""

from __future__ import annotations

import base64
import io as _io
import zipfile

import numpy as np

from . import diagnose, io, methods

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

# 批量页和"挑亮度"都用这个小尺寸，保证一屏能放得下、也算得快
THUMB_EDGE = 420
BATCH_EDGE = 640
ZIP_EDGE = 1200

# 认为"高光没被切坏"的过曝上限
SAFE_OVER = 0.02

# 亮度选项：不给数字，给"感觉"
BRIGHTNESS_OPTIONS = (
    (0.30, "偏暗"),
    (0.36, "自然"),
    (0.42, "明亮"),
    (0.50, "很亮"),
)


def _jpeg_b64(arr: np.ndarray, quality: int = 82) -> str:
    buf = _io.BytesIO()
    Image.fromarray(io.to_uint8(arr)).save(
        buf, format="JPEG", quality=quality, subsampling=0, optimize=False
    )
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def brightness_options(img: np.ndarray) -> list[dict]:
    """把同一张图按几种亮度各渲一遍，附上简单指标和推荐标记。

    推荐规则：在过曝不超过 2% 的选项里挑最亮的。
    "能亮就亮，但别把高光切掉"——这条比任何打分都更好解释。
    """
    small = io.resize_to_long_edge(img, THUMB_EDGE)
    out: list[dict] = []
    for target, label in BRIGHTNESS_OPTIONS:
        rendered = methods.enhance(small, methods.Params(target=target))
        d = diagnose.diagnose(rendered)
        out.append(
            {
                "target": target,
                "label": label,
                "image": _jpeg_b64(rendered),
                "over": round(d["over"], 5),
                "score": d["score"],
                "mean": round(d["mean"], 4),
            }
        )

    best = pick_recommended(out)
    for o in out:
        o["recommended"] = o is best
    return out


def pick_recommended(options: list[dict]) -> dict:
    """挑一个推荐项。

    规则：在"高光还没被切坏"（过曝 <= SAFE_OVER）的选项里挑**最亮**的那个；
    如果一个都没有（极端大光比的照片，四档都会过曝），就退而求其次，
    挑**过曝最少**的那个——而不是最亮的。

    不用综合分：实测四档的综合分只差 0.5，区分度太低；
    而过曝从 0% 跳到 4% 是肉眼看得见的差别。
    """
    safe = [o for o in options if o["over"] <= SAFE_OVER]
    if safe:
        return max(safe, key=lambda o: o["target"])
    return min(options, key=lambda o: o["over"])


def batch_render(items: list[tuple[str, np.ndarray]], target: float) -> list[dict]:
    """批量渲染：每张图只算一次，同时返回缩略图和指标。"""
    out: list[dict] = []
    for uid, img in items:
        small = io.resize_to_long_edge(img, BATCH_EDGE)
        rendered = methods.enhance(small, methods.Params(target=target))
        d = diagnose.diagnose(rendered)
        out.append(
            {
                "id": uid,
                "image": _jpeg_b64(rendered),
                "width": small.shape[1],
                "height": small.shape[0],
                "over": round(d["over"], 5),
                "score": d["score"],
                "contrast": round(d["contrast"], 4),
            }
        )
    return out


def build_zip(items: list[tuple[str, str, np.ndarray]], target: float) -> bytes:
    """把所有图按 1200 长边增强后打包成 zip。"""
    buf = _io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for uid, name, img in items:
            small = io.resize_to_long_edge(img, ZIP_EDGE)
            rendered = methods.enhance(small, methods.Params(target=target))
            png = _io.BytesIO()
            Image.fromarray(io.to_uint8(rendered)).save(png, format="PNG", optimize=False)
            stem = name.rsplit(".", 1)[0] or uid
            zf.writestr(f"{stem}_enhanced.png", png.getvalue())
    return buf.getvalue()
