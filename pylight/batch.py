"""批量处理：把一个文件夹里的照片全部增强，输出对比图和 CSV 汇总。

这是"从滤镜变成工具"的那一步：单张图是演示，一整个文件夹才是能用的东西。
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from . import diagnose, io, methods

SUPPORTED = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MAX_EDGE = 1600


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        raise FileNotFoundError(f"目录不存在：{folder}")
    files = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in SUPPORTED]
    if not files:
        raise FileNotFoundError(f"{folder} 下没有支持的图片（{'/'.join(sorted(SUPPORTED))}）")
    return files


def process(
    src: Path,
    out_dir: Path,
    target: float = methods.Params().target,
    max_edge: int = MAX_EDGE,
) -> list[dict]:
    """逐张增强，写入 before/after/compare 三种图，返回逐图指标。"""
    files = list_images(src)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for i, path in enumerate(files, 1):
        img = io.load(path)
        small = io.resize_to_long_edge(img, max_edge)

        t0 = time.perf_counter()
        enhanced = methods.enhance(small, methods.Params(target=target))
        seconds = time.perf_counter() - t0

        stem = path.stem
        io.save(small, out_dir / f"{stem}_before.jpg")
        io.save(enhanced, out_dir / f"{stem}_after.jpg")
        io.save_side_by_side([small, enhanced], out_dir / f"{stem}_compare.jpg")

        d = diagnose.diagnose(enhanced)
        rows.append(
            {
                "file": path.name,
                "width": small.shape[1],
                "height": small.shape[0],
                "seconds": round(seconds, 3),
                "over_exposure": d["over"],
                "noise": d["noise"],
                "contrast": d["contrast"],
                "quality": d["score"],
            }
        )
        print(
            f"  [{i}/{len(files)}] {path.name:28s} {seconds * 1000:5.0f} ms  "
            f"过曝 {d['over'] * 100:4.1f}%  质量 {d['score']:5.1f}",
            flush=True,
        )

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows


def summarize(rows: list[dict]) -> dict:
    return {
        "count": len(rows),
        "mean_seconds": round(float(np.mean([r["seconds"] for r in rows])), 3),
        "mean_quality": round(float(np.mean([r["quality"] for r in rows])), 1),
        "mean_over": round(float(np.mean([r["over_exposure"] for r in rows])), 5),
    }
