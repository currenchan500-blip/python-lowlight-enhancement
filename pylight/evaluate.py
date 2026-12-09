"""批量评测台：把所有方法在所有测试图上跑一遍，产出指标表。

这就是老师要求里的"较深入的数据分析过程"：不是跑一张图看看，而是
方法 × 图像 的完整矩阵，再加上耗时和无参考质量。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import diagnose, io, methods, metrics


@dataclass
class MethodScore:
    name: str
    label: str
    psnr: list[float] = field(default_factory=list)
    ssim: list[float] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)
    quality: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "psnr": round(float(np.mean(self.psnr)), 3) if self.psnr else 0.0,
            "ssim": round(float(np.mean(self.ssim)), 4) if self.ssim else 0.0,
            "seconds": round(float(np.mean(self.seconds)), 3) if self.seconds else 0.0,
            "quality": round(float(np.mean(self.quality)), 2) if self.quality else 0.0,
        }


def list_pairs(data_dir: Path) -> list[tuple[str, Path, Path]]:
    """列出 low/high 成对的测试图。"""
    low_dir = data_dir / "low"
    high_dir = data_dir / "high"
    pairs = []
    for low_path in sorted(low_dir.glob("*.png")):
        high_path = high_dir / low_path.name
        if high_path.exists():
            pairs.append((low_path.stem, low_path, high_path))
    return pairs


def evaluate_all(
    data_dir: Path,
    out_dir: Path | None = None,
    only: list[str] | None = None,
    limit: int | None = None,
    save_images: bool = False,
    verbose: bool = False,
    progress=None,
) -> dict:
    """跑完整评测，返回结构化结果（可直接 json.dump）。"""
    pairs = list_pairs(data_dir)
    if limit:
        pairs = pairs[:limit]
    if not pairs:
        raise FileNotFoundError(f"在 {data_dir} 下没找到成对的 low/high 图片")

    selected = {
        k: v for k, v in methods.METHODS.items() if only is None or k in only
    }
    scores = {k: MethodScore(k, v[0]) for k, v in selected.items()}
    per_image: list[dict] = []

    if out_dir is not None and save_images:
        (out_dir / "results").mkdir(parents=True, exist_ok=True)

    total_steps = len(pairs) * len(selected)
    done = 0
    for stem, low_path, high_path in pairs:
        low = io.load(low_path)
        high = io.load(high_path)
        row = {"image": stem, "methods": {}}

        for key, (label, fn) in selected.items():
            if verbose:
                print(f"      [{stem}] {label} ...", flush=True)
            t0 = time.perf_counter()
            out = fn(low)
            dt = time.perf_counter() - t0

            p = metrics.psnr(out, high)
            s = metrics.ssim(out, high)
            q = diagnose.diagnose(out)["score"]

            scores[key].psnr.append(p)
            scores[key].ssim.append(s)
            scores[key].seconds.append(dt)
            scores[key].quality.append(q)
            row["methods"][key] = {"psnr": round(p, 3), "ssim": round(s, 4), "quality": q}

            if out_dir is not None and save_images:
                io.save(out, out_dir / "results" / key / f"{stem}.png")

            done += 1
            if progress is not None:
                progress(done, total_steps, label)

        per_image.append(row)

    summary = [s.summary() for s in scores.values()]

    # 无参考质量分与 PSNR 的相关系数：用来检验"没有真值时能不能信自己的评分"
    ours = scores.get("bimef")
    correlation = None
    if ours and len(ours.psnr) >= 3:
        corr = np.corrcoef(np.array(ours.quality), np.array(ours.psnr))[0, 1]
        correlation = round(float(corr), 3)

    return {
        "images": len(pairs),
        "summary": summary,
        "per_image": per_image,
        "quality_vs_psnr_corr": correlation,
    }
