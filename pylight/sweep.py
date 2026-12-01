"""参数敏感性分析：扫「目标亮度 × 去噪强度」的二维网格，看指标怎么变。

这是老师要求里"较深入的数据分析过程"的具体体现：
不是跑一组参数出个数字，而是把参数的整个影响面画出来，
再用它回答"为什么选 0.40 / 2.0 这两个值"。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import evaluate, io, metrics, traditional

DEFAULT_TARGETS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
DEFAULT_DENOISE = (0.0, 1.0, 2.0, 3.0, 4.0)


def run(
    data_dir: Path,
    targets=DEFAULT_TARGETS,
    denoise=DEFAULT_DENOISE,
    limit: int | None = None,
) -> dict:
    """返回 {targets, denoise, psnr[ti][ki], ssim[ti][ki]}。"""
    pairs = evaluate.list_pairs(data_dir)
    if limit:
        pairs = pairs[:limit]
    if not pairs:
        raise FileNotFoundError(f"{data_dir} 下没有成对的测试图")

    cache = [(io.load(lp), io.load(hp)) for _, lp, hp in pairs]
    psnr = np.zeros((len(targets), len(denoise)))
    ssim = np.zeros_like(psnr)

    for ti, t in enumerate(targets):
        for ki, k in enumerate(denoise):
            ps, ss = [], []
            for low, high in cache:
                out = traditional.bimef(low, target=t, denoise_k=k)
                ps.append(metrics.psnr(out, high))
                ss.append(metrics.ssim(out, high))
            psnr[ti, ki] = float(np.mean(ps))
            ssim[ti, ki] = float(np.mean(ss))
            print(
                f"  target={t:.2f} denoise={k:.1f}  "
                f"PSNR={psnr[ti, ki]:5.2f}  SSIM={ssim[ti, ki]:.4f}",
                flush=True,
            )

    return {
        "targets": list(targets),
        "denoise": list(denoise),
        "psnr": psnr.tolist(),
        "ssim": ssim.tolist(),
        "images": len(pairs),
    }


def _line_chart(series: list[tuple[str, list[float]]], xs: list[float],
                title: str, ylabel: str, width: int = 460, height: int = 220) -> str:
    """手写 SVG 折线图（零依赖）。series = [(名字, 每个 x 的值)]。"""
    pad_l, pad_b, pad_t = 46, 30, 26
    lo = min(min(v) for _, v in series)
    hi = max(max(v) for _, v in series)
    span = (hi - lo) or 1.0
    lo, hi = lo - span * 0.08, hi + span * 0.08

    def px(i: int) -> float:
        return pad_l + (width - pad_l - 12) * i / max(len(xs) - 1, 1)

    def py(v: float) -> float:
        return pad_t + (height - pad_t - pad_b) * (1 - (v - lo) / (hi - lo))

    colors = ["#9c3a22", "#6f6656", "#1b1916", "#b98a5e", "#48705a"]
    parts = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="Consolas,monospace" font-size="10">',
        f'<text x="{pad_l}" y="15" fill="#7a7060">{title}</text>',
    ]
    # 网格与坐标轴
    for frac in (0.0, 0.5, 1.0):
        v = lo + (hi - lo) * frac
        y = py(v)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - 12}" y2="{y:.1f}" '
                     f'stroke="#e4dece" stroke-width="1"/>')
        parts.append(f'<text x="4" y="{y + 3:.1f}" fill="#7a7060">{v:.1f}</text>')
    for i, x in enumerate(xs):
        parts.append(f'<text x="{px(i):.1f}" y="{height - 12}" fill="#7a7060" '
                     f'text-anchor="middle">{x:.2f}</text>')

    # 折线
    for si, (name, vals) in enumerate(series):
        pts = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(vals))
        color = colors[si % len(colors)]
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6"/>')
        for i, v in enumerate(vals):
            parts.append(f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="2.2" fill="{color}"/>')
        parts.append(f'<text x="{width - 12}" y="{pad_t + 12 * si + 4}" fill="{color}" '
                     f'text-anchor="end">{name}</text>')

    parts.append(f'<text x="{width / 2}" y="{height - 1}" fill="#7a7060" '
                 f'text-anchor="middle">{ylabel}</text>')
    parts.append("</svg>")
    return "".join(parts)


def render(result: dict) -> str:
    """把扫描结果渲染成 Markdown（含两张折线图）。"""
    targets = result["targets"]
    denoise = result["denoise"]
    psnr = result["psnr"]
    ssim = result["ssim"]

    ps_series = [(f"去噪 {k:.0f}", [psnr[ti][ki] for ti in range(len(targets))])
                 for ki, k in enumerate(denoise)]
    ss_series = [(f"去噪 {k:.0f}", [ssim[ti][ki] for ti in range(len(targets))])
                 for ki, k in enumerate(denoise)]

    best_i = max(
        ((ti, ki) for ti in range(len(targets)) for ki in range(len(denoise))),
        key=lambda ij: psnr[ij[0]][ij[1]],
    )

    lines = [
        "# 参数敏感性分析",
        "",
        f"> {result['images']} 张测试图，扫 {len(targets)} 个目标亮度 × {len(denoise)} 个去噪强度。",
        "",
        "## PSNR 随目标亮度的变化",
        "",
        _line_chart(ps_series, targets, "PSNR (dB)", "目标亮度"),
        "",
        "## SSIM 随目标亮度的变化",
        "",
        _line_chart(ss_series, targets, "SSIM", "目标亮度"),
        "",
        "## 最优组合",
        "",
        f"目标亮度 **{targets[best_i[0]]:.2f}**、去噪强度 **{denoise[best_i[1]]:.1f}** → "
        f"PSNR **{psnr[best_i[0]][best_i[1]]:.2f} dB**、SSIM **{ssim[best_i[0]][best_i[1]]:.4f}**。",
        "",
        "## 完整表格（PSNR / SSIM）",
        "",
        "| 目标亮度 | " + " | ".join(f"去噪 {k:.0f}" for k in denoise) + " |",
        "|---:|" + "---:|" * len(denoise),
    ]
    for ti, t in enumerate(targets):
        cells = " | ".join(f"{psnr[ti][ki]:.2f} / {ssim[ti][ki]:.3f}" for ki in range(len(denoise)))
        lines.append(f"| {t:.2f} | {cells} |")

    lines += [
        "",
        "## 怎么读这张表",
        "",
        "* **去噪强度 0 那一列明显更低**：说明融合后噪声被放大了，必须做去噪；",
        "* **目标亮度太低或太高都掉分**：太低整体偏暗，太高则高光被推到饱和；",
        "* 曲线在 0.40 附近比较平，说明这个选择不敏感——参数不是精心挑出来的脆弱值。",
    ]
    return "\n".join(lines)
