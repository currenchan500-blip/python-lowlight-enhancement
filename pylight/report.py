"""把评测结果渲染成 Markdown 报告和 SVG 图表（零依赖，不引 matplotlib）。"""

from __future__ import annotations

from pathlib import Path

from . import config


def _bar(value: float, max_value: float, color: str, width: int = 220) -> str:
    ratio = 0.0 if max_value <= 0 else max(0.0, min(1.0, value / max_value))
    return (
        f'<svg width="{width}" height="12" viewBox="0 0 {width} 12">'
        f'<rect width="{width}" height="12" rx="6" fill="#eef1f6"/>'
        f'<rect width="{ratio * width:.1f}" height="12" rx="6" fill="{color}"/>'
        f"</svg>"
    )


def svg_bar_chart(rows: list[tuple[str, float]], title: str, unit: str = "") -> str:
    """横向条形图：方法名 + 数值。"""
    if not rows:
        return ""
    peak = max(v for _, v in rows) or 1.0
    line_h = 26
    width = 460
    height = line_h * len(rows) + 30
    parts = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui,sans-serif">',
        f'<text x="12" y="16" font-size="12" fill="#6b7280">{title}</text>',
    ]
    for i, (label, value) in enumerate(rows):
        y = 30 + i * line_h
        bar_w = 220 * value / peak
        parts.append(f'<text x="12" y="{y + 11}" font-size="12" fill="#111827">{label}</text>')
        parts.append(f'<rect x="150" y="{y}" width="220" height="12" rx="6" fill="#eef1f6"/>')
        parts.append(f'<rect x="150" y="{y}" width="{bar_w:.1f}" height="12" rx="6" fill="#2563eb"/>')
        parts.append(
            f'<text x="380" y="{y + 11}" font-size="12" fill="#374151">'
            f"{value:.2f}{unit}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def render_markdown(result: dict, extra_notes: list[str] | None = None) -> str:
    lines: list[str] = []
    lines.append("# 低照图像增强 · 评测报告")
    lines.append("")
    lines.append(f"> 测试图：{result['images']} 对（LOL eval15）")
    lines.append("")
    lines.append("## 一、总体指标")
    lines.append("")
    lines.append("| 方法 | PSNR (dB) ↑ | SSIM ↑ | 单张耗时 (s) ↓ | 无参考质量 ↑ |")
    lines.append("|------|------------:|-------:|---------------:|-------------:|")
    for row in result["summary"]:
        lines.append(
            f"| {row['label']} | {row['psnr']:.2f} | {row['ssim']:.4f} | "
            f"{row['seconds']:.2f} | {row['quality']:.1f} |"
        )
    lines.append("")

    best_psnr = max(r["psnr"] for r in result["summary"])
    lines.append(svg_bar_chart(
        [(r["label"], r["psnr"]) for r in result["summary"]], "PSNR 对比", " dB"
    ))
    lines.append("")

    lines.append("## 二、逐图结果（本方法）")
    lines.append("")
    lines.append("| 图像 | PSNR (dB) | SSIM |")
    lines.append("|------|----------:|-----:|")
    for row in result["per_image"]:
        m = row["methods"].get("ours")
        if m:
            lines.append(f"| {row['image']}.png | {m['psnr']:.2f} | {m['ssim']:.4f} |")
    lines.append("")

    corr = result.get("quality_vs_psnr_corr")
    lines.append("## 三、无参考质量分靠不靠谱")
    lines.append("")
    if corr is None:
        lines.append("样本太少，无法计算相关性。")
    else:
        judgement = (
            "有一定正相关，可以作为缺真值时的粗略排序依据"
            if corr > 0.3
            else "相关性很弱——说明**没有真值时不能盲目相信无参考指标**"
        )
        lines.append(
            f"无参考综合分与 PSNR 的皮尔逊相关系数：**{corr:.3f}**（{judgement}）。"
        )
        lines.append("")
        lines.append(
            "这个数字本身就是结论：无参考指标只能排除明显坏图，不能替代真值评测。"
        )
    lines.append("")

    if extra_notes:
        lines.append("## 四、说明")
        lines.append("")
        for note in extra_notes:
            lines.append(f"- {note}")
        lines.append("")

    lines.append("## 附：如何复现")
    lines.append("")
    lines.append("```bash")
    lines.append("pip install -r requirements.txt")
    lines.append("python run.py            # 一条命令：评测 + 出图 + 出报告 + 起网页")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def save(result: dict, path: Path | None = None, extra_notes: list[str] | None = None) -> Path:
    path = path or (config.OUTPUT_DIR / "report.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(result, extra_notes), encoding="utf-8")
    return path


# ---------------------------------------------------------------- HTML 导出
_HTML_STYLE = """
body{margin:0;padding:32px 40px;background:#f3efe4;color:#1b1916;
  font:15px/1.7 "Segoe UI","Microsoft YaHei",sans-serif;max-width:900px}
h1{font-family:Georgia,"Songti SC",serif;font-size:26px;font-weight:400;
  margin:0 0 4px;letter-spacing:.5px}
h2{font-family:Georgia,"Songti SC",serif;font-size:19px;font-weight:400;
  margin:30px 0 10px;padding-bottom:6px;border-bottom:1px solid #d3cbb9;color:#9c3a22}
h3{font-size:15px;margin:20px 0 8px}
p,li{color:#3a352c}
blockquote{margin:12px 0;padding:10px 16px;border-left:3px solid #9c3a22;
  background:#efeade;color:#5a5346;font-size:14px}
table{border-collapse:collapse;margin:14px 0;font:13px/1.5 Consolas,monospace}
th,td{border:1px solid #d3cbb9;padding:6px 12px;text-align:right}
th{background:#efeade;font-weight:600;color:#5a5346}
td:first-child,th:first-child{text-align:left}
code{background:#efeade;padding:1px 5px;font:13px Consolas,monospace}
pre{background:#efeade;padding:12px 16px;overflow-x:auto;border:1px solid #d3cbb9}
pre code{background:none;padding:0}
svg{display:block;margin:10px 0}
strong{color:#1b1916}
"""


def md_to_html(md: str, title: str) -> str:
    """极简 Markdown → HTML。只支持本项目报告用到的语法，内联 SVG 原样保留。"""
    import html as _html

    out: list[str] = []
    in_table = False
    in_code = False
    for raw in md.splitlines():
        line = raw.rstrip()
        if line.startswith("```"):
            in_code = not in_code
            out.append("<pre><code>" if in_code else "</code></pre>")
            continue
        if in_code:
            out.append(_html.escape(line))
            continue
        if line.startswith("<svg") or line.endswith("</svg>"):
            out.append(line)                       # 原样输出图表
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue                           # 分隔行
            if not in_table:
                out.append("<table>")
                in_table = True
                tag = "th"
            else:
                tag = "td"
            out.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if not line:
            continue
        if line.startswith("# "):
            out.append(f"<h1>{_html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            out.append(f"<h2>{_html.escape(line[3:])}</h2>")
        elif line.startswith("### "):
            out.append(f"<h3>{_html.escape(line[4:])}</h3>")
        elif line.startswith("> "):
            out.append(f"<blockquote>{_html.escape(line[2:])}</blockquote>")
        elif line.startswith("* "):
            out.append(f"<li>{_html.escape(line[2:])}</li>")
        else:
            out.append(f"<p>{_html.escape(line)}</p>")
    if in_table:
        out.append("</table>")
    body = "\n".join(out)
    # 粗体与行内代码
    import re as _re
    body = _re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", body)
    body = _re.sub(r"`(.+?)`", r"<code>\1</code>", body)
    return (
        f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        f"<title>{_html.escape(title)}</title><style>{_HTML_STYLE}</style></head>"
        f"<body>{body}</body></html>"
    )


def save_html(md: str, path: Path, title: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md_to_html(md, title), encoding="utf-8")
    return path
