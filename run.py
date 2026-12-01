#!/usr/bin/env python
"""低照图像增强 · 命令行入口。

    python run.py              直接启动交互界面（秒开，不做评测）
    python run.py report       跑完整评测并生成报告
    python run.py batch DIR    批量处理整个文件夹
    python run.py sweep        参数敏感性分析（扫目标亮度 × 去噪强度）
    python run.py evaluate     只跑评测，不写报告
    python run.py serve        启动交互界面
    python run.py check        环境自检
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pylight import config, evaluate, methods, report  # noqa: E402


def _setup_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def cmd_evaluate(args) -> dict:
    print("[1/3] 评测中（方法 × 测试图）...")
    result = evaluate.evaluate_all(
        config.EVAL_DIR,
        out_dir=config.OUTPUT_DIR,
        limit=args.limit,
        only=args.methods,
        save_images=args.save_images,
        verbose=bool(args.verbose),
    )
    print(f"      完成：{result['images']} 张图")
    for row in result["summary"]:
        print(
            f"      {row['label']:28s} PSNR={row['psnr']:6.2f}  SSIM={row['ssim']:.4f}"
            f"  {row['seconds']:5.2f}s"
        )
    corr = result.get("quality_vs_psnr_corr")
    if corr is not None:
        print(f"      无参考分与 PSNR 的相关系数：{corr:.3f}")
    return result


def cmd_report(args) -> None:
    result = cmd_evaluate(args)
    path = report.save(result, extra_notes=config.REPORT_NOTES)
    md = path.read_text(encoding="utf-8")
    html_path = report.save_html(md, path.with_suffix(".html"), "评测报告")
    print(f"[2/3] 报告已生成：{path.relative_to(ROOT)}")
    print(f"      可视化：    {html_path.relative_to(ROOT)}   ← 双击用浏览器打开")


def cmd_serve(args) -> None:
    from pylight import web

    web.serve(host=args.host, port=args.port, open_browser=args.open)


def cmd_batch(args) -> None:
    from pylight import batch

    src = Path(args.folder)
    out = Path(args.out) if args.out else config.OUTPUT_DIR / "batch"
    print(f"[批量] 源目录：{src}")
    print(f"[批量] 输出到：{out}")
    rows = batch.process(src, out, target=args.target, max_edge=args.max_edge)
    s = batch.summarize(rows)
    print(
        f"\n完成 {s['count']} 张，平均 {s['mean_seconds'] * 1000:.0f} ms/张，"
        f"平均质量 {s['mean_quality']}，平均过曝 {s['mean_over'] * 100:.2f}%"
    )
    print(f"对比图与 summary.csv 在：{out}")


def cmd_sweep(args) -> None:
    from pylight import sweep

    print("[扫描] 目标亮度 × 去噪强度 ...")
    result = sweep.run(config.EVAL_DIR, limit=args.limit)
    from pylight import report

    md = sweep.render(result)
    path = config.OUTPUT_DIR / "sweep.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md, encoding="utf-8")
    html_path = report.save_html(md, config.OUTPUT_DIR / "sweep.html", "参数敏感性分析")
    print(f"\n扫描结果：{path.relative_to(ROOT)}")
    print(f"可视化：  {html_path.relative_to(ROOT)}   ← 双击用浏览器打开就能看图")
    if args.open:
        import webbrowser

        webbrowser.open(html_path.resolve().as_uri())


def cmd_check(args) -> None:
    print("环境自检")
    print(f"  Python   : {sys.version.split()[0]}")
    print(f"  工作目录 : {ROOT}")
    try:
        import numpy

        print(f"  numpy    : {numpy.__version__}")
    except Exception:
        print("  numpy    : 缺失！请 pip install -r requirements.txt")
    try:
        import PIL

        print(f"  Pillow   : {PIL.__version__}")
    except Exception:
        print("  Pillow   : 缺失！请 pip install -r requirements.txt")
    pairs = evaluate.list_pairs(config.EVAL_DIR)
    print(f"  测试数据 : {len(pairs)} 对（data/eval15/low + high）")
    print(f"  输出目录 : {config.OUTPUT_DIR}")


def cmd_all(args) -> None:
    """不带子命令时直接开界面——不再先跑一遍评测（那要十几秒，像卡死）。"""
    from pylight import web

    web.serve(host=args.host, port=args.port, open_browser=args.open)


def main(argv: list[str] | None = None) -> int:
    _setup_stdout()
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--port", type=int, default=config.DEFAULT_PORT)
    common.add_argument("--host", default=config.DEFAULT_HOST)
    common.add_argument("--open", action="store_true")
    common.add_argument("--limit", type=int, default=None, help="只跑前 N 张图")
    common.add_argument("--methods", nargs="*", default=None, help="只跑指定方法")
    common.add_argument("--verbose", "-v", action="store_true", help="逐张图打印进度")
    common.add_argument("--save-images", action="store_true",
                        help="把每张增强结果也存到 outputs/results/（会慢很多、占几十 MB）")

    parser = argparse.ArgumentParser(
        prog="retinex", description="低照图像增强（纯 numpy，不训练模型）",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("evaluate", parents=[common])
    sub.add_parser("report", parents=[common])
    sub.add_parser("serve", parents=[common])
    sub.add_parser("check", parents=[common])
    p_batch = sub.add_parser("batch", parents=[common])
    p_batch.add_argument("folder", help="要处理的图片文件夹")
    p_batch.add_argument("--out", default=None, help="输出目录")
    p_batch.add_argument("--target", type=float, default=0.40, help="目标亮度")
    p_batch.add_argument("--max-edge", type=int, default=1600, help="长边上限")
    sub.add_parser("sweep", parents=[common])

    args = parser.parse_args(argv)
    handlers = {
        "evaluate": cmd_evaluate,
        "report": cmd_report,
        "serve": cmd_serve,
        "check": cmd_check,
        "batch": cmd_batch,
        "sweep": cmd_sweep,
        None: cmd_all,
    }
    handlers[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
