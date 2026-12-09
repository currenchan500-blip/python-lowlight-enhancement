#!/usr/bin/env python
"""低照图像增强 · 命令行入口。

    python run.py              直接打开交互界面（秒开）
    python run.py serve        打开交互界面（同上）
    python run.py evaluate     只跑评测，表格打印在终端
    python run.py test         逐条列出 49 个测试的结果
    python run.py batch 目录   批量处理一个文件夹
    python run.py check        环境自检
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pylight import config, evaluate  # noqa: E402


def _setup_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)  # type: ignore[attr-defined]
        except Exception:
            pass


def _print_summary(result: dict) -> None:
    for row in result["summary"]:
        print(
            f"      {row['label']:28s} PSNR={row['psnr']:6.2f}  "
            f"SSIM={row['ssim']:.4f}  {row['seconds']:5.2f}s"
        )
    corr = result.get("quality_vs_psnr_corr")
    if corr is not None:
        print(f"      无参考分与 PSNR 的相关系数：{corr:.3f}")


def cmd_evaluate(args) -> dict:
    from pylight.progress import Progress

    pairs = evaluate.list_pairs(config.EVAL_DIR)
    if args.limit:
        pairs = pairs[: args.limit]
    total = len(pairs) * len(args.methods or evaluate.methods.METHODS)

    print(f"[评测] {len(pairs)} 张图 × 6 个方法 = {total} 次增强")
    bar = Progress(total=total, label="评测")

    def _tick(done, total_steps, label):
        bar.update(done - bar.n, suffix=label)

    result = evaluate.evaluate_all(
        config.EVAL_DIR,
        limit=args.limit,
        only=args.methods,
        progress=_tick,
    )
    bar.close(f"       完成：{result['images']} 张图")
    _print_summary(result)


def cmd_serve(args) -> None:
    from pylight import web

    web.serve(host=args.host, port=args.port, open_browser=args.open)


def cmd_test(args) -> int:
    from pylight import selftest

    return selftest.run()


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
    """不带子命令：直接启动界面（不做评测，秒开）。"""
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

    parser = argparse.ArgumentParser(
        prog="pylight", description="低照图像增强（纯 numpy，不训练模型）",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("evaluate", parents=[common])
    sub.add_parser("serve", parents=[common])
    sub.add_parser("test", parents=[common])
    sub.add_parser("check", parents=[common])
    p_batch = sub.add_parser("batch", parents=[common])
    p_batch.add_argument("folder", help="要处理的图片文件夹")
    p_batch.add_argument("--out", default=None, help="输出目录")
    p_batch.add_argument("--target", type=float, default=0.40, help="目标亮度")
    p_batch.add_argument("--max-edge", type=int, default=1600, help="长边上限")

    args = parser.parse_args(argv)
    handlers = {
        "evaluate": cmd_evaluate,
        "serve": cmd_serve,
        "test": cmd_test,
        "check": cmd_check,
        "batch": cmd_batch,
        None: cmd_all,
    }
    return handlers[args.command](args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
