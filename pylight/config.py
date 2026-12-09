"""全局配置。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EVAL_DIR = DATA_DIR / "eval15"
OUTPUT_DIR = ROOT / "outputs"
ASSETS_DIR = ROOT / "assets"   # 网页用的图片素材

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8800

REPORT_NOTES = [
    "BIMEF 的融合权重、噪声自适应去噪、亮度归一化都是本项目自己实现的，只依赖 numpy。",
    "LIME 和 Dong 两条「先猜光照图再除掉」的路线作为对照，在本数据上都不如融合路线。",
    "所有方法共用同一个亮度归一化步骤，保证比较是公平的。",
]
