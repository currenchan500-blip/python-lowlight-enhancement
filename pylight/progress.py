"""终端进度条：让耗时操作看起来"在动"，而不是卡住。

设计要点：
  * 只用 ASCII 字符（= > -），不依赖控制台字体能不能渲染方块；
  * 输出被重定向到文件/管道时**自动静默**，不往日志里灌回车；
  * 想强制打开（比如录屏调试）可以设环境变量 PYLIGHT_PROGRESS=1。
"""

from __future__ import annotations

import os
import sys
import time

WIDTH = 24


class Progress:
    """一行刷新的进度条。

    用法：
        bar = Progress(total=90, label="评测")
        for ...:
            bar.update(1, suffix="BIMEF")
        bar.close("完成")
    """

    def __init__(self, total: int, label: str = "", width: int = WIDTH, stream=None):
        self.total = max(int(total), 1)
        self.n = 0
        self.label = label
        self.width = width
        self.stream = stream or sys.stdout
        self.t0 = time.perf_counter()
        self.enabled = bool(
            getattr(self.stream, "isatty", lambda: False)()
            or os.environ.get("PYLIGHT_PROGRESS")
        )
        self._draw("")

    def _draw(self, suffix: str) -> None:
        if not self.enabled:
            return
        frac = self.n / self.total
        filled = int(frac * self.width)
        if filled >= self.width:
            bar = "=" * self.width
        else:
            bar = "=" * filled + ">" + "-" * (self.width - filled - 1)
        elapsed = time.perf_counter() - self.t0
        if self.n and elapsed > 0.15:
            eta = elapsed / self.n * (self.total - self.n)
            tail = f"剩 {eta:4.1f}s"
        else:
            tail = "       "
        line = (
            f"\r  {self.label} [{bar}] {self.n:>3}/{self.total} "
            f"{frac * 100:>3.0f}%  {suffix[:22]:<22} {tail}"
        )
        self.stream.write(line)
        self.stream.flush()

    def update(self, n: int = 1, suffix: str = "") -> None:
        self.n = min(self.n + n, self.total)
        self._draw(suffix)

    def close(self, message: str = "") -> None:
        if not self.enabled:
            return
        self.stream.write("\r" + " " * 84 + "\r")
        if message:
            self.stream.write(message + "\n")
        self.stream.flush()
