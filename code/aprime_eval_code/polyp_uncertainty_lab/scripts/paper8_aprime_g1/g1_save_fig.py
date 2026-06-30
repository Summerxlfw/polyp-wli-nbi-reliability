#!/usr/bin/env python3
"""G1 三联导出工具: svg + pdf + png(≥300dpi)。

polyp_uncertainty_lab 历史 save_fig 只导 png+pdf(G2/A'/paper8 系脚本 0 个 svg savefig);
handoff 字段6 step2-5 硬要求 svg|pdf|png 三联。本模块封装三联导出,后端 FigureCanvasSVG 已验证可用。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def save_fig_tri(fig, out_stem: Path | str, *, dpi: int = 300, close: bool = True) -> dict[str, str]:
    """三联导出 svg + pdf + png。

    Args:
        fig: matplotlib Figure.
        out_stem: 输出路径(不含扩展名),或含 .png 的完整路径(自动去后缀).
        dpi: png 分辨率(handoff 要求 ≥300).
        close: 导出后是否 plt.close(fig).

    Returns:
        {ext: abs_path} 三联绝对路径 dict.
    """
    stem = Path(out_stem)
    if stem.suffix:  # 传了 .png/.pdf 等就去掉
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for ext in ("svg", "pdf", "png"):
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p, format=ext, dpi=dpi, bbox_inches="tight")
        paths[ext] = str(p)
    if close:
        plt.close(fig)
    return paths
