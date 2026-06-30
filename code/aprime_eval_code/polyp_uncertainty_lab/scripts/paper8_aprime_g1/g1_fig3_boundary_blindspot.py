#!/usr/bin/env python3
"""Fig3 — boundary calibration blind spot (8/8 NBI ece_boundary > ece_pixel).

Panel (a) 散点: x=NBI ece_pixel, y=NBI ece_boundary(8 模型 PICCOLO-NBI 聚合 mean),
    对角线 y=x; 8/8 点严格在对角线上方 = boundary 带是校准盲区.
Panel (b) 分组柱: 每模型 ece_pixel(浅) vs ece_boundary(深), 直观显示 boundary >> pixel.

数据源: per_sample_extended_8models.csv 聚合(wli_baseline_ratio.csv 缺 pranet_v2, 故不用).
recount_check: 8 模型 ece 聚合从 per_sample 重算, 7 模型可对 eval_killgate 双源.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from g1_dataload import (
    MODELS_8, FAIL_MODELS, STABLE_MODELS, DISPLAY_NAME,
    load_per_sample, piccolo_nbi_subset,
)

COLOR_FAIL = "#C62828"
COLOR_STABLE = "#2E7D32"
COLOR_NEUTRAL = "#9E9E9E"


def _model_color(m: str) -> str:
    if m in FAIL_MODELS:
        return COLOR_FAIL
    if m in STABLE_MODELS:
        return COLOR_STABLE
    return COLOR_NEUTRAL


def aggregate_ece_8models() -> tuple[dict, dict]:
    """8 模型 × PICCOLO-NBI 的 (ece_pixel_mean, ece_boundary_mean)."""
    nbi = piccolo_nbi_subset(load_per_sample())
    px, bd = {}, {}
    for m in MODELS_8:
        sub = nbi[nbi["model"] == m]
        px[m] = float(np.nanmean(sub["ece_pixel"]))
        bd[m] = float(np.nanmean(sub["ece_boundary"]))
    return px, bd


def build(out_dir: Path) -> tuple[dict[str, str], list[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    px, bd = aggregate_ece_8models()
    plotted: list[dict] = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    ax_s, ax_b = axes

    # ── (a) 散点 ece_pixel vs ece_boundary ──
    order = sorted(MODELS_8, key=lambda m: bd[m] - px[m])  # delta 降序
    for m in order:
        c = _model_color(m)
        ax_s.scatter(px[m], bd[m], s=130, color=c, edgecolor="k", lw=0.9, zorder=3)
        ax_s.annotate(DISPLAY_NAME[m], (px[m], bd[m]), fontsize=8, color=c,
                      xytext=(6, 4), textcoords="offset points")
        plotted.append({"figure_id": "Fig3", "plotted_item": f"{m}_ece_pixel",
                        "source_file": "per_sample_extended_8models.csv", "source_column": "ece_pixel",
                        "source_filter": f"model=={m} & dataset==PICCOLO-NBI (mean)",
                        "plotted_value": round(px[m], 6)})
        plotted.append({"figure_id": "Fig3", "plotted_item": f"{m}_ece_boundary",
                        "source_file": "per_sample_extended_8models.csv", "source_column": "ece_boundary",
                        "source_filter": f"model=={m} & dataset==PICCOLO-NBI (mean)",
                        "plotted_value": round(bd[m], 6)})
    lo = min(min(px.values()), min(bd.values())) * 0.8
    hi = max(max(px.values()), max(bd.values())) * 1.08
    ax_s.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.6, label="y = x (boundary == pixel)")
    ax_s.set_xlim(lo, hi); ax_s.set_ylim(lo, hi)
    ax_s.set_xlabel("NBI pixel-level ECE", fontsize=10)
    ax_s.set_ylabel("NBI boundary-band ECE", fontsize=10)
    n_above = sum(1 for m in MODELS_8 if bd[m] > px[m])
    ax_s.set_title(f"(a) 8/8 models: boundary ECE > pixel ECE  ({n_above}/{len(MODELS_8)} above diagonal)",
                   fontsize=10.5)
    ax_s.legend(fontsize=8, loc="upper left")
    ax_s.grid(True, alpha=0.25)

    # ── (b) 分组柱 ece_pixel vs ece_boundary ──
    models_sorted = sorted(MODELS_8, key=lambda m: bd[m], reverse=True)
    x = np.arange(len(models_sorted))
    w = 0.38
    ax_b.bar(x - w / 2, [px[m] for m in models_sorted], w, label="pixel ECE",
             color="#90CAF9", edgecolor="k", lw=0.5)
    ax_b.bar(x + w / 2, [bd[m] for m in models_sorted], w, label="boundary ECE",
             color=[_model_color(m) for m in models_sorted], edgecolor="k", lw=0.5, alpha=0.85)
    for i, m in enumerate(models_sorted):
        ax_b.text(i + w / 2, bd[m] + 0.005, f"{bd[m] / px[m]:.1f}×" if px[m] > 0 else "",
                  ha="center", fontsize=7.5, color=_model_color(m))
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([DISPLAY_NAME[m] for m in models_sorted], rotation=25, ha="right", fontsize=8.5)
    ax_b.set_ylabel("ECE (PICCOLO-NBI mean)", fontsize=10)
    ax_b.set_title("(b) boundary vs pixel ECE (ratio labeled)", fontsize=10.5)
    ax_b.legend(fontsize=8.5)
    ax_b.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Fig 3 · Boundary-band calibration blind spot under NBI modality shift",
                 fontsize=12)
    fig.text(0.5, -0.02,
             "All 8 WLI-trained models are markedly miscalibrated at the boundary band under NBI "
             "(boundary ECE ≫ pixel ECE), even when overall pixel ECE looks tolerable.",
             ha="center", fontsize=8, style="italic", color="#444")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))

    from g1_save_fig import save_fig_tri
    paths = save_fig_tri(fig, out_dir / "fig3_boundary_calibration_blindspot")
    return paths, plotted


if __name__ == "__main__":
    out = Path("/home/xiat/polyp_uncertainty_lab/runs/paper8_Aprime_g1_figures_2026-06-26/figures")
    paths, plotted = build(out)
    px, bd = aggregate_ece_8models()
    print(f"Fig3 saved: {paths['png']} ; plotted items: {len(plotted)}")
    print("boundary>pixel check:", {m: round(bd[m] > px[m], 3) for m in MODELS_8})
