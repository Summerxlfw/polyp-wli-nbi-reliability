#!/usr/bin/env python3
"""Fig1 — PICCOLO paired-lesion ΔDice + ΔECE_pixel (forest plot).

8 模型纵向 forest, 点 = paired_delta_mean(NBI − WLI, 63 shared lesion bootstrap mean),
水平 errorbar = 95% CI(parse 自 paired_delta_CI). 按升序排列, 失效模型(meganet/caranet)红、
稳定反例(pranet/pranet_v2/aemmamba)绿、中性灰; 显著(paired_delta_sig=yes)实心点, no 空心点.

叙事: C1 = modality-shift silent failure 的 paired-lesion 主测量(不是帧级, 不 inflate)。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from g1_dataload import (
    FORMAL_V1, MODELS_8, FAIL_MODELS, STABLE_MODELS, DISPLAY_NAME,
    load_recount, recount_pivot,
)

COLOR_FAIL = "#C62828"   # 失效(C1/C3 load-bearing)
COLOR_STABLE = "#2E7D32"  # 稳定反例(C2)
COLOR_NEUTRAL = "#9E9E9E"


def _model_color(model: str) -> str:
    if model in FAIL_MODELS:
        return COLOR_FAIL
    if model in STABLE_MODELS:
        return COLOR_STABLE
    return COLOR_NEUTRAL


def build(out_dir: Path) -> tuple[dict[str, str], list[dict]]:
    rc = load_recount()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    plotted: list[dict] = []
    metric_specs = [("dice", "Δ Dice (NBI − WLI)", axes[0]),
                    ("ece_pixel", "Δ ECE_pixel (NBI − WLI)", axes[1])]
    for metric, ylabel, ax in metric_specs:
        sub = recount_pivot(rc, metric)  # 升序
        y = np.arange(len(sub))
        for i, row in sub.iterrows():
            model = row["model"]
            mean = float(row["paired_delta_mean"])
            lo = float(row["paired_delta_ci_lo"])
            hi = float(row["paired_delta_ci_hi"])
            sig = str(row["paired_delta_sig"]) == "yes"
            color = _model_color(model)
            ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="o",
                        color=color, ecolor=color, alpha=0.85,
                        markersize=9 if sig else 8,
                        markeredgecolor=color, markerfacecolor=color if sig else "white",
                        markeredgewidth=1.8, capsize=3, lw=1.6, zorder=3)
            ax.text(mean, i, f"  {mean:+.3f}", va="center", ha="left" if mean >= 0 else "right",
                    fontsize=7.5, color=color)
            plotted.append({
                "figure_id": "Fig1", "plotted_item": f"{model}_{metric}_delta",
                "source_file": "formal_v1_recount.csv", "source_column": "paired_delta_mean",
                "source_filter": f"model=={model} & metric=={metric}",
                "plotted_value": round(mean, 4),
            })
        ax.axvline(0, color="k", lw=0.8, ls="--", alpha=0.6, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels([DISPLAY_NAME[m] for m in sub["model"]], fontsize=9)
        ax.set_xlabel(ylabel, fontsize=10)
        ax.set_title(f"PICCOLO paired-lesion {ylabel.split()[0]}", fontsize=11)
        ax.grid(True, axis="x", alpha=0.25)
        # 失效/稳定图例
        from matplotlib.lines import Line2D
        legend = [Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_FAIL,
                         markersize=9, label="silent-failure (meganet/caranet)"),
                  Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_STABLE,
                         markersize=9, label="stable counterexample"),
                  Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
                         markeredgecolor="k", markersize=8, label="ns (CI ∋ 0)")]
        ax.legend(handles=legend, fontsize=7.5, loc="lower left", framealpha=0.9)
    fig.suptitle("Fig 1 · PICCOLO WLI→NBI modality shift: paired-lesion Δ (63 shared lesions, bootstrap 95% CI)",
                 fontsize=11.5)
    fig.text(0.5, -0.02,
             "paired-lesion (not frame-level) avoids lesion-size inflation. "
             "Negative = NBI worse. MEGANet/CaraNet severe subset failure; PraNet/ÆMMamba stable.",
             ha="center", fontsize=8, style="italic", color="#444")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    from g1_save_fig import save_fig_tri
    paths = save_fig_tri(fig, out_dir / "fig1_paired_lesion_delta")
    return paths, plotted


if __name__ == "__main__":
    out = Path("/home/xiat/polyp_uncertainty_lab/runs/paper8_Aprime_g1_figures_2026-06-26/figures")
    paths, plotted = build(out)
    print(f"Fig1 saved: {paths['png']}")
    print(f"plotted items: {len(plotted)}")
