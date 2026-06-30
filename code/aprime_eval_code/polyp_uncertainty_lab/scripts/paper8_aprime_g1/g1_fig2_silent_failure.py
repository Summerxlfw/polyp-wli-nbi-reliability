#!/usr/bin/env python3
"""Fig2 — silent-failure reliability readout (3 panels).

核心论点: 不是"Dice 掉", 而是"错了却 flag 不出来"(低 entropy/低风险分数区分不了错误).

Panels:
  (a) risk-coverage 曲线: 按 predictive_entropy 升序保留前 cov 比例样本的 mean risk(1−dice).
      silent-failure 模型(meganet/caranet)曲线高且随 coverage 不降(排不出去), 稳定模型降.
  (b) Dice vs predictive_entropy 散点(8 模型叠加, log-x): 失效模型聚集在"低 entropy + 低 dice"
      silent zone(左下红框), 稳定模型在低 entropy 但高 dice(左上).
  (c) AURC bar(8 模型 frame-level 现算, uncertainty=entropy): 失效高, 稳定低.

AURC 全 8 模型 frame-level 现算(eval_killgate 只 7 模型聚合级, pranet_v2 缺).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from g1_dataload import (
    MODELS_8, FAIL_MODELS, STABLE_MODELS, DISPLAY_NAME,
    load_per_sample, piccolo_nbi_subset, compute_aurc_8models_piccolo_nbi,
    selective_risk_curve,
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


def build(out_dir: Path) -> tuple[dict[str, str], list[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ps = load_per_sample()
    nbi = piccolo_nbi_subset(ps)
    aurc_df = compute_aurc_8models_piccolo_nbi(ps)
    aurc_map = dict(zip(aurc_df["model"], aurc_df["aurc_entropy"]))

    plotted: list[dict] = []
    fig = plt.figure(figsize=(15, 5))
    ax_a = fig.add_subplot(1, 3, 1)
    ax_b = fig.add_subplot(1, 3, 2)
    ax_c = fig.add_subplot(1, 3, 3)
    coverages = np.arange(0.05, 1.01, 0.05)

    # ── (a) risk-coverage ──
    for m in MODELS_8:
        sub = nbi[nbi["model"] == m]
        d = sub["dice"].to_numpy(float)
        ent = sub["predictive_entropy"].to_numpy(float)
        cov, risk = selective_risk_curve(d, ent, coverages)
        c = _model_color(m)
        lw = 2.2 if m in FAIL_MODELS + STABLE_MODELS else 1.0
        ax_a.plot(cov, risk, color=c, lw=lw,
                  linestyle="-" if m in FAIL_MODELS else ("--" if m in STABLE_MODELS else ":"),
                  alpha=0.9 if m in FAIL_MODELS + STABLE_MODELS else 0.6,
                  label=f"{DISPLAY_NAME[m]} ({risk.mean():.2f})")
    ax_a.set_xlabel("coverage (retain low-entropy first)", fontsize=9)
    ax_a.set_ylabel("selective risk (1 − Dice)", fontsize=9)
    ax_a.set_title("(a) Risk-coverage (silent = stays high)", fontsize=10)
    ax_a.legend(fontsize=6.5, loc="upper right", ncol=2, framealpha=0.9)
    ax_a.grid(True, alpha=0.25)

    # ── (b) Dice vs entropy scatter (log-x) + silent zone ──
    for m in MODELS_8:
        sub = nbi[nbi["model"] == m]
        d = sub["dice"].to_numpy(float)
        ent = np.clip(sub["predictive_entropy"].to_numpy(float), 1e-5, None)
        c = _model_color(m)
        ax_b.scatter(ent, d, s=5, alpha=0.12, color=c, rasterized=True)
        # 质心
        ax_b.scatter(np.median(ent), np.median(d), s=55, color=c,
                     edgecolor="k", lw=0.8, zorder=5, marker="X")
        ax_b.annotate(DISPLAY_NAME[m], (np.median(ent), np.median(d)),
                      fontsize=7, color=c, xytext=(4, 4), textcoords="offset points")
    # silent zone: 低 entropy + 低 dice
    ent_all = np.clip(nbi["predictive_entropy"].to_numpy(float), 1e-5, None)
    ent_thr = np.median(ent_all)
    ax_b.axvline(ent_thr, color="#C62828", lw=0.8, ls="--", alpha=0.5)
    ax_b.axhline(0.5, color="#C62828", lw=0.8, ls="--", alpha=0.5)
    ax_b.fill_between([1e-5, ent_thr], 0, 0.5, color="#C62828", alpha=0.06, zorder=0)
    ax_b.text(ent_thr * 0.5, 0.05, "silent zone\n(low entropy, low Dice)", fontsize=7.5,
              color="#C62828", ha="center", style="italic")
    ax_b.set_xscale("log")
    ax_b.set_xlabel("predictive entropy (low = confident)", fontsize=9)
    ax_b.set_ylabel("Dice", fontsize=9)
    ax_b.set_title("(b) Dice vs confidence (✗ confident-yet-wrong)", fontsize=10)
    ax_b.grid(True, alpha=0.25)

    # ── (c) AURC bar ──
    order = aurc_df.sort_values("aurc_entropy")
    bars = ax_c.barh([DISPLAY_NAME[m] for m in order["model"]], order["aurc_entropy"],
                     color=[_model_color(m) for m in order["model"]], alpha=0.85)
    for bar, m, v in zip(bars, order["model"], order["aurc_entropy"]):
        ax_c.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}",
                  va="center", fontsize=8)
    ax_c.set_xlabel("AURC (entropy)  lower = better flagging", fontsize=9)
    ax_c.set_title("(c) AURC — failure flaggability", fontsize=10)
    ax_c.set_xlim(0, max(order["aurc_entropy"]) * 1.18)
    ax_c.grid(True, axis="x", alpha=0.25)

    fig.suptitle("Fig 2 · Silent-failure reliability (PICCOLO-NBI, 1190 frames × 8 models)",
                 fontsize=12)
    fig.text(0.5, -0.02,
             "MEGANet/CaraNet: low entropy yet low Dice (confident-yet-wrong); risk-coverage stays high; AURC 0.70/0.94. "
             "Stable models (PraNet/ÆMMamba) flag failures.", ha="center", fontsize=8, style="italic", color="#444")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))

    # plotted values for recount_check
    for _, r in aurc_df.iterrows():
        m = r["model"]
        plotted.append({"figure_id": "Fig2", "plotted_item": f"{m}_aurc_entropy",
                        "source_file": "derived(compute_aurc)", "source_column": "-",
                        "source_filter": f"model=={m} & dataset==PICCOLO-NBI",
                        "plotted_value": round(float(r["aurc_entropy"]), 6)})
        plotted.append({"figure_id": "Fig2", "plotted_item": f"{m}_risk_at_full_cov",
                        "source_file": "per_sample_extended_8models.csv", "source_column": "dice",
                        "source_filter": f"model=={m} & dataset==PICCOLO-NBI",
                        "plotted_value": round(float(r["risk_at_full_cov"]), 6),
                        "transform": "1-mean"})

    from g1_save_fig import save_fig_tri
    paths = save_fig_tri(fig, out_dir / "fig2_silent_failure_reliability")
    return paths, plotted


if __name__ == "__main__":
    out = Path("/home/xiat/polyp_uncertainty_lab/runs/paper8_Aprime_g1_figures_2026-06-26/figures")
    paths, plotted = build(out)
    print(f"Fig2 saved: {paths['png']} ; plotted items: {len(plotted)}")
