#!/usr/bin/env python3
"""派生 paper8 A' failure-anatomy 诊断统计: AURC entropy + risk_at_full_cov.

为 _handoff/from_server_2026-06-28_paper8-aprime-failure-anatomy-csv 回传而写。
复用 g1_dataload.compute_aurc_8models_piccolo_nbi (本目录 g1_dataload.py:196),
**不重写 AURC**。纯 per_sample CSV 聚合, 不读 prob maps (守 handoff 边界)。

口径(与 Fig2 / figure_recount_check.csv 完全一致):
  - error = 1 - dice
  - uncertainty = predictive_entropy 升序 (自信优先保留)
  - AURC = mean(cumulative selective_risk)
  - risk_at_full_cov = 1 - mean(dice)
  - scope = PICCOLO-NBI 全 1190 帧 × 8 模型 (跨 train/val/test split, 须披露)

自检: 全 8 模型 (aurc_entropy, risk_at_full_cov) 对 figure_recount_check.csv 的
     Fig2 锚 diff ≤ 1e-6 才输出, 否则终止 (拒绝写错误数据)。

输出: <OUT_DIR>/aurc_risk_8models_piccolo_nbi.csv
      列: model, n, aurc_entropy, dice_mean, risk_at_full_cov, entropy_mean
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# 同目录 import g1_dataload (复用 AURC 实现, 不重写)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from g1_dataload import (  # noqa: E402
    RUNS,
    MODELS_8,
    load_per_sample,
    compute_aurc_8models_piccolo_nbi,
)

# ── 路径 ────────────────────────────────────────────────────────────────────
G1_RUN = RUNS / "paper8_Aprime_g1_figures_2026-06-26"
RECOUNT_CHECK = G1_RUN / "figure_recount_check.csv"
OUT_DIR = Path(
    "/home/xiat/polyp_uncertainty_lab/_handoff/"
    "from_server_2026-06-28_paper8-aprime-failure-anatomy-csv"
)
OUT_CSV = OUT_DIR / "aurc_risk_8models_piccolo_nbi.csv"
TOL = 1e-6  # recount_check 自身 PASS diff < 6e-8, 放宽到 1e-6 容浮点


def selfcheck(aurc: pd.DataFrame) -> list[str]:
    """全 8 模型对 figure_recount_check.csv 的 Fig2 锚, 返回失败列表(空=全 PASS)."""
    if not RECOUNT_CHECK.is_file():
        return [f"自检锚源缺失: {RECOUNT_CHECK}"]
    rc = pd.read_csv(RECOUNT_CHECK)
    fig2 = rc[rc["figure_id"] == "Fig2"]
    fails: list[str] = []
    for m in MODELS_8:
        got_aurc = float(aurc.loc[aurc["model"] == m, "aurc_entropy"].iloc[0])
        got_risk = float(aurc.loc[aurc["model"] == m, "risk_at_full_cov"].iloc[0])
        try:
            anchor_aurc = float(
                fig2.loc[fig2["plotted_item"] == f"{m}_aurc_entropy", "plotted_value"].iloc[0]
            )
            anchor_risk = float(
                fig2.loc[fig2["plotted_item"] == f"{m}_risk_at_full_cov", "plotted_value"].iloc[0]
            )
        except (IndexError, ValueError) as e:
            fails.append(f"{m}: 锚值读取失败 {e}")
            continue
        d_a = abs(got_aurc - anchor_aurc)
        d_r = abs(got_risk - anchor_risk)
        if d_a > TOL or d_r > TOL:
            fails.append(
                f"{m}: aurc Δ{d_a:.2e} (锚 {anchor_aurc:.6f} / 算 {got_aurc:.6f}); "
                f"risk Δ{d_r:.2e} (锚 {anchor_risk:.6f} / 算 {got_risk:.6f}) > {TOL:.0e}"
            )
    return fails


def main() -> int:
    ps = load_per_sample()
    print(f"[load] per_sample_extended_8models: {len(ps)} 行, {ps['model'].nunique()} 模型")

    aurc = compute_aurc_8models_piccolo_nbi(ps)
    print("[derive] AURC 8 模型 × PICCOLO-NBI:")
    print(aurc.to_string(index=False))

    fails = selfcheck(aurc)
    if fails:
        print("[self-check] FAIL — 重算与 Fig2 recount_check 锚不一致 (数据源可能已变):")
        for f in fails:
            print(f"  - {f}")
        print("[self-check] 拒绝输出, 终止。")
        return 1
    print(f"[self-check] PASS — 全 8 模型 aurc/risk 对 Fig2 recount_check 锚 diff ≤ {TOL:.0e}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aurc.to_csv(OUT_CSV, index=False)
    print(f"[write] {OUT_CSV} ({len(aurc)} 行)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
