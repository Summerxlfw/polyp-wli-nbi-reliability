#!/usr/bin/env python3
"""mechanism_probe_verdict.md — 综合 probe (e) boundary decomp + (a/b) forward, 数值化判定 C2 verdict.

verdict 规则(数值化, 不假报):
  C2_UPGRADE  — 存在某 transform: 崩模型(meganet/caranet) Δdice > +0.10 且 跨帧恢复 frac > 0.5,
                且 稳定模型该 transform |Δdice| < 0.05(崩模型颜色依赖, 稳模型不依赖).
  KEEP_WEAK   — 崩模型某 transform 的 max Δdice 比稳定模型 max |Δdice| 大 ≥ 0.03(有方向但不满足 UPGRADE 严格条件),
                或 boundary decomp 显示崩/稳错误模式不同(FN 主导 vs FP 主导).
  DROP_MECHANISM — 所有 transform 崩/稳 Δdice 相似(差异 < 0.03)且 boundary 模式无区分.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RUN_ROOT = Path("/home/xiat/polyp_uncertainty_lab/runs/paper8_Aprime_g1_figures_2026-06-26")
FAIL = ["meganet", "caranet"]
STABLE = ["pranet", "pranet_v2", "aemmamba_official"]


def determine(probe: pd.DataFrame, bd: pd.DataFrame) -> tuple[str, str]:
    upgrade_transforms = []
    directional_signals = []
    for t in sorted(probe["transform"].unique()):
        sub = probe[probe["transform"] == t]
        fail = sub[sub["model"].isin(FAIL)]
        stab = sub[sub["model"].isin(STABLE)]
        fail_delta_max = float(fail["delta_dice_vs_baseline"].max()) if len(fail) else 0
        fail_frac_max = float(fail["frac_frames_dice_recover_gt0.05"].max()) if len(fail) else 0
        stab_abs_max = float(stab["delta_dice_vs_baseline"].abs().max()) if len(stab) else 0
        # UPGRADE: 崩模型显著恢复 + 跨帧一致 + 稳模型不动
        if fail_delta_max > 0.10 and fail_frac_max > 0.5 and stab_abs_max < 0.05:
            upgrade_transforms.append(t)
        # 方向性: 崩模型 Δ 比稳模型 |Δ| 大 ≥ 0.03
        if fail_delta_max - stab_abs_max >= 0.03:
            directional_signals.append(
                f"{t}: fail_max_Δdice={fail_delta_max:+.3f} vs stable_max|Δ|={stab_abs_max:.3f}")

    # boundary decomp: 崩 vs 稳 错误模式区分
    bd_fail = bd[bd["model"].isin(FAIL)]
    bd_stab = bd[bd["model"].isin(STABLE)]
    fail_fn = float(bd_fail["fn_area_ratio_band"].mean()) if len(bd_fail) else 0
    stab_fn = float(bd_stab["fn_area_ratio_band"].mean()) if len(bd_stab) else 0
    fail_fpconf = float(bd_fail["fp_confidence_mean"].mean()) if len(bd_fail) else 0
    stab_fpconf = float(bd_stab["fp_confidence_mean"].mean()) if len(bd_stab) else 0
    boundary_diff = abs(fail_fn - stab_fn) > 0.10 or abs(fail_fpconf - stab_fpconf) > 0.20

    if upgrade_transforms:
        return "C2_UPGRADE", (f"UPGRADE transforms: {upgrade_transforms}. "
                              f"Fail models recover Δdice>0.10 (frac>0.5) while stable models |Δdice|<0.05 "
                              f"→ fail models are color-dependent, stable are not.")
    if directional_signals or boundary_diff:
        detail = "; ".join(directional_signals) if directional_signals else "no transform direction"
        bdetail = (f"boundary: fail FN_ratio={fail_fn:.2f}/fp_conf={fail_fpconf:.2f} vs "
                   f"stable FN_ratio={stab_fn:.2f}/fp_conf={stab_fpconf:.2f}")
        return "KEEP_WEAK", f"Directional clues but not UPGRADE-grade. {detail}. {bdetail}"
    return "DROP_MECHANISM", ("No allowed probe distinguishes fail vs stable models; "
                              "all transforms yield similar Δdice and boundary modes coincide.")


def main() -> None:
    probe = pd.read_csv(RUN_ROOT / "mechanism_probe_summary.csv")
    bd = pd.read_csv(RUN_ROOT / "mechanism_boundary_decomp.csv")
    verdict, rationale = determine(probe, bd)

    md = ["# paper8 A' G1 — bounded C2 mechanism probe verdict", "",
          f"**Verdict: `{verdict}`**", "", rationale, "",
          "## probe (a/b) forward transforms (PICCOLO-NBI 1190 frames × 5 models)",
          "Δdice vs baseline (positive = transform recovers Dice vs original NBI forward):",
          "", probe.to_markdown(index=False), "",
          "## probe (e) boundary error decomposition (zero-forward)",
          "fp_confidence_mean = mean prob in boundary-band FP; fn_area_ratio_band = band FN fraction:",
          "", bd.to_markdown(index=False), "",
          "## verdict 规则(数值化)",
          "- C2_UPGRADE: 某 transform 崩模型 Δdice>+0.10 & 跨帧恢复 frac>0.5 & 稳模型 |Δdice|<0.05.",
          "- KEEP_WEAK: 有方向(崩模型 max Δdice − 稳模型 max|Δ| ≥ 0.03)或 boundary 错误模式区分, 但不满足 UPGRADE.",
          "- DROP_MECHANISM: 所有 transform 崩/稳相似, boundary 无区分.",
          "",
          "## 红线遵守",
          "- inference only, 无训练/调阈值/sweep.",
          "- verdict 一次由数据定, 未回改 metric.",
          "- PICCOLO modality = G/R 阈值代理; CaraNet = our-reimpl (GAP caveat).",
          ]
    out = RUN_ROOT / "mechanism_probe_verdict.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"verdict = {verdict}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
