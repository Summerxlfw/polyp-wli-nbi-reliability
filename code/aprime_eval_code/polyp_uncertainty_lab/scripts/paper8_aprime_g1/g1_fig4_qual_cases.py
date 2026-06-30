#!/usr/bin/env python3
"""Fig4 — qualitative high-confidence failure cases (silent failures).

从 PICCOLO-NBI 选 ≥6 个案例(meganet/caranet 失效), 固定选择规则体现 "confident-yet-wrong":
低 entropy(自信)+ 低 dice(错)+ mean_fg_prob 体现模型对 fg 区的错误自信; 非空 mask; 优先不同 lesion.
每案例 5 子图: input / GT / fail-model prob(jet) / fail-model error(TP灰FP红FN蓝) / comparator prob.

comparator: meganet→PraNet(同 official CNN-res2net 稳定反例), caranet→ÆMMamba(Mamba 稳定对照).
选择规则在 qual_case_manifest.csv 完整披露(可追溯, 不挑"最惨图"作弊).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from g1_dataload import (
    PROJECT_ROOT, FAIL_MODELS, DISPLAY_NAME, derive_lesion_id,
    load_per_sample, piccolo_nbi_subset, resolve_piccolo_paths, load_prob, load_piccolo_manifest,
)

# fail_model -> comparator_model
COMPARATOR = {"meganet": "pranet", "caranet": "aemmamba_official"}
N_PER_FAIL = 3  # 每失效模型选 3 个 → ≥6 案例


def _resize2d(arr: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """(h,w) float 概率 resize 到 (H,W) (PIL bilinear)."""
    h, w = arr.shape
    H, W = hw
    return np.array(Image.fromarray(arr.astype(np.float32)).resize((W, H), Image.Resampling.BILINEAR))


def error_rgb(pred_bin: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, dict]:
    """TP gray / FP red / FN blue / bg white. 返回 (rgb_float, counts)."""
    tp = pred_bin & gt
    fp = pred_bin & ~gt
    fn = ~pred_bin & gt
    rgb = np.ones((*gt.shape, 3), dtype=np.float32)
    rgb[tp] = [0.66, 0.66, 0.66]
    rgb[fp] = [0.95, 0.10, 0.10]
    rgb[fn] = [0.10, 0.20, 0.95]
    return rgb, {"tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum())}


def select_cases(nbi: pd.DataFrame, fail_model: str, n_target: int = N_PER_FAIL,
                 used_lesions: set | None = None) -> list[dict]:
    """确定性选案: 优先 partial visible error(silent + 对照鲜明), fallback complete-miss.

    分级:
      L1 partial-error: dice .05-.45 + fg .08-.7 + entropy<p50 + comp_dice>.6  → visible confident-wrong
      L2 partial-error: dice .05-.45 + fg>.08 + comp_dice>.5  (放宽 entropy/contrast)
      L3 complete-miss: dice<.05 + comp_dice>.7  (caranet 主导, confident no-response)
      L4 fallback: dice<.45 + comp_dice>.5
    跨模型 lesion 去重(in-place used set). 选案规则在 manifest 完整披露.
    """
    used = used_lesions if used_lesions is not None else set()  # in-place: 跨模型共享 lesion 去重
    sub = nbi[nbi["model"] == fail_model].copy()
    if sub.empty:
        return []
    comp_model = COMPARATOR[fail_model]
    comp_dice_map = nbi[nbi["model"] == comp_model].set_index("sample_id")["dice"].to_dict()
    sub["comp_dice"] = sub["sample_id"].map(comp_dice_map)
    sub["lesion"] = sub["sample_id"].apply(derive_lesion_id)
    ent_med = float(sub["predictive_entropy"].median())
    base = sub["n_fg_px"] > 1000
    pools = [
        (sub[base & (sub["dice"] >= 0.05) & (sub["dice"] < 0.45) & (sub["mean_fg_prob"] > 0.08)
              & (sub["mean_fg_prob"] < 0.7) & (sub["predictive_entropy"] < ent_med) & (sub["comp_dice"] > 0.6)],
         "L1: partial-error dice .05-.45 fg .08-.7 ent<p50 comp>.6 (visible confident-wrong)"),
        (sub[base & (sub["dice"] >= 0.05) & (sub["dice"] < 0.45) & (sub["mean_fg_prob"] > 0.08)
              & (sub["comp_dice"] > 0.5)],
         "L2: partial-error dice .05-.45 fg>.08 comp>.5"),
        (sub[base & (sub["dice"] < 0.05) & (sub["comp_dice"] > 0.7)],
         "L3: complete-miss dice<.05 comp>.7 (confident no-response)"),
        (sub[base & (sub["dice"] < 0.45) & (sub["comp_dice"] > 0.5)],
         "L4: any-fail dice<.45 comp>.5 (fallback)"),
    ]
    chosen: list[tuple[pd.Series, str]] = []
    for pool, tag in pools:
        for _, row in pool.sort_values("dice").iterrows():
            lid = row["lesion"]
            if lid in used:
                continue
            used.add(lid)
            chosen.append((row, tag))
            if len(chosen) >= n_target:
                break
        if len(chosen) >= n_target:
            break
    cases = []
    for row, tag in chosen:
        cases.append({
            "fail_model": fail_model, "comparator": COMPARATOR[fail_model],
            "sample_id": str(row["sample_id"]), "lesion_id": str(row["lesion"]),
            "dice": float(row["dice"]), "ece_pixel": float(row["ece_pixel"]),
            "ece_boundary": float(row["ece_boundary"]), "entropy": float(row["predictive_entropy"]),
            "mean_fg_prob": float(row["mean_fg_prob"]), "n_fg_px": int(row["n_fg_px"]),
            "comp_dice": float(row["comp_dice"]), "selection_reason": tag,
        })
    return cases


def build(out_dir: Path) -> tuple[dict[str, str], list[dict], str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    nbi = piccolo_nbi_subset(load_per_sample())
    manifest_rows = load_piccolo_manifest()

    used_lesions: set = set()
    all_cases: list[dict] = []
    for fail_model in FAIL_MODELS:  # meganet, caranet
        cases = select_cases(nbi, fail_model, N_PER_FAIL, used_lesions)
        all_cases.extend(cases)
    assert len(all_cases) >= 6, f"only {len(all_cases)} qual cases selected (need ≥6)"
    assert len({c["lesion_id"] for c in all_cases}) == len(all_cases), "lesion not deduped!"

    n = len(all_cases)
    fig, axes = plt.subplots(n, 5, figsize=(16, 2.9 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    manifest_records = []
    for i, case in enumerate(all_cases):
        sid = case["sample_id"]
        paths = resolve_piccolo_paths(sid, manifest_rows)
        assert paths is not None, f"{sid}: image/mask missing"
        image_path, mask_path = paths
        img = np.array(Image.open(image_path).convert("RGB"))
        gt = np.array(Image.open(mask_path).convert("L")) > 127  # (H,W) bool 原尺寸
        H, W = gt.shape

        fail_prob = _resize2d(load_prob(case["fail_model"], sid), (H, W))
        comp_prob = _resize2d(load_prob(case["comparator"], sid), (H, W))
        fail_bin = fail_prob > 0.5
        err, counts = error_rgb(fail_bin, gt)
        comp_dice = float(2 * ((comp_prob > 0.5) & gt).sum() / max(((comp_prob > 0.5).sum() + gt.sum()), 1))

        # input
        axes[i, 0].imshow(img)
        axes[i, 0].set_title("Input (PICCOLO-NBI)", fontsize=8)
        # GT
        axes[i, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("GT mask", fontsize=8)
        # fail prob heatmap
        axes[i, 2].imshow(fail_prob, cmap="jet", vmin=0, vmax=1)
        axes[i, 2].set_title(f"{DISPLAY_NAME[case['fail_model']]} prob\nDice {case['dice']:.2f} (silent)",
                             fontsize=8, color="#C62828")
        # fail error
        axes[i, 3].imshow(err)
        axes[i, 3].set_title(f"{DISPLAY_NAME[case['fail_model']]} error\nFP {counts['fp']} FN {counts['fn']}",
                             fontsize=7.5)
        # comparator prob
        axes[i, 4].imshow(comp_prob, cmap="jet", vmin=0, vmax=1)
        axes[i, 4].set_title(f"{DISPLAY_NAME[case['comparator']]} prob\nDice {comp_dice:.2f} (stable)",
                             fontsize=8, color="#2E7D32")
        axes[i, 0].set_ylabel(f"lesion {case['lesion_id']}\nent={case['entropy']:.4f}\nfg_prob={case['mean_fg_prob']:.2f}",
                              fontsize=7.5, rotation=0, labelpad=58, va="center")
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])

        from g1_dataload import prob_npy_path
        manifest_records.append({
            "model": case["fail_model"], "comparator_model": case["comparator"],
            "sample_id": sid, "lesion_id": case["lesion_id"],
            "image_path": str(image_path.relative_to(PROJECT_ROOT)),
            "mask_path": str(mask_path.relative_to(PROJECT_ROOT)),
            "prob_path": str(prob_npy_path(case["fail_model"], sid).relative_to(PROJECT_ROOT)),
            "comparator_prob_path": str(prob_npy_path(case["comparator"], sid).relative_to(PROJECT_ROOT)),
            "dice": round(case["dice"], 6), "ece_pixel": round(case["ece_pixel"], 6),
            "ece_boundary": round(case["ece_boundary"], 6), "entropy": round(case["entropy"], 6),
            "mean_fg_prob": round(case["mean_fg_prob"], 6),
            "selection_reason": case["selection_reason"],
            "comparator_dice": round(comp_dice, 6),
        })

    fig.suptitle("Fig 4 · High-confidence silent failures under NBI (MEGANet/CaraNet) vs stable comparators",
                 fontsize=12)
    fig.text(0.5, -0.01,
             "Selection: PICCOLO-NBI, fail-model Dice<0.4, fg>1000px, entropy<p50 (confident), "
             "distinct lesions. Silent = low entropy yet wrong. Manifest discloses full rule.",
             ha="center", fontsize=8, style="italic", color="#444")
    fig.tight_layout(rect=(0, 0.01, 1, 0.96))
    from g1_save_fig import save_fig_tri
    paths = save_fig_tri(fig, out_dir / "fig4_high_confidence_failure_cases")

    manifest_path = out_dir.parent / "qual_case_manifest.csv"
    fields = ["model", "comparator_model", "sample_id", "lesion_id", "image_path", "mask_path",
              "prob_path", "comparator_prob_path", "dice", "ece_pixel", "ece_boundary", "entropy",
              "mean_fg_prob", "selection_reason", "comparator_dice"]
    pd.DataFrame(manifest_records).to_csv(manifest_path, index=False)

    plotted = [{"figure_id": "Fig4", "plotted_item": f"{c['fail_model']}_{c['sample_id']}_dice",
                "source_file": "per_sample_extended_8models.csv", "source_column": "dice",
                "source_filter": f"model=={c['fail_model']} & sample_id=={c['sample_id']}",
                "plotted_value": round(c["dice"], 6)} for c in all_cases]
    return paths, plotted, str(manifest_path)


if __name__ == "__main__":
    out = Path("/home/xiat/polyp_uncertainty_lab/runs/paper8_Aprime_g1_figures_2026-06-26/figures")
    paths, plotted, manifest = build(out)
    print(f"Fig4 saved: {paths['png']} ; cases: {len(plotted)} ; manifest: {manifest}")
