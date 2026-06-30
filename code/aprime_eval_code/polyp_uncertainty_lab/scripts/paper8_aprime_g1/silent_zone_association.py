#!/usr/bin/env python3
"""silent-zone × attribution association 审计 (零 forward, 读 prob npy + GT + per_sample + color_probe perframe).

锁阈值 (本地 protocol, handoff 第 98-99 行, **不可改**):
  silent-zone frame = predictive_entropy < 0.006854296894744039  AND  Dice < 0.5

数据流:
  1. per_sample_extended_8models.csv → 查每帧 (model,sample_id) 的 entropy/dice → silent 标记
  2. load prob npy + GT mask → 算 per-frame pred_fg/FN/FP/gt_fg/bnd_fn_frac/bnd_fp_frac
  3. 按 (model, silent/non) 分组聚合 → silent_zone_attribution_association.csv
  4. color_probe_8models_perframe/*.csv → silent-zone frames 的 recovery fraction → silent_zone_color_recovery.csv

红线: 阈值锁死不改 / 不 forward / association ≠ causation (MD 写 "consistent with")。
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation

UNC = Path("/home/xiat/polyp_uncertainty_lab")
KILLGATE = UNC / "runs" / "paper8_A_modality_killgate_2026-06-26"
FORMAL_V1 = UNC / "runs" / "paper8_Aprime_formal_v1_2026-06-26"
PICCOLO_ROOT = UNC / "data" / "piccolo_release0.1"
PICCOLO_MANIFEST = PICCOLO_ROOT / "piccolo_modality_manifest.csv"
OUT_DIR = UNC / "_handoff" / "from_server_2026-06-28_paper8-aprime-attribution-probes"
PER_SAMPLE = FORMAL_V1 / "per_sample_extended_8models.csv"
COLOR_PERFRAME = OUT_DIR / "color_probe_8models_perframe"

MODELS_8 = ["aemmamba_official", "caranet", "ctnet", "hsnet",
            "meganet", "polyp_pvt", "pranet", "pranet_v2"]
ROLE = {"meganet": "severe", "caranet": "severe",
        "hsnet": "moderate", "polyp_pvt": "moderate", "pranet_v2": "moderate",
        "aemmamba_official": "stable", "ctnet": "stable", "pranet": "stable"}
SIZE = 352
BAND_WIDTH = 5
THRESH = 0.5
ENT_THR = 0.006854296894744039  # 本地锁, handoff 第 98 行, 不可改
DICE_THR = 0.5


def prob_root(m: str) -> Path:
    if m == "pranet_v2":
        return FORMAL_V1 / "_pranet_v2" / "predictions_prob" / "pranet_v2"
    return KILLGATE / "predictions_prob" / m


def load_piccolo_nbi_samples() -> list[tuple[str, Path]]:
    rows = [r for r in csv.DictReader(PICCOLO_MANIFEST.open(encoding="utf-8"))
            if r["modality"] == "NBI"]
    out = []
    for r in rows:
        stem = Path(r["filename"]).stem
        mask = PICCOLO_ROOT / r["split"] / "masks" / f"{stem}_Corrected.tif"
        if mask.is_file():
            out.append((stem, mask))
    return out


def load_mask_352(mask_path: Path) -> np.ndarray:
    img = Image.open(mask_path).convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)
    return (np.array(img) > 127).astype(np.uint8)


def boundary_band(gt: np.ndarray, width: int = BAND_WIDTH) -> np.ndarray:
    struct = np.ones((2 * width + 1, 2 * width + 1), dtype=np.uint8)
    fg = (gt > 0.5).astype(np.uint8)
    return binary_dilation(fg, structure=struct) & binary_dilation(1 - fg, structure=struct)


def segment_a() -> pd.DataFrame:
    """段 A: per-frame confusion/boundary → 按 silent/non 分组聚合。"""
    samples = load_piccolo_nbi_samples()
    print(f"[segA] PICCOLO-NBI samples: {len(samples)}")
    ps = pd.read_csv(PER_SAMPLE, dtype={"model": str, "sample_id": str})
    ps_idx = ps[ps["dataset"] == "PICCOLO-NBI"].set_index(["model", "sample_id"])

    acc = defaultdict(lambda: {"pred_fg": [], "fn": [], "fp": [], "gt_fg": [],
                               "bnd_fn": [], "bnd_fp": []})
    silent_count = {m: 0 for m in MODELS_8}
    for m in MODELS_8:
        root = prob_root(m)
        for sid, mp in samples:
            if (m, sid) not in ps_idx.index:
                continue
            npy = root / f"PICCOLO-NBI_NBI_{sid}.npy"
            if not npy.is_file():
                continue
            row = ps_idx.loc[(m, sid)]
            ent = float(row["predictive_entropy"]); dice = float(row["dice"])
            silent = (ent < ENT_THR) and (dice < DICE_THR)
            if silent:
                silent_count[m] += 1
            grp = "silent" if silent else "non"
            prob = np.load(npy).astype(np.float32)
            if prob.shape != (SIZE, SIZE):
                continue
            gt = load_mask_352(mp); gtb = gt.astype(bool); pb = prob > THRESH
            tp = int((pb & gtb).sum()); fp = int((pb & ~gtb).sum())
            fn = int((~pb & gtb).sum()); pred_fg = int(pb.sum()); gt_fg = tp + fn
            band = boundary_band(gt)
            if band.any():
                bn = int(band.sum())
                bnd_fp_f = float((pb & ~gtb & band).sum()) / bn
                bnd_fn_f = float((~pb & gtb & band).sum()) / bn
            else:
                bnd_fp_f = bnd_fn_f = float("nan")
            a = acc[(m, grp)]
            a["pred_fg"].append(pred_fg); a["fn"].append(fn); a["fp"].append(fp)
            a["gt_fg"].append(gt_fg); a["bnd_fn"].append(bnd_fn_f); a["bnd_fp"].append(bnd_fp_f)
        print(f"  {m:20s} silent={silent_count[m]} non={len(acc[(m,'non')]['pred_fg'])}")

    rows = []
    for m in MODELS_8:
        for grp in ["silent", "non"]:
            a = acc.get((m, grp))
            if not a or not a["pred_fg"]:
                rows.append({"model": m, "role": ROLE[m], "group": grp, "n_frames": 0,
                             "pred_fg_area_mean": "", "gt_fg_area_mean": "",
                             "fn_area_mean": "", "fp_area_mean": "",
                             "fn_over_gtfg_mean": "", "fp_over_gtbg_mean": "",
                             "bnd_fn_frac_mean": "", "bnd_fp_frac_mean": ""})
                continue
            pf = np.array(a["pred_fg"]); fn = np.array(a["fn"]); fp = np.array(a["fp"])
            gf = np.array(a["gt_fg"])
            rows.append({
                "model": m, "role": ROLE[m], "group": grp, "n_frames": len(pf),
                "pred_fg_area_mean": round(float(pf.mean()), 1),
                "gt_fg_area_mean": round(float(gf.mean()), 1),
                "fn_area_mean": round(float(fn.mean()), 1),
                "fp_area_mean": round(float(fp.mean()), 1),
                "fn_over_gtfg_mean": round(float((fn / np.maximum(gf, 1)).mean()), 4),  # 漏检率
                "fp_over_gtbg_mean": round(float((fp / np.maximum(352 * 352 - gf, 1)).mean()), 4),
                "bnd_fn_frac_mean": round(float(np.nanmean(a["bnd_fn"])), 4),
                "bnd_fp_frac_mean": round(float(np.nanmean(a["bnd_fp"])), 4),
            })
    return pd.DataFrame(rows)


def segment_b() -> pd.DataFrame:
    """段 B: silent-zone frames 在各 color transform 下的 recovery fraction (delta_dice>0.05)。

    依赖 color_probe_8models_perframe/*.csv (#3 输出)。若不存在, 返回空 DataFrame 并告警。
    """
    if not COLOR_PERFRAME.is_dir():
        print(f"[segB] {COLOR_PERFRAME} 不存在 (color probe 未完成), 段 B 跳过")
        return pd.DataFrame()
    ps = pd.read_csv(PER_SAMPLE, dtype={"model": str, "sample_id": str})
    ps_idx = ps[ps["dataset"] == "PICCOLO-NBI"].set_index(["model", "sample_id"])

    rows = []
    for m in MODELS_8:
        # 该模型 silent-zone frame 集合
        silent_ids = set()
        for (mm, sid), row in ps_idx.iterrows():
            if mm != m:
                continue
            if float(row["predictive_entropy"]) < ENT_THR and float(row["dice"]) < DICE_THR:
                silent_ids.add(sid)
        for tname in ["grayscale", "zero_R", "zero_G", "zero_B", "permute_GBR"]:
            pf = COLOR_PERFRAME / f"{m}_{tname}.csv"
            if not pf.is_file():
                continue
            df = pd.read_csv(pf, dtype={"sample_id": str})
            df_s = df[df["sample_id"].isin(silent_ids)]
            if len(df_s) == 0:
                continue
            recov = float((df_s["delta_dice"] > 0.05).mean())
            rows.append({
                "model": m, "role": ROLE[m], "transform": tname,
                "n_silent_frames": len(df_s),
                "delta_dice_mean_silent": round(float(df_s["delta_dice"].mean()), 4),
                "recovery_frac_gt0.05_silent": round(recov, 3),
            })
    return pd.DataFrame(rows)


def run() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_a = segment_a()
    out_a = OUT_DIR / "silent_zone_attribution_association.csv"
    df_a.to_csv(out_a, index=False)
    print(f"[write] {out_a} ({len(df_a)} 行)")

    df_b = segment_b()
    out_b = OUT_DIR / "silent_zone_color_recovery.csv"
    if len(df_b) > 0:
        df_b.to_csv(out_b, index=False)
        print(f"[write] {out_b} ({len(df_b)} 行)")
    else:
        print(f"[skip] {out_b} (color probe perframe 未就绪)")
    return 0


if __name__ == "__main__":
    sys.exit(run())
