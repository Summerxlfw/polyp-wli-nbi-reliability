#!/usr/bin/env python3
"""probe (e) boundary error decomposition — 零 forward, 只用现有 prob npy + GT mask.

回答: 失效模型(meganet/caranet)的 boundary 校准崩(Fig3)是 FP 主导(过自信误报)
还是 FN 主导(漏检)? 稳定模型呢?

5 模型 × PICCOLO-NBI 1190 帧, boundary band(width=5, 镜像 eval_driver_killgate.boundary_band_ece
的 fg/bg dilation 交集)内分解 TP/FP/FN, 算 FP 区平均置信度(fp_confidence)与 FN 面积比.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

_REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPRO))

UNC = Path("/home/xiat/polyp_uncertainty_lab")
KILLGATE = UNC / "runs" / "paper8_A_modality_killgate_2026-06-26"
FORMAL_V1 = UNC / "runs" / "paper8_Aprime_formal_v1_2026-06-26"
PICCOLO_ROOT = UNC / "data" / "piccolo_release0.1"
PICCOLO_MANIFEST = PICCOLO_ROOT / "piccolo_modality_manifest.csv"
OUT_ROOT = UNC / "runs" / "paper8_Aprime_g1_figures_2026-06-26"

MODELS = ["meganet", "caranet", "pranet", "pranet_v2", "aemmamba_official"]
FAIL = ["meganet", "caranet"]
STABLE = ["pranet", "pranet_v2", "aemmamba_official"]
SIZE = 352
BAND_WIDTH = 5


def prob_root(m: str) -> Path:
    if m == "pranet_v2":
        return FORMAL_V1 / "_pranet_v2" / "predictions_prob" / "pranet_v2"
    return KILLGATE / "predictions_prob" / m


def load_piccolo_nbi_manifest() -> list[dict]:
    rows = [r for r in csv.DictReader(PICCOLO_MANIFEST.open(encoding="utf-8"))
            if r["modality"] == "NBI"]
    out = []
    for r in rows:
        stem = Path(r["filename"]).stem
        mask = PICCOLO_ROOT / r["split"] / "masks" / f"{stem}_Corrected.tif"
        if mask.is_file():
            out.append({"sample_id": stem, "mask_path": mask})
    return out


def load_mask_352(mask_path: Path) -> np.ndarray:
    img = Image.open(mask_path).convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)
    return (np.array(img) > 127).astype(np.uint8)


def boundary_band(gt: np.ndarray, width: int = BAND_WIDTH) -> np.ndarray:
    struct = np.ones((2 * width + 1, 2 * width + 1), dtype=np.uint8)
    fg = (gt > 0.5).astype(np.uint8)
    return (binary_dilation(fg, structure=struct) & binary_dilation(1 - fg, structure=struct))


def run() -> Path:
    samples = load_piccolo_nbi_manifest()
    print(f"[boundary_decomp] PICCOLO-NBI samples: {len(samples)}")
    out_csv = OUT_ROOT / "mechanism_boundary_decomp.csv"
    fields = ["model", "role", "n_frames", "n_band_pixels_mean",
              "fp_confidence_mean", "fn_area_ratio_band", "boundary_fp_frac", "boundary_fn_frac"]
    rows = []
    for m in MODELS:
        root = prob_root(m)
        role = "fail" if m in FAIL else "stable"
        fp_confs, fn_ratios, fp_fracs, fn_fracs, band_sizes = [], [], [], [], []
        n_ok = 0
        for s in samples:
            sid = s["sample_id"]
            npy = root / f"PICCOLO-NBI_NBI_{sid}.npy"
            if not npy.is_file():
                continue
            prob = np.load(npy).astype(np.float32)
            gt = load_mask_352(s["mask_path"])
            if prob.shape != (SIZE, SIZE):
                continue
            band = boundary_band(gt)
            if not band.any():
                continue
            pb = prob > 0.5
            tp = (pb & gt.astype(bool) & band)
            fp = (pb & ~gt.astype(bool) & band)
            fn = (~pb & gt.astype(bool) & band)
            band_n = int(band.sum())
            fp_confs.append(float(prob[fp].mean()) if fp.any() else 0.0)
            fn_ratios.append(float(fn.sum()) / band_n)
            fp_fracs.append(float(fp.sum()) / band_n)
            fn_fracs.append(float(fn.sum()) / band_n)
            band_sizes.append(band_n)
            n_ok += 1
        rows.append({
            "model": m, "role": role, "n_frames": n_ok,
            "n_band_pixels_mean": float(np.mean(band_sizes)) if band_sizes else 0,
            "fp_confidence_mean": float(np.mean(fp_confs)) if fp_confs else 0,
            "fn_area_ratio_band": float(np.mean(fn_ratios)) if fn_ratios else 0,
            "boundary_fp_frac": float(np.mean(fp_fracs)) if fp_fracs else 0,
            "boundary_fn_frac": float(np.mean(fn_fracs)) if fn_fracs else 0,
        })
        print(f"  {m:20s} ({role}) n={n_ok} fp_conf={rows[-1]['fp_confidence_mean']:.3f} "
              f"fn_ratio={rows[-1]['fn_area_ratio_band']:.3f}")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_csv}")
    return out_csv


if __name__ == "__main__":
    run()
