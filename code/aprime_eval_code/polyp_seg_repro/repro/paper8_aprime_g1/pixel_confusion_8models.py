#!/usr/bin/env python3
"""8 模型 × PICCOLO-NBI 像素级 confusion probe (零 forward, 读现有 prob npy + GT mask).

两个产出一次 load:
  (1) boundary_decomp_8models.csv — 沿用 g1_boundary_decomp.py 口径(band width=5,
      fg/bg dilation 交集; prob>0.5; band 空帧跳过 → n_frames≈1180), 扩展到全 8 模型
      (加 hsnet/polyp_pvt/ctnet)。前 5 模型须与 runs/paper8_Aprime_g1_figures_2026-06-26/
      mechanism_boundary_decomp.csv 自检 diff≤1e-6。
  (2) global_hard_confusion_8models.csv — 整图像素级 hard TP/FP/FN/TN (pooled) +
      FN/FP ratio + pred/gt fg 像素(per-frame mean) + fn/fp area rate。
      threshold=0.5 (同 eval_driver_killgate L143/165/305, 既有 eval 口径)。

prob npy: KILLGATE/predictions_prob/{model}/PICCOLO-NBI_NBI_{sid}.npy (7 模型) +
          FORMAL_V1/_pranet_v2/predictions_prob/pranet_v2/ (pranet_v2)。
GT mask : PICCOLO {split}/masks/{stem}_Corrected.tif, resize 352 NEAREST, >127。
post-sigmoid [0,1] prob, 不二次 sigmoid (与 G1 一致)。

红线: 不 forward / 不调阈值 / 不 sweep / 缺 prob 的模型保留缺失行写明原因, 不伪造。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

UNC = Path("/home/xiat/polyp_uncertainty_lab")
KILLGATE = UNC / "runs" / "paper8_A_modality_killgate_2026-06-26"
FORMAL_V1 = UNC / "runs" / "paper8_Aprime_formal_v1_2026-06-26"
G1_RUN = UNC / "runs" / "paper8_Aprime_g1_figures_2026-06-26"
PICCOLO_ROOT = UNC / "data" / "piccolo_release0.1"
PICCOLO_MANIFEST = PICCOLO_ROOT / "piccolo_modality_manifest.csv"
OUT_DIR = UNC / "_handoff" / "from_server_2026-06-28_paper8-aprime-attribution-probes"
ANCHOR_BND = G1_RUN / "mechanism_boundary_decomp.csv"  # 5 模型自检锚

# 8 模型 (formal-v1 全集) + role (与本地 failure_phenotype_summary 一致)
MODELS_8 = ["aemmamba_official", "caranet", "ctnet", "hsnet",
            "meganet", "polyp_pvt", "pranet", "pranet_v2"]
ROLE = {"meganet": "severe", "caranet": "severe",
        "hsnet": "moderate", "polyp_pvt": "moderate", "pranet_v2": "moderate",
        "aemmamba_official": "stable", "ctnet": "stable", "pranet": "stable"}
SIZE = 352
BAND_WIDTH = 5
THRESH = 0.5  # 既有 eval 口径 (eval_driver_killgate)
SELFCHK_TOL = 1e-6


def prob_root(m: str) -> Path:
    if m == "pranet_v2":
        return FORMAL_V1 / "_pranet_v2" / "predictions_prob" / "pranet_v2"
    return KILLGATE / "predictions_prob" / m


def load_piccolo_nbi_samples() -> list[tuple[str, Path]]:
    """PICCOLO-NBI manifest 命中 + mask 存在的 (sample_id, mask_path)。"""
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
    """fg/bg dilation 交集 (镜像 g1_boundary_decomp.boundary_band / eval_driver boundary_band_ece)。"""
    struct = np.ones((2 * width + 1, 2 * width + 1), dtype=np.uint8)
    fg = (gt > 0.5).astype(np.uint8)
    return binary_dilation(fg, structure=struct) & binary_dilation(1 - fg, structure=struct)


def run() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = load_piccolo_nbi_samples()
    print(f"[pixel_confusion] PICCOLO-NBI samples (mask OK): {len(samples)}")

    bnd_rows, glb_rows, missing = [], [], []
    for m in MODELS_8:
        root = prob_root(m)
        role = ROLE[m]
        # boundary 累加器 (仅 band 非空帧, 复刻原口径)
        fp_confs, bnd_fp, bnd_fn, band_sz = [], [], [], []
        # global 累加器 (所有 prob OK 帧, pooled pixels)
        TP = FP = FN = TN = 0
        pred_fg_tot = gt_fg_tot = 0
        glb_n = bnd_n = 0
        any_prob = False
        for sid, mp in samples:
            npy = root / f"PICCOLO-NBI_NBI_{sid}.npy"
            if not npy.is_file():
                continue
            prob = np.load(npy).astype(np.float32)
            if prob.shape != (SIZE, SIZE):
                continue
            any_prob = True
            gt = load_mask_352(mp)
            gtb = gt.astype(bool)
            pb = prob > THRESH
            # ── global confusion (pooled pixels) ──
            tp_i = int((pb & gtb).sum())
            fp_i = int((pb & ~gtb).sum())
            fn_i = int((~pb & gtb).sum())
            tn_i = int((~pb & ~gtb).sum())
            TP += tp_i; FP += fp_i; FN += fn_i; TN += tn_i
            pred_fg_tot += int(pb.sum()); gt_fg_tot += int(gtb.sum())
            glb_n += 1
            # ── boundary band (仅 band 非空帧) ──
            band = boundary_band(gt)
            if band.any():
                bn = int(band.sum())
                bfp = pb & ~gtb & band
                bfn = ~pb & gtb & band
                fp_confs.append(float(prob[bfp].mean()) if bfp.any() else 0.0)
                bnd_fp.append(float(bfp.sum()) / bn)
                bnd_fn.append(float(bfn.sum()) / bn)
                band_sz.append(bn)
                bnd_n += 1

        if not any_prob:
            missing.append(m)
            bnd_rows.append({"model": m, "role": role, "n_frames": 0,
                             "n_band_pixels_mean": 0, "fp_confidence_mean": float("nan"),
                             "fn_area_ratio_band": float("nan"),
                             "boundary_fp_frac": float("nan"), "boundary_fn_frac": float("nan")})
            glb_rows.append({"model": m, "role": role, "n_frames": 0, "threshold": THRESH,
                             "TP": 0, "FP": 0, "FN": 0, "TN": 0,
                             "pred_fg_px_mean": 0, "gt_fg_px_mean": 0,
                             "fn_fp_ratio": float("nan"),
                             "fn_area_rate": float("nan"), "fp_area_rate": float("nan")})
            print(f"  {m:20s} ({role}) MISSING prob npy")
            continue

        bnd_rows.append({
            "model": m, "role": role, "n_frames": bnd_n,
            "n_band_pixels_mean": float(np.mean(band_sz)) if band_sz else 0.0,
            "fp_confidence_mean": float(np.mean(fp_confs)) if fp_confs else 0.0,
            "fn_area_ratio_band": float(np.mean(bnd_fn)) if bnd_fn else 0.0,
            "boundary_fp_frac": float(np.mean(bnd_fp)) if bnd_fp else 0.0,
            "boundary_fn_frac": float(np.mean(bnd_fn)) if bnd_fn else 0.0,
        })
        gt_fg = FN + TP  # = total GT foreground pixels (pooled)
        fn_fp_ratio = (FN / FP) if FP > 0 else float("nan")
        glb_rows.append({
            "model": m, "role": role, "n_frames": glb_n, "threshold": THRESH,
            "TP": TP, "FP": FP, "FN": FN, "TN": TN,
            "pred_fg_px_mean": round(pred_fg_tot / glb_n, 2) if glb_n else 0,
            "gt_fg_px_mean": round(gt_fg_tot / glb_n, 2) if glb_n else 0,
            "fn_fp_ratio": round(fn_fp_ratio, 4) if not np.isnan(fn_fp_ratio) else "",
            # fn_area_rate = FN / GT_fg (漏检率, FN 占 GT 前景); fp_area_rate = FP / GT_bg (误报率)
            "fn_area_rate": round(FN / gt_fg, 4) if gt_fg > 0 else float("nan"),
            "fp_area_rate": round(FP / (FP + TN), 4) if (FP + TN) > 0 else float("nan"),
        })
        print(f"  {m:20s} ({role}) glb_n={glb_n} bnd_n={bnd_n} "
              f"TP={TP} FP={FP} FN={FN} fn_area={glb_rows[-1]['fn_area_rate']:.3f} "
              f"bnd_fn_frac={bnd_rows[-1]['boundary_fn_frac']:.3f}")

    # ── 自检: 前 5 模型 boundary vs mechanism_boundary_decomp.csv ──
    selfcheck_fail = []
    if ANCHOR_BND.is_file():
        anchor = {r["model"]: r for r in csv.DictReader(ANCHOR_BND.open(encoding="utf-8"))}
        for r in bnd_rows:
            m = r["model"]
            if m not in anchor:
                continue
            a = anchor[m]
            for col in ("fp_confidence_mean", "fn_area_ratio_band",
                        "boundary_fp_frac", "boundary_fn_frac"):
                got = float(r[col]); exp = float(a[col])
                if not (abs(got - exp) <= SELFCHK_TOL):
                    selfcheck_fail.append(f"{m}.{col}: 算 {got:.6f} vs 锚 {exp:.6f} Δ{abs(got-exp):.2e}")
        if selfcheck_fail:
            print("[self-check] FAIL — 前 5 模型 boundary 与原 mechanism_boundary_decomp 不一致:")
            for f in selfcheck_fail:
                print(f"  - {f}")
            print("[self-check] 拒绝输出, 终止 (口径偏移, 接手方需查)。")
            return 1
        print(f"[self-check] PASS — 前 5 模型 boundary 4 指标对锚 diff ≤ {SELFCHK_TOL:.0e}")
    else:
        print(f"[self-check] SKIP — 锚 {ANCHOR_BND} 不存在 (无法对照, 仍输出)")

    if missing:
        print(f"[warn] 缺 prob 的模型(保留缺失行): {missing}")

    # ── 写 ──
    bnd_fields = ["model", "role", "n_frames", "n_band_pixels_mean",
                  "fp_confidence_mean", "fn_area_ratio_band", "boundary_fp_frac", "boundary_fn_frac"]
    glb_fields = ["model", "role", "n_frames", "threshold", "TP", "FP", "FN", "TN",
                  "pred_fg_px_mean", "gt_fg_px_mean", "fn_fp_ratio", "fn_area_rate", "fp_area_rate"]
    with (OUT_DIR / "boundary_decomp_8models.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=bnd_fields); w.writeheader(); w.writerows(bnd_rows)
    with (OUT_DIR / "global_hard_confusion_8models.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=glb_fields); w.writeheader(); w.writerows(glb_rows)
    print(f"[write] boundary_decomp_8models.csv ({len(bnd_rows)}) + "
          f"global_hard_confusion_8models.csv ({len(glb_rows)}) → {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
