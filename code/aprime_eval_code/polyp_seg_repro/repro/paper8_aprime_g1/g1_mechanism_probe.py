#!/usr/bin/env python3
"""probe (a) grayscale + (b) channel ablation/permute — GPU forward (inference only).

5 模型(崩 meganet/caranet + 稳 pranet/pranet_v2/aemmamba) × PICCOLO-NBI 1190 帧.
变换在 [0,1] RGB tensor 上施加(_FusionWrap 内部才 ImageNet-norm, 故变换在 norm 前 = 原图域).
对每变换算逐帧 dice/ece_pixel/ece_boundary/entropy, delta vs baseline(per_sample_extended).
verdict 规则: C2_UPGRADE(崩模型某 probe 后 dice 恢复>+0.1 跨>50%帧 + 稳模型<0.05) /
              KEEP_WEAK(有方向但不一致) / DROP_MECHANISM(无 probe 区分崩/稳).

红线: 不训练 / 不调阈值 / 不 sweep / 结果一次定 verdict 不回改 metric.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPRO))

import eval_driver_killgate as ed
from eval_driver_killgate import MODEL_SELECT, load_piccolo
from adapters.sota_adapters import REGISTRY
from harness4exp.core.dense_eval import fast_seg_metrics_batched

UNC = Path("/home/xiat/polyp_uncertainty_lab")
OUT_ROOT = UNC / "runs" / "paper8_Aprime_g1_figures_2026-06-26"
MODELS = ["meganet", "caranet", "pranet", "pranet_v2", "aemmamba_official"]
FAIL = ["meganet", "caranet"]
STABLE = ["pranet", "pranet_v2", "aemmamba_official"]


# ── 变换(在 [0,1] RGB [B,3,H,W] tensor 上)──
def t_grayscale(x):
    g = x.mean(dim=1, keepdim=True)
    return g.expand(-1, 3, -1, -1).contiguous()

def t_zero_R(x):
    y = x.clone(); y[:, 0] = 0; return y

def t_zero_G(x):
    y = x.clone(); y[:, 1] = 0; return y

def t_zero_B(x):
    y = x.clone(); y[:, 2] = 0; return y

def t_permute_gbr(x):
    return x[:, [2, 0, 1]].contiguous()

TRANSFORMS = {
    "grayscale": t_grayscale,
    "zero_R": t_zero_R, "zero_G": t_zero_G, "zero_B": t_zero_B,
    "permute_GBR": t_permute_gbr,
}


@torch.no_grad()
def probe_forward(adapter, imgs, masks, ids, device, transform, bs=8) -> list[dict]:
    """forward(变换后)→ 算逐帧指标(不 dump npy, 省 disk)."""
    model = adapter._model.to(device).eval()
    dev = torch.device(device)
    rows = []
    n = imgs.size(0)
    for start in range(0, n, bs):
        ib = transform(imgs[start:start + bs]).to(dev, non_blocking=True)
        mb = masks[start:start + bs].to(dev, non_blocking=True)
        logits = model(ib)
        if isinstance(logits, (list, tuple)):
            raise RuntimeError("multi-output not fused")
        probs = torch.sigmoid(F.interpolate(logits.float(), size=mb.shape[-2:],
                                            mode="bilinear", align_corners=False))
        seg = fast_seg_metrics_batched(probs, mb, include_bf1=True, include_soft=False)
        pc = probs.detach().cpu().numpy()
        mc = mb.detach().cpu().numpy()
        for i in range(pc.shape[0]):
            idx = start + i
            p2 = pc[i, 0]; m2 = mc[i, 0]
            ece_px = ed.expected_calibration_error(p2.reshape(-1), m2.reshape(-1))
            ece_bd = ed.boundary_band_ece(p2, m2)
            _, ment = ed.image_level_scores(p2, m2)
            rows.append({
                "sample_id": ids[idx],
                "dice": float(seg["dice"][i]) if "dice" in seg else float("nan"),
                "ece_pixel": ece_px, "ece_boundary": ece_bd, "entropy": ment,
            })
    return rows


def load_baseline() -> pd.DataFrame:
    """per_sample_extended PICCOLO-NBI 5 模型 baseline(逐帧, 与 probe 同口径)."""
    df = pd.read_csv(UNC / "runs" / "paper8_Aprime_formal_v1_2026-06-26" / "per_sample_extended_8models.csv",
                     dtype={"model": str, "sample_id": str})
    return df[(df["model"].isin(MODELS)) & (df["dataset"] == "PICCOLO-NBI")][
        ["model", "sample_id", "dice", "ece_pixel", "ece_boundary", "predictive_entropy"]]


def run(gpu: int = 2) -> Path:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[mechanism_probe] device={device} gpu={gpu}")
    imgs, masks, ids = load_piccolo("NBI")  # [N,3,352,352][0,1], [N,1,352,352], stems
    print(f"  PICCOLO-NBI: {len(ids)} frames")
    baseline = load_baseline()
    bl_idx = baseline.set_index(["model", "sample_id"])

    out_csv = OUT_ROOT / "mechanism_probe_summary.csv"
    fields = ["model", "role", "transform", "n", "dice_mean", "delta_dice_vs_baseline",
              "ece_pixel_mean", "delta_ece", "entropy_mean", "delta_entropy",
              "frac_frames_dice_recover_gt0.05"]
    summary = []
    perframe_dir = OUT_ROOT / "mechanism_probe_perframe"
    perframe_dir.mkdir(exist_ok=True)

    for m in MODELS:
        cfg = MODEL_SELECT[m]
        ckpt = Path(cfg["ckpt"])
        if not ckpt.is_file():
            print(f"  [{m}] BLOCKED_NO_CKPT: {ckpt}")
            continue
        adapter = REGISTRY[m](device=device, **cfg.get("init_kwargs", {}))
        adapter.load_checkpoint(ckpt)
        print(f"  [{m}] loaded")
        role = "fail" if m in FAIL else "stable"
        bl_m = bl_idx.loc[m] if m in bl_idx.index.get_level_values(0) else pd.DataFrame()

        for tname, tfn in TRANSFORMS.items():
            try:
                rows = probe_forward(adapter, imgs, masks, ids, device, tfn)
            except Exception as e:  # noqa: BLE001
                print(f"    {m}/{tname} ERROR: {e}")
                continue
            # 逐帧 delta vs baseline
            pf_rows = []
            dws = []
            for r in rows:
                sid = r["sample_id"]
                if sid in bl_m.index:
                    b = bl_m.loc[sid]
                    dd = r["dice"] - float(b["dice"])
                    dws.append(dd)
                    pf_rows.append({**r, "model": m, "transform": tname,
                                    "baseline_dice": float(b["dice"]),
                                    "delta_dice": dd})
            # 写逐帧(可选, 供复核)
            if pf_rows:
                pd.DataFrame(pf_rows).to_csv(perframe_dir / f"{m}_{tname}.csv", index=False)
            dice_mean = float(np.nanmean([r["dice"] for r in rows])) if rows else float("nan")
            ece_mean = float(np.nanmean([r["ece_pixel"] for r in rows])) if rows else float("nan")
            ent_mean = float(np.nanmean([r["entropy"] for r in rows])) if rows else float("nan")
            bl_dice = float(baseline[baseline["model"] == m]["dice"].mean())
            bl_ece = float(baseline[baseline["model"] == m]["ece_pixel"].mean())
            bl_ent = float(baseline[baseline["model"] == m]["predictive_entropy"].mean())
            frac_recov = float(np.mean([1 if d > 0.05 else 0 for d in dws])) if dws else float("nan")
            summary.append({
                "model": m, "role": role, "transform": tname, "n": len(rows),
                "dice_mean": round(dice_mean, 4), "delta_dice_vs_baseline": round(dice_mean - bl_dice, 4),
                "ece_pixel_mean": round(ece_mean, 4), "delta_ece": round(ece_mean - bl_ece, 4),
                "entropy_mean": round(ent_mean, 5), "delta_entropy": round(ent_mean - bl_ent, 5),
                "frac_frames_dice_recover_gt0.05": round(frac_recov, 3),
            })
            print(f"    {m}/{tname}: dice={dice_mean:.3f} (Δ{dice_mean-bl_dice:+.3f}) "
                  f"recover>0.05 frac={frac_recov:.2f}")
        del adapter
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    pd.DataFrame(summary).to_csv(out_csv, index=False)
    print(f"wrote {out_csv}")
    return out_csv


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=2)
    args = ap.parse_args()
    run(args.gpu)
