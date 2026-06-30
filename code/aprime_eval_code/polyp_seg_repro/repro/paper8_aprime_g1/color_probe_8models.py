#!/usr/bin/env python3
"""8 模型 × PICCOLO-NBI color-transform probe (GPU forward, inference only).

扩展 g1_mechanism_probe.py 从 5 模型到全 8 模型 (加 hsnet/polyp_pvt/ctnet),
同 5 变换 (grayscale/zero_R/zero_G/zero_B/permute_GBR), **同口径**。
对每变换算逐帧 dice/ece_pixel/ece_boundary/entropy, delta vs baseline (per_sample_extended)。

红线: 不训练 / 不调阈值 / 不 sweep / 结果一次定不回改 metric。
缺 ckpt 的模型跳过并在 MD 写明 (不伪造)。

输出:
  color_probe_8models_summary.csv  — 8模型×5变换 aggregate
  color_probe_8models_perframe/{model}_{transform}.csv — 逐帧 delta (最多 40 个)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPRO))

import eval_driver_killgate as ed  # noqa: E402
from eval_driver_killgate import MODEL_SELECT, load_piccolo  # noqa: E402
from adapters.sota_adapters import REGISTRY  # noqa: E402
from harness4exp.core.dense_eval import fast_seg_metrics_batched  # noqa: E402

UNC = Path("/home/xiat/polyp_uncertainty_lab")
OUT_DIR = UNC / "_handoff" / "from_server_2026-06-28_paper8-aprime-attribution-probes"

MODELS_8 = ["aemmamba_official", "caranet", "ctnet", "hsnet",
            "meganet", "polyp_pvt", "pranet", "pranet_v2"]
ROLE = {"meganet": "severe", "caranet": "severe",
        "hsnet": "moderate", "polyp_pvt": "moderate", "pranet_v2": "moderate",
        "aemmamba_official": "stable", "ctnet": "stable", "pranet": "stable"}


# ── 变换 (在 [0,1] RGB [B,3,H,W] tensor 上, norm 前 = 原图域; 与 g1_mechanism_probe 一致) ──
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

TRANSFORMS = {"grayscale": t_grayscale, "zero_R": t_zero_R, "zero_G": t_zero_G,
              "zero_B": t_zero_B, "permute_GBR": t_permute_gbr}


@torch.no_grad()
def probe_forward(adapter, imgs, masks, ids, device, transform, bs=8):
    """forward(变换后) → 算逐帧指标 (不 dump npy, 省 disk)。复刻 g1_mechanism_probe。"""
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
    """per_sample_extended PICCOLO-NBI 全 8 模型 baseline (逐帧, 与 probe 同口径)。"""
    df = pd.read_csv(UNC / "runs" / "paper8_Aprime_formal_v1_2026-06-26" / "per_sample_extended_8models.csv",
                     dtype={"model": str, "sample_id": str})
    return df[(df["model"].isin(MODELS_8)) & (df["dataset"] == "PICCOLO-NBI")][
        ["model", "sample_id", "dice", "ece_pixel", "ece_boundary", "predictive_entropy"]]


def run(gpu: int = 1) -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[color_probe_8models] device={device} gpu={gpu}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    imgs, masks, ids = load_piccolo("NBI")  # [N,3,352,352][0,1], [N,1,352,352], stems
    print(f"  PICCOLO-NBI: {len(ids)} frames", flush=True)
    baseline = load_baseline()
    bl_idx = baseline.set_index(["model", "sample_id"])
    bl_mean = baseline.groupby("model").agg(
        bl_dice=("dice", "mean"), bl_ece=("ece_pixel", "mean"), bl_ent=("predictive_entropy", "mean"))

    out_csv = OUT_DIR / "color_probe_8models_summary.csv"
    perframe_dir = OUT_DIR / "color_probe_8models_perframe"
    perframe_dir.mkdir(exist_ok=True)
    summary = []
    blocked = []

    for m in MODELS_8:
        cfg = MODEL_SELECT[m]
        ckpt = Path(cfg["ckpt"])
        if not ckpt.is_file():
            print(f"  [{m}] BLOCKED_NO_CKPT: {ckpt}", flush=True)
            blocked.append(m)
            continue
        adapter = REGISTRY[m](device=device, **cfg.get("init_kwargs", {}))
        adapter.load_checkpoint(ckpt)
        print(f"  [{m}] loaded (role={ROLE[m]})", flush=True)
        role = ROLE[m]
        bl_m = bl_idx.loc[m] if m in bl_idx.index.get_level_values(0) else pd.DataFrame()
        bmd = bl_mean.loc[m]

        for tname, tfn in TRANSFORMS.items():
            try:
                rows = probe_forward(adapter, imgs, masks, ids, device, tfn)
            except Exception as e:  # noqa: BLE001
                print(f"    {m}/{tname} ERROR: {e}", flush=True)
                continue
            pf_rows = []
            dws = []
            for r in rows:
                sid = r["sample_id"]
                if sid in bl_m.index:
                    b = bl_m.loc[sid]
                    dd = r["dice"] - float(b["dice"])
                    dws.append(dd)
                    pf_rows.append({**r, "model": m, "transform": tname,
                                    "baseline_dice": float(b["dice"]), "delta_dice": dd})
            if pf_rows:
                pd.DataFrame(pf_rows).to_csv(perframe_dir / f"{m}_{tname}.csv", index=False)
            dice_mean = float(np.nanmean([r["dice"] for r in rows])) if rows else float("nan")
            ece_mean = float(np.nanmean([r["ece_pixel"] for r in rows])) if rows else float("nan")
            ent_mean = float(np.nanmean([r["entropy"] for r in rows])) if rows else float("nan")
            frac_recov = float(np.mean([1 if d > 0.05 else 0 for d in dws])) if dws else float("nan")
            summary.append({
                "model": m, "role": role, "transform": tname, "n": len(rows),
                "dice_mean": round(dice_mean, 4),
                "delta_dice_vs_baseline": round(dice_mean - float(bmd["bl_dice"]), 4),
                "ece_pixel_mean": round(ece_mean, 4),
                "delta_ece": round(ece_mean - float(bmd["bl_ece"]), 4),
                "entropy_mean": round(ent_mean, 5),
                "delta_entropy": round(ent_mean - float(bmd["bl_ent"]), 5),
                "frac_frames_dice_recover_gt0.05": round(frac_recov, 3),
            })
            print(f"    {m}/{tname}: dice={dice_mean:.3f} "
                  f"(Δ{dice_mean - float(bmd['bl_dice']):+.3f}) recover>0.05={frac_recov:.2f}", flush=True)
        del adapter
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    pd.DataFrame(summary).to_csv(out_csv, index=False)
    if blocked:
        print(f"[warn] BLOCKED 模型(无 ckpt): {blocked}", flush=True)
    print(f"[write] {out_csv} ({len(summary)} 行) + perframe/{len(summary)} CSV", flush=True)
    print(f"[DONE] color_probe_8models complete", flush=True)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1)
    args = ap.parse_args()
    sys.exit(run(args.gpu))
