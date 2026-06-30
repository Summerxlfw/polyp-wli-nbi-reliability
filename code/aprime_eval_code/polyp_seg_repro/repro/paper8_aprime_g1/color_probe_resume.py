#!/usr/bin/env python3
"""color probe resume — 修复 sys.modules['lib'] 跨模型污染 (每模型独立 subprocess).

根因: adapter _build 用 sys.path.insert(0, root) (sota_adapters.py:57), 但 hsnet 先
`from lib.pvtv2` 把 sys.modules['lib'] 锁到 HSNet/lib, 致 polyp_pvt `from lib.pvt import
PolypPVT` 找到 HSNet/lib/pvt.py (无 PolypPVT)。多模型都用 `lib` 包指向不同 _third_party
仓 (Polyp-PVT/HSNet/PraNet), 同进程顺序加载必然互相污染。

修复: 每模型独立 subprocess (sys.modules 干净)。

模式:
  (无 --model) orchestrator: 对 MODELS_8 每模型, 若 perframe(5 CSV)不全则 subprocess 跑
      单模型模式, 然后从全部 perframe rebuild summary。
  --model M : 单模型 forward (被 subprocess 调), 输出 5 perframe CSV。
  --rebuild-only : 仅从 perframe 重建 summary。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

_REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPRO))

UNC = Path("/home/xiat/polyp_uncertainty_lab")
OUT_DIR = UNC / "_handoff" / "from_server_2026-06-28_paper8-aprime-attribution-probes"
PERFRAME_DIR = OUT_DIR / "color_probe_8models_perframe"
PER_SAMPLE = UNC / "runs" / "paper8_Aprime_formal_v1_2026-06-26" / "per_sample_extended_8models.csv"

MODELS_8 = ["aemmamba_official", "caranet", "ctnet", "hsnet",
            "meganet", "polyp_pvt", "pranet", "pranet_v2"]
ROLE = {"meganet": "severe", "caranet": "severe",
        "hsnet": "moderate", "polyp_pvt": "moderate", "pranet_v2": "moderate",
        "aemmamba_official": "stable", "ctnet": "stable", "pranet": "stable"}
TRANSFORMS = ["grayscale", "zero_R", "zero_G", "zero_B", "permute_GBR"]


def perframe_complete(m: str) -> bool:
    return all((PERFRAME_DIR / f"{m}_{t}.csv").is_file() for t in TRANSFORMS)


def run_one_model(m: str, gpu: int) -> int:
    """单模型 forward, 输出 5 perframe。独立进程模式 (sys.modules 干净)。"""
    import torch  # noqa: F401
    # 复用 color_probe_8models 的 probe_forward / TRANSFORMS / load_baseline (import 不 build 模型)
    from paper8_aprime_g1.color_probe_8models import probe_forward, TRANSFORMS as TF, load_baseline
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    PERFRAME_DIR.mkdir(parents=True, exist_ok=True)

    from eval_driver_killgate import MODEL_SELECT, load_piccolo
    from adapters.sota_adapters import REGISTRY
    cfg = MODEL_SELECT[m]
    ckpt = Path(cfg["ckpt"])
    if not ckpt.is_file():
        print(f"[{m}] BLOCKED_NO_CKPT: {ckpt}", flush=True)
        return 1
    adapter = REGISTRY[m](device=device, **cfg.get("init_kwargs", {}))
    adapter.load_checkpoint(ckpt)
    print(f"[{m}] loaded on {device}, forward 5 transforms...", flush=True)

    imgs, masks, ids = load_piccolo("NBI")
    baseline = load_baseline()
    bl_idx = baseline.set_index(["model", "sample_id"])
    bl_m = bl_idx.loc[m] if m in bl_idx.index.get_level_values(0) else pd.DataFrame()

    for tname, tfn in TF.items():
        rows = probe_forward(adapter, imgs, masks, ids, device, tfn)
        pf_rows = []
        for r in rows:
            sid = r["sample_id"]
            if sid in bl_m.index:
                b = bl_m.loc[sid]
                pf_rows.append({**r, "model": m, "transform": tname,
                                "baseline_dice": float(b["dice"]),
                                "delta_dice": r["dice"] - float(b["dice"])})
        if pf_rows:
            pd.DataFrame(pf_rows).to_csv(PERFRAME_DIR / f"{m}_{tname}.csv", index=False)
        print(f"  {m}/{tname}: {len(pf_rows)} frames", flush=True)
    print(f"[{m}] DONE", flush=True)
    return 0


def rebuild_summary() -> int:
    """从全部 perframe + per_sample baseline 重建 summary (口径与 color_probe_8models 一致)。"""
    ps = pd.read_csv(PER_SAMPLE, dtype={"model": str, "sample_id": str})
    ps_nbi = ps[ps["dataset"] == "PICCOLO-NBI"]
    bl_mean = ps_nbi.groupby("model").agg(
        bl_dice=("dice", "mean"), bl_ece=("ece_pixel", "mean"), bl_ent=("predictive_entropy", "mean"))
    rows = []
    for m in MODELS_8:
        if m not in bl_mean.index:
            continue
        bmd = bl_mean.loc[m]
        for t in TRANSFORMS:
            pf = PERFRAME_DIR / f"{m}_{t}.csv"
            if not pf.is_file():
                continue
            df = pd.read_csv(pf, dtype={"sample_id": str})
            if len(df) == 0:
                continue
            rows.append({
                "model": m, "role": ROLE[m], "transform": t, "n": len(df),
                "dice_mean": round(float(df["dice"].mean()), 4),
                "delta_dice_vs_baseline": round(float(df["delta_dice"].mean()), 4),
                "ece_pixel_mean": round(float(df["ece_pixel"].mean()), 4),
                "delta_ece": round(float(df["ece_pixel"].mean()) - float(bmd["bl_ece"]), 4),
                "entropy_mean": round(float(df["entropy"].mean()), 5),
                "delta_entropy": round(float(df["entropy"].mean()) - float(bmd["bl_ent"]), 5),
                "frac_frames_dice_recover_gt0.05": round(float((df["delta_dice"] > 0.05).mean()), 3),
            })
    out = OUT_DIR / "color_probe_8models_summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[rebuild] {out} ({len(rows)} 行)")
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="单模型模式 (subprocess 调)")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--rebuild-only", action="store_true")
    a = ap.parse_args()

    if a.model:
        return run_one_model(a.model, a.gpu)
    if a.rebuild_only:
        rebuild_summary()
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    script = Path(__file__).resolve()
    for m in MODELS_8:
        if perframe_complete(m):
            print(f"[orchestrator] {m}: perframe 齐全 (5/5), skip", flush=True)
            continue
        print(f"[orchestrator] {m}: perframe 缺, subprocess 跑 (独立进程避免 lib 污染)", flush=True)
        r = subprocess.run([py, str(script), "--model", m, "--gpu", str(a.gpu)],
                           cwd=str(_REPRO))
        if r.returncode != 0:
            print(f"[orchestrator] {m}: subprocess FAIL rc={r.returncode}", flush=True)
    rebuild_summary()
    print("[orchestrator] ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
