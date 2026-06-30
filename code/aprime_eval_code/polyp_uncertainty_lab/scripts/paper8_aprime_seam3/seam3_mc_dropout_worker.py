#!/usr/bin/env python3
"""paper8 A' 缝3 目标B MC-Dropout worker: 单模型 T 次随机前向 → 样本间 pairwise-Dice。

每模型独立 subprocess（防 sys.modules['lib'] 多模型污染, attribution-probes 教训）。
model.train() 启用 nn.Dropout/DropPath, BatchNorm 强制 eval（防 running-stat 污染）。
阈值 0.5（与目标A 同口径）, PICCOLO WLI/NBI 全量。零 dump prob（省配额）, 只写 per-frame MC score。

验证: 开头对第一帧跑 2 次 .train() 前向, 若 |Δprob|≈0 → 该模型无 MC 随机性（DropPath rate=0 且无
nn.Dropout），标 WARN_no_MC_randomness（mean_pdice_mc 会退化为 1.0）。
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPRO = Path("/home/xiat/polyp_seg_repro/repro")
SEAM3 = Path("/home/xiat/polyp_uncertainty_lab/scripts/paper8_aprime_seam3")
sys.path.insert(0, str(REPRO))
sys.path.insert(0, str(SEAM3))
import eval_driver_killgate as EK  # noqa: E402  (MODEL_SELECT, load_piccolo, IMG_SIZE)
from adapters.sota_adapters import REGISTRY  # noqa: E402
import seam3_core as C  # noqa: E402


def run(model_name: str, T: int, device: str, out_csv: Path, smoke_n: int = 0):
    cfg = EK.MODEL_SELECT[model_name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adapter = REGISTRY[model_name](device=device, **cfg.get("init_kwargs", {}))
        adapter.load_checkpoint(cfg["ckpt"])
    # 修 eMMamba SOBER forward: self.sobel_factor/self.bias/... = self.X.cuda() 把 nn.Parameter
    # 降级成普通 tensor, 新 torch __setattr__ 拒绝 Parameter 名赋 tensor。patch Parameter.cuda()
    # 返回 Parameter（保持类型），forward 里重新赋值不崩（仅本 worker 进程内）。
    _orig_pcuda = nn.Parameter.cuda
    def _pcuda(self, *a, **k):
        out = _orig_pcuda(self, *a, **k)
        return out if isinstance(out, nn.Parameter) else nn.Parameter(out, requires_grad=self.requires_grad)
    nn.Parameter.cuda = _pcuda
    model = adapter._model.to(device)
    model.train()  # 启用 Dropout/DropPath（MC-Dropout 核心）
    n_bn = 0
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()
            n_bn += 1
    dev = torch.device(device)

    rows = []
    rng_diff = float("nan")
    for modality in ["WLI", "NBI"]:
        imgs, masks, ids = EK.load_piccolo(modality)
        if smoke_n > 0:
            imgs, masks, ids = imgs[:smoke_n], masks[:smoke_n], ids[:smoke_n]
        n = imgs.size(0)
        bs = 4
        for start in range(0, n, bs):
            img_b = imgs[start:start + bs].to(dev, non_blocking=True)
            bsz = img_b.size(0)
            probs_T = []
            for _t in range(T):
                with torch.no_grad():
                    logits = model(img_b)
                    if isinstance(logits, (list, tuple)):  # 防御: 取最大/首
                        logits = logits[0]
                    probs = torch.sigmoid(F.interpolate(
                        logits.float(), size=(EK.IMG_SIZE, EK.IMG_SIZE),
                        mode="bilinear", align_corners=False))
                probs_T.append(probs[:, 0].detach().cpu().numpy())  # (bsz,H,W)
            for i in range(bsz):
                p_T = np.stack([probs_T[t][i] for t in range(T)])  # (T,H,W)
                rows.append({
                    "model": model_name, "modality": modality,
                    "sample_id": ids[start + i],
                    "lesion_id": str(ids[start + i]).split("_")[0],
                    "mean_pdice_mc": C.pairwise_dice_frame(p_T),
                    "mean_prob_mc": float(np.mean(p_T)),
                })
            if modality == "WLI" and start == 0:
                rng_diff = float(np.abs(probs_T[0][0] - probs_T[1][0]).mean())
            if (start // bs) % 25 == 0:
                print(f"  [{model_name}/{modality}] {min(start + bs, n)}/{n}", flush=True)

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    flag = "WARN_no_MC_randomness" if rng_diff < 1e-8 else "OK"
    print(f"[{model_name}] done n={len(df)} BN_eval={n_bn} T={T} "
          f"rng_diff(first frame t0-t1 |Δprob|mean)={rng_diff:.2e} {flag} "
          f"→ {out_csv.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke-n", type=int, default=0)
    args = ap.parse_args()
    run(args.model, args.T, args.device, Path(args.out), args.smoke_n)


if __name__ == "__main__":
    main()
