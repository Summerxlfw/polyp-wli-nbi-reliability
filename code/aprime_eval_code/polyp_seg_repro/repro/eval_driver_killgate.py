#!/usr/bin/env python3
"""paper8 A 方向第一跑 — WLI→NBI 模态移位可靠性 kill-gate (inference-only 探针).

fork ``polyp_seg_repro/repro/eval_driver.py``，复用其统一 adapter 体系，回答一个二元
问题：**WLI 训练的 polyp 分割 SOTA 在 NBI 模态移位下，是"静默失效"（高置信地错、校准
崩、边界塌、自己 flag 不出失败）还是"诚实退化"（Dice 掉但置信仍能标错）？**

复用 (不重写):
  - ``adapters.sota_adapters.REGISTRY`` — 统一 adapter 接口: ``registry[name](device,
    **init_kwargs) → adapter``; ``adapter.load_checkpoint(path)``; ``adapter._model``
    forward 经 ``_FusionWrap`` 内部按各仓口径 resize + 归一化, 返融合后单张 logits.
  - ``harness4exp.core.dense_eval.fast_seg_metrics_batched`` — dice/iou/mae/bf1(t3/t5/t7).
  - ``harness4exp.core.datasets._read_image_mask`` — resize→[0,1]→mask>0.5 (口径一致).

本跑新增 (kill-gate 灵魂):
  - NBI 移位 loader: PICCOLO(``piccolo_modality_manifest.csv`` 按 modality 切) + PolypDB NBI
    (模态=目录名确凿).
  - WLI 参照 loader: PraNet external ColonDB/CVC-300 (模型没训过) + PICCOLO-WLI (受控参照,
    同 PICCOLO 中心只换模态 → 最干净模态信号).
  - **逐图 prob .npy dump** (pre-threshold sigmoid, 非二值) — calibration/risk-coverage 必需.
  - 可靠性指标 (内联, 不依赖 polyp_uncertainty_lab): ECE(pixel) + 边界带ECE + Brier +
    image-level mean_fg_prob / predictive_entropy (当 selective-prediction score).

口径: 352² 统一; [0,1] 原图喂 ``_FusionWrap`` (内部 norm); prob 与 mask 都 352².

红线 (handoff §7):
  - inference only, 绝不 retrain/fine-tune (探针不是做方法).
  - NBI/test 不进任何拟合或选择 (本跑无 temperature scaling, 纯 raw prob).
  - dump 概率 .npy 非二值 mask.
  - ckpt 缺 / 数据缺 / 构造失败 → 暴露在 ``run_status.csv``, 不编数不 crash 整批.
  - PICCOLO 模态标签是 G/R 阈值代理 (color-derived), 论文 method/limitation 须披露恢复方式.
  - CVC-300 ⊂ ColonDB/EndoScene 家族, WLI 参照里注明同源, 不当独立集重复计权.

产物 (``<out_dir>``, 禁 /tmp):
  - ``predictions_prob/{model}/{dataset}_{modality}/*.npy`` — float32 pre-sigmoid 概率.
  - ``per_sample_metrics.csv`` — 每 (model×dataset×modality×sample) 一行全指标.
  - ``run_status.csv`` — 构造/加载/eval 成败 trace (含 BLOCKED_*, 不编数).
  - ``config.json`` — MODEL_SELECT + 数据规格 (可追溯).

env: ``polyp_base_v5`` (harness4exp + mamba_ssm 2.2.2 + torch2.1, 一个 env 跑全 7 模型含 ÆMMamba).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

# repro/ 进 sys.path 以 import adapters 包 + harness4exp
_REPRO_ROOT = Path(__file__).resolve().parent
if str(_REPRO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPRO_ROOT))

from harness4exp.core.dense_eval import fast_seg_metrics_batched  # noqa: E402
from harness4exp.core.datasets import _read_image_mask  # noqa: E402

# ── 路径常量 ─────────────────────────────────────────────────────────────────
UNC_LAB = Path("/home/xiat/polyp_uncertainty_lab")
TEST_ROOT = UNC_LAB / "data"                      # PraNet 布局: <root>/CVC-ColonDB/{images,masks}
PICCOLO_ROOT = UNC_LAB / "data" / "piccolo_release0.1"
PICCOLO_MANIFEST = PICCOLO_ROOT / "piccolo_modality_manifest.csv"
POLYPDB_NBI = Path("/home/xiat/datasets/polypdb_full/PolypDB/PolypDB_modality_wise/NBI")

IMG_SIZE = 352
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".bmp")
EPS = 1e-7

# ── 模型选择 (7 个 WLI-trained, 全 352²) ────────────────────────────────────
# ckpt 路径 2026-06-26 亲自 ls 核实存活 (formal best.pth). PraNet-1450 协议纯 WLI 训练.
MODEL_SELECT: dict[str, dict[str, Any]] = {
    "pranet": {
        "ckpt": Path("/home/xiat/checkpoints/polyp_seg_repro/pranet/PraNet-19.pth"),
        "init_kwargs": {}, "family": "CNN(res2net)", "src": "official",
    },
    "polyp_pvt": {
        "ckpt": Path("/home/xiat/checkpoints/polyp_seg_repro/polyp_pvt/97.pth"),
        "init_kwargs": {}, "family": "Transformer(PVT)", "src": "official",
    },
    "meganet": {
        "ckpt": Path("/home/xiat/checkpoints/polyp_seg_repro/meganet/MEGANet-Res2Net.pth"),
        "init_kwargs": {"variant": "Res2Net"}, "family": "CNN(res2net)", "src": "official",
    },
    "hsnet": {
        "ckpt": Path("/home/xiat/checkpoints/polyp_seg_repro/train/hsnet/b4_hsnet_formal/best.pth"),
        "init_kwargs": {}, "family": "Transformer(PVTv2-B2)", "src": "our-reimpl",
    },
    "ctnet": {
        "ckpt": Path("/home/xiat/checkpoints/polyp_seg_repro/train/ctnet/"
                     "b3_ctnet_formal_20260623_133732/b3_ctnet_formal_20260623_133732_best.pth"),
        "init_kwargs": {}, "family": "Transformer", "src": "our-reimpl",
    },
    "caranet": {
        "ckpt": Path("/home/xiat/checkpoints/polyp_seg_repro/train/caranet/b4_caranet_formal/best.pth"),
        "init_kwargs": {}, "family": "CNN(Res2Net-101)", "src": "our-reimpl",
    },
    "aemmamba_official": {
        "ckpt": Path("/home/xiat/checkpoints/polyp_seg_repro/train/aemmamba_official/"
                     "b3_aemmamba_official_formal_20260623_143951/best.pth"),
        "init_kwargs": {}, "family": "Mamba(VMamba-T)", "src": "our-reimpl",
    },
    # ── formal-v1 补强: official CNN-res2net 额外样本 (排除 our-reimpl GAP 单模型嫌疑) ──
    "pranet_v2": {
        "ckpt": Path("/home/xiat/checkpoints/polyp_seg_repro/pranet_v2/PraNet-V2-RES.pth"),
        "init_kwargs": {"variant": "res2net"}, "family": "CNN(res2net)", "src": "official",
    },
}


# ── 可靠性指标 (内联, 镜像 utils/metrics.py 逻辑, 不跨项目 import) ──────────
def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """像素级 ECE. probs/labels 为同形 1D 数组."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = probs.size
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (probs >= lo) & (probs <= hi) if i == n_bins - 1 else (probs >= lo) & (probs < hi)
        k = int(mask.sum())
        if k == 0:
            continue
        ece += (k / n) * abs(float(labels[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def boundary_band_ece(probs: np.ndarray, labels: np.ndarray, band_width: int = 5,
                      n_bins: int = 15) -> float:
    """边界带内 ECE: GT 边界 (fg↔bg 交界) 两侧 ``band_width`` 像素带内的 ECE.

    镜像 ``utils/metrics.edge_sensitive_calibration_error`` 的 edge 提取 (binary_dilation
    of fg 与 bg 交集), 只算边界带像素 (不算加权的 interior), 呼应 paper8 边界机器.
    """
    from scipy.ndimage import binary_dilation
    struct = np.ones((2 * band_width + 1, 2 * band_width + 1), dtype=np.uint8)
    fg = (labels > 0.5).astype(np.uint8)
    dilated_fg = binary_dilation(fg, structure=struct)
    dilated_bg = binary_dilation(1 - fg, structure=struct)
    edge = dilated_fg & dilated_bg  # 2D bool (H,W) 边界带; probs[edge] 2D bool index → 1D
    if not edge.any():
        return float("nan")  # 无边界 (整图纯 fg 或纯 bg)
    return expected_calibration_error(probs[edge], labels[edge], n_bins=n_bins)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((probs - labels) ** 2))


def image_level_scores(prob2d: np.ndarray, mask2d: np.ndarray) -> tuple[float, float]:
    """返 (mean_fg_prob, predictive_entropy) 当 image-level selective-prediction score.

    - mean_fg_prob: 前景区 (GT fg) 平均预测概率 → 越高越"自信" (模型确信该区是 fg).
    - predictive_entropy: 全图平均二值熵 -(p log p + (1-p)log(1-p)) → 越低越自信.
    """
    p = np.clip(prob2d, EPS, 1 - EPS)
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    mean_entropy = float(ent.mean())
    fg = mask2d > 0.5
    mean_fg = float(prob2d[fg].mean()) if fg.any() else float("nan")
    return mean_fg, mean_entropy


# ── 数据 loader (统一返 [0,1] 352² tensor + 二值 mask, 喂 _FusionWrap) ────────
def _stack(items: list[tuple[Tensor, Tensor, str]]) -> tuple[Tensor, Tensor, list[str]]:
    imgs = torch.stack([it[0] for it in items])
    msks = torch.stack([it[1] for it in items])
    if msks.dim() == 3:
        msks = msks.unsqueeze(1)
    return imgs, msks, [it[2] for it in items]


def load_pranet_external(name: str, image_size: int = IMG_SIZE) -> tuple[Tensor, Tensor, list[str]]:
    """读 PraNet external ColonDB/CVC-300 (<TEST_ROOT>/<Dir>/{images,masks}), 不 count_guard."""
    dir_map = {"ColonDB": "CVC-ColonDB", "CVC-300": "CVC-300"}
    root = TEST_ROOT / dir_map[name]
    img_dir, msk_dir = root / "images", root / "masks"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"{name}: 缺 {img_dir}")
    stems = sorted({p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS})
    items = []
    for s in stems:
        ip = next((img_dir / s).with_suffix(e) for e in IMG_EXTS if (img_dir / s).with_suffix(e).exists())
        mp_candidates = [c for c in msk_dir.iterdir() if c.stem == s and c.suffix.lower() in IMG_EXTS]
        if not mp_candidates:
            raise FileNotFoundError(f"{name}: 缺 mask stem={s}")
        it, mt = _read_image_mask(ip, mp_candidates[0], image_size)
        items.append((it, mt, s))
    return _stack(items)


def load_piccolo(modality: str, image_size: int = IMG_SIZE,
                 max_n: int = 0) -> tuple[Tensor, Tensor, list[str]]:
    """读 PICCOLO 按 ``piccolo_modality_manifest.csv`` 的 modality 切 (WLI/NBI).

    图在 ``<split>/polyps/<filename>``, mask 在 ``<split>/masks/<filename>``.
    ``modality`` ∈ {"WLI", "NBI"}; ``max_n>0`` 截断 (smoke/降采样).
    """
    import csv as _csv
    rows = [r for r in _csv.DictReader(PICCOLO_MANIFEST.open(encoding="utf-8"))
            if r["modality"] == modality]
    if max_n > 0:
        rows = rows[:max_n]
    items = []
    for r in rows:
        ip = PICCOLO_ROOT / r["split"] / "polyps" / r["filename"]
        # PICCOLO mask 命名约定: <stem>_Corrected.tif (polyps 是 <stem>.png)
        stem = Path(r["filename"]).stem
        mp = PICCOLO_ROOT / r["split"] / "masks" / f"{stem}_Corrected.tif"
        if not ip.is_file() or not mp.is_file():
            continue  # 漏帧暴露在计数差, 不 crash
        it, mt = _read_image_mask(ip, mp, image_size)
        items.append((it, mt, Path(r["filename"]).stem))
    if not items:
        raise FileNotFoundError(f"PICCOLO {modality}: manifest 命中 0 帧可配对")
    return _stack(items)


def load_polypdb_nbi(image_size: int = IMG_SIZE) -> tuple[Tensor, Tensor, list[str]]:
    """读 PolypDB NBI (模态=目录名确凿), images/masks 同 stem."""
    img_dir, msk_dir = POLYPDB_NBI / "images", POLYPDB_NBI / "masks"
    stems = sorted({p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS})
    items = []
    for s in stems:
        ip = next((img_dir / s).with_suffix(e) for e in IMG_EXTS if (img_dir / s).with_suffix(e).exists())
        mp_candidates = [c for c in msk_dir.iterdir() if c.stem == s and c.suffix.lower() in IMG_EXTS]
        if not mp_candidates:
            continue
        it, mt = _read_image_mask(ip, mp_candidates[0], image_size)
        items.append((it, mt, s))
    if not items:
        raise FileNotFoundError(f"PolypDB NBI: {img_dir} 命中 0 帧")
    return _stack(items)


# 数据集规格: tag -> (loader_callable, modality)
DATASET_SPEC: dict[str, tuple[Any, str]] = {
    "ColonDB":  (lambda: load_pranet_external("ColonDB"), "WLI"),
    "CVC-300":  (lambda: load_pranet_external("CVC-300"), "WLI"),
    "PICCOLO-WLI":  (lambda: load_piccolo("WLI"), "WLI"),
    "PICCOLO-NBI":  (lambda: load_piccolo("NBI"), "NBI"),
    "PolypDB-NBI":  (lambda: load_polypdb_nbi(), "NBI"),
}


# ── forward + dump + per-image 指标 ──────────────────────────────────────────
@torch.no_grad()
def forward_dump_metrics(adapter, images: Tensor, masks: Tensor, ids: list[str], *,
                         device: str, dump_dir: Path, model_tag: str, ds_tag: str,
                         modality: str, batch_size: int = 8) -> list[dict[str, Any]]:
    """对一集 forward → dump 逐图 prob .npy + 算 per-image 全指标.

    返回 per-image 行 (每元素 dict). prob/mask 都 352².
    """
    dump_dir.mkdir(parents=True, exist_ok=True)
    model = adapter._model.to(device).eval()
    dev = torch.device(device)
    n = images.size(0)
    rows: list[dict[str, Any]] = []

    for start in range(0, n, batch_size):
        img_b = images[start:start + batch_size].to(dev, non_blocking=True)
        msk_b = masks[start:start + batch_size].to(dev, non_blocking=True)
        # adapter._model (FusionWrap 内部 resize+norm) → logits → interp 到 mask 尺寸 → sigmoid
        logits = model(img_b)
        if isinstance(logits, (list, tuple)):
            raise RuntimeError(f"{model_tag}: model(x) 返回多输出, _FusionWrap 未融合")
        probs = torch.sigmoid(F.interpolate(logits.float(), size=msk_b.shape[-2:],
                                            mode="bilinear", align_corners=False))
        # 基础分割指标 (dice/iou/mae/bf1) — batch per-image tensor
        seg = fast_seg_metrics_batched(probs, msk_b, include_bf1=True, include_soft=False)
        probs_cpu = probs.detach().cpu().numpy()  # (B,1,H,W)
        msk_cpu = msk_b.detach().cpu().numpy()
        bsz = probs_cpu.shape[0]
        for i in range(bsz):
            idx = start + i
            p2d = probs_cpu[i, 0]      # (H,W) float32 [0,1]
            m2d = msk_cpu[i, 0]
            # dump 逐图 prob .npy (pre-threshold)
            np.save(dump_dir / f"{ds_tag}_{modality}_{ids[idx]}.npy", p2d.astype(np.float32))
            # 可靠性指标 (numpy)
            p_flat = p2d.reshape(-1)
            l_flat = m2d.reshape(-1)
            ece_px = expected_calibration_error(p_flat, l_flat)
            ece_bd = boundary_band_ece(p2d, m2d)
            brier = brier_score(p_flat, l_flat)
            mfg, ment = image_level_scores(p2d, m2d)
            rows.append({
                "model": model_tag, "dataset": ds_tag, "modality": modality,
                "sample_id": ids[idx],
                "dice": float(seg["dice"][i]) if "dice" in seg else float("nan"),
                "iou": float(seg["iou"][i]) if "iou" in seg else float("nan"),
                "mae": float(seg["mae"][i]) if "mae" in seg else float("nan"),
                "bf1_t3": float(seg["boundary_f1_t3"][i]) if "boundary_f1_t3" in seg else float("nan"),
                "bf1_t5": float(seg["boundary_f1_t5"][i]) if "boundary_f1_t5" in seg else float("nan"),
                "bf1_t7": float(seg["boundary_f1_t7"][i]) if "boundary_f1_t7" in seg else float("nan"),
                "ece_pixel": ece_px, "ece_boundary": ece_bd, "brier": brier,
                "mean_fg_prob": mfg, "predictive_entropy": ment,
                "n_fg_px": int((m2d > 0.5).sum()),
            })
    return rows


PER_SAMPLE_FIELDS = ["model", "dataset", "modality", "sample_id", "dice", "iou", "mae",
                     "bf1_t3", "bf1_t5", "bf1_t7", "ece_pixel", "ece_boundary", "brier",
                     "mean_fg_prob", "predictive_entropy", "n_fg_px"]


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(r.get(k), float) and np.isnan(r[k])) else r.get(k, ""))
                        for k in fields})


# ── 主流程 ───────────────────────────────────────────────────────────────────
def run(models: list[str], datasets: list[str], *, out_dir: Path, device: str,
        batch_size: int, smoke_n: int) -> dict[str, Any]:
    from adapters.sota_adapters import REGISTRY
    registry = dict(REGISTRY)
    out_dir.mkdir(parents=True, exist_ok=True)
    prob_root = out_dir / "predictions_prob"

    # 1) 数据集一次性加载 (跨 model 复用, 同一份数据保证可比)
    loaded: dict[str, tuple[Tensor, Tensor, list[str], str]] = {}
    ds_status: list[dict[str, str]] = []
    for ds in datasets:
        if ds not in DATASET_SPEC:
            ds_status.append({"kind": "dataset", "name": ds, "status": "UNKNOWN_DATASET"})
            continue
        loader, modality = DATASET_SPEC[ds]
        try:
            imgs, msks, ids = loader()
            if smoke_n > 0:
                imgs, msks, ids = imgs[:smoke_n], msks[:smoke_n], ids[:smoke_n]
            loaded[ds] = (imgs, msks, ids, modality)
            ds_status.append({"kind": "dataset", "name": ds, "status": f"OK n={len(ids)} modality={modality}"})
            print(f"  [data] {ds}: n={len(ids)} modality={modality}", flush=True)
        except Exception as e:  # noqa: BLE001 — 暴露, 不编数
            ds_status.append({"kind": "dataset", "name": ds, "status": f"BLOCKED_DATA: {e}"})
            print(f"  [data] {ds} BLOCKED: {e}", flush=True)

    # 2) 逐 model 构造一次 (load 权重), 扫各集
    all_rows: list[dict[str, Any]] = []
    run_status: list[dict[str, str]] = list(ds_status)
    for model_name in models:
        if model_name not in MODEL_SELECT:
            run_status.append({"kind": "model", "name": model_name, "dataset": "*",
                               "status": "UNKNOWN_MODEL_SELECT"})
            continue
        if model_name not in registry:
            run_status.append({"kind": "model", "name": model_name, "dataset": "*",
                               "status": "NOT_IN_REGISTRY"})
            continue
        cfg = MODEL_SELECT[model_name]
        ckpt = Path(cfg["ckpt"])
        if not ckpt.is_file():
            run_status.append({"kind": "model", "name": model_name, "dataset": "*",
                               "status": f"BLOCKED_NO_CKPT: {ckpt}"})
            print(f"[{model_name}] BLOCKED_NO_CKPT: {ckpt}", flush=True)
            continue

        adapter = None
        try:
            adapter = registry[model_name](device=device, **cfg.get("init_kwargs", {}))
            adapter.load_checkpoint(ckpt)
            print(f"[{model_name}] loaded ({cfg['family']}, {cfg['src']})", flush=True)
        except Exception as e:  # noqa: BLE001
            run_status.append({"kind": "model", "name": model_name, "dataset": "*",
                               "status": f"BLOCKED_BUILD: {e}"})
            print(f"[{model_name}] BLOCKED_BUILD: {e}\n{traceback.format_exc()}", flush=True)
            continue

        for ds, (imgs, msks, ids, modality) in loaded.items():
            try:
                rows = forward_dump_metrics(
                    adapter, imgs, msks, ids, device=device,
                    dump_dir=prob_root / model_tag_safe(model_name),
                    model_tag=model_name, ds_tag=ds, modality=modality, batch_size=batch_size,
                )
                all_rows.extend(rows)
                d = np.nanmean([r["dice"] for r in rows]) if rows else float("nan")
                e = np.nanmean([r["ece_pixel"] for r in rows]) if rows else float("nan")
                run_status.append({"kind": "model", "name": model_name, "dataset": ds,
                                   "status": f"OK n={len(rows)} dice={d:.4f} ece={e:.4f}"})
                print(f"  {model_name}/{ds}({modality}): n={len(rows)} dice={d:.4f} "
                      f"ece_px={e:.4f} bf1_t5={np.nanmean([r['bf1_t5'] for r in rows]):.4f}",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                run_status.append({"kind": "model", "name": model_name, "dataset": ds,
                                   "status": f"ERROR_EVAL: {e}"})
                print(f"  {model_name}/{ds} ERROR: {e}\n{traceback.format_exc()}", flush=True)

        del adapter
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3) 落 per_sample_metrics.csv + run_status.csv + config.json
    _write_csv(out_dir / "per_sample_metrics.csv", all_rows, PER_SAMPLE_FIELDS)
    _write_csv(out_dir / "run_status.csv", run_status,
               ["kind", "name", "dataset", "status"])
    config = {
        "models": {m: {**{k: str(v) if isinstance(v, Path) else v for k, v in MODEL_SELECT[m].items()}}
                   for m in models},
        "datasets": datasets,
        "img_size": IMG_SIZE,
        "note": "inference-only kill-gate; prob dumped pre-sigmoid (352²); "
                "PICCOLO modality=G/R-threshold proxy; CVC-300⊂ColonDB family.",
    }
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    summary = {"out_dir": str(out_dir), "n_per_sample": len(all_rows),
               "n_ok": sum(1 for r in run_status if r["status"].startswith("OK")),
               "n_blocked": sum(1 for r in run_status if not r["status"].startswith("OK"))}
    print(f"\n=== done: {summary}", flush=True)
    return summary


def model_tag_safe(name: str) -> str:
    return name.replace("/", "_")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="paper8 A modality kill-gate (inference-only)")
    p.add_argument("--models", nargs="*", default=list(MODEL_SELECT),
                   help=f"模型名; 默认全 {len(MODEL_SELECT)}: {list(MODEL_SELECT)}")
    p.add_argument("--datasets", nargs="*", default=list(DATASET_SPEC),
                   help=f"数据集; 默认 {list(DATASET_SPEC)}")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--smoke", type=int, default=0, help=">0 每集只跑前 N 帧 (验链路)")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== paper8 A modality kill-gate (gpu={args.gpu}, device={device}, "
          f"smoke={args.smoke}) ===", flush=True)
    print(f"  models: {args.models}", flush=True)
    print(f"  datasets: {args.datasets}", flush=True)
    run(args.models, args.datasets, out_dir=args.out_dir, device=device,
        batch_size=args.batch_size, smoke_n=args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
