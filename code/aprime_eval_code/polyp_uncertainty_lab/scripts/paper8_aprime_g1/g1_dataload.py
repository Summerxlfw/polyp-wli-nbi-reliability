#!/usr/bin/env python3
"""G1 共享数据加载层 —— 所有 fig / recount_check 模块的单一数据契约。

设计原则: 一个函数一个数据源, parse/派生在此集中, fig 模块只取数绘图, 不碰业务逻辑。
口径镜像 formal_v1_recount_cluster.py (lesion_id / paired_delta bootstrap) 与
eval_driver_killgate.py (prob dump 命名)。
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

# ── 路径常量 ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path("/home/xiat/polyp_uncertainty_lab")
RUNS = PROJECT_ROOT / "runs"
FORMAL_V1 = RUNS / "paper8_Aprime_formal_v1_2026-06-26"
KILLGATE = RUNS / "paper8_A_modality_killgate_2026-06-26"
PICCOLO_ROOT = PROJECT_ROOT / "data" / "piccolo_release0.1"
PICCOLO_MANIFEST = PICCOLO_ROOT / "piccolo_modality_manifest.csv"

# ── 8 模型(全 WLI-trained, NBI 是测试时移位) ────────────────────────────────
MODELS_8 = ["aemmamba_official", "caranet", "ctnet", "hsnet",
            "meganet", "polyp_pvt", "pranet", "pranet_v2"]
# C1/C3 load-bearing 失效模型(C2 崩方)
FAIL_MODELS = ["meganet", "caranet"]
# 稳定反例(C2 稳方): 同家族反例 + Mamba 稳
STABLE_MODELS = ["pranet", "pranet_v2", "aemmamba_official"]
# 中性(附录, 不进 C2 主证)
NEUTRAL_MODELS = ["ctnet", "hsnet", "polyp_pvt"]

# 论文显示名
DISPLAY_NAME = {
    "aemmamba_official": "ÆMMamba", "caranet": "CaraNet", "ctnet": "CTNet",
    "hsnet": "HSNet", "meganet": "MEGANet", "polyp_pvt": "Polyp-PVT",
    "pranet": "PraNet", "pranet_v2": "PraNet-v2",
}

# recount.csv 里每个模型的 PICCOLO paired-lesion Δdice(用于排序/叙事引用)
PAIRED_DELTA_DICE = {
    "caranet": -0.4900, "meganet": -0.2379, "hsnet": -0.0629, "pranet_v2": -0.0562,
    "polyp_pvt": -0.0533, "ctnet": -0.0385, "pranet": -0.0239, "aemmamba_official": 0.0057,
}


# ── CI 字符串 parse ──────────────────────────────────────────────────────────
def parse_ci(s) -> tuple[float, float]:
    """recount 的 *_CI 列是字符串 '[lo,hi]'(可能带引号/空格), 解析为 (lo, hi).

    缺失/nan → (nan, nan).
    """
    if s is None:
        return (float("nan"), float("nan"))
    if isinstance(s, (int, float)):
        return (float("nan"), float("nan")) if np.isnan(s) else (float(s), float(s))
    s = str(s).strip().strip('"').strip("'")
    if not s or s.lower() == "nan":
        return (float("nan"), float("nan"))
    s = s.strip("[]()")
    if "," not in s:
        return (float("nan"), float("nan"))
    lo, hi = s.split(",")
    return (float(lo), float(hi))


# ── recount.csv ──────────────────────────────────────────────────────────────
def load_recount() -> pd.DataFrame:
    """读 formal_v1_recount.csv (8 模型 × 3 metric = 24 行), 加 ci_lo/hi 列.

    paired_delta_mean = 63 shared lesion 的 (NBI_lesion_mean − WLI_lesion_mean) bootstrap mean.
    metric ∈ {dice, ece_pixel, ece_boundary} (三个都有 paired_delta).
    """
    df = pd.read_csv(FORMAL_V1 / "formal_v1_recount.csv", dtype={"model": str, "metric": str})
    ci = df["paired_delta_CI"].apply(parse_ci)
    df["paired_delta_ci_lo"] = ci.apply(lambda t: t[0])
    df["paired_delta_ci_hi"] = ci.apply(lambda t: t[1])
    return df


def recount_pivot(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """取某 metric 的 8 模型行, 按 paired_delta_mean 升序返回."""
    sub = df[df["metric"] == metric].copy()
    sub = sub.set_index("model").reindex(MODELS_8).reset_index()
    sub["abs_delta"] = sub["paired_delta_mean"].abs()
    return sub.sort_values("paired_delta_mean").reset_index(drop=True)


# ── per_sample 主表 ──────────────────────────────────────────────────────────
def load_per_sample() -> pd.DataFrame:
    """读 per_sample_extended_8models.csv (31998 行, 逐帧 8 模型).

    sample_id 强制 str(ColonDB 是整数 id, PICCOLO 是 001_VP1_frame...).
    """
    df = pd.read_csv(FORMAL_V1 / "per_sample_extended_8models.csv",
                     dtype={"model": str, "dataset": str, "modality": str, "sample_id": str})
    return df


def piccolo_nbi_subset(df: pd.DataFrame) -> pd.DataFrame:
    """过滤 PICCOLO-NBI 1190 帧 × 8 模型."""
    return df[(df["dataset"] == "PICCOLO-NBI") & (df["modality"] == "NBI")].copy()


def derive_lesion_id(sample_id) -> str:
    """lesion id = sample_id.split('_')[0] (镜像 formal_v1_recount_cluster.lesion_id).

    PICCOLO '001_VP1_frame0245' → '001'; ColonDB '1' → '1'(无下划线透传).
    """
    return str(sample_id).split("_")[0]


# ── kill-gate 聚合(7 模型, recount_check 双源对照) ─────────────────────────
def load_killgate_agg() -> pd.DataFrame:
    """读 eval_killgate.csv (7 模型 × 5 数据集聚合级, 含 aurc_fg/aurc_entropy).

    注意: 无 pranet_v2; AURC 是聚合级非逐帧. 仅供 recount_check 对照 7 模型.
    """
    return pd.read_csv(KILLGATE / "eval_killgate.csv",
                       dtype={"model": str, "dataset": str, "modality": str})


# ── PICCOLO manifest + 路径解析 ──────────────────────────────────────────────
def load_piccolo_manifest() -> pd.DataFrame:
    """读 piccolo_modality_manifest.csv (3433 行).

    列: split, filename(含 .png), lesion(如 '001'), R, G, B, G_over_R, modality(WLI/NBI).
    """
    return pd.read_csv(PICCOLO_MANIFEST,
                       dtype={"split": str, "filename": str, "lesion": str, "modality": str})


def resolve_piccolo_paths(sample_id: str, manifest: pd.DataFrame | None = None) -> tuple[Path, Path] | None:
    """sample_id(stem, 无扩展名) → (image_path, mask_path).

    image = {PICCOLO_ROOT}/{split}/polyps/{sample_id}.png
    mask  = {PICCOLO_ROOT}/{split}/masks/{sample_id}_Corrected.tif
    split 从 manifest 查; 文件不存在返 None.
    """
    if manifest is None:
        manifest = load_piccolo_manifest()
    fname = f"{sample_id}.png"
    row = manifest[manifest["filename"] == fname]
    if row.empty:
        return None
    split = row.iloc[0]["split"]
    image = PICCOLO_ROOT / split / "polyps" / fname
    mask = PICCOLO_ROOT / split / "masks" / f"{sample_id}_Corrected.tif"
    if not image.is_file() or not mask.is_file():
        return None
    return (image, mask)


# ── prob npy 加载(合并 killgate 7 模型 + formal-v1 pranet_v2 两 dump) ───────
def _prob_root(model: str) -> Path:
    """7 模型 prob 在 killgate/predictions_prob/{model}/; pranet_v2 在 formal_v1/_pranet_v2/."""
    if model == "pranet_v2":
        return FORMAL_V1 / "_pranet_v2" / "predictions_prob" / "pranet_v2"
    return KILLGATE / "predictions_prob" / model


def prob_npy_path(model: str, sample_id: str, dataset: str = "PICCOLO-NBI", modality: str = "NBI") -> Path:
    """{dataset}_{modality}_{sample_id}.npy 命名(eval_driver_killgate.forward_dump_metrics L286)."""
    return _prob_root(model) / f"{dataset}_{modality}_{sample_id}.npy"


def load_prob(model: str, sample_id: str, dataset: str = "PICCOLO-NBI", modality: str = "NBI") -> np.ndarray:
    """读单帧 prob npy → (H, W) float32 post-sigmoid [0,1].

    shape 不强制(aemmamba 384, 其余 352); 调用方按需 resize. 不二次 sigmoid.
    """
    return np.load(prob_npy_path(model, sample_id, dataset, modality)).astype(np.float32)


# ── AURC: 8 模型 frame-level 现算(eval_killgate 只 7 模型聚合级, 不够) ──────
def compute_aurc(dice_scores: np.ndarray, uncertainty_scores: np.ndarray) -> float:
    """Area Under Risk-Coverage curve (越低越好).

    镜像 selective_prediction_analysis.compute_aurc: 按 uncertainty 升序(自信优先),
    累积 selective risk = mean(1 − dice), 返各 coverage 点的均值.
    """
    dice_scores = np.asarray(dice_scores, dtype=float)
    uncertainty_scores = np.asarray(uncertainty_scores, dtype=float)
    mask = np.isfinite(dice_scores) & np.isfinite(uncertainty_scores)
    dice_scores, uncertainty_scores = dice_scores[mask], uncertainty_scores[mask]
    n = len(dice_scores)
    if n == 0:
        return float("nan")
    order = np.argsort(uncertainty_scores)  # 自信优先
    errors = 1.0 - dice_scores
    selective_risk = np.cumsum(errors[order]) / np.arange(1, n + 1)
    return float(np.mean(selective_risk))


def compute_aurc_8models_piccolo_nbi(per_sample: pd.DataFrame | None = None) -> pd.DataFrame:
    """8 模型 × PICCOLO-NBI frame-level AURC(uncertainty=predictive_entropy).

    Returns DataFrame[model, n, aurc_entropy, dice_mean, risk_at_full_cov(=1-dice_mean)].
    """
    if per_sample is None:
        per_sample = load_per_sample()
    nbi = piccolo_nbi_subset(per_sample)
    rows = []
    for m in MODELS_8:
        sub = nbi[nbi["model"] == m]
        d = sub["dice"].to_numpy(dtype=float)
        ent = sub["predictive_entropy"].to_numpy(dtype=float)
        rows.append({
            "model": m, "n": len(sub),
            "aurc_entropy": compute_aurc(d, ent),
            "dice_mean": float(np.nanmean(d)),
            "risk_at_full_cov": float(1.0 - np.nanmean(d)),
            "entropy_mean": float(np.nanmean(ent)),
        })
    return pd.DataFrame(rows)


def selective_risk_curve(dice: np.ndarray, uncertainty: np.ndarray,
                         coverages: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """risk-coverage 曲线: 按 uncertainty 升序保留前 cov 比例样本, 返 (coverage, mean_risk=1−mean_dice).

    镜像 selective_prediction_analysis.selective_dice_curve 的 risk 版.
    """
    dice = np.asarray(dice, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    m = np.isfinite(dice) & np.isfinite(uncertainty)
    dice, uncertainty = dice[m], uncertainty[m]
    n = len(dice)
    if coverages is None:
        coverages = np.arange(0.05, 1.01, 0.05)
    order = np.argsort(uncertainty)
    risks = []
    for cov in coverages:
        k = max(1, int(cov * n))
        risks.append(float(1.0 - np.mean(dice[order[:k]])))
    return coverages, np.asarray(risks)


if __name__ == "__main__":
    # smoke: 验证数据契约
    rc = load_recount()
    print(f"recount: {len(rc)} 行, metric 值 {sorted(rc['metric'].unique())}")
    d = recount_pivot(rc, "dice")[["model", "paired_delta_mean", "paired_delta_sig"]]
    print("Δdice paired-lesion (升序):")
    print(d.to_string(index=False))
    ps = load_per_sample()
    nbi = piccolo_nbi_subset(ps)
    print(f"\nper_sample: {len(ps)} 行; PICCOLO-NBI: {len(nbi)} 行 ({len(nbi)//8} 帧 × 8 模型)")
    aurc = compute_aurc_8models_piccolo_nbi(ps)
    print("AURC 8 模型:")
    print(aurc.to_string(index=False))
