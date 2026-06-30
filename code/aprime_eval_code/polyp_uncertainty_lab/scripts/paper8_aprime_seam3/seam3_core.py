#!/usr/bin/env python3
"""paper8 A' 缝3 核心指标 + lesion-level cluster-aware CI（纯 numpy，不占 GPU）。

口径镜像（不跨 repo import，符合 polyp_uncertainty_lab ↔ polyp_seg_repro 靠文件耦合约定）：
  - AURC: g1_dataload.compute_aurc（按 uncertainty 升序、error=1−dice、selective_risk 均值）。
  - boot_ci + lesion-cluster: formal_v1_recount_cluster.boot_ci + lesion_metric_map。

口径钉死（handoff §5 护栏）：
  - 二值化阈值 0.5（与 harness4exp.dense_eval.fast_seg_metrics_batched 一致）。
  - pairwise-Dice eps=1e-7；两空预测（都漏检）→ dice=1.0，**不掩盖**——这正是"错误同步"
    信号：模型们在失败帧上达成一致的错误共识（都漏检却一致），disagreement 报警器因此失明。
  - CI 全部 lesion-level cluster-aware（block-resample over lesions），禁帧级膨胀。
  - 失败帧定义: ensemble-mean Dice < 0.5（集体失败）。
"""
from __future__ import annotations

import sys
from itertools import combinations

import numpy as np

# 复用 g1_dataload 的 load_prob/compute_aurc/derive_lesion_id（单一数据契约）
sys.path.insert(0, "/home/xiat/polyp_uncertainty_lab/scripts/paper8_aprime_g1")
import g1_dataload as G  # noqa: E402

THRESHOLD = 0.5          # 二值化阈值（钉死，不在 NBI 调）
EPS = 1e-7               # pairwise-Dice eps（镜像 dense_eval）
FAILURE_DICE = 0.5       # 失败帧阈值（与 failure-AUROC 同口径）


# ── bootstrap（镜像 formal_v1_recount_cluster.boot_ci）──────────────────────────
def boot_ci(vals, n_boot=2000, seed=42, agg=np.mean):
    """百分位法 95% CI（2.5/97.5）。喂入前须先聚合到 lesion 级，否则帧级膨胀。"""
    rng = np.random.RandomState(seed)
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    means = [agg(rng.choice(arr, arr.size, replace=True)) for _ in range(n_boot)]
    return float(agg(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ── ensemble disagreement score（目标A 核心）──────────────────────────────────
def pairwise_dice_frame(probs_M, threshold=THRESHOLD, eps=EPS):
    """M 模型 prob map (M,H,W) [0,1] → 二值化 >threshold → C(M,2) 对 Dice 算术平均。

    返回 mean pairwise-Dice（高=模型一致=低分歧=高 confidence）。
    两空预测 → dice=1.0（不掩盖，错误同步信号）。
    """
    masks = (probs_M > threshold).astype(np.float32)
    M = masks.shape[0]
    if M < 2:
        return float("nan")
    pds = []
    for i, j in combinations(range(M), 2):
        mi, mj = masks[i], masks[j]
        inter = float((mi * mj).sum())
        uni = float(mi.sum() + mj.sum())
        pds.append((2.0 * inter + eps) / (uni + eps))
    return float(np.mean(pds))


def ensemble_uncertainty(mean_pairwise_dice):
    """confidence=mean_pairwise_dice → uncertainty=1−confidence（高分=更可能失败）。"""
    return 1.0 - np.asarray(mean_pairwise_dice, dtype=float)


# ── 失败检测指标 ────────────────────────────────────────────────────────────────
def failure_auroc(dice, uncertainty):
    """failure-AUROC: labels=(dice<0.5), score=uncertainty（高分=failure）。越高越好。

    单类（全失败/全正常）→ nan（bootstrap 重采样后可能触发，CI 内 filter）。
    """
    from sklearn.metrics import roc_auc_score
    dice = np.asarray(dice, dtype=float)
    unc = np.asarray(uncertainty, dtype=float)
    m = np.isfinite(dice) & np.isfinite(unc)
    dice, unc = dice[m], unc[m]
    labels = (dice < FAILURE_DICE).astype(int)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    return float(roc_auc_score(labels, unc))


def aurc_metric(dice, uncertainty):
    """AURC 包装（G.compute_aurc，越低越好）。传入 ensemble uncertainty。"""
    return G.compute_aurc(np.asarray(dice, dtype=float), np.asarray(uncertainty, dtype=float))


# ── lesion-level cluster-aware CI（核心统计）──────────────────────────────────
def _lesion_to_frame_idx(lesion_ids):
    lids = np.asarray(lesion_ids)
    return {l: np.where(lids == l)[0] for l in np.unique(lids)}


def cluster_metric_ci(dice, unc, lesion_ids, metric_fn, n_boot=2000, seed=42):
    """全局指标的 lesion-level CI: block-resample lesion → 展帧 → metric_fn → 分布百分位。

    metric_fn(dice, unc) -> scalar（aurc_metric / failure_auroc）。
    """
    dice = np.asarray(dice, dtype=float)
    unc = np.asarray(unc, dtype=float)
    les2idx = _lesion_to_frame_idx(lesion_ids)
    unique_les = list(les2idx.keys())
    point = metric_fn(dice, unc)
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(unique_les, len(unique_les), replace=True)
        idx = np.concatenate([les2idx[l] for l in samp])
        boots.append(metric_fn(dice[idx], unc[idx]))
    boots = np.asarray(boots, dtype=float)
    boots = boots[~np.isnan(boots)]
    if boots.size == 0:
        return {"point": point, "ci_lo": float("nan"), "ci_hi": float("nan")}
    return {"point": point,
            "ci_lo": float(np.percentile(boots, 2.5)),
            "ci_hi": float(np.percentile(boots, 97.5))}


def paired_degradation_ci(wli_dice, wli_unc, wli_lids, nbi_dice, nbi_unc, nbi_lids,
                          metric_fn, higher_is_better, n_boot=2000, seed=42):
    """H1 退化 CI: 配对 block-resample over 共有 lesion, WLI/NBI 各算 metric, 取退化 delta。

    delta>0 始终表示"退化":
      higher_is_better=False (AURC, 越低越好) → delta = NBI − WLI;
      higher_is_better=True  (failure-AUROC) → delta = WLI − NBI。
    主判据 sig_degradation = delta CI 下界 > 0。
    """
    wli_dice = np.asarray(wli_dice, float); wli_unc = np.asarray(wli_unc, float)
    nbi_dice = np.asarray(nbi_dice, float); nbi_unc = np.asarray(nbi_unc, float)
    wli_map = _lesion_to_frame_idx(wli_lids)
    nbi_map = _lesion_to_frame_idx(nbi_lids)
    shared = sorted(set(wli_map) & set(nbi_map))
    rng = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        samp = rng.choice(shared, len(shared), replace=True)
        wi = np.concatenate([wli_map[l] for l in samp])
        ni = np.concatenate([nbi_map[l] for l in samp])
        mw = metric_fn(wli_dice[wi], wli_unc[wi])
        mn = metric_fn(nbi_dice[ni], nbi_unc[ni])
        deltas.append((mn - mw) if not higher_is_better else (mw - mn))
    deltas = np.asarray(deltas, float)
    deltas = deltas[~np.isnan(deltas)]
    wli_point = metric_fn(wli_dice, wli_unc)
    nbi_point = metric_fn(nbi_dice, nbi_unc)
    if deltas.size == 0:
        return {"wli_point": wli_point, "nbi_point": nbi_point,
                "delta_mean": float("nan"), "delta_ci_lo": float("nan"),
                "delta_ci_hi": float("nan"), "sig_degradation": False,
                "n_shared_lesion": len(shared)}
    return {"wli_point": wli_point, "nbi_point": nbi_point,
            "delta_mean": float(np.mean(deltas)),
            "delta_ci_lo": float(np.percentile(deltas, 2.5)),
            "delta_ci_hi": float(np.percentile(deltas, 97.5)),
            "sig_degradation": bool(np.percentile(deltas, 2.5) > 0),
            "n_shared_lesion": len(shared)}


# ── H2 机制探针：失败帧错误同步一致性 ──────────────────────────────────────────
def h2_failure_consistency(wli_ens_dice, wli_pdice, wli_lids,
                           nbi_ens_dice, nbi_pdice, nbi_lids,
                           n_boot=2000, seed=42):
    """失败帧(ensemble-mean Dice<0.5)上 mean pairwise-Dice(输出一致性),
    WLI-failed vs NBI-failed, lesion-level CI + paired delta。

    期望 NBI-failed 一致性显著高于 WLI-failed（错误同步）→
      paired_delta(NBI−WLI) CI 下界 > 0 → sig_error_sync=True。
    """
    def les_failed_means(ens_dice, pdice, lids):
        ens_dice = np.asarray(ens_dice, float); pdice = np.asarray(pdice, float)
        lids = np.asarray(lids)
        fail = ens_dice < FAILURE_DICE
        out = {}
        for l in np.unique(lids):
            sel = (lids == l) & fail
            if sel.sum() > 0:
                out[l] = float(np.mean(pdice[sel]))
        return out

    wli_lm = les_failed_means(wli_ens_dice, wli_pdice, wli_lids)
    nbi_lm = les_failed_means(nbi_ens_dice, nbi_pdice, nbi_lids)
    w_mean, w_lo, w_hi = boot_ci(list(wli_lm.values()), n_boot, seed)
    n_mean, n_lo, n_hi = boot_ci(list(nbi_lm.values()), n_boot, seed)
    shared = sorted(set(wli_lm) & set(nbi_lm))
    paired = [nbi_lm[l] - wli_lm[l] for l in shared]
    d_mean, d_lo, d_hi = boot_ci(paired, n_boot, seed)
    return {
        "n_failed_lesion_wli": len(wli_lm), "n_failed_lesion_nbi": len(nbi_lm),
        "n_shared_failed_lesion": len(shared),
        "mean_pdice_failed_wli": w_mean, "wli_ci_lo": w_lo, "wli_ci_hi": w_hi,
        "mean_pdice_failed_nbi": n_mean, "nbi_ci_lo": n_lo, "nbi_ci_hi": n_hi,
        "paired_delta_mean": d_mean, "delta_ci_lo": d_lo, "delta_ci_hi": d_hi,
        "sig_error_sync": bool((not np.isnan(d_lo)) and d_lo > 0),
    }
