#!/usr/bin/env python3
"""paper8 A' 缝3 目标A: deep-ensemble + pairwise-Dice 失败检测（纯 numpy，不占 GPU）。

阶段（handoff §5 分开命名）:
  smoke  : 1 lesion (001), n_boot=100,  验 pipeline + 对锚零 diff。
  sanity : 10 lesion (seed42 共有子集), n_boot=500, formal 前的方向/量级 gate。
  formal : 全量 WLI76/NBI63/共有63, n_boot=2000, 唯一进 verdict。

ensemble 变体:
  all8       : 8 异构模型（含 CaraNet）。
  no_caranet7: 去 CaraNet（reimpl GAP caveat 敏感性）。

score 类型:
  ens_pdice       : 目标A 主——8 模型 pairwise-Dice 均值（disagreement-based）, unc=1−mean_pdice。
  ens_entropy_mean: 对照——8 模型 predictive_entropy 均值（confidence-based ensemble）, unc=mean_entropy。

每 score × {WLI,NBI} 算: AURC(+lesion CI)、failure-AUROC(+lesion CI)、
WLI→NBI 退化 paired delta CI。H2 探针: 失败帧 mean pairwise-Dice WLI-failed vs NBI-failed。
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/xiat/polyp_uncertainty_lab/scripts/paper8_aprime_g1")
import g1_dataload as G  # noqa: E402
sys.path.insert(0, "/home/xiat/polyp_uncertainty_lab/scripts/paper8_aprime_seam3")
import seam3_core as C  # noqa: E402

PROJECT_ROOT = Path("/home/xiat/polyp_uncertainty_lab")
LOG_ROOT = PROJECT_ROOT / "logs"
PER_SAMPLE = G.FORMAL_V1 / "per_sample_extended_8models.csv"

ENSEMBLES = {
    "all8": list(G.MODELS_8),
    "no_caranet7": [m for m in G.MODELS_8 if m != "caranet"],
}
# score 定义: (uncertainty 怎么从 per-frame 量派生)
SCORES = ["ens_pdice", "ens_entropy_mean"]


def select_lesion_subset(shared_les, stage, seed):
    """smoke=001 / sanity=10 共有(seed42) / formal=全部(None 表示全量)。"""
    if stage == "smoke":
        return ["001"] if "001" in shared_les else [shared_les[0]]
    if stage == "sanity":
        rng = np.random.RandomState(seed)
        return list(rng.choice(sorted(shared_les), min(10, len(shared_les)), replace=False))
    return None  # formal: 全量


def build_frame_records(per_sample, models, modality, dataset, lesion_subset):
    """对该 modality 的 lesion_subset 帧, 逐帧算 ensemble 量。

    返回 records: list[dict(sample_id, lesion_id, ens_mean_dice, ens_entropy_mean,
                            mean_pdice, n_models)]。
    流式 load prob（零 dump npy, 内存峰值 ~M×0.5MB/帧）。
    """
    sub = per_sample[(per_sample["dataset"] == dataset) & (per_sample["model"].isin(models))]
    sample_ids = sub["sample_id"].drop_duplicates().tolist()
    if lesion_subset is not None:
        sample_ids = [s for s in sample_ids if G.derive_lesion_id(s) in set(lesion_subset)]
    sample_ids = sorted(set(sample_ids))

    # pivot: sample_id -> {model: (dice, entropy)}
    piv = {}
    for r in sub.itertuples(index=False):
        piv.setdefault(r.sample_id, {})[r.model] = (float(r.dice), float(r.predictive_entropy))

    records = []
    base_shape = None
    for k, sid in enumerate(sample_ids):
        pm = piv.get(sid, {})
        if len(pm) < len(models):
            continue  # 该帧缺模型，跳过
        # load M 模型 prob → 统一形状 stack
        probs = []
        for m in models:
            p = G.load_prob(m, sid, dataset, modality)
            if base_shape is None:
                base_shape = p.shape
            elif p.shape != base_shape:
                # 非预期形状差异（实测 PICCOLO 全 352），统一到 base_shape
                from PIL import Image
                p = np.asarray(
                    Image.fromarray((p * 255).astype(np.uint8)).resize(
                        (base_shape[1], base_shape[0]), Image.BILINEAR),
                    dtype=np.float32) / 255.0
            probs.append(p)
        probs_M = np.stack(probs, axis=0)  # (M,H,W)
        mean_pdice = C.pairwise_dice_frame(probs_M)
        dices = np.array([pm[m][0] for m in models], dtype=float)
        ents = np.array([pm[m][1] for m in models], dtype=float)
        records.append({
            "sample_id": sid,
            "lesion_id": G.derive_lesion_id(sid),
            "ens_mean_dice": float(np.mean(dices)),
            "ens_entropy_mean": float(np.mean(ents)),
            "mean_pdice": mean_pdice,
        })
        if (k + 1) % 200 == 0:
            print(f"    [{modality}] {k+1}/{len(sample_ids)} frames", flush=True)
    return pd.DataFrame(records), base_shape


def uncertainty_of(score, df):
    """score 名 → 该 score 的 per-frame uncertainty 数组（高=更可能失败）。"""
    if score == "ens_pdice":
        return C.ensemble_uncertainty(df["mean_pdice"].to_numpy())
    if score == "ens_entropy_mean":
        return np.asarray(df["ens_entropy_mean"].to_numpy(), dtype=float)
    raise ValueError(score)


def run_stage(stage, ensemble, n_boot, seed, out_dir):
    t0 = time.time()
    per_sample = G.load_per_sample()
    models = ENSEMBLES[ensemble]

    # ── 对锚 check（单模型 entropy AURC PICCOLO-NBI 须零 diff）─────────────────
    anchor = G.compute_aurc_8models_piccolo_nbi(per_sample)
    anchor.to_csv(out_dir / f"anchor_entropy_aurc_piccolo_nbi_{stage}_{ensemble}.csv", index=False)
    caranet_aurc = float(anchor[anchor["model"] == "caranet"]["aurc_entropy"].iloc[0])
    assert abs(caranet_aurc - 0.943853) < 1e-4, f"对锚失败 caranet AURC={caranet_aurc}"

    # lesion 子集
    nbi_sub = per_sample[per_sample["dataset"] == "PICCOLO-NBI"]
    shared_les = sorted(set(nbi_sub["sample_id"].apply(G.derive_lesion_id).unique()))
    lesion_subset = select_lesion_subset(shared_les, stage, seed)

    print(f"[{stage}/{ensemble}] models={len(models)} lesion_subset="
          f"{'ALL' if lesion_subset is None else len(lesion_subset)} n_boot={n_boot}", flush=True)

    print("  build WLI frame records ...", flush=True)
    wli_df, shp_w = build_frame_records(per_sample, models, "WLI", "PICCOLO-WLI", lesion_subset)
    print("  build NBI frame records ...", flush=True)
    nbi_df, shp_n = build_frame_records(per_sample, models, "NBI", "PICCOLO-NBI", lesion_subset)
    print(f"  WLI={len(wli_df)} frames/{wli_df['lesion_id'].nunique()} lesions, "
          f"NBI={len(nbi_df)} frames/{nbi_df['lesion_id'].nunique()} lesions, "
          f"prob shape={shp_w}", flush=True)

    # 自检
    assert wli_df["mean_pdice"].between(0, 1).all(), "pairwise-Dice 越界"
    assert nbi_df["mean_pdice"].between(0, 1).all(), "pairwise-Dice 越界"
    assert not wli_df["mean_pdice"].isna().any() and not nbi_df["mean_pdice"].isna().any(), "score 含 nan"

    wli_dice = wli_df["ens_mean_dice"].to_numpy()
    nbi_dice = nbi_df["ens_mean_dice"].to_numpy()
    wli_lids = wli_df["lesion_id"].to_numpy()
    nbi_lids = nbi_df["lesion_id"].to_numpy()

    # ── H1: 每 score × modality 的 AURC / failure-AUROC + 退化 CI ──────────────
    rows = []
    for score in SCORES:
        wli_unc = uncertainty_of(score, wli_df)
        nbi_unc = uncertainty_of(score, nbi_df)

        for metric_name, metric_fn, hib in [
            ("aurc", C.aurc_metric, False),          # 越低越好
            ("failure_auroc", C.failure_auroc, True)  # 越高越好
        ]:
            wli_ci = C.cluster_metric_ci(wli_dice, wli_unc, wli_lids, metric_fn, n_boot, seed)
            nbi_ci = C.cluster_metric_ci(nbi_dice, nbi_unc, nbi_lids, metric_fn, n_boot, seed)
            deg = C.paired_degradation_ci(
                wli_dice, wli_unc, wli_lids, nbi_dice, nbi_unc, nbi_lids,
                metric_fn, hib, n_boot, seed)
            rows.append({
                "stage": stage, "ensemble_variant": ensemble, "score_type": score,
                "metric": metric_name, "higher_is_better": hib,
                "n_frames_wli": len(wli_df), "n_lesions_wli": wli_df["lesion_id"].nunique(),
                "n_frames_nbi": len(nbi_df), "n_lesions_nbi": nbi_df["lesion_id"].nunique(),
                "n_failed_wli": int((wli_dice < C.FAILURE_DICE).sum()),
                "n_failed_nbi": int((nbi_dice < C.FAILURE_DICE).sum()),
                "wli_point": wli_ci["point"], "wli_ci_lo": wli_ci["ci_lo"], "wli_ci_hi": wli_ci["ci_hi"],
                "nbi_point": nbi_ci["point"], "nbi_ci_lo": nbi_ci["ci_lo"], "nbi_ci_hi": nbi_ci["ci_hi"],
                "degradation_delta_mean": deg["delta_mean"],
                "degradation_ci_lo": deg["delta_ci_lo"],
                "degradation_ci_hi": deg["delta_ci_hi"],
                "sig_degradation": deg["sig_degradation"],
                "n_shared_lesion": deg["n_shared_lesion"],
            })

    # ── H2: 失败帧错误同步一致性（ens_pdice 作一致性, ens_mean_dice 作失败定义）──
    h2 = C.h2_failure_consistency(
        wli_dice, wli_df["mean_pdice"].to_numpy(), wli_lids,
        nbi_dice, nbi_df["mean_pdice"].to_numpy(), nbi_lids,
        n_boot, seed)
    h2_row = {"stage": stage, "ensemble_variant": ensemble, **h2}

    # ── 写 CSV ────────────────────────────────────────────────────────────────
    h1_df = pd.DataFrame(rows)
    h2_df = pd.DataFrame([h2_row])
    h1_path = out_dir / f"failure_detection_aurc_{stage}_{ensemble}.csv"
    h2_path = out_dir / f"error_correlation_probe_{stage}_{ensemble}.csv"
    h1_df.to_csv(h1_path, index=False)
    h2_df.to_csv(h2_path, index=False)

    # ── 摘要打印（sanity gate 判据）────────────────────────────────────────────
    print(f"\n=== [{stage}/{ensemble}] H1 摘要 (ens_pdice) ===", flush=True)
    for metric_name in ["aurc", "failure_auroc"]:
        r = h1_df[(h1_df.score_type == "ens_pdice") & (h1_df.metric == metric_name)].iloc[0]
        print(f"  {metric_name}: WLI={r.wli_point:.4f} NBI={r.nbi_point:.4f} "
              f"deg_delta={r.degradation_delta_mean:.4f} "
              f"CI[{r.degradation_ci_lo:.4f},{r.degradation_ci_hi:.4f}] "
              f"sig={r.sig_degradation}", flush=True)
    print(f"  H2: WLI-failed pdice={h2['mean_pdice_failed_wli']:.4f} "
          f"NBI-failed pdice={h2['mean_pdice_failed_nbi']:.4f} "
          f"delta(NBI-WLI)={h2['paired_delta_mean']:.4f} "
          f"CI[{h2['delta_ci_lo']:.4f},{h2['delta_ci_hi']:.4f}] "
          f"sig_error_sync={h2['sig_error_sync']}", flush=True)
    print(f"\n  wrote {h1_path.name}, {h2_path.name}  ({time.time()-t0:.1f}s)", flush=True)
    return h1_df, h2_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "sanity", "formal"], required=True)
    ap.add_argument("--ensemble", choices=list(ENSEMBLES), default="all8")
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    n_boot = args.n_boot or {"smoke": 100, "sanity": 500, "formal": 2000}[args.stage]
    out_dir = args.out_dir or (LOG_ROOT / f"paper8_aprime_seam3_{date.today()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"out_dir={out_dir} stage={args.stage} ensemble={args.ensemble} n_boot={n_boot}", flush=True)
    run_stage(args.stage, args.ensemble, n_boot, args.seed, out_dir)


if __name__ == "__main__":
    main()
