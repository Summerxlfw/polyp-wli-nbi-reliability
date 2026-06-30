#!/usr/bin/env python3
"""paper8 A' 缝3 补充: silent-failure 直接证据（handoff §0 核心 claim）。

handoff §0: 报警器"抓不住沉默失败帧(low Dice + high confidence)"。
failure-AUROC 测的是全局二元区分能力(仍强), 不直接量化"最自信尾部里的失败"。
本脚本直接算: 最自信(uncertainty 最低)的 top-c% 帧里, failure(dice<0.5) 比例, WLI vs NBI。
NBI 显著更高 = silent failure = 报警器失明的直接证据(对齐 §0)。

lesion-level cluster-aware CI(每 lesion 的 confident 帧 failure 比例 → bootstrap over lesions)。
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/xiat/polyp_uncertainty_lab/scripts/paper8_aprime_g1")
import g1_dataload as G  # noqa: E402
sys.path.insert(0, "/home/xiat/polyp_uncertainty_lab/scripts/paper8_aprime_seam3")
import seam3_core as C  # noqa: E402
import seam3_run_targetA as RA  # noqa: E402

FAILURE_DICE = C.FAILURE_DICE
COVERAGES = [0.10, 0.20, 0.30]


def silent_failure_ci(dice, unc, lids, coverage, n_boot=2000, seed=42):
    """最自信(unc 最低) top-coverage 帧里 failure 比例 + lesion-level CI。

    rate = mean over lesions(每 lesion confident 帧的 failure 比例) — lesion 等权, cluster-aware。
    """
    dice = np.asarray(dice, float); unc = np.asarray(unc, float); lids = np.asarray(lids)
    n = len(dice)
    order = np.argsort(unc)  # 自信优先(unc 低在前)
    k = max(1, int(round(n * coverage)))
    conf_idx = order[:k]
    conf_dice = dice[conf_idx]; conf_lids = lids[conf_idx]
    les_rates = {}
    for l in np.unique(conf_lids):
        sel = conf_lids == l
        les_rates[l] = float(np.mean(conf_dice[sel] < FAILURE_DICE))
    vals = list(les_rates.values())
    m, lo, hi = C.boot_ci(vals, n_boot, seed)
    return {"coverage": coverage, "n_confident_frames": int(k),
            "n_confident_lesions": len(les_rates),
            "silent_failure_rate": m, "ci_lo": lo, "ci_hi": hi}


def run(ensemble, n_boot, out_dir):
    per_sample = G.load_per_sample()
    models = RA.ENSEMBLES[ensemble]
    print(f"[silent/{ensemble}] build frame records (models={len(models)}) ...", flush=True)
    wli_df, _ = RA.build_frame_records(per_sample, models, "WLI", "PICCOLO-WLI", None)
    nbi_df, _ = RA.build_frame_records(per_sample, models, "NBI", "PICCOLO-NBI", None)

    # dump per-frame CSV（小文件, 供追溯, 非 npy）
    pf = pd.concat([
        wli_df.assign(modality="WLI", ensemble_variant=ensemble),
        nbi_df.assign(modality="NBI", ensemble_variant=ensemble)], ignore_index=True)
    pf["unc_pdice"] = 1.0 - pf["mean_pdice"]
    pf["unc_entropy"] = pf["ens_entropy_mean"]
    pf_path = out_dir / f"per_frame_{ensemble}.csv"
    pf.to_csv(pf_path, index=False)

    rows = []
    for score, unc_col in [("ens_pdice", "unc_pdice"), ("ens_entropy_mean", "unc_entropy")]:
        for modality, dfm in [("WLI", wli_df), ("NBI", nbi_df)]:
            dice = dfm["ens_mean_dice"].to_numpy()
            unc = (1.0 - dfm["mean_pdice"].to_numpy()) if score == "ens_pdice" else dfm["ens_entropy_mean"].to_numpy()
            lids = dfm["lesion_id"].to_numpy()
            for cov in COVERAGES:
                r = silent_failure_ci(dice, unc, lids, cov, n_boot)
                rows.append({"ensemble_variant": ensemble, "score_type": score,
                             "modality": modality, **r})
    sf = pd.DataFrame(rows)
    sf_path = out_dir / f"silent_failure_{ensemble}.csv"
    sf.to_csv(sf_path, index=False)

    # 摘要: ens_pdice @ coverage 0.20
    print(f"\n=== silent-failure rate (ens_pdice, top-confident, lesion-level) ===", flush=True)
    for cov in COVERAGES:
        w = sf[(sf.score_type == "ens_pdice") & (sf.modality == "WLI") & (sf.coverage == cov)].iloc[0]
        nb = sf[(sf.score_type == "ens_pdice") & (sf.modality == "NBI") & (sf.coverage == cov)].iloc[0]
        print(f"  cov={cov:.0%}: WLI={w.silent_failure_rate:.3f}[{w.ci_lo:.3f},{w.ci_hi:.3f}] "
              f"NBI={nb.silent_failure_rate:.3f}[{nb.ci_lo:.3f},{nb.ci_hi:.3f}] "
              f"Δ(NBI-WLI)={nb.silent_failure_rate-w.silent_failure_rate:+.3f}", flush=True)
    print(f"\n  wrote {pf_path.name}, {sf_path.name}", flush=True)
    return sf


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble", default="all8", choices=list(RA.ENSEMBLES))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("/home/xiat/polyp_uncertainty_lab/logs/paper8_aprime_seam3_" + str(date.today())))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run(args.ensemble, args.n_boot, args.out_dir)


if __name__ == "__main__":
    main()
