#!/usr/bin/env python3
"""paper8 A' 缝3 目标B aggregate: 4 模型 MC-Dropout per-frame → 失败检测退化（对齐目标A 协议）。

读 mc_perframe_{model}.csv（worker 产物, per-frame mean_pdice_mc）+ per_sample CSV（取该模型 dice@0.5）,
对每模型算 aurc / failure-AUROC / **Excess-AURC**（控制难度纯排序）退化 + silent-failure,
WLI vs NBI, lesion-level cluster-aware CI。

判据: 4 模型 e_AURC 退化是否都不显著 → 强化目标A 的 FAIL（MC-Dropout 也不失明 = 对不确定性来源鲁棒）。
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
import seam3_silent_failure as SF  # noqa: E402

MODELS_B = ["polyp_pvt", "hsnet", "ctnet", "aemmamba_official"]
OUT = Path("/home/xiat/polyp_uncertainty_lab/logs/paper8_aprime_seam3_" + str(date.today()))


def eaurc_metric(dice, unc):
    """Excess-AURC = AURC − overall_risk(oracle)。作为 metric_fn 喂 paired_degradation_ci。"""
    dice = np.asarray(dice, float)
    return G.compute_aurc(dice, np.asarray(unc, float)) - float(np.mean(1.0 - dice))


def load_model_frame(model, per_sample):
    """读 mc_perframe + join per_sample dice → {modality: DataFrame[dice, unc, lesion_id]}。"""
    mc = pd.read_csv(OUT / f"mc_perframe_{model}.csv", dtype={"sample_id": str, "lesion_id": str})
    ps = per_sample[(per_sample["model"] == model) & (per_sample["dataset"].isin(["PICCOLO-WLI", "PICCOLO-NBI"]))][
        ["dataset", "sample_id", "dice"]].copy()
    out = {}
    for modality, ds in [("WLI", "PICCOLO-WLI"), ("NBI", "PICCOLO-NBI")]:
        mc_m = mc[mc["modality"] == modality][["sample_id", "lesion_id", "mean_pdice_mc"]]
        ps_m = ps[ps["dataset"] == ds][["sample_id", "dice"]]
        m = mc_m.merge(ps_m, on="sample_id", how="inner")
        m["unc"] = 1.0 - m["mean_pdice_mc"]
        out[modality] = m
    return out


def run(n_boot=2000, seed=42):
    per_sample = G.load_per_sample()
    det_rows = []
    sil_rows = []
    for model in MODELS_B:
        p = OUT / f"mc_perframe_{model}.csv"
        if not p.exists():
            print(f"[{model}] SKIP: {p.name} 不存在（worker 失败/BLOCKED）", flush=True)
            continue
        fr = load_model_frame(model, per_sample)
        w, n = fr["WLI"], fr["NBI"]
        if len(w) == 0 or len(n) == 0:
            print(f"[{model}] WARN: 空 frame（worker 未产出？） WLI={len(w)} NBI={len(n)}", flush=True)
            continue
        wd, wu, wl = w["dice"].to_numpy(), w["unc"].to_numpy(), w["lesion_id"].to_numpy()
        nd, nu, nl = n["dice"].to_numpy(), n["unc"].to_numpy(), n["lesion_id"].to_numpy()

        for metric_name, metric_fn, hib in [
            ("aurc", C.aurc_metric, False),
            ("failure_auroc", C.failure_auroc, True),
            ("excess_aurc", eaurc_metric, False),
        ]:
            deg = C.paired_degradation_ci(wd, wu, wl, nd, nu, nl, metric_fn, hib, n_boot, seed)
            det_rows.append({"model": model, "metric": metric_name, "higher_is_better": hib,
                             "wli_point": deg["wli_point"], "nbi_point": deg["nbi_point"],
                             "delta_mean": deg["delta_mean"], "delta_ci_lo": deg["delta_ci_lo"],
                             "delta_ci_hi": deg["delta_ci_hi"], "sig_degradation": deg["sig_degradation"],
                             "n_shared_lesion": deg["n_shared_lesion"]})

        for cov in [0.20, 0.30]:
            sw = SF.silent_failure_ci(wd, wu, wl, cov, n_boot, seed)
            sn = SF.silent_failure_ci(nd, nu, nl, cov, n_boot, seed)
            sil_rows.append({"model": model, "coverage": cov,
                             "wli_rate": sw["silent_failure_rate"], "wli_ci_lo": sw["ci_lo"], "wli_ci_hi": sw["ci_hi"],
                             "nbi_rate": sn["silent_failure_rate"], "nbi_ci_lo": sn["ci_lo"], "nbi_ci_hi": sn["ci_hi"]})

    det = pd.DataFrame(det_rows)
    sil = pd.DataFrame(sil_rows)
    det.to_csv(OUT / "targetB_failure_detection.csv", index=False)
    sil.to_csv(OUT / "targetB_silent_failure.csv", index=False)

    # 摘要
    print("\n=== 目标B MC-Dropout: e_AURC 退化（控制难度, 关键）===", flush=True)
    ea = det[det.metric == "excess_aurc"]
    all_nosig = True
    for _, r in ea.iterrows():
        flag = "退化sig" if r.sig_degradation else "不退化"
        if r.sig_degradation:
            all_nosig = False
        print(f"  {r.model}: WLI={r.wli_point:+.4f} NBI={r.nbi_point:+.4f} Δ={r.delta_mean:+.4f} "
              f"CI[{r.delta_ci_lo:+.4f},{r.delta_ci_hi:+.4f}] {flag}", flush=True)
    print(f"\n  → 4 模型 e_AURC 退化 {'全不显著（强化目标A FAIL：MC-Dropout 也不失明）' if all_nosig else '有显著退化（需讨论）'}",
          flush=True)
    print("\n=== failure-AUROC 退化 ===", flush=True)
    for _, r in det[det.metric == "failure_auroc"].iterrows():
        print(f"  {r.model}: WLI={r.wli_point:.4f} NBI={r.nbi_point:.4f} Δ={r.delta_mean:+.4f} "
              f"sig={r.sig_degradation}", flush=True)
    print("\n=== silent-failure rate (cov30%) ===", flush=True)
    for _, r in sil[sil.coverage == 0.30].iterrows():
        print(f"  {r.model}: WLI={r.wli_rate:.3f} NBI={r.nbi_rate:.3f}", flush=True)
    print(f"\n  wrote targetB_failure_detection.csv, targetB_silent_failure.csv", flush=True)
    return det, sil, all_nosig


if __name__ == "__main__":
    run()
