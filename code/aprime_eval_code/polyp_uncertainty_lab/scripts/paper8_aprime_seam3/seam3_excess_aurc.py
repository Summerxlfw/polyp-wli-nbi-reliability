#!/usr/bin/env python3
"""paper8 A' 缝3 补充: Excess-AURC 退化（控制整体难度的纯排序度量）。

关键混淆排查: AURC = mean selective risk(绝对值)。NBI 整体 dice 更低(fail_rate 19% vs 15%),
即使报警器排序完美, NBI 的 AURC 也必然更高 → AURC 退化可能是"NBI 更难"的混淆, 非报警器失明。

Excess-AURC(e_AURC) = AURC − overall_risk(=oracle 全保留 risk), 控制 overall 难度,
是纯排序质量度量(越接近 0 越好, 负=优于随机保留)。e_AURC 退化才是"报警器真退化"。

paired-lesion bootstrap over 共有 63 lesion, WLI/NBI 各算 e_AURC, delta(NBI−WLI) CI。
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


def eaurc(dice, unc):
    """Excess-AURC = AURC − overall_risk(oracle)。负=优于全保留。"""
    dice = np.asarray(dice, float); unc = np.asarray(unc, float)
    return G.compute_aurc(dice, unc) - float(np.mean(1.0 - dice))


def eaurc_degradation_paired(wli_df, nbi_df, score, n_boot=2000, seed=42):
    wli_dice = wli_df["ens_mean_dice"].to_numpy()
    nbi_dice = nbi_df["ens_mean_dice"].to_numpy()
    wli_unc = RA.uncertainty_of(score, wli_df)
    nbi_unc = RA.uncertainty_of(score, nbi_df)
    wli_lids = wli_df["lesion_id"].to_numpy()
    nbi_lids = nbi_df["lesion_id"].to_numpy()
    wli_map = {l: np.where(wli_lids == l)[0] for l in np.unique(wli_lids)}
    nbi_map = {l: np.where(nbi_lids == l)[0] for l in np.unique(nbi_lids)}
    shared = sorted(set(wli_map) & set(nbi_map))
    rng = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        s = rng.choice(shared, len(shared), replace=True)
        wi = np.concatenate([wli_map[x] for x in s])
        ni = np.concatenate([nbi_map[x] for x in s])
        dw = eaurc(wli_dice[wi], wli_unc[wi])
        dn = eaurc(nbi_dice[ni], nbi_unc[ni])
        deltas.append(dn - dw)
    deltas = np.asarray(deltas, float)
    return {
        "score_type": score,
        "wli_eaurc": eaurc(wli_dice, wli_unc),
        "nbi_eaurc": eaurc(nbi_dice, nbi_unc),
        "wli_aurc": G.compute_aurc(wli_dice, wli_unc),
        "nbi_aurc": G.compute_aurc(nbi_dice, nbi_unc),
        "wli_overall_risk": float(np.mean(1.0 - wli_dice)),
        "nbi_overall_risk": float(np.mean(1.0 - nbi_dice)),
        "delta_eaurc_mean": float(np.mean(deltas)),
        "delta_eaurc_ci_lo": float(np.percentile(deltas, 2.5)),
        "delta_eaurc_ci_hi": float(np.percentile(deltas, 97.5)),
        "sig_degradation": bool(np.percentile(deltas, 2.5) > 0),
        "n_shared_lesion": len(shared),
    }


def run(ensembles, n_boot, out_dir):
    per_sample = G.load_per_sample()
    rows = []
    for ens in ensembles:
        models = RA.ENSEMBLES[ens]
        print(f"[excess_aurc/{ens}] build ...", flush=True)
        wli_df, _ = RA.build_frame_records(per_sample, models, "WLI", "PICCOLO-WLI", None)
        nbi_df, _ = RA.build_frame_records(per_sample, models, "NBI", "PICCOLO-NBI", None)
        for score in RA.SCORES:
            r = eaurc_degradation_paired(wli_df, nbi_df, score, n_boot)
            r["ensemble_variant"] = ens
            rows.append(r)
            print(f"  [{ens}/{score}] e_AURC WLI={r['wli_eaurc']:+.4f} NBI={r['nbi_eaurc']:+.4f} "
                  f"Δ={r['delta_eaurc_mean']:+.4f} CI[{r['delta_eaurc_ci_lo']:+.4f},"
                  f"{r['delta_eaurc_ci_hi']:+.4f}] sig={r['sig_degradation']} "
                  f"(ΔAURC={r['nbi_aurc']-r['wli_aurc']:+.4f} vs Δoverall_risk="
                  f"{r['nbi_overall_risk']-r['wli_overall_risk']:+.4f})", flush=True)
    df = pd.DataFrame(rows)
    path = out_dir / "excess_aurc_degradation.csv"
    df.to_csv(path, index=False)
    print(f"\n  wrote {path.name}", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensembles", nargs="+", default=["all8", "no_caranet7"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("/home/xiat/polyp_uncertainty_lab/logs/paper8_aprime_seam3_" + str(date.today())))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run(args.ensembles, args.n_boot, args.out_dir)


if __name__ == "__main__":
    main()
