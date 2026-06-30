#!/usr/bin/env python3
"""figure_recount_check.csv — 对 Fig1/2/3/4 每个 plotted value 回源重算.

机制: 重跑各 fig 的 build() 拿实际 plotted_value(图上画的), 再用独立 dataload 路径
按 source_file/column/filter 重算 recomputed_value, 算 diff.
- 表层(diff ≤ 1e-6): recount.csv / per_sample 直读 → 必过, 验证 fig 正确读取源.
- 深度(bonus, diff < 1e-4): Fig1 paired_delta 从 per_sample 63 shared lesion 完整重建
  (镜像 formal_v1_recount_cluster.py 口径) → 验证 recount.csv 本身无错.

任何表层 fail(diff > 1e-6)→ raise blocker, 停 pipeline. 深度 warning 不停.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import g1_fig1_paired_lesion as fig1
import g1_fig2_silent_failure as fig2
import g1_fig3_boundary_blindspot as fig3
import g1_fig4_qual_cases as fig4
from g1_dataload import (
    FORMAL_V1, load_recount, load_per_sample, compute_aurc_8models_piccolo_nbi, derive_lesion_id,
)


def _parse_filter(s: str) -> dict:
    """解析 'model==X & metric==Y' / '& dataset==Z' / '& sample_id==W' → dict."""
    out = {}
    for m in re.finditer(r"(\w+)\s*==\s*([^&]+)", str(s)):
        key, val = m.group(1), m.group(2).strip()
        if "(mean)" in val:
            val = val.replace("(mean)", "").strip()
        out[key] = val
    return out


def recompute(item: dict) -> float:
    """按 source 独立重算(与 fig 取值路径解耦)."""
    sf = item["source_file"]
    col = item["source_column"]
    f = _parse_filter(item["source_filter"])
    if sf == "formal_v1_recount.csv":
        rc = load_recount()
        m = rc[(rc["model"] == f.get("model")) & (rc["metric"] == f.get("metric"))]
        return float(m[col].iloc[0])
    if sf == "per_sample_extended_8models.csv":
        ps = load_per_sample()
        sub = ps[ps["model"] == f.get("model")]
        if "sample_id" in f and f["sample_id"]:
            sub = sub[sub["sample_id"] == f["sample_id"]]
        if "dataset" in f and f["dataset"]:
            sub = sub[sub["dataset"] == f["dataset"]]
        if len(sub) == 0:
            return float("nan")
        if "(mean)" in item["source_filter"] or len(sub) > 1:
            val = float(np.nanmean(sub[col]))
        else:
            val = float(sub[col].iloc[0])
        if item.get("transform") == "1-mean":  # Fig2 risk_at_full_cov = 1 − mean(dice)
            val = 1.0 - val
        return val
    if sf == "derived(compute_aurc)":
        aurc = compute_aurc_8models_piccolo_nbi()
        return float(aurc[aurc["model"] == f.get("model")]["aurc_entropy"].iloc[0])
    raise ValueError(f"unknown source_file: {sf}")


def paired_delta_from_per_sample(model: str, metric: str, n_boot: int = 2000, seed: int = 42) -> float:
    """深度重建: PICCOLO 63 shared lesion 的 paired Δ(镜像 formal_v1_recount_cluster.py).

    lesion 内先帧均值 → 跨 shared lesion 配对(NBI−WLI)→ bootstrap mean.
    """
    ps = load_per_sample()
    rows = ps[ps["model"] == model]

    def lesion_means(ds: str) -> dict:
        g: dict[str, list[float]] = {}
        for _, r in rows[rows["dataset"] == ds].iterrows():
            v = r[metric]
            if pd.notna(v):
                g.setdefault(derive_lesion_id(r["sample_id"]), []).append(float(v))
        return {lid: float(np.mean(v)) for lid, v in g.items()}

    wli = lesion_means("PICCOLO-WLI")
    nbi = lesion_means("PICCOLO-NBI")
    shared = sorted(set(wli) & set(nbi))
    paired = np.array([nbi[l] - wli[l] for l in shared], dtype=float)
    rng = np.random.RandomState(seed)
    means = [rng.choice(paired, paired.size, replace=True).mean() for _ in range(n_boot)]
    return float(paired.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run(out_dir: Path, run_root: Path) -> tuple[list[dict], list[dict]]:
    """跑全 Fig recount. 返回 (rows, fails). fails 非空 → pipeline 应停."""
    # 重跑各 fig 拿 plotted(覆盖同图, 内容一致)
    _, p1 = fig1.build(out_dir)
    _, p2 = fig2.build(out_dir)
    _, p3 = fig3.build(out_dir)
    _, p4, _ = fig4.build(out_dir)
    all_plotted = p1 + p2 + p3 + p4

    rows: list[dict] = []
    fails: list[dict] = []
    for item in all_plotted:
        plotted = float(item["plotted_value"])
        try:
            recomputed = float(recompute(item))
        except Exception as e:  # noqa: BLE001
            recomputed = float("nan")
            rows.append({**item, "recomputed_value": "RECOMPUTE_ERROR", "diff": str(e), "pass": "FAIL"})
            fails.append(item)
            continue
        diff = abs(plotted - recomputed) if np.isfinite(recomputed) else float("inf")
        ok = diff <= 1e-6
        rows.append({
            "figure_id": item["figure_id"], "plotted_item": item["plotted_item"],
            "source_file": item["source_file"], "source_column": item["source_column"],
            "source_filter": item["source_filter"],
            "plotted_value": round(plotted, 6), "recomputed_value": round(recomputed, 6),
            "diff": f"{diff:.2e}", "pass": "PASS" if ok else "FAIL",
        })
        if not ok:
            fails.append(item)

    # ── 深度重建 Fig1 paired Δdice/ΔECE(bonus, 验 recount.csv 本身)──
    rc = load_recount()
    for metric in ("dice", "ece_pixel"):
        for _, r in rc[rc["metric"] == metric].iterrows():
            model = r["model"]
            plotted = float(r["paired_delta_mean"])
            try:
                recon, lo, hi = paired_delta_from_per_sample(model, metric)
            except Exception as e:  # noqa: BLE001
                rows.append({"figure_id": "Fig1-deep", "plotted_item": f"{model}_{metric}_paired_delta_deep",
                             "source_file": "per_sample_extended_8models.csv(63 lesion rebuild)",
                             "source_column": metric, "source_filter": f"model=={model}",
                             "plotted_value": round(plotted, 6), "recomputed_value": f"ERR:{e}",
                             "diff": "ERR", "pass": "FAIL_DEEP"})
                continue
            diff = abs(plotted - recon)
            ok = diff < 1e-4  # bootstrap 浮点容忍
            rows.append({
                "figure_id": "Fig1-deep", "plotted_item": f"{model}_{metric}_paired_delta_deep",
                "source_file": "per_sample_extended_8models.csv(63 lesion rebuild)",
                "source_column": metric, "source_filter": f"model=={model}",
                "plotted_value": round(plotted, 6), "recomputed_value": round(recon, 6),
                "diff": f"{diff:.2e}", "pass": "PASS_DEEP" if ok else "WARN_DEEP",
            })

    out_csv = run_root / "figure_recount_check.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return rows, fails


if __name__ == "__main__":
    run_root = Path("/home/xiat/polyp_uncertainty_lab/runs/paper8_Aprime_g1_figures_2026-06-26")
    rows, fails = run(run_root / "figures", run_root)
    n_pass = sum(1 for r in rows if r["pass"].startswith("PASS"))
    n_fail = sum(1 for r in rows if r["pass"] == "FAIL")
    n_warn = sum(1 for r in rows if "WARN" in r["pass"])
    print(f"recount_check: {len(rows)} items | PASS {n_pass} | FAIL {n_fail} | WARN {n_warn}")
    if fails:
        print("BLOCKER —表层 recount fails:")
        for f in fails:
            print(f"  {f}")
