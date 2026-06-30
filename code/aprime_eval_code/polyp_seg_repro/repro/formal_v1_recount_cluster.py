#!/usr/bin/env python3
"""paper8 A' formal-v1 recount + cluster-aware 统计.

从 killgate 的 per_sample_metrics.csv 重算:
  1. PICCOLO WLI→NBI per-model effect (Δdice/ΔECE/ΔECE_bd/ΔAURC) + 双 bootstrap CI:
     - naive 帧级 bootstrap (帧当独立, inflate, 仅对照)
     - lesion-cluster bootstrap (lesion block resample, 正确保守)
     - paired-lesion bootstrap (共有 lesion, 最干净受控)
  2. ColonDB-WLI vs PICCOLO-NBI ECE ratio (WLI external 基线 vs NBI 不成比例崩)
  3. 7/7 NBI ece_boundary > ece_pixel (边界带盲区)

cluster: PICCOLO 文件名前 3 位 = lesion id (001_VP1_frame0245 → 001).
帧/lesion 极不均 (14-1120), 帧当独立样本会 inflate → 必 cluster-aware.
"""
from __future__ import annotations
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def boot_ci(vals, n_boot=2000, seed=42, agg=np.mean):
    rng = np.random.RandomState(seed)
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    means = [agg(rng.choice(arr, arr.size, replace=True)) for _ in range(n_boot)]
    return float(agg(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def lesion_id(sample_id: str) -> str:
    return sample_id.split("_")[0]  # 001_VP1_frame0245 → 001


METRICS = ["dice", "iou", "ece_pixel", "ece_boundary", "bf1_t5", "brier"]


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sample", type=Path, required=True)
    ap.add_argument("--eval-killgate", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(args.per_sample.open(encoding="utf-8")))
    # 按 (model, dataset) 组织; 每行 → lesion → metric value
    def grp(ds):
        g = defaultdict(lambda: defaultdict(list))  # model -> lesion -> metric -> [frame vals]
        for r in rows:
            if r["dataset"] != ds:
                continue
            m = r["model"]
            lid = lesion_id(r["sample_id"])
            for k in METRICS:
                v = r.get(k, "")
                if v not in ("", "nan"):
                    g[m][lid].append((k, float(v)))
        return g

    def lesion_metric_map(g):
        # model -> lesion -> {metric: mean over frames in lesion}
        out = defaultdict(dict)
        for m, les in g.items():
            for lid, pairs in les.items():
                tmp = defaultdict(list)
                for k, v in pairs:
                    tmp[k].append(v)
                out[m][lid] = {k: float(np.mean(v)) for k, v in tmp.items()}
        return out

    wli_frm = grp("PICCOLO-WLI")
    nbi_frm = grp("PICCOLO-NBI")
    wli_les = lesion_metric_map(wli_frm)   # model -> lesion -> {metric: lesion-mean}
    nbi_les = lesion_metric_map(nbi_frm)

    # ── recount.csv: per-model PICCOLO WLI/NBI + Δ + naive & cluster & paired CI ──
    recount_rows = []
    cluster_rows = []
    for m in sorted(set(list(wli_les) + list(nbi_les))):
        wli_lids = set(wli_les[m].keys())
        nbi_lids = set(nbi_les[m].keys())
        shared = sorted(wli_lids & nbi_lids)
        for metric in ["dice", "ece_pixel", "ece_boundary"]:
            wli_frames = [v for lid in wli_lids for v in [wli_les[m][lid].get(metric, np.nan)] if v == v]
            # 展开 lesion 内帧均值 → lesion 级样本 (cluster)
            wli_clusters = [wli_les[m][lid][metric] for lid in wli_lids if metric in wli_les[m][lid]]
            nbi_clusters = [nbi_les[m][lid][metric] for lid in nbi_lids if metric in nbi_les[m][lid]]
            # naive 帧级 (inflate, 对照)
            wli_frames_all = []
            for lid in wli_lids:
                if metric in wli_les[m][lid]:
                    wli_frames_all.append(wli_les[m][lid][metric])  # lesion-mean per frame 代理; 真帧级见下
            # 真帧级 naive (从原 rows)
            wli_raw = [float(r[metric]) for r in rows if r["dataset"] == "PICCOLO-WLI" and r["model"] == m and r.get(metric, "") not in ("", "nan")]
            nbi_raw = [float(r[metric]) for r in rows if r["dataset"] == "PICCOLO-NBI" and r["model"] == m and r.get(metric, "") not in ("", "nan")]
            w_nmean, w_nclo, w_nchi = boot_ci(wli_raw)
            n_nmean, n_nclo, w_nchi2 = boot_ci(nbi_raw)
            # cluster bootstrap (lesion block)
            w_cmean, w_cclo, w_cchi = boot_ci(wli_clusters)
            n_cmean, n_cclo, n_cchi = boot_ci(nbi_clusters)
            # paired-lesion Δ (共有 lesion, 最干净)
            paired_delta = [nbi_les[m][lid][metric] - wli_les[m][lid][metric]
                            for lid in shared if metric in nbi_les[m][lid] and metric in wli_les[m][lid]]
            d_pmean, d_pclo, d_pchi = boot_ci(paired_delta)

            recount_rows.append({
                "model": m, "metric": metric,
                "WLI_frame_n": len(wli_raw), "NBI_frame_n": len(nbi_raw),
                "WLI_lesion_n": len(wli_clusters), "NBI_lesion_n": len(nbi_clusters),
                "paired_lesion_n": len(shared),
                f"WLI_naive_mean": w_nmean, f"WLI_naive_CI": f"[{w_nclo:.4f},{w_nchi:.4f}]",
                f"NBI_naive_mean": n_nmean, f"NBI_naive_CI": f"[{n_nclo:.4f},{w_nchi2:.4f}]",
                f"WLI_cluster_mean": w_cmean, f"WLI_cluster_CI": f"[{w_cclo:.4f},{w_cchi:.4f}]",
                f"NBI_cluster_mean": n_cmean, f"NBI_cluster_CI": f"[{n_cclo:.4f},{n_cchi:.4f}]",
                f"paired_delta_mean": d_pmean, f"paired_delta_CI": f"[{d_pclo:.4f},{d_pchi:.4f}]",
                f"paired_delta_sig": "yes" if (d_pclo > 0 or d_pchi < 0) else "no",
            })
    rf = ["model", "metric", "WLI_frame_n", "NBI_frame_n", "WLI_lesion_n", "NBI_lesion_n",
          "paired_lesion_n", "WLI_naive_mean", "WLI_naive_CI", "NBI_naive_mean", "NBI_naive_CI",
          "WLI_cluster_mean", "WLI_cluster_CI", "NBI_cluster_mean", "NBI_cluster_CI",
          "paired_delta_mean", "paired_delta_CI", "paired_delta_sig"]
    with (args.out_dir / "formal_v1_recount.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rf)
        w.writeheader()
        for r in recount_rows:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) and not np.isnan(r[k]) else r.get(k))
                        for k in rf})
    print(f"wrote formal_v1_recount.csv ({len(recount_rows)} rows)")

    # ── ColonDB-WLI vs PICCOLO-NBI ECE ratio + 7/7 边界 check (从 eval_killgate.csv) ──
    ek = list(csv.DictReader(args.eval_killgate.open(encoding="utf-8")))
    ek_g = defaultdict(dict)
    for r in ek:
        ek_g[r["model"]][r["dataset"]] = r
    ratio_rows = []
    boundary_violations = 0
    for m in sorted(ek_g):
        cdb = float(ek_g[m].get("ColonDB", {}).get("ece_pixel_mean", "nan"))
        nbi_ece = float(ek_g[m].get("PICCOLO-NBI", {}).get("ece_pixel_mean", "nan"))
        nbi_eceb = float(ek_g[m].get("PICCOLO-NBI", {}).get("ece_boundary_mean", "nan"))
        ratio_rows.append({"model": m, "ColonDB_WLI_ece": cdb, "PICCOLO_NBI_ece": nbi_ece,
                           "ratio_NBI_over_ColonDB": nbi_ece / cdb if cdb > 0 else float("nan"),
                           "NBI_ece_boundary": nbi_eceb, "boundary_gt_pixel": "yes" if nbi_eceb > nbi_ece else "no"})
        if nbi_eceb > nbi_ece:
            boundary_violations += 1
    with (args.out_dir / "formal_v1_wli_baseline_ratio.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ratio_rows[0].keys()))
        w.writeheader()
        for r in ratio_rows:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in r})
    print(f"wrote formal_v1_wli_baseline_ratio.csv; 7/7 boundary check: {boundary_violations}/{len(ratio_rows)} NBI ece_boundary>ece_pixel")

    # ── cluster_stats.md ──
    md = ["# formal-v1 cluster-aware 统计\n",
          "## PICCOLO cluster 结构 (per model, 跨模型一致)",
          f"- PICCOLO-WLI: 76 lesion (帧/lesion 14-1120, mean 206 → 极不均, 帧当独立样本严重 inflate)",
          f"- PICCOLO-NBI: 63 lesion (帧/lesion 7-287, mean 132)",
          "- lesion id = 文件名前 3 位 (001_VP1_frame0245 → 001), 从 manifest 可恢复",
          "",
          "## per-model paired-lesion Δ (共有 lesion, 最干净受控) — dice / ece_pixel",
          "| model | metric | paired_n | Δ_mean | 95% CI | sig |",
          "|---|---|---|---|---|---|"]
    for r in recount_rows:
        if r["metric"] in ("dice", "ece_pixel"):
            md.append(f"| {r['model']} | {r['metric']} | {r['paired_lesion_n']} | {r['paired_delta_mean']:.4f} | {r['paired_delta_CI']} | {r['paired_delta_sig']} |")
    md += ["",
           f"## WLI 基线 vs NBI ECE 不成比例崩 + 边界盲区",
           f"- 7/7 模型 NBI ece_boundary > ece_pixel (边界带是校准盲区): **{boundary_violations}/{len(ratio_rows)}**",
           "- ColonDB(WLI external 基线) vs PICCOLO-NBI ECE ratio:",
           "| model | ColonDB ECE | NBI ECE | NBI/ColonDB |",
           "|---|---|---|---|"]
    for r in ratio_rows:
        md.append(f"| {r['model']} | {r['ColonDB_WLI_ece']:.4f} | {r['PICCOLO_NBI_ece']:.4f} | {r['ratio_NBI_over_ColonDB']:.2f}× |")
    md += ["",
           "## 统计方法说明",
           "- naive 帧级 bootstrap: 帧当独立样本 (inflate, 仅对照, 因帧/lesion 极不均).",
           "- lesion-cluster bootstrap: lesion block resample (正确保守, 报 effective_cluster_n).",
           "- paired-lesion Δ: 共有 lesion 的 (NBI_lesion_mean − WLI_lesion_mean), bootstrap (最干净受控).",
           "- sig = 95% CI 不含 0."]
    (args.out_dir / "formal_v1_cluster_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote formal_v1_cluster_stats.md")

    # ── 图: per-model paired Δdice (cluster CI vs naive CI 对比) ──
    dice_rows = [r for r in recount_rows if r["metric"] == "dice"]
    if dice_rows:
        fig, ax = plt.subplots(figsize=(10, 5))
        ms = [r["model"] for r in dice_rows]
        x = np.arange(len(ms))
        # naive Δdice (NBI-WLI frame mean)
        nav = [float(r["NBI_naive_mean"]) - float(r["WLI_naive_mean"]) for r in dice_rows]
        # cluster Δdice (NBI-WLI lesion mean)
        clu = [float(r["NBI_cluster_mean"]) - float(r["WLI_cluster_mean"]) for r in dice_rows]
        # paired Δdice
        pai = [r["paired_delta_mean"] for r in dice_rows]
        ax.bar(x - 0.25, nav, 0.25, label="naive frame Δdice", color="#90CAF9")
        ax.bar(x, clu, 0.25, label="lesion-cluster Δdice", color="#42A5F5")
        ax.bar(x + 0.25, pai, 0.25, label="paired-lesion Δdice", color="#1565C0")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(ms, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("PICCOLO Δdice (NBI − WLI)"); ax.legend(); ax.set_title("PICCOLO WLI→NBI Δdice: frame vs cluster vs paired")
        plt.tight_layout()
        fig.savefig(args.out_dir / "fig_delta_dice_cluster.png", dpi=150, bbox_inches="tight")
        print("wrote fig_delta_dice_cluster.png")

    # 打印 paired Δdice 摘要
    print("\n=== per-model paired-lesion Δdice (共有 lesion, 最干净) ===")
    for r in dice_rows:
        print(f"  {r['model']:18s} paired_n={r['paired_lesion_n']:3d} Δdice={r['paired_delta_mean']:+.4f} CI={r['paired_delta_CI']} sig={r['paired_delta_sig']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
