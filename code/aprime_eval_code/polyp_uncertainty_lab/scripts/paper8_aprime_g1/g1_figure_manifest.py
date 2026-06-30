#!/usr/bin/env python3
"""figure_manifest.csv — 图件清单 + 脚本 sha256(可追溯, 防手工补点).

记录 Fig1-4 三联图(svg/pdf/png)的路径+sha256, 以及生成它们的脚本路径+sha256.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

UNC = Path("/home/xiat/polyp_uncertainty_lab")
RUN_ROOT = UNC / "runs" / "paper8_Aprime_g1_figures_2026-06-26"
FIG_DIR = RUN_ROOT / "figures"
FIG_SCRIPT_DIR = UNC / "scripts" / "paper8_aprime_g1"
PROBE_SCRIPT_DIR = Path("/home/xiat/polyp_seg_repro/repro/paper8_aprime_g1")

FIGURES = [
    ("Fig1", "fig1_paired_lesion_delta", "g1_fig1_paired_lesion.py",
     "formal_v1_recount.csv", "8 模型 PICCOLO paired-lesion ΔDice + ΔECE_pixel (forest, 95% CI)"),
    ("Fig2", "fig2_silent_failure_reliability", "g1_fig2_silent_failure.py",
     "per_sample_extended_8models.csv", "risk-coverage + Dice-vs-entropy silent zone + AURC (8 模型现算)"),
    ("Fig3", "fig3_boundary_calibration_blindspot", "g1_fig3_boundary_blindspot.py",
     "per_sample_extended_8models.csv", "8/8 模型 NBI ece_boundary vs ece_pixel (blind spot)"),
    ("Fig4", "fig4_high_confidence_failure_cases", "g1_fig4_qual_cases.py",
     "per_sample_extended_8models.csv|PICCOLO images/masks|predictions_prob", "≥6 silent-failure 定性案例 (跨 lesion) + qual_case_manifest.csv"),
]
PROBE_SCRIPTS = ["g1_boundary_decomp.py", "g1_mechanism_probe.py"]
SHARED_SCRIPTS = ["g1_dataload.py", "g1_save_fig.py", "g1_recount_check.py", "g1_figure_manifest.py"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> None:
    rows = []
    for fig_id, stem, script, inputs, desc in FIGURES:
        spath = FIG_SCRIPT_DIR / script
        s_sha = sha256(spath) if spath.is_file() else "MISSING"
        for ext in ("svg", "pdf", "png"):
            fpath = FIG_DIR / f"{stem}.{ext}"
            rows.append({
                "figure_id": fig_id,
                "figure_file": str(fpath.relative_to(UNC)) if fpath.is_file() else f"MISSING:{fpath.name}",
                "figure_sha256": sha256(fpath) if fpath.is_file() else "-",
                "source_script": str(spath.relative_to(UNC)),
                "script_sha256": s_sha,
                "inputs": inputs,
                "description": desc,
            })
    for s in PROBE_SCRIPTS:
        spath = PROBE_SCRIPT_DIR / s
        rows.append({"figure_id": "probe", "figure_file": "-",
                     "figure_sha256": "-",
                     "source_script": str(spath),
                     "script_sha256": sha256(spath) if spath.is_file() else "MISSING",
                     "inputs": "predictions_prob/*.npy|PICCOLO masks|MODEL_SELECT ckpts",
                     "description": f"mechanism probe script: {s}"})
    for s in SHARED_SCRIPTS:
        spath = FIG_SCRIPT_DIR / s
        rows.append({"figure_id": "shared", "figure_file": "-",
                     "figure_sha256": "-",
                     "source_script": str(spath.relative_to(UNC)),
                     "script_sha256": sha256(spath) if spath.is_file() else "MISSING",
                     "inputs": "-", "description": f"shared: {s}"})

    out = RUN_ROOT / "figure_manifest.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["figure_id", "figure_file", "figure_sha256",
                                          "source_script", "script_sha256", "inputs", "description"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    for r in rows:
        if r["figure_sha256"] != "-":
            print(f"  {r['figure_id']:6s} {Path(r['figure_file']).name:42s} sha={r['figure_sha256']}")


if __name__ == "__main__":
    main()
