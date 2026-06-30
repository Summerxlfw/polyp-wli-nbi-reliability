#!/usr/bin/env python3
# Fig.4 — 模态移下"失败检测器鲁棒"证据图（缝3 target A + target B）
# 纪律：纯真实 CSV 驱动，零补点/零趋势捏造。每个画出的数字都能回 CSV。
# 数据源（全部本地 from_server bundle）：
#   failure_detection_aurc_formal_all8.csv      (ensemble pairwise-Dice, 8 模型, 含 per-point CI)
#   failure_detection_aurc_formal_no_caranet7.csv (去 CaraNet, 7 模型)
#   excess_aurc_degradation.csv                 (raw AURC vs Excess-AURC vs overall risk)
#   targetB_failure_detection.csv               (MC-Dropout, 4 dropout 模型, 仅 delta CI)
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUNDLE = "data"
OUTDIR = "."

def load(fn):
    with open(os.path.join(BUNDLE, fn)) as f:
        return list(csv.DictReader(f))

fd_all8 = load("failure_detection_aurc_formal_all8.csv")
fd_no7  = load("failure_detection_aurc_formal_no_caranet7.csv")
ex      = load("excess_aurc_degradation.csv")
tb      = load("targetB_failure_detection.csv")

def row(rows, **kv):
    for r in rows:
        if all(r[k] == v for k, v in kv.items()):
            return r
    raise KeyError(kv)

# ---- Panel A 数据：failure-AUROC WLI vs NBI ----
fa_all8 = row(fd_all8, ensemble_variant="all8", score_type="ens_pdice", metric="failure_auroc")
fa_no7  = row(fd_no7,  ensemble_variant="no_caranet7", score_type="ens_pdice", metric="failure_auroc")
ens = [
    ("Ensemble pairwise-Dice (8 models)", fa_all8, "#1f4e79"),
    ("Ensemble pairwise-Dice (7, no CaraNet)", fa_no7, "#2e75b6"),
]
mc_names = {"polyp_pvt": "MC-Dropout: Polyp-PVT", "hsnet": "MC-Dropout: HSNet",
            "ctnet": "MC-Dropout: CTNet", "aemmamba_official": "MC-Dropout: AEMMamba"}
mc = [(mc_names[m], row(tb, model=m, metric="failure_auroc")) for m in mc_names]

# ---- Panel B 数据：raw AURC vs Excess-AURC（ens_pdice all8）+ overall risk ----
exr = row(ex, ensemble_variant="all8", score_type="ens_pdice")
aurc_row = row(fd_all8, ensemble_variant="all8", score_type="ens_pdice", metric="aurc")
wli_aurc, nbi_aurc = float(exr["wli_aurc"]), float(exr["nbi_aurc"])
wli_eaurc, nbi_eaurc = float(exr["wli_eaurc"]), float(exr["nbi_eaurc"])
wli_risk, nbi_risk = float(exr["wli_overall_risk"]), float(exr["nbi_overall_risk"])
d_aurc = float(aurc_row["degradation_delta_mean"])
d_eaurc = float(exr["delta_eaurc_mean"])

# ---- 画 ----
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8,
                     "axes.linewidth": 1.0, "savefig.facecolor": "white",
                     "figure.facecolor": "white"})
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.0, 3.2))

# Panel A: slope WLI->NBI
x = [0, 1]
for label, r, c in ens:
    wli, nbi = float(r["wli_point"]), float(r["nbi_point"])
    wlo, whi = float(r["wli_ci_lo"]), float(r["wli_ci_hi"])
    nlo, nhi = float(r["nbi_ci_lo"]), float(r["nbi_ci_hi"])
    axA.plot(x, [wli, nbi], "-o", color=c, lw=2.0, ms=5, label=label, zorder=3)
    axA.errorbar(0, wli, yerr=[[wli - wlo], [whi - wli]], color=c, capsize=3, lw=1.0, zorder=2)
    axA.errorbar(1, nbi, yerr=[[nbi - nlo], [nhi - nbi]], color=c, capsize=3, lw=1.0, zorder=2)
for label, r in mc:
    wli, nbi = float(r["wli_point"]), float(r["nbi_point"])
    axA.plot(x, [wli, nbi], "--s", color="#888888", lw=1.0, ms=3.5, alpha=0.9,
             label=label, zorder=1)
axA.set_xlim(-0.25, 1.25); axA.set_xticks(x); axA.set_xticklabels(["WLI", "NBI"])
axA.set_ylim(0.80, 1.00); axA.set_ylabel("Failure-AUROC")
axA.set_title("a  Failure detection stays high under shift", loc="left", fontsize=8.5, fontweight="bold")
axA.legend(fontsize=5.6, loc="lower left", framealpha=0.9)
axA.grid(axis="y", ls=":", alpha=0.4)

# Panel B: raw AURC vs Excess-AURC, WLI vs NBI
groups = ["Raw AURC", "Excess-AURC"]
gx = [0, 1]; w = 0.34
wli_vals = [wli_aurc, wli_eaurc]; nbi_vals = [nbi_aurc, nbi_eaurc]
axB.bar([g - w/2 for g in gx], wli_vals, w, label="WLI", color="#9dc3e6", edgecolor="black", lw=0.8)
axB.bar([g + w/2 for g in gx], nbi_vals, w, label="NBI", color="#c55a11", edgecolor="black", lw=0.8)
axB.axhline(0, color="black", lw=0.8)
axB.set_xticks(gx); axB.set_xticklabels(groups)
axB.set_ylabel("Score")
axB.set_title("b  Raw-AURC rise is a difficulty confound", loc="left", fontsize=8.5, fontweight="bold")
axB.annotate(f"$\\Delta$=+{d_aurc:.3f}\n(CI excl. 0)", (0, max(wli_aurc, nbi_aurc) + 0.02),
             ha="center", va="bottom", fontsize=6.2)
axB.annotate(f"$\\Delta$={d_eaurc:.3f}\n(CI incl. 0)", (1, max(wli_eaurc, nbi_eaurc) + 0.02),
             ha="center", va="bottom", fontsize=6.2)
axB.text(0.5, -0.205, f"NBI overall risk {wli_risk:.3f}$\\to${nbi_risk:.3f} rises more than AURC",
         ha="center", fontsize=5.8, style="italic")
axB.legend(fontsize=6.2, loc="upper right", framealpha=0.9)
axB.set_ylim(-0.22, 0.24)
axB.grid(axis="y", ls=":", alpha=0.4)

fig.tight_layout()
os.makedirs(OUTDIR, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUTDIR, f"fig4_failure_detection_robust.{ext}"), dpi=300, bbox_inches="tight")

# ---- recount：打印每个画出的数字，供 figure-text 一致性核对 ----
print("=== Fig.4 recount (画出值 vs CSV) ===")
print(f"[A] ens all8 failure-AUROC WLI {fa_all8['wli_point'][:6]} NBI {fa_all8['nbi_point'][:6]}")
print(f"[A] ens no_caranet7 failure-AUROC WLI {fa_no7['wli_point'][:6]} NBI {fa_no7['nbi_point'][:6]}")
for label, r in mc:
    print(f"[A] {label}: WLI {r['wli_point'][:6]} NBI {r['nbi_point'][:6]}")
print(f"[B] raw AURC WLI {wli_aurc:.4f} NBI {nbi_aurc:.4f}  dAURC +{d_aurc:.4f}")
print(f"[B] Excess-AURC WLI {wli_eaurc:.4f} NBI {nbi_eaurc:.4f}  dExcess {d_eaurc:.4f}")
print(f"[B] overall risk WLI {wli_risk:.4f} NBI {nbi_risk:.4f}")
print("saved:", os.path.join(OUTDIR, "fig4_failure_detection_robust.pdf"))
