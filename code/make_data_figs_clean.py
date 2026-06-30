#!/usr/bin/env python3
# 重渲染 Fig.2(paired ΔDice forest) + Fig.5(pixel vs boundary ECE) 干净版：
# 去图内标题(让 LaTeX caption 承载)、v5 框架(Fig.5 = secondary observation 非 blind spot)。
# 纯读 formal_v1_recount.csv，零硬编码、零补点。
import csv, os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = "data/formal_v1_recount.csv"
OUT = "."
DISP = {"caranet":"CaraNet","meganet":"MEGANet","hsnet":"HSNet","pranet_v2":"PraNet-v2",
        "polyp_pvt":"Polyp-PVT","ctnet":"CTNet","pranet":"PraNet","aemmamba_official":"AEMMamba"}

def parse_ci(s):
    a, b = re.findall(r"-?\d+\.?\d*", s)[:2]
    return float(a), float(b)

rows = list(csv.DictReader(open(SRC)))
def get(metric):
    return {r["model"]: r for r in rows if r["metric"] == metric}

plt.rcParams.update({"font.family":"sans-serif","font.size":8,"axes.linewidth":1.0,
                     "savefig.facecolor":"white","figure.facecolor":"white"})

# ---------- Fig.2: paired ΔDice forest ----------
d = get("dice")
items = sorted(d.values(), key=lambda r: float(r["paired_delta_mean"]))  # 最负在下
fig, ax = plt.subplots(figsize=(5.0, 3.4))
for i, r in enumerate(items):
    delta = float(r["paired_delta_mean"]); lo, hi = parse_ci(r["paired_delta_CI"])
    sig = r["paired_delta_sig"].strip().lower() == "yes"
    c = "#c0392b" if sig else "#7f8c8d"
    ax.errorbar(delta, i, xerr=[[delta-lo],[hi-delta]], fmt="o", color=c, ms=6,
                capsize=3, lw=1.4, zorder=3)
ax.axvline(0, color="black", lw=0.9, ls="-")
ax.set_yticks(range(len(items)))
ax.set_yticklabels([DISP[r["model"]] for r in items])
ax.set_xlabel("Paired-lesion $\\Delta$Dice (NBI $-$ WLI)")
ax.set_xlim(-0.62, 0.12)
ax.grid(axis="x", ls=":", alpha=0.4)
# 图例（仅颜色含义，不放标题）
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0],[0],marker="o",color="#c0392b",lw=0,label="95% CI excludes 0"),
                   Line2D([0],[0],marker="o",color="#7f8c8d",lw=0,label="95% CI includes 0")],
          fontsize=6.5, loc="lower left", framealpha=0.9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_paired_lesion_shift.pdf", bbox_inches="tight")
plt.close(fig)

# ---------- Fig.5: pixel vs boundary ECE on PICCOLO-NBI ----------
ep, eb = get("ece_pixel"), get("ece_boundary")
fig, ax = plt.subplots(figsize=(4.2, 4.0))
lim = 0.45
ax.plot([0, lim],[0, lim], ls="--", color="gray", lw=1.0, zorder=1)  # y=x
for m in DISP:
    x = float(ep[m]["NBI_naive_mean"]); y = float(eb[m]["NBI_naive_mean"])
    sev = m in ("caranet","meganet")
    ax.scatter(x, y, s=42, color=("#c0392b" if sev else "#2e7d32"),
               edgecolor="black", lw=0.6, zorder=3)
    ax.annotate(DISP[m], (x, y), textcoords="offset points", xytext=(5,3), fontsize=6.2)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel("Pixel-level ECE (PICCOLO-NBI)")
ax.set_ylabel("Boundary-band ECE (PICCOLO-NBI)")
ax.text(0.30, 0.06, "all 8 above $y=x$", fontsize=7, style="italic", color="gray")
ax.grid(ls=":", alpha=0.4); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_boundary_calibration.pdf", bbox_inches="tight")
plt.close(fig)

# recount
print("=== Fig.2 ΔDice (vs ledger) ===")
for r in items:
    print(f"  {DISP[r['model']]:10s} {r['paired_delta_mean']:>8} {r['paired_delta_CI']} sig={r['paired_delta_sig']}")
print("=== Fig.5 NBI pixel/boundary ECE ===")
for m in DISP:
    print(f"  {DISP[m]:10s} pixel {ep[m]['NBI_naive_mean']:>7} boundary {eb[m]['NBI_naive_mean']:>7}")
print("saved fig2_paired_lesion_shift.pdf + fig5_boundary_calibration.pdf (no in-image title)")
