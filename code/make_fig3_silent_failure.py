#!/usr/bin/env python3
# 重渲染 Fig.3 silent-failure（3 panel）干净版，去图内标题。
# 数据：per_sample_extended_8models.csv 逐帧 entropy+dice（PICCOLO-NBI）。
# 内置对锚：自算 entropy-AURC 必须复现 figure_recount_check 的 8 个值（tol 1e-3），否则 assert 停。
# 运行：python scripts/make_fig3_silent_failure.py（从 A_prime_manuscript_seed/ 跑）
import csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# numpy 2.x 移除 np.trapz（改名 trapezoid），兼容两版
_trapz = getattr(np, "trapezoid", None) or np.trapz

PS = "data/per_sample_extended_8models.csv"
OUT = "."
DISP = {"caranet":"CaraNet","meganet":"MEGANet","hsnet":"HSNet","pranet_v2":"PraNet-v2",
        "polyp_pvt":"Polyp-PVT","ctnet":"CTNet","pranet":"PraNet","aemmamba_official":"AEMMamba"}
ANCHOR = {"caranet":0.943853,"meganet":0.700539,"pranet_v2":0.501505,"hsnet":0.263731,
          "polyp_pvt":0.228622,"aemmamba_official":0.217547,"pranet":0.198362,"ctnet":0.165234}

def aurc(risk, score):
    order = np.argsort(score)             # 低 entropy(最自信)先保留
    r = np.asarray(risk)[order]
    cov = np.arange(1, len(r)+1)/len(r)
    sel = np.cumsum(r)/np.arange(1, len(r)+1)
    return float(_trapz(sel, cov))

data = {m: {"ent": [], "dice": []} for m in DISP}
for row in csv.DictReader(open(PS)):
    if row["dataset"] != "PICCOLO-NBI":
        continue
    m = row["model"]
    if m in data:
        data[m]["ent"].append(float(row["predictive_entropy"]))
        data[m]["dice"].append(float(row["dice"]))

print("=== AURC 对锚（自算 vs recount）===")
ok = True; comp = {}
for m in DISP:
    ent = np.array(data[m]["ent"]); dice = np.array(data[m]["dice"])
    a = aurc(1-dice, ent); comp[m] = a
    diff = abs(a - ANCHOR[m])
    if diff >= 1e-3: ok = False
    print(f"  {DISP[m]:10s} self {a:.4f}  recount {ANCHOR[m]:.4f}  diff {diff:.2e} {'OK' if diff<1e-3 else 'MISMATCH'}")
assert ok, "AURC 对锚失败，口径不一致，停止（勿出图）"

plt.rcParams.update({"font.family":"sans-serif","font.size":7.5,"axes.linewidth":1.0,
                     "savefig.facecolor":"white","figure.facecolor":"white"})
fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(9.2, 3.2))
order = sorted(DISP, key=lambda m: -comp[m])
def col(m): return "#c0392b" if m in ("caranet","meganet") else "#9aa0a6"

for m in order:
    ent = np.array(data[m]["ent"]); dice = np.array(data[m]["dice"])
    o = np.argsort(ent); r = (1-dice)[o]
    cov = np.arange(1, len(r)+1)/len(r); sel = np.cumsum(r)/np.arange(1, len(r)+1)
    lw = 2.0 if m in ("caranet","meganet") else 1.0
    axA.plot(cov, sel, color=col(m), lw=lw, alpha=0.9 if m in ("caranet","meganet") else 0.6,
             label=DISP[m] if m in ("caranet","meganet","pranet","aemmamba_official") else None)
axA.set_xlabel("Coverage (retain low-entropy first)"); axA.set_ylabel("Selective risk (1 - Dice)")
axA.set_title("a  Risk-coverage", loc="left", fontsize=8.5, fontweight="bold")
axA.legend(fontsize=6, loc="upper left"); axA.grid(ls=":", alpha=0.4)

for m in ("caranet","meganet"):
    ent = np.array(data[m]["ent"]); dice = np.array(data[m]["dice"])
    axB.scatter(ent, dice, s=5, color=col(m), alpha=0.35, label=DISP[m])
axB.axhline(0.5, color="gray", ls="--", lw=0.8)
axB.set_xscale("log"); axB.set_xlabel("Predictive entropy (low = confident)")
axB.set_ylabel("Dice"); axB.set_ylim(-0.02, 1.02)
axB.set_title("b  Confident-yet-wrong (severe models)", loc="left", fontsize=8.5, fontweight="bold")
axB.legend(fontsize=6.5, loc="upper left"); axB.grid(ls=":", alpha=0.4)

yp = np.arange(len(order))
axC.barh(yp, [comp[m] for m in order], color=[col(m) for m in order], edgecolor="black", lw=0.6)
axC.set_yticks(yp); axC.set_yticklabels([DISP[m] for m in order]); axC.invert_yaxis()
axC.set_xlabel("Entropy AURC (lower = better flagging)")
axC.set_title("c  Failure flagging by own entropy", loc="left", fontsize=8.5, fontweight="bold")
for i, m in enumerate(order):
    axC.text(comp[m]+0.01, i, f"{comp[m]:.2f}", va="center", fontsize=6)
axC.set_xlim(0, 1.05); axC.grid(axis="x", ls=":", alpha=0.4)

fig.tight_layout(); fig.savefig(f"{OUT}/fig3_risk_coverage.pdf", bbox_inches="tight"); plt.close(fig)
print("saved fig3_risk_coverage.pdf (no in-image title; AURC anchor-matched)")
