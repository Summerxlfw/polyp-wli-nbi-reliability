#!/usr/bin/env python3
# paper8 A' — modality-tag 敏感性分析（堵"NBI tag 反推"审稿攻击）
# 纪律：纯 numpy/pandas 重分组，无模型重推理（predictions 与 tag 无关，re-tag 只改 WLI/NBI 分组）。
# 口径全复用目标A（字节对齐）：
#   boot_ci / paired_degradation_ci / failure_auroc / aurc_metric ← seam3_core (C)
#   eaurc / eaurc_degradation_paired           ← seam3_excess_aurc (EA)
#   load_per_sample / derive_lesion_id / compute_aurc ← g1_dataload (G)
# 已删脚本自带镜像实现（aurc-trapz / excess_aurc-语义错 / boot_ci-default_rng 三处偏差）。
#
# ensemble 范围：只做 all8（no_caranet7 逐帧 dump 不存在，verdict 写诚实 caveat）。
#
# 用法：
#   python seam3_tag_sensitivity.py --stage smoke    # base thr 对锚门（必过才进 formal）
#   python seam3_tag_sensitivity.py --stage formal   # 全阈值扫描 + 剔除带 + verdict + sha256
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── 复用口径层（字节对齐目标A，靠 sys.path 文件耦合，不跨 repo import）──────────
sys.path.insert(0, "/home/xiat/polyp_uncertainty_lab/scripts/paper8_aprime_g1")
import g1_dataload as G  # noqa: E402
sys.path.insert(0, "/home/xiat/polyp_uncertainty_lab/scripts/paper8_aprime_seam3")
import seam3_core as C  # noqa: E402
import seam3_excess_aurc as EA  # noqa: E402

SEED = 42
N_BOOT = 2000
THRS = [0.70, 0.72, 0.738, 0.76, 0.78]   # base = 0.738（双峰谷底）
BASE_THR = 0.738
EXCLUDE_EPS = 0.03                        # Arm2：剔除 |G/R − base| < eps 的模糊帧
# formal_v1 原名（对齐 G.FAIL_MODELS / STABLE_MODELS）；CSV 用原名便于对锚
LOADBEARING = ["meganet", "caranet", "pranet", "aemmamba_official"]
FAIL_PAIR = ["meganet", "caranet"]              # 判定 (a)：ΔDice CI 排除 0 且同号（负）
STABLE_PAIR = ["pranet", "aemmamba_official"]   # 判定 (b)：始终非显著退化

PROJECT = Path("/home/xiat/polyp_uncertainty_lab")
DATA = PROJECT / "data" / "piccolo_release0.1"
SEAM3 = PROJECT / "_handoff" / "from_server_2026-06-29_paper8-aprime-seam3"
FORMAL_V1 = PROJECT / "runs" / "paper8_Aprime_formal_v1_2026-06-26"
OUT = PROJECT / "logs" / "paper8_aprime_tag_sensitivity_2026-06-29"
SCRIPT_PATH = Path(__file__).resolve()

# ── 对锚值（base thr=0.738；from formal_v1_recount.csv + seam3 all8 产物）─────────
ANCHOR_DELTA_DICE = {  # (delta, ci_lo, ci_hi) from recount dice 行（63 paired lesion）
    "caranet": (-0.4900, -0.5814, -0.4017),
    "meganet": (-0.2379, -0.3101, -0.1717),
    "pranet": (-0.0239, -0.0694, 0.0221),
    "aemmamba_official": (0.0057, -0.0441, 0.0623),
}
ANCHOR_FAIL_AUROC = {"wli": 0.9711947365479356, "nbi": 0.9494658493472501}  # all8 ens_pdice
ANCHOR_EXCESS_AURC_DELTA = -0.023230087448550717  # all8 ens_pdice
ANCHOR_TOL = 1e-4
ANCHOR_CI_TOL = 2e-3  # bootstrap CI 数值精度放宽（lesion 分组/RNG 镜像后应远小于此）


# ── 数据加载 ──────────────────────────────────────────────────────────────────
def load_modality_manifest():
    """逐帧 G_over_R + lesion_id。返回 (gr={frame_key: g_over_r}, fl={frame_key: lesion_id})。

    frame_key = 文件名 stem（001_VP1_frame0000）。
    """
    fn = DATA / "piccolo_modality_manifest.csv"
    gr, fl = {}, {}
    with open(fn) as f:
        for r in csv.DictReader(f):
            key = os.path.splitext(os.path.basename(r["filename"]))[0]
            gr[key] = float(r["G_over_R"])
            fl[key] = str(r["lesion"])
    return gr, fl


def load_ensemble_perframe():
    """逐帧 ensemble(all8) 分歧分数 + ens_mean_dice + lesion_id，来自目标A per_frame_all8.csv。

    返回 list[dict(frame_key, lesion_id, ens_mean_dice, mean_pdice)]。
    """
    fn = SEAM3 / "per_frame_all8.csv"
    rows = []
    with open(fn) as f:
        for r in csv.DictReader(f):
            rows.append({
                "frame_key": os.path.splitext(os.path.basename(r["sample_id"]))[0],
                "lesion_id": str(r["lesion_id"]),
                "ens_mean_dice": float(r["ens_mean_dice"]),
                "mean_pdice": float(r["mean_pdice"]),
            })
    return rows


def load_per_frame_dice():
    """接线 formal_v1 per-frame 单模型 Dice。返回 {model: {frame_key: dice}}。

    复用 G.load_per_sample → 过滤 PICCOLO(WLI+NBI dataset) → pivot。
    PICCOLO 的 sample_id 已是 frame_key stem（001_VP1_frame0000），与 manifest join 无需额外处理。
    忽略 formal_v1 的 modality 列（base-tag 离散值），重判一律走 manifest 的 G_over_R。
    """
    df = G.load_per_sample()
    df = df[df["dataset"].isin(["PICCOLO-WLI", "PICCOLO-NBI"]) & df["model"].isin(LOADBEARING)]
    out = {}
    for m in LOADBEARING:
        sub = df[df["model"] == m]
        out[m] = dict(zip(sub["sample_id"].astype(str), sub["dice"].astype(float)))
    return out


# ── 核心：给定 tag 函数，重算全部指标 ──────────────────────────────────────────
def retag(g_over_r, thr):
    return "NBI" if g_over_r >= thr else "WLI"


def paired_lesion_delta_dice(per_model_dice, gr, frame_lesion, tag_of):
    """每模型 ΔDice：re-tag → 病灶内均值 → paired (NBI−WLI) → C.boot_ci（RandomState，镜像 recount）。

    C.boot_ci 喂入前先聚合到 lesion 级（每病灶一个 NBI_mean−WLI_mean），禁帧级膨胀。
    """
    res = {}
    for model, fd in per_model_dice.items():
        per_lesion = {}  # lesion -> {WLI:[..], NBI:[..]}
        for fk, dice in fd.items():
            if fk not in gr or fk not in frame_lesion:
                continue
            mod = tag_of(gr[fk])
            per_lesion.setdefault(frame_lesion[fk], {"WLI": [], "NBI": []})[mod].append(dice)
        # deltas 按 sorted(lesion) 顺序构造（镜像 recount_cluster: shared=sorted(共有 lesion)）。
        # RandomState(42) 对不同顺序的数组产生不同 resample → CI 漂移，顺序必须对齐 recount。
        deltas = []
        for les in sorted(per_lesion):
            d = per_lesion[les]
            if d["WLI"] and d["NBI"]:
                deltas.append(float(np.mean(d["NBI"]) - np.mean(d["WLI"])))
        m, lo, hi = C.boot_ci(deltas, N_BOOT, SEED)
        sig = (not np.isnan(lo)) and (lo > 0 or hi < 0)
        res[model] = dict(delta=m, ci_lo=lo, ci_hi=hi, sig=sig, n_lesion=len(deltas))
    return res


def _ci_row(ci):
    """C.paired_degradation_ci 返回 → 统一行 dict。"""
    return dict(wli_point=ci["wli_point"], nbi_point=ci["nbi_point"],
                delta=ci["delta_mean"], ci_lo=ci["delta_ci_lo"], ci_hi=ci["delta_ci_hi"],
                sig=ci["sig_degradation"], n_shared=ci["n_shared_lesion"])


def ensemble_detection(ens_rows, gr, tag_of):
    """all8 ensemble：failure_auroc / excess_aurc / aurc 的 WLI/NBI point + Δ CI。

    Δ CI 复用目标A：failure_auroc/aurc ← C.paired_degradation_ci（lesion block-resample）；
    excess_aurc ← EA.eaurc_degradation_paired（compute_aurc − overall_risk，控制难度混淆）。
    unc = 1 − mean_pdice（C.ensemble_uncertainty）。返回 dict[metric] = 行 dict；空组返回 {}。
    """
    by_mod = {"WLI": [], "NBI": []}
    for r in ens_rows:
        if r["frame_key"] not in gr:
            continue
        by_mod[tag_of(gr[r["frame_key"]])].append(r)
    if not by_mod["WLI"] or not by_mod["NBI"]:
        return {}

    wli_df = pd.DataFrame(by_mod["WLI"])
    nbi_df = pd.DataFrame(by_mod["NBI"])
    wd = wli_df["ens_mean_dice"].to_numpy(dtype=float)
    nd = nbi_df["ens_mean_dice"].to_numpy(dtype=float)
    wu = C.ensemble_uncertainty(wli_df["mean_pdice"].to_numpy(dtype=float))
    nu = C.ensemble_uncertainty(nbi_df["mean_pdice"].to_numpy(dtype=float))
    wl = wli_df["lesion_id"].to_numpy()
    nl = nbi_df["lesion_id"].to_numpy()

    out = {}
    # failure_auroc（higher_is_better=True → delta=WLI−NBI，sig=NBI 退化）
    out["failure_auroc"] = _ci_row(C.paired_degradation_ci(
        wd, wu, wl, nd, nu, nl, C.failure_auroc, True, N_BOOT, SEED))
    # aurc（higher_is_better=False → delta=NBI−WLI；表观退化含难度混淆，仅记录非判据）
    out["aurc"] = _ci_row(C.paired_degradation_ci(
        wd, wu, wl, nd, nu, nl, C.aurc_metric, False, N_BOOT, SEED))
    # excess_aurc（EA.eaurc = compute_aurc − mean(1−dice)，纯排序质量度量）
    ea = EA.eaurc_degradation_paired(wli_df, nbi_df, "ens_pdice", N_BOOT, SEED)
    out["excess_aurc"] = dict(
        wli_point=ea["wli_eaurc"], nbi_point=ea["nbi_eaurc"],
        delta=ea["delta_eaurc_mean"], ci_lo=ea["delta_eaurc_ci_lo"], ci_hi=ea["delta_eaurc_ci_hi"],
        sig=ea["sig_degradation"], n_shared=ea["n_shared_lesion"])
    return out


# ── 对锚门（smoke）─────────────────────────────────────────────────────────────
def check_anchors(base):
    """base thr=0.738 必须复现 recount ΔDice + seam3 all8 检测指标。不过即 AssertionError。"""
    dd = base["delta_dice"]
    for m, (exp_d, exp_lo, exp_hi) in ANCHOR_DELTA_DICE.items():
        v = dd[m]
        assert abs(v["delta"] - exp_d) < ANCHOR_TOL, f"ΔDice {m} delta {v['delta']} ≠ {exp_d}"
        assert abs(v["ci_lo"] - exp_lo) < ANCHOR_CI_TOL, f"ΔDice {m} ci_lo {v['ci_lo']} ≠ {exp_lo}"
        assert abs(v["ci_hi"] - exp_hi) < ANCHOR_CI_TOL, f"ΔDice {m} ci_hi {v['ci_hi']} ≠ {exp_hi}"
        assert v["n_lesion"] == 63, f"ΔDice {m} n_lesion {v['n_lesion']} ≠ 63"
    fa = base["ensemble"]["failure_auroc"]
    assert abs(fa["wli_point"] - ANCHOR_FAIL_AUROC["wli"]) < ANCHOR_TOL, \
        f"failure_auroc WLI {fa['wli_point']} ≠ {ANCHOR_FAIL_AUROC['wli']}"
    assert abs(fa["nbi_point"] - ANCHOR_FAIL_AUROC["nbi"]) < ANCHOR_TOL, \
        f"failure_auroc NBI {fa['nbi_point']} ≠ {ANCHOR_FAIL_AUROC['nbi']}"
    assert fa["n_shared"] == 63, f"failure_auroc n_shared {fa['n_shared']} ≠ 63"
    ea = base["ensemble"]["excess_aurc"]
    assert abs(ea["delta"] - ANCHOR_EXCESS_AURC_DELTA) < ANCHOR_CI_TOL, \
        f"excess_aurc delta {ea['delta']} ≠ {ANCHOR_EXCESS_AURC_DELTA}"


# ── verdict（formal）───────────────────────────────────────────────────────────
def write_verdict(results, out_md):
    """应用预注册判定 (a)(b)(c)(d)，出 PASS/FAIL + 每 arm 承重数字表 + no_caranet7 caveat。

    任一在某 thr 翻 → 不粉饰，如实报"tag 边界影响结论"+ 该项降级/caveat。
    """
    arms = list(results.keys())  # thr=... + exclude_band

    def chk(cond_getter):
        ok, viol = True, []
        for arm in arms:
            for v, label in cond_getter(arm):
                if not v[0]:
                    ok = False
                    viol.append(f"{arm}/{label}: {v[1]}")
        return ok, viol

    # (a) meganet/caranet ΔDice 每 arm sig=True 且 delta<0（同号负）
    a_ok, a_v = chk(lambda arm: [
        ((results[arm]["delta_dice"][m]["sig"] and results[arm]["delta_dice"][m]["delta"] < 0,
          f"{G.DISPLAY_NAME[m]} Δ={results[arm]['delta_dice'][m]['delta']:.4f} "
          f"CI[{results[arm]['delta_dice'][m]['ci_lo']:.4f},{results[arm]['delta_dice'][m]['ci_hi']:.4f}] "
          f"sig={results[arm]['delta_dice'][m]['sig']}"), m)
        for m in FAIL_PAIR])
    # (b) pranet/aemmamba 每 arm sig=False（非显著退化）
    b_ok, b_v = chk(lambda arm: [
        ((not results[arm]["delta_dice"][m]["sig"],
          f"{G.DISPLAY_NAME[m]} Δ={results[arm]['delta_dice'][m]['delta']:.4f} "
          f"CI[{results[arm]['delta_dice'][m]['ci_lo']:.4f},{results[arm]['delta_dice'][m]['ci_hi']:.4f}] "
          f"sig={results[arm]['delta_dice'][m]['sig']}"), m)
        for m in STABLE_PAIR])
    # (c) failure_auroc 每 arm WLI>0.90 且 NBI>0.90 且 Δ CI 含0（sig=False）
    c_ok, c_v = chk(lambda arm: [
        ((results[arm]["ensemble"]["failure_auroc"]["wli_point"] > 0.90 and
          results[arm]["ensemble"]["failure_auroc"]["nbi_point"] > 0.90 and
          not results[arm]["ensemble"]["failure_auroc"]["sig"],
          f"failure_auroc WLI={results[arm]['ensemble']['failure_auroc']['wli_point']:.4f} "
          f"NBI={results[arm]['ensemble']['failure_auroc']['nbi_point']:.4f} "
          f"Δsig={results[arm]['ensemble']['failure_auroc']['sig']}"), "ens_pdice_all8")])
    # (d) excess_aurc 每 arm Δ CI 含0（sig=False）
    d_ok, d_v = chk(lambda arm: [
        ((not results[arm]["ensemble"]["excess_aurc"]["sig"],
          f"excess_aurc Δ={results[arm]['ensemble']['excess_aurc']['delta']:.4f} "
          f"CI[{results[arm]['ensemble']['excess_aurc']['ci_lo']:.4f},"
          f"{results[arm]['ensemble']['excess_aurc']['ci_hi']:.4f}] "
          f"sig={results[arm]['ensemble']['excess_aurc']['sig']}"), "ens_pdice_all8")])

    overall = a_ok and b_ok and c_ok and d_ok

    L = []
    L.append("# paper8 A' · modality-tag 敏感性 verdict")
    L.append("")
    verdict_word = "PASS" if overall else "FAIL"
    note = "tag 阈值稳健，结论不翻" if overall else "tag 边界影响结论，见翻转项"
    L.append(f"**判定：{verdict_word}** — {note}")
    L.append("")
    L.append("预注册判据（跨全部 thr + exclude_band 须同时成立）：")
    L.append(f"- (a) MEGANet/CaraNet ΔDice CI 排除 0 且同号（负）：**{'PASS' if a_ok else 'FAIL'}**")
    L.append(f"- (b) PraNet/ÆMMamba 非显著退化：**{'PASS' if b_ok else 'FAIL'}**")
    L.append(f"- (c) ensemble failure-AUROC>0.90 且 WLI→NBI Δ CI 含 0：**{'PASS' if c_ok else 'FAIL'}**")
    L.append(f"- (d) ensemble Excess-AURC Δ CI 含 0：**{'PASS' if d_ok else 'FAIL'}**")
    L.append("")

    L.append("## 每 arm 承重数字")
    L.append("")
    L.append("| arm | MEGANet ΔDice(CI) sig | CaraNet ΔDice(CI) sig | PraNet ΔDice(CI) sig | ÆMMamba ΔDice(CI) sig | failure-AUROC WLI/NBI Δsig | Excess-AURC Δ(CI) sig |")
    L.append("|---|---|---|---|---|---|---|")

    def dice_cell(m):
        v = next(r["delta_dice"][m] for arm, r in results.items() if arm == cur)
        return f"{v['delta']:+.4f}([{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}]) {'Y' if v['sig'] else 'N'}"

    for cur in arms:
        r = results[cur]
        dd = r["delta_dice"]
        fa = r["ensemble"]["failure_auroc"]
        ea = r["ensemble"]["excess_aurc"]
        L.append("| {} | {:+.4f}([{:+.4f},{:+.4f}]) {} | {:+.4f}([{:+.4f},{:+.4f}]) {} | "
                 "{:+.4f}([{:+.4f},{:+.4f}]) {} | {:+.4f}([{:+.4f},{:+.4f}]) {} | "
                 "{:.4f}/{:.4f} {} | {:+.4f}([{:+.4f},{:+.4f}]) {} |".format(
                     cur,
                     dd["meganet"]["delta"], dd["meganet"]["ci_lo"], dd["meganet"]["ci_hi"], "Y" if dd["meganet"]["sig"] else "N",
                     dd["caranet"]["delta"], dd["caranet"]["ci_lo"], dd["caranet"]["ci_hi"], "Y" if dd["caranet"]["sig"] else "N",
                     dd["pranet"]["delta"], dd["pranet"]["ci_lo"], dd["pranet"]["ci_hi"], "Y" if dd["pranet"]["sig"] else "N",
                     dd["aemmamba_official"]["delta"], dd["aemmamba_official"]["ci_lo"], dd["aemmamba_official"]["ci_hi"], "Y" if dd["aemmamba_official"]["sig"] else "N",
                     fa["wli_point"], fa["nbi_point"], "Y" if fa["sig"] else "N",
                     ea["delta"], ea["ci_lo"], ea["ci_hi"], "Y" if ea["sig"] else "N"))
    L.append("")

    for ok, viol, name in [(a_ok, a_v, "(a)"), (b_ok, b_v, "(b)"), (c_ok, c_v, "(c)"), (d_ok, d_v, "(d)")]:
        if not ok:
            L.append(f"## 翻转项 {name}")
            L.append("")
            for line in viol:
                L.append(f"- {line}")
            L.append("")

    L.append("## no_caranet7 caveat（诚实披露）")
    L.append("")
    L.append("- 本分析 ensemble 部分只覆盖 **all8**。no_caranet7 的逐帧 dump 不存在（targetA 里靠读 7 模型 prob npy 实时算），")
    L.append("  本轮未单独做其 tag 阈值扰动。")
    L.append("- no_caranet7 在 **base thr** 的检测鲁棒性（Excess-AURC Δ=−0.0187 CI[−0.0496,0.0145] sig=False）已由 seam3 verdict 证，不退化。")
    L.append("- tag 扰动轴与 CaraNet 成员轴正交：all8 的 tag 稳健性间接支持 no_caranet7 在 tag 扰动下亦不翻。")
    L.append("- 若审稿人要求，读 7 模型 prob npy（~12GB，纯 CPU）重算逐帧 mean_pdice 约 20–40min 可补 no_caranet7 的全 thr 扫描。")
    L.append("")
    out_md.write_text("\n".join(L), encoding="utf-8")
    return overall


# ── sha256 trace ───────────────────────────────────────────────────────────────
def write_sha256(csv_path, verdict_path, out_path):
    lines = ["--- scripts ---",
             f"{hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()}  _handoff/seam3_tag_sensitivity.py",
             "--- products ---",
             f"{hashlib.sha256(csv_path.read_bytes()).hexdigest()}  {csv_path.name}",
             f"{hashlib.sha256(verdict_path.read_bytes()).hexdigest()}  {verdict_path.name}"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ── 主流程 ────────────────────────────────────────────────────────────────────
def run_one(tag_of, label, per_model_dice, ens_rows, gr, frame_lesion, writer):
    dd = paired_lesion_delta_dice(per_model_dice, gr, frame_lesion, tag_of)
    for m in LOADBEARING:
        v = dd[m]
        writer.writerow([label, "paired_delta_dice", m, "", "",
                         f"{v['delta']:.4f}", f"{v['ci_lo']:.4f}", f"{v['ci_hi']:.4f}",
                         v["sig"], v["n_lesion"]])
    det = ensemble_detection(ens_rows, gr, tag_of)
    for metric in ("failure_auroc", "excess_aurc", "aurc"):
        if metric not in det:
            continue
        v = det[metric]
        writer.writerow([label, metric, "ens_pdice_all8",
                         f"{v['wli_point']:.4f}", f"{v['nbi_point']:.4f}",
                         f"{v['delta']:.4f}", f"{v['ci_lo']:.4f}", f"{v['ci_hi']:.4f}",
                         v["sig"], v["n_shared"]])
    return {"delta_dice": dd, "ensemble": det}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "formal"], default="smoke")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    gr, gr_lesion = load_modality_manifest()
    ens_rows = load_ensemble_perframe()
    frame_lesion = gr_lesion  # manifest 的 lesion 最全（3433），单模型 ΔDice 用它
    per_model_dice = load_per_frame_dice()

    thrs = [BASE_THR] if args.stage == "smoke" else THRS
    csv_path = OUT / "tag_sensitivity.csv"
    results = {}  # label -> run_one 返回
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "metric", "model_or_ensemble", "wli", "nbi", "delta",
                    "ci_lo", "ci_hi", "sig", "n"])
        for thr in thrs:
            label = f"thr={thr}"
            results[label] = run_one(
                lambda g, t=thr: retag(g, t), label, per_model_dice, ens_rows, gr, frame_lesion, w)
        if args.stage == "formal":
            keep = {k: v for k, v in gr.items() if abs(v - BASE_THR) >= EXCLUDE_EPS}
            results["exclude_band"] = run_one(
                lambda g: retag(g, BASE_THR), "exclude_band", per_model_dice,
                ens_rows, keep, frame_lesion, w)

    if args.stage == "smoke":
        check_anchors(results["thr=0.738"])
        print("✓ smoke 对锚门 PASS（ΔDice×4 + all8 failure_auroc/excess_aurc 全复现 seam3/recount base 锚值）")
    else:
        verdict_path = OUT / "tag_sensitivity_verdict.md"
        overall = write_verdict(results, verdict_path)
        write_sha256(csv_path, verdict_path, OUT / "sha256_scripts.txt")
        print(f"✓ formal done → {csv_path}")
        print(f"  verdict → {verdict_path}")
        print(f"  判定：{'PASS' if overall else 'FAIL'}（详见 verdict.md 的 a/b/c/d + 翻转项）")


if __name__ == "__main__":
    main()
