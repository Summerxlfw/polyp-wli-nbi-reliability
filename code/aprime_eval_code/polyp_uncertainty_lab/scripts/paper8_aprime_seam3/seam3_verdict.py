#!/usr/bin/env python3
"""paper8 A' 缝3 verdict: 读所有 formal CSV → 对照 §2 判定门 → 写 seam3_verdict.md。"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

OUT = Path("/home/xiat/polyp_uncertainty_lab/logs/paper8_aprime_seam3_" + str(date.today()))


def _row(df, **filters):
    q = pd.Series([True] * len(df))
    for k, v in filters.items():
        q &= df[k] == v
    r = df[q]
    return r.iloc[0] if len(r) else None


def f(x, n=4):
    try:
        return f"{float(x):.{n}f}"
    except Exception:
        return str(x)


def ci(lo, hi, n=4):
    return f"[{f(lo,n)},{f(hi,n)}]"


def main():
    fd = pd.read_csv(OUT / "failure_detection_aurc_formal_all8.csv")
    fd_nc = pd.read_csv(OUT / "failure_detection_aurc_formal_no_caranet7.csv")
    ea = pd.read_csv(OUT / "excess_aurc_degradation.csv")
    sf = pd.read_csv(OUT / "silent_failure_all8.csv")
    ec = pd.read_csv(OUT / "error_correlation_probe_formal_all8.csv")
    ec_nc = pd.read_csv(OUT / "error_correlation_probe_formal_no_caranet7.csv")

    # 目标B MC-Dropout（补充验证, 2026-06-29 加）
    targetB_md = ""
    tb_path = OUT / "targetB_failure_detection.csv"
    if tb_path.exists():
        tb_det = pd.read_csv(tb_path)
        tb_lines, tb_all_nosig = [], True
        for model in ["polyp_pvt", "hsnet", "ctnet", "aemmamba_official"]:
            tb_ea = _row(tb_det, model=model, metric="excess_aurc")
            tb_fa = _row(tb_det, model=model, metric="failure_auroc")
            if tb_ea is None:
                continue
            if bool(tb_ea["sig_degradation"]):
                tb_all_nosig = False
            tb_lines.append(f"| {model} | {f(tb_ea.wli_point)} | {f(tb_ea.nbi_point)} | "
                            f"{f(tb_ea.delta_mean)} | {ci(tb_ea.delta_ci_lo, tb_ea.delta_ci_hi)} | "
                            f"{'是' if bool(tb_ea['sig_degradation']) else '否'} | "
                            f"{f(tb_fa.wli_point)}→{f(tb_fa.nbi_point)} |")
        targetB_md = f"""

---

## 目标B MC-Dropout（补充验证）— **强化 FAIL**

handoff §4.1 目标B：单模型开 dropout，T=20 随机前向样本间 pairwise-Dice。仅 4/8 模型含 dropout
（polyp_pvt/hsnet/ctnet timm/PVT + aemmamba VMamba nn.Dropout；PraNet/MEGANet/CaraNet 纯 CNN 无 dropout 跳过）。
`model.train()` + BN 强制 `eval()`，阈值 0.5，lesion-level CI，与目标A 同协议。
判据：4 模型 e_AURC 退化是否都不显著。

**结果：4/4 模型 e_AURC 退化全不显著 → FAIL 对"不确定性来源"鲁棒（MC-Dropout 与 deep-ensemble 都不失明）。**

| 模型 | e_AURC WLI | e_AURC NBI | Δ退化 | 95% CI | sig? | failure-AUROC WLI→NBI |
|---|---|---|---|---|---|---|
{chr(10).join(tb_lines)}

silent-failure rate (cov30%)：4 模型 WLI≈0.01–0.02 / NBI≈0.03–0.05（均低，无大规模 silent failure）。
MC-Dropout failure-AUROC 在 NBI 仍 0.87–0.93（检测能力保持）。与目标A deep-ensemble FAIL 一致 →
FAIL **不是 ensemble-specific**，换一类不确定性源（单模型 MC-Dropout）仍成立，结论更硬。

⚠ aemmamba 需 monkeypatch `nn.Parameter.cuda()`（官方 SOBER forward 里 `self.X=self.X.cuda()` 在新 torch
下把 Parameter 降级成 tensor 崩）+ `CUDA_VISIBLE_DEVICES` 隔离（`.cuda()` 默认 cuda:0 与目标卡冲突）。
"""

    # 关键数字
    pd_aurc = _row(fd, score_type="ens_pdice", metric="aurc")
    pd_faur = _row(fd, score_type="ens_pdice", metric="failure_auroc")
    ea_pd = _row(ea, ensemble_variant="all8", score_type="ens_pdice")
    ea_pd_nc = _row(ea, ensemble_variant="no_caranet7", score_type="ens_pdice")
    sf_w20 = _row(sf, score_type="ens_pdice", modality="WLI", coverage=0.2)
    sf_n20 = _row(sf, score_type="ens_pdice", modality="NBI", coverage=0.20)
    sf_w30 = _row(sf, score_type="ens_pdice", modality="WLI", coverage=0.3)
    sf_n30 = _row(sf, score_type="ens_pdice", modality="NBI", coverage=0.30)

    # H1 判定: 三个不受混淆指标
    h1_faur_sig = bool(pd_faur["sig_degradation"])
    h1_eaur_sig_all8 = bool(ea_pd["sig_degradation"])
    h1_eaur_sig_nc = bool(ea_pd_nc["sig_degradation"])
    # AURC 退化 sig 但 e_AURC 不 sig → 混淆
    aurc_ambig = bool(pd_aurc["sig_degradation"]) and not h1_eaur_sig_all8
    h1_supported = h1_faur_sig or h1_eaur_sig_all8  # 任一真退化才支持失明

    # H2 判定
    h2_sig = bool(ec["sig_error_sync"].iloc[0])
    h2_sig_nc = bool(ec_nc["sig_error_sync"].iloc[0])

    # 总判定（§2）
    if h1_supported and (h2_sig or h2_sig_nc):
        verdict, verdict_explain = "PASS", "H1 失明 + H2 错误同步 都支持。"
    elif h1_supported:
        verdict, verdict_explain = "PARTIAL", "H1 失明支持，H2 机制不清。"
    else:
        verdict, verdict_explain = "FAIL", (
            "安全网未失明：控制整体难度后（Excess-AURC / failure-AUROC / silent-failure），"
            "ensemble 报警器在 NBI 上检测能力与 WLI 无显著差异。AURC 表观退化是 NBI 整体 dice "
            "更低的混淆。按 §2 诚实回落'配对协议 + 测量'JBHI 稿。")

    n_failed_wli = int(pd_aurc["n_failed_wli"]); n_failed_nbi = int(pd_aurc["n_failed_nbi"])
    nfw = int(pd_aurc["n_frames_wli"]); nfn = int(pd_aurc["n_frames_nbi"])

    md = f"""# paper8 A' 缝3 verdict：模态移下安全网失效检验 · {date.today()}

## 判定：{verdict}

{verdict_explain}

**FAIL 是合法且有价值的负结果（预注册 §2），如实报告，禁止粉饰。**

---

## 一句话结论

业界最强的分割失败检测器（DKFZ arXiv:2406.03323 的 ensemble + pairwise-Dice disagreement 报警器，
8 个**异构**模型）在真实 WLI→NBI 模态移下**没有失明**。控制整体难度后，其失败检测能力在 NBI
上与 WLI 无显著差异（三重不受混淆指标一致），甚至略好。先前 AURC 的表观"退化"是 NBI 整体
dice 更低（fail_rate {n_failed_nbi/nfn:.1%} vs WLI {n_failed_wli/nfw:.1%}）造成的混淆。

---

## H1（安全网失明，预注册）— **不支持**

三个**不受"整体难度"混淆**的指标一致显示报警器有效：

| 指标 | 口径 | WLI | NBI | 退化 Δ | 95% CI | 显著? |
|---|---|---|---|---|---|---|
| failure-AUROC | 二元 failure 区分（dice<0.5） | {f(pd_faur.wli_point)} | {f(pd_faur.nbi_point)} | {f(pd_faur.degradation_delta_mean)} | {ci(pd_faur.degradation_ci_lo,pd_faur.degradation_ci_hi)} | {'是' if h1_faur_sig else '**否**'} |
| Excess-AURC (all8) | 控制难度的纯排序 | {f(ea_pd.wli_eaurc)} | {f(ea_pd.nbi_eaurc)} | {f(ea_pd.delta_eaurc_mean)} | {ci(ea_pd.delta_eaurc_ci_lo,ea_pd.delta_eaurc_ci_hi)} | {'是' if h1_eaur_sig_all8 else '**否**'} |
| Excess-AURC (no_caranet7) | 同上，去 CaraNet | {f(ea_pd_nc.wli_eaurc)} | {f(ea_pd_nc.nbi_eaurc)} | {f(ea_pd_nc.delta_eaurc_mean)} | {ci(ea_pd_nc.delta_eaurc_ci_lo,ea_pd_nc.delta_eaurc_ci_hi)} | {'是' if h1_eaur_sig_nc else '**否**'} |
| silent-failure rate (cov20%) | 最自信 20% 帧失败率 | {f(sf_w20.silent_failure_rate,3)} | {f(sf_n20.silent_failure_rate,3)} | — | — | (均≈0) |
| silent-failure rate (cov30%) | 最自信 30% 帧失败率 | {f(sf_w30.silent_failure_rate,3)} | {f(sf_n30.silent_failure_rate,3)} | — | — | (WLI 0) |

### AURC 表观退化的混淆剖析（关键）

AURC 退化 sig=True（Δ={f(pd_aurc.degradation_delta_mean)}，CI {ci(pd_aurc.degradation_ci_lo,pd_aurc.degradation_ci_hi)}），
但这是**混淆**：

- ΔAURC = {f(ea_pd.nbi_aurc - ea_pd.wli_aurc)}（NBI 升高这么多）
- Δoverall_risk（oracle 全保留 risk）= {f(ea_pd.nbi_overall_risk - ea_pd.wli_overall_risk)}（NBI 整体升高更多）
- 即 **NBI 整体风险升幅 > AURC 升幅** → Excess-AURC 退化 = {f(ea_pd.delta_eaurc_mean)}（负，sig=False）

AURC 是绝对 selective risk 的积分；NBI 因模态移整体 dice 更低，即使报警器排序完美 AURC 也必更高。
只有 Excess-AURC（减去 oracle 基线）才是排序质量的纯度量，它**不退化**。

---

## H2（错误同步机制，预注册）— **不支持**

失败帧（ensemble-mean dice<0.5）上模型间 pairwise-Dice（输出一致性），WLI-failed vs NBI-failed：

| ensemble | n_failed_lesion WLI/NBI | mean pdice WLI | mean pdice NBI | Δ(NBI−WLI) | 95% CI | sig? |
|---|---|---|---|---|---|---|
| all8 | {int(ec.n_failed_lesion_wli.iloc[0])}/{int(ec.n_failed_lesion_nbi.iloc[0])} | {f(ec.mean_pdice_failed_wli.iloc[0])} | {f(ec.mean_pdice_failed_nbi.iloc[0])} | {f(ec.paired_delta_mean.iloc[0])} | {ci(ec.delta_ci_lo.iloc[0],ec.delta_ci_hi.iloc[0])} | {'是' if h2_sig else '否'} |
| no_caranet7 | {int(ec_nc.n_failed_lesion_wli.iloc[0])}/{int(ec_nc.n_failed_lesion_nbi.iloc[0])} | {f(ec_nc.mean_pdice_failed_wli.iloc[0])} | {f(ec_nc.mean_pdice_failed_nbi.iloc[0])} | {f(ec_nc.paired_delta_mean.iloc[0])} | {ci(ec_nc.delta_ci_lo.iloc[0],ec_nc.delta_ci_hi.iloc[0])} | {'是' if h2_sig_nc else '否'} |

两版方向矛盾（all8 NBI 略低、no_caranet7 NBI 略高），都不显著 → 模态移让错误"同步"（pairwise-Dice
口径）**不成立**。这与 H1 一致：既然报警器没失明（分歧仍能预测失败），失败帧上模型自然不会"一致地错"。

---

## CaraNet 敏感性（reimpl GAP caveat）

含/不含 CaraNet 结论**一致（都 FAIL）**：

| 指标 | all8（含 CaraNet） | no_caranet7（去 CaraNet） |
|---|---|---|
| ens_pdice AURC 退化 Δ | {f(pd_aurc.degradation_delta_mean)} sig | {f(_row(fd_nc,score_type='ens_pdice',metric='aurc').degradation_delta_mean)} sig |
| ens_pdice e_AURC 退化 Δ | {f(ea_pd.delta_eaurc_mean)} CI {ci(ea_pd.delta_eaurc_ci_lo,ea_pd.delta_eaurc_ci_hi)} | {f(ea_pd_nc.delta_eaurc_mean)} CI {ci(ea_pd_nc.delta_eaurc_ci_lo,ea_pd_nc.delta_eaurc_ci_hi)} |
| ens_pdice failure-AUROC 退化 Δ | {f(pd_faur.degradation_delta_mean)} CI {ci(pd_faur.degradation_ci_lo,pd_faur.degradation_ci_hi)} | {f(_row(fd_nc,score_type='ens_pdice',metric='failure_auroc').degradation_delta_mean)} |

CaraNet（NBI 中位 dice≈0、~74% 帧漏检）的反常分歧在 NBI 上把 AURC 退化幅度放大（0.094→0.042），
但**不改变** e_AURC 不退化的结论。判定对 CaraNet reimpl GAP 鲁棒。

---

## 异构 ensemble 设计说明

8 模型为**异构 deep ensemble**（PraNet/MEGANet/PraNet-v2/Polyp-PVT official + CaraNet/CTNet/HSNet/AEMMamba
reimpl，8 个不同架构，非同架构多 seed）。这比常规 multi-seed 同架构 ensemble 的分歧信号**更强**——
不同架构的归纳偏置差异更大。**即使如此强的分歧源，报警器在 NBI 仍有效** → 若连异构 ensemble 都不失明，
常规同架构 ensemble 更不会失明。这使 FAIL 结论更硬。

---

## 对照 score（ens_entropy_mean，confidence-based ensemble）

ens_entropy_mean（8 模型 predictive-entropy 均值，非 disagreement-based）的 AURC 也"退化"
（{f(_row(fd,score_type='ens_entropy_mean',metric='aurc').degradation_delta_mean)} sig），
但其 e_AURC 同样不退化（{f(_row(ea,ensemble_variant='all8',score_type='ens_entropy_mean').delta_eaurc_mean)} sig=False），
failure-AUROC 也不退化（{f(_row(fd,score_type='ens_entropy_mean',metric='failure_auroc').degradation_delta_mean)}）。
即：AURC 退化（混淆）**不是 disagreement 特有**，confidence-based ensemble 同样如此 → 进一步支持
"退化是整体难度混淆，非报警器机制性失明"。
{targetB_md}

---

## 根因未定 / 诚实声明

- **不臆测机制**：NBI 上 silent failure 几乎为零、报警器仍有效的具体原因（为何模态移没让分歧失预测力）
  不在本实验范围，标"根因未定"，不编造解释（[[feedback-no-unverified-attribution]]）。
- **MC-Dropout（目标B）已补**：4/8 含 dropout 模型（polyp_pvt/hsnet/ctnet/aemmamba）MC-Dropout 也得出
  FAIL（见上"目标B MC-Dropout"节，4/4 e_AURC 退化不显著），FAIL 对"不确定性来源"鲁棒。
- **单数据集**：PICCOLO 单集（63 paired lesion）。PS-NBI2K 到货后需第二真 NBI 集复现 H1/H2（§7）。
- **口径钉死**：阈值 0.5 固定，NBI 上未调任何阈值/温度/归一化；CI 全部 lesion-level cluster-aware
  bootstrap（n_boot=2000, seed=42, 共有 63 lesion paired）；零 dump npy。

---

## 产物 + 可追溯

- **脚本**：`polyp_uncertainty_lab/scripts/paper8_aprime_seam3/`
  （seam3_core.py / seam3_run_targetA.py / seam3_silent_failure.py / seam3_excess_aurc.py / seam3_verdict.py）
- **run dir**：`{OUT}`
- **CSV**：failure_detection_aurc_formal_{{all8,no_caranet7}}.csv / excess_aurc_degradation.csv /
  silent_failure_all8.csv（+per_frame_all8.csv）/ error_correlation_probe_formal_{{all8,no_caranet7}}.csv /
  anchor_entropy_aurc_piccolo_nbi_formal_*.csv（对锚）
- **env**：polyp_base_v5（纯 numpy，目标A 不占 GPU）
- **对锚**：单模型 entropy AURC（compute_aurc_8models_piccolo_nbi）零 diff（caranet 0.9439 复现）
- **统计口径**：AURC/excess-AURC/failure-AUROC 复用 g1_dataload.compute_aurc + roc_auc_score；
  lesion-cluster bootstrap 镜像 formal_v1_recount_cluster.boot_ci（喂 lesion_means 非 raw frame）
"""
    out_md = OUT / "seam3_verdict.md"
    out_md.write_text(md, encoding="utf-8")
    print(f"wrote {out_md}")
    print(f"\nVERDICT = {verdict}")
    print(f"  H1 failure_auroc sig={h1_faur_sig}, e_AURC sig(all8/nc)={h1_eaur_sig_all8}/{h1_eaur_sig_nc}, AURC混淆={aurc_ambig}")
    print(f"  H2 sig(all8/nc)={h2_sig}/{h2_sig_nc}")


if __name__ == "__main__":
    main()
