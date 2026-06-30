# aprime_eval_code — manifest

> paper8 A'(WLI→NBI 可靠性稿)eval / analysis 代码包。生成于 2026-06-30(server xiat)。
> 共 **25 个 `.py`**,跨 `polyp_uncertainty_lab` + `polyp_seg_repro` 两 repo。
> 完整 sha256 见同目录 `aprime_eval_code_sha256.txt`;逐脚本 sha256 亦内联于 §A。

依赖分级:`L`=轻量(纯 numpy/pandas/scipy/PIL/matplotlib,无 torch,Mac 可直接跑)/ `H`=重型(需 torch + polyp_base_v5)/ `X`=断链(import bundle 外 server-only / 未打包依赖,逻辑可读不可开箱执行)。`L*`=本身轻量但运行时 subprocess 调重型脚本。

## §A 逐脚本清单(25)

| # | 相对路径 | 产出 / 作用 | 级别 | sha256 | 断链 / 依赖 |
|---|---|---|---|---|---|
| 1 | polyp_seg_repro/repro/eval_driver_killgate.py | 枢纽 eval driver → per_sample_metrics.csv / run_status.csv / config.json;MODEL_SELECT(8 模型)+ load_piccolo | X | 9dd9b8e2a732557a72f060df7451c8cd66c6de0564b4fb07ddada61b3cee5f8a | harness4exp.core.{datasets,dense_eval};被 #3/#4/#6/#21 import |
| 2 | polyp_seg_repro/repro/formal_v1_recount_cluster.py | → formal_v1_recount.csv / formal_v1_wli_baseline_ratio.csv / formal_v1_cluster_stats.md(paired-lesion bootstrap ΔDice+CI / entropy AURC / cluster) | L | 3f730c558c2b506c6db4259ed5bf97772c84fcf02ece157eccdbaab379d6e3d2 | numpy+matplotlib |
| 3 | polyp_seg_repro/repro/paper8_aprime_g1/color_probe_8models.py | → color_probe_8models_summary.csv(color probe 跨 8 模型) | X | f7551528f7fd54c4666807db64df06a1536e784715017ece3499ea9835750977 | adapters + harness4exp + eval_driver;torch |
| 4 | polyp_seg_repro/repro/paper8_aprime_g1/color_probe_resume.py | → color_probe_8models_summary.csv(续跑合并) | L* | 541a10e984d7d2c2ccb8bb46f024dc7401dc4e115fc54cd4e7c0c6451255d4bf | 纯 pandas;subprocess 调 #3(间接 X) |
| 5 | polyp_seg_repro/repro/paper8_aprime_g1/g1_boundary_decomp.py | → mechanism_boundary_decomp.csv(边界误差分解) | L | 1a57b8a2d6f044da709eaada28b3c78ce582e9bc3df5b0f01854b809177aaedb | PIL+scipy+numpy |
| 6 | polyp_seg_repro/repro/paper8_aprime_g1/g1_mechanism_probe.py | → mechanism_probe_summary.csv(mechanism probe) | X | 1ec76da77993af38f7314dc081ff279d5c31121e0ef3a00aef6fde653cf6a6ff | adapters + harness4exp + eval_driver;torch |
| 7 | polyp_seg_repro/repro/paper8_aprime_g1/pixel_confusion_8models.py | → boundary_decomp_8models.csv + global_hard_confusion_8models.csv | L | 8c46f79cca2f74abb674743ff2f631e8aa26ad68fc4f2d03c4b7a2fa564ace4d | PIL+scipy+numpy |
| 8 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/derive_failure_anatomy_stats.py | 派生 failure anatomy stats(消费 recount) | L | f49a5b2948261174163915499efbdd333ecde336365fc904af88d2de9d143df4 | g1_dataload(#9,包内)+pandas |
| 9 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/g1_dataload.py | PICCOLO manifest + recount 加载 hub | L | 84e38031ea81a6c74a2f51e3e574a0284b9a66bae69d6683d4f3b64b0f65bb28 | numpy+pandas;被 g1/seam3 多脚本依赖(包内) |
| 10 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/g1_fig1_paired_lesion.py | Fig1 paired Δdice/ΔECE forest | L | ea415fb08ff9946f5fa1b0db84f83800a28748103eef70f28e16ac486190a7a4 | matplotlib+numpy+#9 |
| 11 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/g1_fig2_silent_failure.py | Fig2 silent-failure | L | 2f4950f643610f8d37494681c558c68e78047f1c23932d4d0832f499e3da764e | matplotlib+numpy+#9 |
| 12 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/g1_fig3_boundary_blindspot.py | Fig3 boundary blindspot | L | fcaa4694dca668d1cb4e4d6eadaefa2d62e61308f588efa93a89d668d718ef7f | matplotlib+numpy+#9 |
| 13 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/g1_fig4_qual_cases.py | Fig4 定性案例 + → qual_case_manifest.csv | L | 476d0a793d3867b4e16b47a98f61e7e80ee83ba4056ab84f9f0ff683c1f5a356 | matplotlib+PIL+numpy+pandas+#9 |
| 14 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/g1_figure_manifest.py | → figure_manifest.csv | L | 5cc427f3e26b7706eb4ef6eed70f783aea1c108b5328f887a780e319adf09b07 | 纯标准库 |
| 15 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/g1_probe_verdict.py | 读 mechanism_probe/boundary_decomp 出 verdict | L | d97ba3cbeaff2b54dfd74f9030917dab1e24d22b2d2f8899521d03a4b69cccaa | numpy+pandas |
| 16 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/g1_recount_check.py | → figure_recount_check.csv | L | 4b53e604df4f5fe55339bcdc882a392039db7087c8f43fcbf8d24f5392f8f56a | #9 + #10-13 + numpy+pandas |
| 17 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/g1_save_fig.py | 图件保存 util | L | ed4130e00af4e8da1cb2b26d27d8d0c6ec6eaca262aa7a17a35c13a78b325038 | matplotlib |
| 18 | polyp_uncertainty_lab/scripts/paper8_aprime_g1/silent_zone_association.py | → silent_zone_attribution_association.csv + silent_zone_color_recovery.csv | L | 2b9659803f033ce8ef17237e030cba52df38d1859b9ae13becf379362cd16b020 | PIL+scipy+numpy+pandas |
| 19 | polyp_uncertainty_lab/scripts/paper8_aprime_seam3/seam3_core.py | 指标+CI(paired bootstrap / failure-AUROC) | L | 3f7641098b3a6a26e30d486dbb3e151d47d53c0b2d1b6bfa587b1d760f98536e | #9+numpy;★锚 MATCH |
| 20 | polyp_uncertainty_lab/scripts/paper8_aprime_seam3/seam3_excess_aurc.py | Excess-AURC | L | 95b629eb11b9fc17e90f692601e7af32a577bc7d5f03458de296b75e35071bb7 | #19+#22+#9;★锚 MATCH |
| 21 | polyp_uncertainty_lab/scripts/paper8_aprime_seam3/seam3_mc_dropout_worker.py | MC-Dropout target B worker(forward) | X | 015370be8128df60430b2c42c80a488e3fa65ee90bdbeb380d623a56b5b6d192 | adapters+harness4exp+#1;torch;★锚 MATCH |
| 22 | polyp_uncertainty_lab/scripts/paper8_aprime_seam3/seam3_run_targetA.py | targetA 主 runner(--stage smoke/sanity/formal) | L | 26b9ab6a8dbcc401ae7e6dcb0837c4936c86f9643f7d3c8ef513c259e21ec32e | #19+#9;★锚 MATCH |
| 23 | polyp_uncertainty_lab/scripts/paper8_aprime_seam3/seam3_run_targetB.py | targetB(MC-Dropout)runner | L | 9d20c4507281d9b043e8f48e7bfd0a5b073c76211a2a8eb63119ae7cc1ea93c0 | #19+#24+#9;★锚 MATCH |
| 24 | polyp_uncertainty_lab/scripts/paper8_aprime_seam3/seam3_silent_failure.py | silent-failure 指标 | L | 09823387316dd6cc4b3969416b33a46252939cb7c1b2a820a580b79aa4a4a375 | #19+#22+#9;★锚 MATCH |
| 25 | polyp_uncertainty_lab/scripts/paper8_aprime_seam3/seam3_verdict.py | → seam3_verdict.md | L | 6d8a994607ec15f03f029ed1b0347fe5783774557134dc729729e35e06b39394 | pandas;★锚 MATCH |

## §B 7 seam3 脚本 sha256 vs 本地 provenance 锚(7/7 MATCH)

锚源:`from_server_2026-06-29_paper8-aprime-seam3/sha256_scripts.txt`(本地已封)。

| 脚本 | 锚 sha256 | 现 sha256 | 结果 |
|---|---|---|---|
| seam3_core | 3f7641098b3a6a26e30d486dbb3e151d47d53c0b2d1b6bfa587b1d760f98536e | 3f7641098b3a6a26e30d486dbb3e151d47d53c0b2d1b6bfa587b1d760f98536e | MATCH |
| seam3_excess_aurc | 95b629eb11b9fc17e90f692601e7af32a577bc7d5f03458de296b75e35071bb7 | 95b629eb11b9fc17e90f692601e7af32a577bc7d5f03458de296b75e35071bb7 | MATCH |
| seam3_mc_dropout_worker | 015370be8128df60430b2c42c80a488e3fa65ee90bdbeb380d623a56b5b6d192 | 015370be8128df60430b2c42c80a488e3fa65ee90bdbeb380d623a56b5b6d192 | MATCH |
| seam3_run_targetA | 26b9ab6a8dbcc401ae7e6dcb0837c4936c86f9643f7d3c8ef513c259e21ec32e | 26b9ab6a8dbcc401ae7e6dcb0837c4936c86f9643f7d3c8ef513c259e21ec32e | MATCH |
| seam3_run_targetB | 9d20c4507281d9b043e8f48e7bfd0a5b073c76211a2a8eb63119ae7cc1ea93c0 | 9d20c4507281d9b043e8f48e7bfd0a5b073c76211a2a8eb63119ae7cc1ea93c0 | MATCH |
| seam3_silent_failure | 09823387316dd6cc4b3969416b33a46252939cb7c1b2a820a580b79aa4a4a375 | 09823387316dd6cc4b3969416b33a46252939cb7c1b2a820a580b79aa4a4a375 | MATCH |
| seam3_verdict | 6d8a994607ec15f03f029ed1b0347fe5783774557134dc729729e35e06b39394 | 6d8a994607ec15f03f029ed1b0347fe5783774557134dc729729e35e06b39394 | MATCH |

**结论:7/7 MATCH,零漂移** —— released CSV 对应的 seam3 脚本版本与本地锚完全一致。

## §C 上游产物 / 未定位缺口(诚实暴露,不静默)

下列 to_server §2 列出的 CSV / manifest,**生产脚本不在本 bundle**(不在任一 server repo,或属上游产物):

- **`per_sample_extended_8models.csv`** — UPSTREAM ARTIFACT。3 个脚本(color_probe_resume / g1_mechanism_probe 等)只 `read_csv` 读它,无脚本 `to_csv` 写它。上游 = `eval_driver_killgate` 产的 `per_sample_metrics.csv`(字段布局不同)经未文档化 rename / aggregate,聚合步骤未留存为可打包 `.py`。本 bundle 提供两端(eval_driver 产 metrics + formal_v1_recount_cluster 消费),中间聚合链缺失。
- **`piccolo_modality_manifest.csv`** — 上游数据预处理产物(`data/piccolo_release0.1/`),记录 WLI/NBI modality tag(G_over_R 阈值判),不在 A' 脚本链;A' 脚本只读它。
- **63-lesion pairing** — 无独立 manifest 文件;pairing 逻辑(lesion_id bootstrap)内嵌 `formal_v1_recount_cluster.py`(已打包,#2)。
- **PICCOLO green/red split** — 无独立文件;即 `piccolo_modality_manifest.csv` 的 `G_over_R` 派生列。

## §D 跨 repo 7 脚本 sha256 首测基线声明

`polyp_seg_repro` 的 7 个脚本(#1-7)在 server 端 git 全 UNTRACKED(`polyp_seg_repro` 是独立 repo,但这 7 个 `??`),本地无历史 sha256 锚。因此:

- 本次记录的 sha256 为**首测基线 BASELINE-2026-06-30**,可供后续比对。
- **不宣称"完整性已验证"** —— 与 seam3(对锚验证 7/7 MATCH)是两件事,不可混为一谈。
- 7 脚本全 `python -m py_compile` 通过(语法干净,见打包日志)。

## §E 范围外但相关的脚本(未打,留 audit trail)

- **`scripts/paper8_method_pilot/`**(8 `.py` + 1 `.sh`,detect / recover / omission-aware readout pilot,2026-06-29~30)—— A' 方法线延伸,但 to_server §2 released CSV 清单不含其产物,本次未打。如稿件 DAS 后续承诺 detect/recover 方法代码,可补打。
- **`seam3_tag_sensitivity.py`** —— 已在本地 release_bundle,to_server 明确"不用再拉"。
- **顶层 `paper8_cf_*` / `paper8_component_f_*` / `paper8_stage_*` 等** —— paper8 主线(CF refinement / component F distill),非 A'(WLI→NBI)线,不在本 bundle 范围。

## §F 断链依赖总览

| 断链依赖 | 位置 | 影响脚本 |
|---|---|---|
| `harness4exp.core.{datasets,dense_eval}` | server-only `/home/xiat/harness4exp`(私有 eval harness,未打包) | #1 eval_driver_killgate / #3 color_probe_8models / #6 g1_mechanism_probe / #21 seam3_mc_dropout_worker |
| `adapters.sota_adapters` | `polyp_seg_repro/repro/adapters/`(8 模型 adapter,体积大未打包) | #3 / #6 / #21 |
| `eval_driver_killgate`(已打包 #1,需 `repro/` 在 PYTHONPATH) | `polyp_seg_repro/repro/` | #3 / #4 / #6 / #21 import 它 |

> 这 4 个 X 级脚本逻辑完整可审计(MODEL_SELECT 8 模型清单 / load_piccolo / 指标口径 / fast_seg_metrics 调用全在代码内),但在缺 harness4exp + adapters 的环境不可执行。其余 21 个 L/L* 级脚本 Mac 端装 numpy/pandas/scipy/matplotlib/PIL + 已封输入 CSV 即可重算指标 / 重绘图。
