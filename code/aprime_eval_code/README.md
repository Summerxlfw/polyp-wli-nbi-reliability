# paper8 A' — eval / analysis 代码包(WLI→NBI 可靠性稿)

本 bundle 含 paper8 A'(WLI→NBI 模态迁移可靠性)从 saved predictions 到论文 released CSV 的
**eval / analysis `.py` 代码链**,共 **25 个脚本**,跨两个 server repo:

- `polyp_uncertainty_lab/scripts/paper8_aprime_seam3/`(seam3 决定性实验,7)
- `polyp_uncertainty_lab/scripts/paper8_aprime_g1/`(G1 图件 + 分析层,11)
- `polyp_seg_repro/repro/`(formal_v1 eval + 枢纽 eval driver,2)
- `polyp_seg_repro/repro/paper8_aprime_g1/`(mechanism / boundary / color-probe 生产,5)

> 这是 **read-only 代码包**:仅含 `.py` reproducibility 代码,不含 checkpoint / `.npy` / raw predictions /
> 私有数据。所有论文 released CSV / figure 已封存,本 bundle **不重算、不重构脚本**。

## 环境

| 级别 | 含义 | 需要的 env |
|---|---|---|
| **L** | 轻量:纯 numpy / pandas / scipy / PIL / matplotlib(无 torch),读已封 CSV 重算指标 / 重绘图 | 任意 Python ≥3.9 + numpy/pandas/scipy/matplotlib/PIL |
| **H** | 重型:需 torch 做 forward(MC-Dropout / 跨模型 eval) | `polyp_base_v5`(torch 2.1 + mamba_ssm) |
| **X** | 断链:逻辑可读,但 import 了本 bundle 外的 server-only / 未打包依赖,**不可开箱执行** | 见下「断链声明」 |

逐脚本的级别见 `aprime_eval_code_manifest.md` §A。

## 断链声明(诚实红线)

下列 4 个脚本逻辑可读(MODEL_SELECT 8 模型清单 / load_piccolo 加载器 / 指标计算口径都完整),
但 `import` 了本 bundle 外的依赖,Mac / 评审端拿到后**不能直接跑**,只能审计代码逻辑:

- `polyp_seg_repro/repro/eval_driver_killgate.py`
- `polyp_seg_repro/repro/paper8_aprime_g1/color_probe_8models.py`
- `polyp_seg_repro/repro/paper8_aprime_g1/g1_mechanism_probe.py`
- `polyp_uncertainty_lab/scripts/paper8_aprime_seam3/seam3_mc_dropout_worker.py`

两处断链依赖:

1. **`harness4exp.core.{datasets,dense_eval}`** —— server-only 安装(`/home/xiat/harness4exp`),
   属私有 eval harness,非 A' eval 代码,未打包。
2. **`adapters.sota_adapters`** —— `polyp_seg_repro/repro/adapters/` 本地包(8 个 SOTA 模型 adapter
   代码,含模型定义/权重加载),体积大且非 A' 原创 eval 逻辑,未打包。

> 因此本 bundle 提供**审计级代码**(逻辑可读、指标口径可核),而非"一键复现"。
> 论文 released CSV 由 server 端 `polyp_base_v5` 完整 env + harness4exp + adapters 一次性产出;
> 本 bundle 让审稿人 / 未来研究者能逐行核对"从 prediction 到论文数字"的计算逻辑。

## PYTHONPATH / 运行注意

- `eval_driver_killgate.py` 在 `polyp_seg_repro/repro/` 根,被 `paper8_aprime_g1/` 下 3 个脚本
  `import`(它自带 `_REPRO_ROOT` sys.path 注入)。跨目录 import 时需把 `polyp_seg_repro/repro/`
  加入 `PYTHONPATH`。
- `g1_dataload.py` 是 `polyp_uncertainty_lab/scripts/paper8_aprime_g1/` 与 `paper8_aprime_seam3/`
  的共同数据加载 hub(读 PICCOLO manifest + recount CSV),同目录脚本互相 import 需相应
  `PYTHONPATH`。
- 运行任何脚本前,需先有对应的**已封输入 CSV**(per_frame / per_sample_extended / mechanism
  等),这些是上游产物,不在本 bundle(见 manifest §C)。

## 上游产物(本 bundle 不独立再生)

- `per_sample_extended_8models.csv`:无脚本直接 `to_csv` 写它;来自
  `eval_driver_killgate` 的 `per_sample_metrics.csv` 经 rename / aggregate,聚合步骤未留存为
  可打包 `.py`。本 bundle 提供 `eval_driver_killgate`(产 `per_sample_metrics.csv`)+
  `formal_v1_recount_cluster`(消费它做 paired-lesion bootstrap)两端,中间聚合链缺失。
- PICCOLO modality manifest / 63-lesion pairing / green-red split:见 manifest §C。

## 命名纠错记录

`to_server` handoff §2 写的生产脚本名 `g1_figures_mechanism.py` **不存在**(全仓 find 确认)。
实际是两个独立脚本,都已打包:

- `polyp_seg_repro/repro/paper8_aprime_g1/g1_mechanism_probe.py` → `mechanism_probe_summary.csv`
- `polyp_seg_repro/repro/paper8_aprime_g1/g1_boundary_decomp.py` → `mechanism_boundary_decomp.csv`

## 完整性校验

- 7 个 seam3 脚本 sha256 vs 本地 provenance 锚(`from_server_2026-06-29_paper8-aprime-seam3/sha256_scripts.txt`)
  **7/7 MATCH,零漂移** —— 详 manifest §B。
- 跨 repo 的 7 个脚本(`polyp_seg_repro`)server 端全 UNTRACKED,本地无历史锚,本次 sha256 为
  **首测基线 BASELINE-2026-06-30**,可供后续比对;**不宣称"完整性已验证"**(仅 seam3 是验证)。详 manifest §D。
- 全部 25 脚本 sha256 见同目录 `aprime_eval_code_sha256.txt`;14 个 seam3 product CSV 的
  sanity sha256 见 bundle 外附件 `sha256_products_sanity.txt`(供 Mac 端交叉核对已封产物)。
