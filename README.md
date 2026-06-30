# Reproducibility archive — Paired-Lesion WLI→NBI Reliability Assessment of Polyp Segmentation Models

This archive contains the derived analysis artifacts and figure/analysis code for the
paired-lesion WLI-to-NBI reliability assessment of eight WLI-trained polyp
segmentation checkpoints on the public PICCOLO dataset.

It lets a reader (a) re-derive every number reported in the paper from the
released CSVs and (b) re-render the data figures (Fig. 2, 3, 4, 5) from those CSVs.

## What is in this archive

```
data/         result CSVs (paired-lesion deltas, risk-coverage/AURC, ensemble-
              disagreement failure detection, MC-Dropout control, attribution
              anatomy, boundary calibration, color-probe, modality-tag sensitivity,
              and figure recount/manifest tables)
code/         (a) curated scripts that re-render the data figures and the tag-
              sensitivity analysis directly from the released CSVs (numpy + matplotlib);
              (b) aprime_eval_code/ — the full upstream eval/analysis pipeline
              (25 scripts across two repos) that produced the CSVs from saved model
              outputs, with per-script dependency grading in
              code/aprime_eval_code/aprime_eval_code_manifest.md
provenance/   checkpoint provenance (sha256 prefixes), run-status table,
              script checksums, tag-sensitivity verdict
SHA256SUMS.txt  SHA-256 of every file in this archive
```

## Key result files (number → file)

| Reported number | File |
|---|---|
| Paired ΔDice / ΔECE per model (CaraNet −0.490, MEGANet −0.238, …) | `data/formal_v1_recount.csv` |
| Entropy AURC per model (CaraNet 0.944, MEGANet 0.701, …) | `data/figure_recount_check.csv`, `data/aurc_risk_8models_piccolo_nbi.csv` |
| Ensemble failure-AUROC WLI→NBI (0.971→0.949), with/without CaraNet | `data/failure_detection_aurc_formal_all8.csv`, `data/failure_detection_aurc_formal_no_caranet7.csv` |
| Excess-AURC (difficulty-corrected) | `data/excess_aurc_degradation.csv` |
| Error-synchronization probe | `data/error_correlation_probe_formal_all8.csv` |
| MC-Dropout control (4 dropout-capable models) | `data/mc_perframe_*.csv`, `data/targetB_*.csv` |
| Attribution anatomy (FN-heavy under-segmentation) | `data/silent_zone_attribution_association.csv`, `data/boundary_decomp_8models.csv` |
| Boundary-band vs pixel ECE (8/8) | `data/formal_v1_recount.csv` (ece_boundary / ece_pixel rows) |
| Modality-tag threshold sensitivity (0.70–0.78 + exclude-band) | `data/tag_sensitivity.csv`, `provenance/tag_sensitivity_verdict.md` |
| Per-frame entropy + Dice (32k rows, all 8 models) | `data/per_sample_extended_8models.csv` |

## How to reproduce the data figures

```bash
python3 -m pip install numpy matplotlib
# from this archive root, with the CSV paths adjusted to data/:
python3 code/make_fig3_silent_failure.py      # risk-coverage / silent failure (Fig. 3)
python3 code/make_fig4_failure_detection.py    # ensemble + MC-Dropout detection (Fig. 4)
python3 code/make_data_figs_clean.py           # paired ΔDice forest + boundary ECE (Figs. 2, 5)
```

`make_fig3_silent_failure.py` re-computes the entropy-AURC for all eight models
from `per_sample_extended_8models.csv` and asserts they reproduce the recount
anchors to < 1e-3 before plotting, so a successful run is itself a numeric check.

(Scripts reference absolute paths from the original working tree; edit the `PS`/
input paths at the top of each script to point at `data/` in this archive.)

## Upstream evaluation/analysis pipeline (`code/aprime_eval_code/`)

For transparency and audit, `code/aprime_eval_code/` ships the **full upstream
pipeline of 25 Python scripts** that produced the released CSVs from saved model
outputs, preserving the original two-repository layout (`polyp_seg_repro/` and
`polyp_uncertainty_lab/`). Each script is graded for dependencies in
`aprime_eval_code/aprime_eval_code_manifest.md`:

- **21 scripts are runnable** on a plain `numpy + pandas + scipy + matplotlib +
  PIL` environment against the released CSVs (paired-lesion bootstrap, entropy
  risk-coverage/AURC, ensemble-disagreement failure-AUROC, Excess-AURC, silent-
  failure, boundary-band ECE, attribution, figure rendering, manifests, verdicts).
- **4 scripts are provided for inspection only and are NOT runnable out-of-box**
  (`eval_driver_killgate.py`, `color_probe_8models.py`, `g1_mechanism_probe.py`,
  `seam3_mc_dropout_worker.py`): they import a private server-side evaluation
  harness (`harness4exp.core.{datasets, dense_eval}`) and the eight-model inference
  adapters, which are large and not redistributed. Their logic — the model roster,
  PICCOLO loading, and metric definitions — is fully readable in-code, but
  re-executing them from raw probability maps requires that harness.
- The seven `paper8_aprime_seam3/` scripts were checksum-verified against the
  sealed provenance anchor (`provenance/sha256_scripts.txt` lineage): **7/7 match,
  zero drift**. The seven cross-repo `polyp_seg_repro/` scripts were untracked at
  packaging time, so their SHA-256 are recorded as a first baseline (2026-06-30),
  not as a verified-against-history integrity check.

One intermediate file, `data/per_sample_extended_8models.csv`, is an **upstream
artifact**: several scripts consume it but no packaged script regenerates it (its
aggregation from the eval driver's per-frame metrics was not preserved as a
script). The released numbers are still re-derivable from it and the other CSVs.

## What is NOT in this archive (and why)

- **PICCOLO source images and ground-truth masks.** PICCOLO is a public dataset
  (Sánchez-Peralta et al., 2020) available from its original distributors under
  its own license; this archive does not redistribute the source imagery. Obtain
  it from the original source and cite the dataset paper.
- **The private server-side evaluation harness and eight-model inference adapters**
  imported by the four inspection-only scripts above (`harness4exp`, model
  adapters). They are large and environment-specific; the released CSVs plus the
  21 runnable scripts already reproduce every reported number.
- **Full per-frame probability maps.** These are large and are archived separately
  under the same record; the compact per-frame CSVs needed to reproduce the
  reported statistics are included here.

## License

- Derived data (CSVs, manifests): CC BY 4.0.
- Code (figure / analysis scripts): MIT.
- PICCOLO source data is governed by its own original license and is not included.

## Citation

If you use this archive, please cite the paper and the PICCOLO dataset
(Sánchez-Peralta et al., Applied Sciences, 2020).
