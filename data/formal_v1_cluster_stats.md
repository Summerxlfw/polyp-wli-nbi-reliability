# formal-v1 cluster-aware 统计

## PICCOLO cluster 结构 (per model, 跨模型一致)
- PICCOLO-WLI: 76 lesion (帧/lesion 14-1120, mean 206 → 极不均, 帧当独立样本严重 inflate)
- PICCOLO-NBI: 63 lesion (帧/lesion 7-287, mean 132)
- lesion id = 文件名前 3 位 (001_VP1_frame0245 → 001), 从 manifest 可恢复

## per-model paired-lesion Δ (共有 lesion, 最干净受控) — dice / ece_pixel
| model | metric | paired_n | Δ_mean | 95% CI | sig |
|---|---|---|---|---|---|
| aemmamba_official | dice | 63 | 0.0057 | [-0.0441,0.0623] | no |
| aemmamba_official | ece_pixel | 63 | 0.0063 | [-0.0082,0.0235] | no |
| caranet | dice | 63 | -0.4900 | [-0.5814,-0.4017] | yes |
| caranet | ece_pixel | 63 | 0.1083 | [0.0749,0.1453] | yes |
| ctnet | dice | 63 | -0.0385 | [-0.0905,0.0115] | no |
| ctnet | ece_pixel | 63 | 0.0178 | [0.0038,0.0370] | yes |
| hsnet | dice | 63 | -0.0629 | [-0.1124,-0.0155] | yes |
| hsnet | ece_pixel | 63 | 0.0296 | [0.0148,0.0507] | yes |
| meganet | dice | 63 | -0.2379 | [-0.3101,-0.1717] | yes |
| meganet | ece_pixel | 63 | 0.0666 | [0.0402,0.0973] | yes |
| polyp_pvt | dice | 63 | -0.0533 | [-0.0979,-0.0098] | yes |
| polyp_pvt | ece_pixel | 63 | 0.0259 | [0.0121,0.0446] | yes |
| pranet | dice | 63 | -0.0239 | [-0.0694,0.0221] | no |
| pranet | ece_pixel | 63 | 0.0305 | [0.0151,0.0507] | yes |
| pranet_v2 | dice | 63 | -0.0562 | [-0.1006,-0.0162] | yes |
| pranet_v2 | ece_pixel | 63 | 0.0198 | [0.0062,0.0373] | yes |

## WLI 基线 vs NBI ECE 不成比例崩 + 边界盲区
- 7/7 模型 NBI ece_boundary > ece_pixel (边界带是校准盲区): **7/7**
- ColonDB(WLI external 基线) vs PICCOLO-NBI ECE ratio:
| model | ColonDB ECE | NBI ECE | NBI/ColonDB |
|---|---|---|---|
| aemmamba_official | 0.0303 | 0.0493 | 1.63× |
| caranet | 0.0371 | 0.1584 | 4.27× |
| ctnet | 0.0282 | 0.0464 | 1.65× |
| hsnet | 0.0434 | 0.0602 | 1.39× |
| meganet | 0.0368 | 0.1101 | 2.99× |
| polyp_pvt | 0.0301 | 0.0592 | 1.97× |
| pranet | 0.0331 | 0.0632 | 1.91× |

## 统计方法说明
- naive 帧级 bootstrap: 帧当独立样本 (inflate, 仅对照, 因帧/lesion 极不均).
- lesion-cluster bootstrap: lesion block resample (正确保守, 报 effective_cluster_n).
- paired-lesion Δ: 共有 lesion 的 (NBI_lesion_mean − WLI_lesion_mean), bootstrap (最干净受控).
- sig = 95% CI 不含 0.
