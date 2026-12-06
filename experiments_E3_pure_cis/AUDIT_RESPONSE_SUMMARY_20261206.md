# A2R-E3c / LOBO 独立复审最终整改回复与双口径全 6 折汇总报告（2026-12-06）

本报告面向独立复审智能体，系统汇总针对 `2026-12-04` 独立复审报告中全部已确认代码/公式缺陷、口径边界质疑、可审计产物缺失及去 `scVI` 验真要求的闭环整改结果。

> **版本与数据隔离声明**：本报告中的所有实验结果均基于修复后最新代码在**全新独立 `run_id` 目录**下重新运行生成，**未修改或覆盖任何历史旧结果**（如 2026-11-28 旧随机切分与 2026-11-30 旧六折结果）。

---

## 一、代码版本追溯与回归测试验证

- **Git 仓库**：`https://github.com/ssongsong122/A2R_E3C.git`（分支 `main`）
- **三次核心提交**：
  1. `c9e4397`：修复独立复审确认的全部指标/模型/口径/文档缺陷（`N01`–`N06`、`F04`–`F11`、`F15`），新增 `test_audit_regressions.py` 与 `CHANGELOG_AUDIT_FIXES_20261204.md`。
  2. `a921877`：新增 `--export-audit-artifacts`（全套可审计落盘）、`--rna-source counts`（原始计数 `CP10K + log1p` 对照）、`--split-scheme within_batch_new_cells`（同批次 80/10/10 留新细胞）、`--split-seed`（划分与训练种子解耦）、`--shuffle-train-pairing {none,global,within_batch}`（训练集配对打乱负对照）及 `train_gene_mean_baseline`（训练集基因均值常数基线）。
  3. `86ab991`：零精度损失性能优化（纯 NumPy 向量化 `evaluate_all_metrics`、跳过验证轮多余 Spearman 秩计算、选模权重常驻 CPU RAM、HDF5 连续切片与可选 `--host-cache-dir` 宿主缓存）。
- **验证状态**：
  - `experiments_E3_pure_cis/` 全部 13 个 `.py` 文件 `py_compile` 全部通过；
  - 单元测试 `test_audit_regressions` + `test_lobo` + `test_rebuild_consensus` 共 **34 项**（本地无 GPU 环境 32 项通过、2 项跳过；GPU 服务器端端到端测试亦已通过）；
  - 向量化 `evaluate_all_metrics` 与原版 Pandas 参照实现在 1,877 基因 × 92 候选（~17.3 万边）上逐指标差异 `< 1e-12`（`top_macro_precision` 差异 `0.00e+00`，`full_spearman_mean` 差异 `4.34e-19`）。

---

## 二、已修复缺陷逐条闭环清单

| 编号 | 所在文件 | 修复摘要 | 对应回归测试 |
|---|---|---|---|
| **N01** | `export_peak_gene_tables.py` | 取消按原索引重排，用布尔列过滤有效参照边，严格保持模型得分降序 | `test_N01_strong_ref_preserves_model_ranking_and_row_order_invariance` |
| **N02** | `export_peak_gene_tables.py` | Top-K 仅取有限预测且保持固定分母 `min(top_k, n_cand)`，全 `NaN` 归零 | `test_N02_top_k_excludes_nan_predictions_and_keeps_fixed_denom` |
| **N03** | `evaluate_filtered_dynamic_k.py` | 二分类 AUPRC 按唯一阈值合并 ties，与 `sklearn.metrics.average_precision_score` 等价 | `test_N03_binary_auprc_tie_handling_and_sklearn_equivalence` |
| **N04** | `e3_trainer.py`, `run_lobo_validation.py` | 更名为 `val_cis_rank_proxy`；Stage 2 逐轮置 `None`，不再复制常数 | `test_N04_stage1_proxy_metric_naming_and_no_stage2_constant_copy` |
| **F04/F07/F09** | `run_lobo_validation.py` | 移除报告中硬编码历史旧数字；显式披露 `0_2kb` / `2_20kb` 小候选 Top-30 饱和边界、共享参数与动态 `K` 口径 | `test_F04_lobo_report_no_hardcoded_historical_constants` |
| **F05** | `common_e3.py`, `e3_model.py`, `test_e3.py` | `compute_exact_local_deletion_sparse` 改用裁剪前 `local_logit_raw` 按真实两层 `[-20, 20]` 截断重算 | `test_F05_exact_two_stage_deletion_saturation_formula_and_ast` |
| **F06** | `common_e3.py` | `evaluate_all_metrics` 仅允许有限预测参与 NDCG，并输出 `finite_pred_fraction` 与 `frac_genes_candidates_le_topk` | `test_F06_ndcg_all_nan_predictions_returns_zero` |
| **F10** | `run_lobo_validation.py` | 距离区间严格互斥：`[0, 2000]`、`(2000, 20000]`、`(20000, +inf)`，消除 `distance=20000` 重复计数 | `test_F10_distance_bins_no_20000_overlap_and_counts_match_all` |
| **F11** | `run_lobo_validation.py` | `--resume-dir` 指纹校验覆盖数据、超参、划分模式、RNA 来源与 5 个核心源码 SHA-256 | `test_F11_resume_fingerprint_validates_all_dimensions` |
| **F15** | `run_lobo_validation.py` | `plot_lobo_summary` 支持负 `Gene Pearson` 自动下扩纵轴并绘制 `y=0` 参考线 | `test_F15_plot_lobo_summary_preserves_negative_pearson` |
| **N05/N06** | `export_e3_umap.py`, `README.md` | 修正 UMAP 回顾性参考投射表述与 GPU Spearman 实测提速口径（`~14×`） | 文档审查核验 |

---

## 三、双口径全 6 折 LOBO 正式主结果（`leave_one_val_batch` + `SnapATAC2`）

两套全 6 折实验均在 6 批次共识峰数据集（70,093 细胞：`AK01`, `AK04`, `AK06`, `SCC01`, `SCC04`, `SCC06`）上运行，采用**最严格双整批留出**：每折留出 1 整批为测试集、留出另 1 整批为验证集，仅用其余 4 批训练并重算全部统计量；金标准均由测试集真实 `SnapATAC2` 计算。

- **套 1（`scvi_normalized` 6 折）**：`runs/LOBO_6fold_v2_scvi_lovb/lobo_20261204_093121_587952_UTC`（6/6 折完成）
- **套 2（原始 `counts` 6 折，`CP10K + log1p`，完全零 scVI）**：`runs/LOBO_6fold_v2_raw_counts_lovb/lobo_20261204_102823_097405_UTC`（6/6 折完成）

### 3.1 盲测基因表达重构（6 折 Mean ± SD，含均值基线对照）

| 口径 | 模型 | Test MSE | Test Gene Pearson (`r`) | Test Gene Spearman | Test Cell Pearson (`r`) |
|---|---|---:|---:|---:|---:|
| **`scvi_normalized` 6 折** | `stage1`（纯顺式，零 PeakVI） | `0.0914 ± 0.0232` | `0.1717 ± 0.0349` | `0.1483` | `0.6355 ± 0.0602` |
| | **`e3c`**（顺式 + PeakVI） | **`0.0396 ± 0.0138`** | **`0.6996 ± 0.0405`** | **`0.6096`** | **`0.8639 ± 0.0441`** |
| | `global_only`（纯 PeakVI） | `0.0390 ± 0.0140` | `0.7022 ± 0.0417` | `0.6080` | `0.8633 ± 0.0442` |
| | `train_gene_mean_baseline` | `0.0977 ± 0.0199` | `NaN`（常数预测） | `NaN` | `0.5980 ± 0.0426` |
| **原始 `counts` 6 折**<br>(`CP10K+log1p`，零 scVI) | `stage1`（纯顺式，零 PeakVI） | `0.1507 ± 0.0304` | `0.0925 ± 0.0213` | `0.0874` | `0.3928 ± 0.0683` |
| | **`e3c`**（顺式 + PeakVI） | **`0.1163 ± 0.0212`** | **`0.2743 ± 0.0412`** | **`0.1751`** | **`0.5849 ± 0.0551`** |
| | `global_only`（纯 PeakVI） | `0.1161 ± 0.0215` | `0.2755 ± 0.0413` | `0.1738` | `0.5838 ± 0.0546` |
| | `train_gene_mean_baseline` | `0.1548 ± 0.0269` | `NaN`（常数预测） | `NaN` | `0.3580 ± 0.0499` |

#### 逐折表达重构明细（Test Batch）

| Fold | Test / Val Batch | Train / Val / Test Cells | `scvi` (`S1` / `E3c` / `Global` Gene `r`) | 原始 `counts` (`S1` / `E3c` / `Global` Gene `r`) |
|---:|---|---|---|---|
| 0 | `AK01` / `AK04` | 46,342 / 12,110 / 11,641 | `0.1411` / `0.6502` / `0.6440` | `0.0814` / `0.2914` / `0.2943` |
| 1 | `AK04` / `AK06` | 45,745 / 12,238 / 12,110 | `0.1753` / `0.7059` / `0.7140` | `0.0835` / `0.2860` / `0.2921` |
| 2 | `AK06` / `SCC01` | 48,487 / 9,368 / 12,238 | `0.2200` / `0.7354` / `0.7373` | `0.1236` / `0.2867` / `0.2860` |
| 3 | `SCC01` / `SCC04` | 47,772 / 12,953 / 9,368 | `0.1438` / `0.7090` / `0.7095` | `0.0855` / `0.3082` / `0.3066` |
| 4 | `SCC04` / `SCC06` | 45,357 / 11,783 / 12,953 | `0.1433` / `0.6519` / `0.6603` | `0.0674` / `0.1924` / `0.1932` |
| 5 | `SCC06` / `AK01` | 46,669 / 11,641 / 11,783 | `0.2067` / `0.7451` / `0.7482` | `0.1133` / `0.2812` / `0.2808` |

### 3.2 顺式 Peak-Gene 选峰主表（6 折 Mean ± SD，全候选 `all` 与远端 `20_250kb`）

#### A. 原始 `counts (CP10K+log1p)` 6 折（完全剥离 scVI）

| 区间 | 方法 | Ref Micro P@K | Ref Macro P@K | Top-30 Macro | Full Spearman | NDCG@30 | 方向一致率 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`all`** | `e3c_gpu_pred_cor` | **`74.45 ± 3.80%`** | `62.46 ± 6.28%` | `59.96 ± 3.94%` | `0.3825` | `0.7048` | **`64.56%`** |
| **`all`** | **`e3c_exact_local_deletion`** | `72.12 ± 4.45%` | **`64.38 ± 6.38%`** | **`60.22 ± 4.86%`** | **`0.3945`** | **`0.7186`** | `61.50%` |
| **`all`** | `global_only_gpu_pred_cor` | `73.95 ± 3.10%` | `61.64 ± 3.95%` | `59.31 ± 4.10%` | `0.3710` | `0.6947` | `63.50%` |
| **`all`** | `stage1_native_cis`（零 PeakVI） | **`66.90 ± 2.61%`** | `60.15 ± 4.31%` | `54.41 ± 2.61%` | `0.2584` | `0.6757` | `61.50%` |
| **`all`** | `train_real_rna_ceiling` | `70.31 ± 4.09%` | `62.58 ± 3.91%` | `57.67 ± 3.18%` | `0.3173` | `0.6995` | `63.61%` |
| **`all`** | `distance_baseline` | `25.66 ± 4.43%` | `21.48 ± 3.37%` | `43.77 ± 0.85%` | `0.1083` | `0.5245` | — |
| **`20_250kb`** | `e3c_gpu_pred_cor` | `73.27 ± 5.60%` | `62.25 ± 7.25%` | `60.28 ± 3.82%` | `0.3560` | `0.6922` | **`63.77%`** |
| **`20_250kb`** | **`e3c_exact_local_deletion`** | `69.46 ± 6.62%` | `61.70 ± 8.23%` | **`60.36 ± 4.84%`** | **`0.3667`** | **`0.7023`** | `60.65%` |
| **`20_250kb`** | `global_only_gpu_pred_cor` | **`73.42 ± 4.87%`** | **`62.66 ± 5.23%`** | `59.90 ± 3.89%` | `0.3473` | `0.6862` | `62.70%` |
| **`20_250kb`** | `stage1_native_cis`（零 PeakVI） | **`63.85 ± 3.54%`** | `56.86 ± 4.60%` | `54.29 ± 2.15%` | `0.2266` | `0.6543` | `60.65%` |
| **`20_250kb`** | `train_real_rna_ceiling` | `67.87 ± 5.24%` | `59.60 ± 4.43%` | `57.73 ± 2.77%` | `0.2871` | `0.6814` | `62.75%` |
| **`20_250kb`** | `distance_baseline` | `12.67 ± 5.68%` | `8.35 ± 3.12%` | `44.32 ± 0.59%` | `0.0616` | `0.4695` | — |

#### B. `scvi_normalized` 6 折

| 区间 | 方法 | Ref Micro P@K | Ref Macro P@K | Top-30 Macro | Full Spearman | NDCG@30 | 方向一致率 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`all`** | `e3c_gpu_pred_cor` | `82.55 ± 2.40%` | `76.34 ± 4.48%` | `70.93 ± 2.96%` | `0.5815` | `0.8602` | `80.41%` |
| **`all`** | `global_only_gpu_pred_cor` | **`84.47 ± 0.54%`** | **`79.30 ± 1.49%`** | **`72.49 ± 2.92%`** | **`0.6137`** | **`0.8736`** | **`81.87%`** |
| **`all`** | `e3c_exact_local_deletion` | `66.18 ± 3.64%` | `59.61 ± 5.82%` | `62.89 ± 4.43%` | `0.4342` | `0.7902` | `69.08%` |
| **`all`** | `stage1_native_cis`（零 PeakVI） | `57.35 ± 5.24%` | `50.84 ± 4.46%` | `57.27 ± 4.17%` | `0.3070` | `0.7377` | `69.08%` |
| **`all`** | `train_real_rna_ceiling` | `60.71 ± 4.27%` | `53.32 ± 2.75%` | `58.45 ± 3.98%` | `0.3248` | `0.7485` | `72.34%` |
| **`all`** | `distance_baseline` | `19.12 ± 3.13%` | `15.04 ± 1.85%` | `41.34 ± 0.68%` | `0.0740` | `0.5278` | — |
| **`20_250kb`** | `e3c_gpu_pred_cor` | `82.14 ± 2.94%` | `76.54 ± 5.06%` | `71.11 ± 2.90%` | `0.5675` | `0.8559` | `79.97%` |
| **`20_250kb`** | `global_only_gpu_pred_cor` | **`84.13 ± 0.89%`** | **`79.24 ± 2.23%`** | **`72.65 ± 2.84%`** | **`0.6010`** | **`0.8690`** | **`81.50%`** |
| **`20_250kb`** | `e3c_exact_local_deletion` | `63.80 ± 4.10%` | `57.15 ± 6.63%` | `63.19 ± 4.42%` | `0.4140` | `0.7813` | `68.33%` |
| **`20_250kb`** | `stage1_native_cis`（零 PeakVI） | `54.87 ± 5.91%` | `48.45 ± 5.00%` | `57.85 ± 3.98%` | `0.2857` | `0.7284` | `68.33%` |
| **`20_250kb`** | `train_real_rna_ceiling` | `58.47 ± 5.26%` | `50.99 ± 3.82%` | `59.06 ± 3.60%` | `0.3037` | `0.7401` | `71.62%` |
| **`20_250kb`** | `distance_baseline` | `9.68 ± 3.67%` | `6.06 ± 2.07%` | `42.76 ± 0.52%` | `0.0367` | `0.4896` | — |

---

## 四、1 折补充对照与负对照结果（同批次新细胞 + 训练集批内配对打乱）

均收录于 `pilot_4runs_lightweight_summary.tar.gz`（均使用 `scvi_normalized` 与最新代码 `86ab991`）：

| 对照实验 | Test `E3c` Gene `r` / MSE | 均值基线 MSE | `all` `e3c_gpu_pred_cor` Micro / Macro / Sign | `all` `stage1_native_cis` Micro / Macro | `20_250kb` `e3c_gpu_pred_cor` Micro |
|---|---|---|---|---|---|
| **Fold 0 (`AK01`) 正常跨批** | `0.6502` / `0.0505` | `0.1169` | `85.14%` / `80.55%` / `77.81%` | `52.46%` / `47.27%` | `85.42%` |
| **`within_batch_new_cells`（同批 80/10/10）** | `0.7953` / `0.0249` | `0.0919` | `91.60%` / `88.40%` / `88.55%` | `81.87%` / `80.25%` | `91.65%` |
| **`shuffle-train-pairing within_batch`（负对照）** | **`0.0967`** / **`0.1089`** | `0.1169` | **`45.79%`** / **`36.70%`** / **`54.42%`** | **`22.45%`** / **`15.96%`** | **`48.49%`** |

---

## 五、科学边界与防过强宣称声明（诚实披露）

1. **表达重构主要由全局细胞状态（`PeakVI`）驱动**：无论在 `scvi_normalized`（`0.6996 vs 0.7022`）还是原始 `counts`（`0.2743 vs 0.2755`）全 6 折上，`E3c` 与 `Global-Only` 的基因表达相关性基本持平，不能把高表达重构归功于纯顺式局部分支；同时 `scvi_normalized` 的跨细胞去噪平滑显著抬升了表达相关性的绝对值（`0.274 → 0.700`）。
2. **`E3c` 局部顺式机制的真实优势在原始 `counts` 下最为清晰**：在高度平滑的 `scvi_normalized` 上，`global_only_gpu_pred_cor`（`84.47%`）在 6 折均值上略高于 `e3c_gpu_pred_cor`（`82.55%`）；但在完全无跨细胞平滑的原始 `counts` 6 折上，`e3c_gpu_pred_cor`（`74.45%` / Macro `62.46%` / NDCG `0.7048`）反超 `global_only`（`73.95%` / `61.64%` / `0.6947`），且局部顺式删边归因 `e3c_exact_local_deletion` 取得全场最高的 Macro P@K（`64.38%`）、NDCG（`0.7186`）、Full Spearman（`0.3945`）和 Top-30（`60.22%`）。零 PeakVI 的 `stage1_native_cis` 亦在 `counts` 远端 `20_250kb` 稳达 `63.85 ± 3.54%`（5 倍于距离基线 `12.67%`）。
3. **打乱负对照 `shuffle_wb` 揭示了 `*_gpu_pred_cor` 的经验零基线**：批内配对打乱使表达预测暴跌 85%（`0.6502 → 0.0967`）、`stage1_native_cis` 暴跌至 `22.45%`、所有方法的方向一致率跌回接近 50% 抛硬币水平（`52.9%–56.2%`），确证流程无细胞级数据泄露；但因批内打乱保留了样本/病种均值差异且 `|Spearman(ATAC_peak, f(ATAC))|` 天然受 ATAC 峰开放度与共开放结构影响，`*_gpu_pred_cor` 在负对照中存在 `~45–50%` 的经验零基线。相对该经验零基线，真实训练仍带来 **+39.35 pp（Micro）/ +43.85 pp（Macro）/ +23.4 pp（方向一致率）** 的净增益。
4. **小候选距离区间与常数均值基线披露**：`0_2kb` 与 `2_20kb` 每基因候选数均小于 `top_k=30`，其 `Top-30` 存在天然饱和，不作为排序区分度主证据；`train_gene_mean_baseline` 的 `Gene Pearson` 严格为 `NaN`，但 `Cell Pearson` 可达 `0.358`（`counts`）/ `0.598`（`scvi`），故表达评估必须以 `Gene Pearson`、MSE 及相对均值基线的降幅（`-24.9%` / `-59.5%`）为主判据。

---

## 六、提交包清单与大产物抽检说明

### 6.1 本次轻量化最终复审包（`A2R_E3c_LOBO_final_audit_submission_20261206.zip`）

| 内容 | 说明 | 校验值（SHA-256） |
|---|---|---|
| `AUDIT_RESPONSE_SUMMARY_20261206.md` | 本汇总报告 | 随包附带 |
| `CHANGELOG_AUDIT_FIXES_20261204.md` | 缺陷修复与性能优化变更明细 | 随包附带 |
| `full_6fold_dual_summary.tar.gz` (`419,039 B`) | 双口径全 6 折全部报告、汇总表、逐折曲线/切分对比、元信息与图（61 个文件） | `c10ea07be10f3a9e044bb36db6f8146fefb81ebae16dbdb101816bc251647092` |
| `pilot_4runs_lightweight_summary.tar.gz` (`69,231 B`) | 4 组 1 折先导对照（含 `within_batch_new_cells` 与 `shuffle_wb` 负对照）及完整日志 | `d8d0523c135cfcfeeb8fed56f1190d4ec9cc1dd93c5d9d63c1e5a671b233c343` |
| `code_snapshot/` | 最新 `86ab991` 核心源码、回归测试与 `README.md` | 随包附带 |

### 6.2 服务器留存完整大产物（供独立复算抽检）

所有 6 折三模型 `best/final` 权重（`.pt`）、压缩预测矩阵（`fold_predictions_and_targets.npz`，含 `scvi` 运行内嵌的 `test_true_raw_counts_cp10k_log1p`）与全量边表（`fold_all_edges.csv.gz`）均完整留存于 GPU 服务器，且全部 SHA-256 已登记在各折 `fold_predictions_meta.json` 中：

- `/cloud/cloud-ssd1/A2R_E3C-main/experiments_E3_pure_cis/runs/LOBO_6fold_v2_scvi_lovb/lobo_20261204_093121_587952_UTC/`
- `/cloud/cloud-ssd1/A2R_E3C-main/experiments_E3_pure_cis/runs/LOBO_6fold_v2_raw_counts_lovb/lobo_20261204_102823_097405_UTC/`
- `/cloud/cloud-ssd1/A2R_E3C-main/experiments_E3_pure_cis/runs/LOBO_audit_pilot_{scvi,raw_counts,within_batch,shuffle_wb}/`

如需针对任意一折独立复算预测矩阵或权重，只需在服务器上按需打包对应单折目录（例如 `fold_00_AK01/`）即可：

```bash
cd /cloud/cloud-ssd1/A2R_E3C-main/experiments_E3_pure_cis
tar -czf spotcheck_fold0_raw_counts.tar.gz \
  runs/LOBO_6fold_v2_raw_counts_lovb/lobo_20261204_102823_097405_UTC/fold_00_AK01/
```
