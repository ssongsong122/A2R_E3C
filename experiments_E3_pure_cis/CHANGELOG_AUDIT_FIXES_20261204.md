# A2R-E3c / LOBO 审计缺陷修复变更记录（2026-12-04）

本次修改针对 2026-12-04 独立复审报告确认的代码实现缺陷、评分边界错误、日志/文档过强表述与防混跑机制漏洞，在 `experiments_E3_pure_cis/` 目录完成精准修复并补齐反例回归测试。

> **重要版本边界声明**：本次修复改动了部分评估与归因公式（`N01`、`N02`、`N03`、`F05`、`F06`、`F10`）。  
> - **此前已经产出的历史文件（含 2026-11-28 旧随机切分导出表与 2026-11-30 六折 `82.67%` 结果）均基于修复前版本生成**，本记录**严禁直接修改或覆盖旧结果数字**；  
> - 凡受本次修复影响的派生表或后续对照复算，均需在 GPU 服务器上以**新的 `run_id`** 重新运行生成。

---

## 一、代码与公式缺陷修复明细

| 编号 | 级别 | 所在文件与函数 | 原缺陷描述 | 修复内容 | 旧结果受影响范围 | 回归测试 |
|---|---|---|---|---|---|---|
| **N01** | 高 | [`export_peak_gene_tables.py`](export_peak_gene_tables.py) (`_score_gene_method`) | `order_df.loc[valid_idx]` 按原文件行索引重排，丢失按模型得分的降序排列 | 在 `order_df` 中保留布尔列 `is_true_ok`，改用 `order_df.loc[order_df["is_true_ok"] & order_df["score_finite"]]` 过滤有效参照边，严格维持模型得分降序；不改变 `per_gene_top30_summary_*.csv` 输出列契约 | **影响**：旧 `exported_tables/per_gene_side_by_side_summary.csv` 中的 `*_ref_010_hits` 与 `*_ref_010_accuracy_percent`（已标注旧版失效，需重跑导出脚本）；**不影响**走 `common_e3.evaluate_all_metrics` 的六折主指标 `82.67%` | `test_N01_strong_ref_preserves_model_ranking_and_row_order_invariance` |
| **N02** | 高 | [`export_peak_gene_tables.py`](export_peak_gene_tables.py) (`_score_gene_method`) | `a2r_top = set(order_df.head(top_k)["peak"])` 未过滤 `score_finite`，且分母用 `len(a2r_top)` 允许缺值缩小分母获益 | 先过滤 `finite_order = order_df.loc[order_df["score_finite"]]` 取 Top-K；固定分母为 `min(top_k, n_cand)`，全 `NaN` 返回 `accuracy=0.0`、`top_peak_status="no_valid_prediction"` | **影响**：旧 `exported_tables/` 的 Top-K 准确率与 `is_model_top` 标记（仅当存在非有限预测时） | `test_N02_top_k_excludes_nan_predictions_and_keeps_fixed_denom` |
| **N03** | 中 | [`evaluate_filtered_dynamic_k.py`](evaluate_filtered_dynamic_k.py) (`_binary_auroc_auprc`) | AP 直接按 `mergesort` 逐样本累加 `(tp / rank)`，未按唯一分数阈值合并 ties，导致同分下 AP 随行序剧烈变化 | 按 `np.diff(vals_sorted) != 0.0` 仅在唯一阈值位置取 `(tp / rank)` 与 `recall` 增量求和，结果与 `sklearn.metrics.average_precision_score` 完全等价且行序不变 | **影响**：历史 `filtered_dynamic_k/` 中的 `auprc` 字段；不影响六折 `lobo_results_lightweight` | `test_N03_binary_auprc_tie_handling_and_sklearn_equivalence` |
| **N04** | 中 | [`e3_trainer.py`](e3_trainer.py)、[`run_lobo_validation.py`](run_lobo_validation.py) | `Pearson(rank_pred, rank_z(target))` 未对 `rank_pred` 再次取秩，却命名为 `val_cis_spearman`；且 Stage 2 逐轮把 `best_s1` 常数复制到该列 | 更名为更准确的代理指标 `val_cis_rank_proxy`（并在文档说明其为线性秩代理）；Stage 2 逐轮行中 `val_cis_rank_proxy` 置为 `None`，不再复制常数；`best_s1_val_cis_rank_proxy` 记入 `training_summary.json` | 仅命名与记录列调整；Stage 1 选模逻辑等价 | `test_N04_stage1_proxy_metric_naming_and_stage2_no_constant_copy` |
| **F05** | 中 | [`common_e3.py`](common_e3.py)、[`e3_model.py`](e3_model.py)、[`test_e3.py`](test_e3.py) | `forward_sparse_batch` 先截断 `local_logit` 再截断 `full_logit`，但 `compute_exact_local_deletion_sparse` 直接从已截断 `full_logit` 扣减贡献，在饱和区不等价于删边前向 | `forward_sparse_batch` 返回裁剪前 `local_logit_raw`；删除路径与新增纯函数 `exact_two_stage_deletion_delta` 均按真实两层 `[-20, 20]` 截断顺序重算，并在 docstring 明确其为 `fixed-PeakVI` 局部顺式删边归因；同步更新 `test_e3.py` 稠密参照与饱和反例 | 历史 `exact_local_deletion` 评分受影响，实际变化幅度需新 `run_id` 重算量化 | `test_F05_exact_two_stage_deletion_saturation_formula_and_ast` + `test_e3.py` |
| **F06** | 中 | [`common_e3.py`](common_e3.py) (`evaluate_all_metrics`) | `pred_ordered.head(denom)` 未过滤 `score_finite`，导致全 `NaN` 预测仍按行序获取真实 `abs_true` gain，使 `NDCG@K = 1.0` | 改为 `pred_ordered.loc[pred_ordered["score_finite"]].head(denom)`；`top_rows` 增加 `n_finite_predictions`，`summary` 增加 `finite_pred_fraction` 与 `frac_genes_candidates_le_topk`；同时为 `h5py/torch/anndata` 增加安全可选导入守卫 | 当历史输入全为有限分数时数值不变；存在 `NaN` 预测的历史 `ndcg_at_k` 需新跑复算 | `test_F06_ndcg_all_nan_predictions_returns_zero` |
| **F10** | 低 | [`run_lobo_validation.py`](run_lobo_validation.py) (`evaluate_distance_bins`) | `2_20kb` (`<= 20000`) 与 `20_250kb` (`>= 20000`) 在 `distance == 20000` 重叠，导致 1 条边被计入两个子箱 | `20_250kb` 改为严格大于 `dist_vals > lo`，三箱互斥 `[0, 2000]`、`(2000, 20000]`、`(20000, +inf)`；每行补充 `max_candidates_per_gene` 与 `frac_genes_le_topk` 显式暴露小候选饱和率 | 旧 `lobo_per_fold_distance_bins.csv` 中 `20_250kb` 曾多包含 1 条 `distance=20000` 的边 | `test_F10_distance_bins_no_20000_overlap_and_counts_match_all` |
| **F11** | 中 | [`run_lobo_validation.py`](run_lobo_validation.py) (`build_resume_fingerprint` / `validate_resume_fingerprint`) | `--resume-dir` 仅检查 `batch_key` 与 `val_mode` | 新增覆盖数据（`batches`, `n_cells`, `cand_sha256`, `rna_target_source`）、超参（`val_frac`, `gold_engine`, `skip_global_only`, `seed`, `stage1_epochs`, `stage2_epochs`, `batch_size`）与 5 个核心源码 `SHA256` 的完整指纹校验 | 防止未来断点续跑静默混合不同配置/代码/数据结果 | `test_F11_resume_fingerprint_validates_all_dimensions` |
| **F15** | 低 | [`run_lobo_validation.py`](run_lobo_validation.py) (`plot_lobo_summary`) | Panel A 硬编码 `ax.set_ylim(0.0, 1.0)`，截断负 `Gene Pearson` 柱子 | 当存在负值时自动下扩 `y_lo = max(-1.05, min_v - 0.08)` 并绘制 `y=0` 参考线 | 修复未来负相关性可视截断 | `test_F15_plot_lobo_summary_preserves_negative_pearson` |

---

## 二、报告、文档与宣传口径修正明细

- **`F04 / F07 / F09`**（[`run_lobo_validation.py`](run_lobo_validation.py) `render_lobo_report`）：移除硬编码历史随机切分数字（`0.7917`、`85.44%`、`81.53%`）；增加小候选区间（`0_2kb`、`2_20kb` 每基因候选数 `< 30`）Top-30 退化提醒、`stage1_native_cis` 与 `e3c_native_cis` 共享冻结参数说明及动态 `K` / 排除 `K=0` 基因披露。
- **`N05`**（[`export_e3_umap.py`](export_e3_umap.py)）：将视角 A 描述修正为“回顾性投射对齐至真实 Test RNA 参考流形（PCA/Scaler 仅 Train 拟合；KNN 投射与聚类标签依托真实 Test 参考，不等同于脱离目标 RNA 的前瞻独立部署）”，并说明聚类标签非人工验证细胞类型注释。
- **`N06`**（[`README.md`](README.md)）：将 GPU Spearman 速度修正为实测口径——旧 8-batch 测试集端到端约 `6.39 s` vs `SnapATAC2` `90.32 s`（约 `~14×`），不再笼统宣称 `< 0.5 秒 / 提速上百倍`。

---

## 三、新增可审计导出、原始 `counts` 对照与基线/负对照功能（[`run_lobo_validation.py`](run_lobo_validation.py)）

为支撑独立复审第九节第 2–6 条验收要求，新增以下向后兼容能力（均在显式传参时启用，不改变默认兼容接口）：
1. **`--export-audit-artifacts`**：在每折落盘 `fold_training_history.csv`（每验证轮同口径 `model.eval()` 下固定 `train_eval` 分层子集与 `val` 曲线）、`model_stage1_{best,final}.pt` / `model_E3c_fold_{best,final}.pt` / `model_global_only_{best,final}.pt` 及 SHA256、`fold_split_comparison_summary.csv` & `fold_per_gene_split_metrics.csv.gz`（含 `stage1` / `e3c` / `global_only` / `train_gene_mean_baseline` 四组对照；常数均值基线的 Pearson/Spearman 严格置 `NaN` 标 `constant_prediction`）、`fold_predictions_and_targets.npz`（含可选独立 `test_true_raw_counts_cp10k_log1p`）与 `fold_all_edges.csv.gz`。
2. **`--rna-source counts` & `--rna-target-mode`**：支持直接读取 `layers/counts` 执行逐细胞 `CP10K + log1p + clip`（`counts` 下 `auto` 自动强制 `scale_log1p`），且金标准与训练集上限计算自动切换至 `CP10K + log1p` 目标并与 `scvi_normalized` 隔离缓存键。
3. **`--split-scheme within_batch_new_cells` & `--split-seed`**：新增同批次内 `80/10/10` 分层留出新细胞评估模式，并将划分种子与训练随机种子解耦以支撑多种子评估（`C05`）。
4. **`--shuffle-train-pairing {none,global,within_batch}`**：仅对训练集应用 ATAC–RNA 配对打乱（导出 `fold_train_shuffle_map.csv.gz`），`val`/`test` 绝不打乱。

---

## 四、待 GPU 服务器阶段运行验证（见 [`README.md`](README.md#五修复后-1-折先导可审计验证命令2026-12-04-新增)）

1. 先用独立 `--output-root` 跑完 `Fold 0` 四组 1 折先导对比（`scvi_normalized` + 审计导出、`counts` 原始计数对照、`within_batch_new_cells`、`within_batch` 打乱负对照）；
2. 确认所有导出矩阵、曲线与漏洞修复指标口径全部对齐后，再按需扩展全 6 折及多种子评估。

---

## 五、零精度损失性能优化（Tier 1 + Tier 3，2026-12-04 补充）

在保持数学定义与随机种子结果严格等价（`< 1e-12`）的前提下，消除了实测占单折 ~77% 耗时的 CPU 评测与重复 I/O 瓶颈：
1. **向量化重写 [`common_e3.py`](common_e3.py) `evaluate_all_metrics`**：以纯 NumPy 基因切片、`np.lexsort`、`scipy.stats.rankdata` 与点积 NDCG 替代原先每折 32 次 × 1,877 基因的单线程 Pandas `groupby/sort_values/merge` 循环（极罕见重复 `(gene, peak)` 退化表自动回退原实现）。
2. **跳过训练验证轮冗余 Spearman 秩计算（[`e3_trainer.py`](e3_trainer.py)、[`run_lobo_validation.py`](run_lobo_validation.py)）**：`compute_gene_cell_metrics` 与 `compute_detailed_gene_split_metrics` 新增 `compute_spearman: bool = True`，中间 epoch 选模与学习曲线仅计算 Pearson，仅在最终盲测/切分汇总表计算精确 `rankdata` Spearman。
3. **选模 Checkpoint 常驻 CPU 内存 + 快速 gzip + 宿主原始矩阵复用（[`run_lobo_validation.py`](run_lobo_validation.py)）**：Stage 1 / Stage 2 / Global-Only 候选最佳状态仅保留在 CPU 内存字典中，不再每 2 个 epoch 往磁盘写入 ~77 MB 临时 `.pt`；大 `.csv.gz` 改为 `compresslevel=1`；非 `counts` 模式一次性保留 `raw_rna_genes_all` 内存切片供各折 `y_test_real` / `train_real_rna_ceiling` 复用，消除 6 折重复扫读 `.h5ad`。
4. **HDF5 读取优化与可选 `--host-cache-dir`（[`common_e3.py`](common_e3.py)、[`run_lobo_validation.py`](run_lobo_validation.py)）**：`MatrixFile.read` 针对全列读取改用连续切片 `[:, :]` 并增大分块至 `1024`，`load_selected_csr` 分块增至 `4096`，`prepare_clean_rna_target` 在 `scale_log1p` 下单次读全块切片复用，不再读两遍；新增基于文件大小/mtime 与参数 SHA-256 校验的未压缩 `.npz` 宿主缓存 `--host-cache-dir`。
