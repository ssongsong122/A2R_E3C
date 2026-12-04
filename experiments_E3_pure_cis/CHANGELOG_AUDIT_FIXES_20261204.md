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

## 三、待 GPU 服务器阶段推进事项（不在此提交内假装已完成）

以下必须依赖 GPU 与服务器完整 `.h5ad` 数据的实验，将在后续独立新 `run_id` 中执行（不修改历史 `82.67%` 归档）：
1. 补充保存每折 `Stage 1 / E3c / Global-Only` 最佳权重、同口径 `model.eval()` 逐 epoch `train_eval / val` 学习曲线、逐细胞预测与逐边明细；
2. 增加 `layers/counts` 原始 UMI 确定性归一化目标对照、训练集基因均值基线与打乱负对照；
3. 先跑 1 折先导验证确认修复后全部数值与导出产物后，再视需求扩展至 6 折（及按需 `leave_one_val_batch` / 3 折 `AK+SCC` 成对留出）。
