# `E3c gpu_pred_cor (all)` 数据汇总与计算源码防幻觉审查手册

> **适用结果包**：`lobo_results_lightweight (1).tar.gz`（6 折 Consensus ATAC LOBO 盲测：`AK01, AK04, AK06, SCC01, SCC04, SCC06`）  
> **配套汇总表格**：
> - 跨折汇总与每折明细：[E3c_gpu_pred_cor_all_summary.csv](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/lobo_consensus_audit/E3c_gpu_pred_cor_all_summary.csv)（6 折明细 + `Mean / SD_ddof1 / Min / Max`）
> - 1,877 基因逐折盲测重构宽表：[E3c_per_gene_lobo_metrics.csv](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/lobo_consensus_audit/E3c_per_gene_lobo_metrics.csv)

---

## 一、`E3c gpu_pred_cor (all)` 六折数据总览

| Fold | 盲测样本 | 盲测细胞数 | 有效基因数 / 强边数 | Ref Micro P@K | Ref Macro P@K | Top-30 Macro | 全排序 Spearman | NDCG@30 | 方向一致率 | 表达 Gene r | 表达 Cell r |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `AK01` | 11,641 | 808 / 2,699 | **86.18%** | 81.59% | 72.07% | 0.5769 | 0.8651 | 78.58% | 0.6632 | 0.8441 |
| 1 | `AK04` | 12,110 | 777 / 2,603 | **84.90%** | 80.25% | 70.51% | 0.6176 | 0.8849 | 86.86% | 0.7063 | 0.8639 |
| 2 | `AK06` | 12,238 | 1,281 / 7,983 | **78.62%** | 69.00% | 73.41% | 0.6178 | 0.8589 | 77.50% | 0.7251 | 0.9151 |
| 3 | `SCC01` | 9,368 | 757 / 2,559 | **82.06%** | 76.65% | 69.48% | 0.5403 | 0.8435 | 77.57% | 0.6861 | 0.8522 |
| 4 | `SCC04` | 12,953 | 550 / 1,356 | **82.74%** | 79.13% | 67.15% | 0.5434 | 0.8493 | 84.33% | 0.6559 | 0.8060 |
| 5 | `SCC06` | 11,783 | 1,132 / 6,214 | **81.49%** | 72.82% | 74.29% | 0.6234 | 0.8685 | 78.58% | 0.7457 | 0.9106 |
| — | **Mean** | 11,682 | 884 / 3,902 | **82.67%** | **76.57%** | **71.15%** | **0.5866** | **0.8617** | **80.57%** | **0.6971** | **0.8653** |
| — | **SD** | 1,223 | 269 / 2,604 | **2.66%** | **4.83%** | **2.64%** | **0.0384** | **0.0147** | **4.00%** | **0.0352** | **0.0419** |

---

## 二、五大计算环节逐行源码审查清单（可直接点击行号核对）

审查 `E3c gpu_pred_cor (all)` 是否存在“作弊、数据泄露或指标幻觉”，只需沿着数据流依次核对下面 5 个函数即可：

### 环节 1：LOBO 折切分与统计量防泄露重算
- **切分源码**：[`build_lobo_splits`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_lobo_validation.py#L349-L408)
  - 第 `371` 行将整批 `test_batch` 的全部细胞设为 `test_idx`；
  - 第 `375-387` 行仅对其余 5 个批次按批次分层切分出 90% `train_idx` 与 10% `val_idx`；
  - 第 `393-398` 行用 6 条 `assert` 硬性校验三者两两互斥、并集等于全集、且 `test_idx` 仅含当前盲测批次。
- **统计量折内重算**：[`FoldDatasetView.__init__`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_lobo_validation.py#L865-L925)
  - 第 `870-892` 行：`peakvi_mean/std`、`q_train`、`inv_std_np`、`edge_norm_factor_np`、`train_gene_mean/std` 与 `train_rank_z` **全部仅切片 `host.*[self.train_idx]` 计算**；
  - 第 `915-924` 行：测试集 `GPUSparseSplit("test", ..., rank_z=None)` 不带任何训练秩目标。
- **审查结论**：训练/选模阶段 **0 接触** 测试批次的真实 RNA 与测试批次统计量。
- **须坦诚标注的唯一前提边界**：`host.peakvi_all`（`obsm['X_peakvi']`）是在 6 个样本的 ATAC 上一起无监督拟合得到的（没看 RNA，但测试批次的 ATAC 参与了 PeakVI 编码器训练）；作为对照，同表中提供的 `stage1_native_cis` / `stage1_gpu_pred_cor` **100% 不使用 PeakVI**。

---

### 环节 2：测试批次前向推理 `e3c_test_pred`（验证输入绝对不含真实 RNA）
- **调用位置**：[`run_single_fold`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_lobo_validation.py#L1227-L1234)
  ```python
  e3c_test_recon, _, e3c_test_pred, _, e3c_test_true = evaluate_split_e3(
      model, fold_data, "test", base_cfg.EVAL_BATCH_SIZE,
      use_global=use_g, use_context_gate=use_cg, use_amp=use_amp,
  )
  ```
- **评估循环源码**：[`evaluate_split_e3`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L83-L115)
  - 第 `85` 行切到 `model.eval()`；
  - 第 `97-99` 行调用 `model.forward_sparse_batch(sp, idx, peak_dropout=0.0, use_global=use_global, use_context_gate=use_context_gate)`；
  - 第 `100-101` 行中的 `sp.target[idx]` 仅在预测完成**之后**用于统计重构 SmoothL1 误差与输出 `y_true`，不传给模型。
- **网络前向源码**：[`FastSparseCisA2R.forward_sparse_batch`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L402-L457)
  - 第 `421` 行只读取 `split_data.peakvi[batch_idx]`；
  - 第 `428` 行 `_gather_nonzero_peaks` 只读取 ATAC CSR 指针 `row_ptr / col_idx / vals_log`；
  - 第 `446-447` 行输出 `y_pred_log = clamp(softplus(local_logit + global_logit), 0.0, 20.0)`。
- **审查结论**：`e3c_test_pred`（即预测表达矩阵 `[N_test, 1877]`）的生成过程 **100% 只依赖测试集 ATAC（与 PeakVI）**，绝无任何真实 RNA 泄露。

---

### 环节 3：`gpu_fast_spearman_scores`（`e3c_gpu_pred_cor` 分数计算）
- **调用位置**：[`run_single_fold`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_lobo_validation.py#L1240-L1244)
  ```python
  e3c_gpu_mat, _, _ = ce3.gpu_fast_spearman_scores(
      host.raw_csr, test_sp.raw_row_indices, host.local_peak_names,
      host.genes, host.peak_lists, e3c_test_pred, device=device, batch_genes=128,
  )
  e3c_gpu_sig, _ = gold_matrix_to_edge_vec(fold_data, e3c_gpu_mat, np.full_like(e3c_gpu_mat, "ok", dtype=object))
  ```
- **核心算法源码**：[`gpu_fast_spearman_scores`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L344-L418)
  - **数学原理**：对于二值向量 $x \in \{0, 1\}^N$，SciPy/SnapATAC2 使用的平均秩 `average_rank(x)` 把所有 `0` 映射到一个常数、把所有 `1` 映射到一个更大的常数，即 $\text{rank}(x) = a\cdot x + b\;(a>0)$。由于 Pearson 相关对正仿射变换严格不变，因此：
    $$\text{Spearman}(x, \hat{y}) = \text{Pearson}\big(\text{rank}(x), \text{rank}(\hat{y})\big) = \text{Pearson}\big(x, \text{rank}(\hat{y})\big)$$
  - **逐行对应**：
    - 第 `375-381` 行：用 `scipy.stats.rankdata(..., method="average", axis=0)` 算出每个基因预测表达 $\hat{y}$ 的精确平均秩，中心化并单位化为 `y_unit_t`（`float64`）；
    - 第 `370` 行与 `391-401` 行：仅截取当前测试批次 `test_sp.raw_row_indices` 的二值 ATAC `(raw_csr > 0)`，在 GPU `float64` 中算 `x_norm` 与 `x_t.T @ y_sub / denom`；
    - 第 `395` & `409-415` 行：全 `0` 或全 `1` 的常数峰标为 `"constant_peak"`、常数基因标为 `"constant_gene"` 并置为 `NaN`（与 SnapATAC2 完全同规范）；
    - 该函数的数值正确性在 [`test_gpu_fast_spearman_matches_scipy`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/test_e3.py#L224-L250) 中已与 `scipy.stats.spearmanr` 逐元素比对至 `places=5`（含大量相同 ties 与常数列）。
  - 第 `1318-1319` 行（`run_lobo_validation.py`）构造评测列：`e3c_gpu_pred_cor = np.abs(e3c_gpu_sig)`（按关联强度排序）与 `e3c_gpu_pred_cor_signed = e3c_gpu_sig`（用于核对正负方向）。

---

### 环节 4：测试集金标准 `true_cor_score` 计算（真实 SnapATAC2）
- **调用位置**：[`run_single_fold`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_lobo_validation.py#L1273-L1294)
  - 第 `1273` 行读取盲测批次的真实 RNA：`y_test_real = host.rna_file.read(test_sp.cells, host.genes)`；
  - 第 `1279-1286` 行调用 [`compute_batched_snap_scores`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L462-L590)（内部调用 [`snap_scores`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L421-L459) 执行真实 `snapatac2.tl.add_cor_scores`），缓存键中包含测试批次名称 `lobo_test_{batch}`、RNA 文件大小/修改时间、候选集 SHA256 与层名，防止串批缓存污染。

---

### 环节 5：最终评测指标 `evaluate_all_metrics`（核实无放水/无平局作弊）
- **调用位置**：[`run_single_fold`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_lobo_validation.py#L1338-L1350) → [`evaluate_distance_bins`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_lobo_validation.py#L411-L460) → [`evaluate_all_metrics`](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L606-L766)。
- **逐项确认无漏洞**：
  1. **只考真有效峰，不拿常数峰充数**（[L631-L638](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L631-L638)）：仅保留 `true_cor_status == "ok"` 且 `|true_cor_score| >= 0.10` 的有效强边计入 $K_g$；若某基因 $K_g = 0$ 则不入分母。
  2. **禁止 `NaN` 占名额与按行顺序占平局便宜**（[L640-L648](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L640-L648)）：`score_finite` 排最前（`NaN` 永排末尾），同分用基于 `(seed, gene)` 哈希的确定性随机排列 `tie_order` 打破平局，绝不会因为基因组坐标排序靠近 TSS 而占便宜。
  3. **`Ref Micro P@K` 与 `Ref Macro P@K` 公式**（[L649-L659](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L649-L659)、[L738-L741](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L738-L741)）：
     - $\text{Micro P@K} = \frac{\sum_g \text{hits}_g}{\sum_g K_g}$（每条有效强边等权）；
     - $\text{Macro P@K} = \frac{1}{G_{\text{eff}}} \sum_g \frac{\text{hits}_g}{K_g}$（每个有效基因等权）。
  4. **方向一致率仅看非零有效边**（[L698-L708](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L698-L708)）：直接对比 `np.sign(e3c_gpu_pred_cor_signed)` 与 `np.sign(true_cor_score)`，排除 `0` 与 `NaN`。

---

## 三、审查结论与仍建议补做的 1 项终极核验

- **本次源码审查结论**：`E3c gpu_pred_cor (all)` 的 **`82.67% ± 2.66%`**（远端 `20_250kb` 为 **`82.29% ± 3.04%`**）**不存在**标签泄露、缓存错串、平局作弊或代码算术 Bug；它是基于统一 500 bp Consensus ATAC、严格留出整批测试样本的真实跨样本成绩。
- **唯一可继续收紧的工程实验**：将 `PeakVI` 也改为**严格 5 批训练 + 第 6 批 `load_query_data` 投射**（目前 `X_peakvi` 是在 6 批无监督合并 ATAC 上一起训练的），用来验证“全新未见过医院样本零预训练直接推理”场景下 `82.67%` 与 `0.6971` 会保留多少。
