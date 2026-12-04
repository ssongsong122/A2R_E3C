# A2R-E3c 源码逐条拆解与核对手册

> **适用源码目录**：[experiments_E3_pure_cis/](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis)（共 7 个 Python 文件，合计 3,325 行）  
> **阅读方式**：本文档按“全局调用地图 → 核心数据/GPU算子 → 模型前向/归因 → 训练与选模 → 入口守护 → 下游对比/过滤导出 → 单元测试 → 高频质疑源码速查”逐模块、逐函数、逐行号拆解，所有行号均可点击直接跳转原代码核对。

---

## 零、代码全局地图与 10 大关键核对项（Checklist）

### 0.1 文件总览

| 文件名 | 总行数 | 核心职责 | 调用关系 |
|---|---:|---|---|
| [common_e3.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py) | 766 | HDF5/CSR 安全读取、干净单次 RNA target、纯 GPU 向量化 Spearman、SnapATAC2 共享缓存与双口径评测 | 被 `e3_model.py`、`e3_trainer.py`、`run_E3_suite.py` 导入 |
| [e3_model.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py) | 533 | GPU 全常驻稀疏数据集 (`SparseGPUDataset`) 与纯非零边双分支模型 (`FastSparseCisA2R`) | 被 `e3_trainer.py`、`run_E3_suite.py` 导入 |
| [e3_trainer.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py) | 471 | Stage 1 / Stage 2 训练循环、严格零 Snap 选模、Test 盲评与三路推理耗秒记录 | 被 `run_E3_suite.py`、`test_e3.py` 调用 |
| [run_E3_suite.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_E3_suite.py) | 313 | `E3a / E3b / E3c` 超参构建、共享 GPU 数据集串行运行与 POSIX 后台守护 | 训练主入口 |
| [export_peak_gene_tables.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/export_peak_gene_tables.py) | 359 | 零重训导出与 `Avalidate` 同格式的逐基因 Top-30 准确率表及逐对明细 | 独立 CLI 脚本 |
| [evaluate_filtered_dynamic_k.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/evaluate_filtered_dynamic_k.py) | 523 | 零重训执行全局 `BH-FDR < 0.05` + 多档 `|ρ|` 过滤与动态 $K_g$ 评测 | 独立 CLI 脚本（依赖 `export_peak_gene_tables.py`） |
| [test_e3.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/test_e3.py) | 365 | 语法解析、稀疏前向等价、精确局部删除等价、GPU Spearman 等价与全流程合成单元测试 | `unittest` 入口 |

### 0.2 模块调用链路图

```mermaid
flowchart LR
  CLI["run_E3_suite.py\n(超参配置 & 后台守护)"] --> DS["e3_model.py\nSparseGPUDataset\n(全量常驻 GPU CSR)"]
  DS --> IO["common_e3.py\nMatrixFile / load_selected_csr\nprepare_clean_rna_target"]
  CLI --> TR["e3_trainer.py\nrun_e3_variant\n(Stage 1 -> Freeze -> Stage 2 -> Blind Test)"]
  TR --> MD["e3_model.py\nFastSparseCisA2R\n(非零边前向 & 解析删除)"]
  TR --> SP["common_e3.py\ngpu_fast_spearman_scores\ncompute_batched_snap_scores\nevaluate_all_metrics"]
  TR --> CSV["peak_gene_ranking_E3_test.csv\n& training_summary.json"]
  CSV --> EX["export_peak_gene_tables.py\n(Top-30 同口径表)"]
  CSV --> FD["evaluate_filtered_dynamic_k.py\n(BH-FDR + 多档动态 K_g 表)"]
```

### 0.3 十项核心防泄露与等价核对清单（Checklist）

你在核对源码时，只需重点检查以下 10 条是否成立：
- [ ] **禁止忽略断言**：所有入口先调 `assert_debug_enabled()`，严禁 `python -O`。
- [ ] **基线对齐无偏移**：通过 SHA256 校验 `metadata`、`candidates`、`obs`、`var` 完全对齐。
- [ ] **Target 仅单次变换**：`prepare_clean_rna_target` 显式拷贝，绝不对连续分块重复 `log1p`。
- [ ] **训练统计量仅用 `train_idx`**：`q_train`、`inv_std`、`PeakVI` 均值方差、`train_gene_mean/std` 全只读训练集。
- [ ] **未开放位置严格为 0**：`inv_std` 仅乘在非零列索引 `p_ids` 上，保证敲除等价与零泄露。
- [ ] **Stage 1 零 Snap 参与**：损失只含 `local_pred_log` 与 `rank_pred`（对真实 RNA `target` 和 `rank_z`），选模只看 `val_cis_spearman`。
- [ ] **Stage 2 严格冻结顺式**：`model.freeze_cis_parameters()` 将全部基础顺式参数 `requires_grad_(False)`，选模只看 `val_full_gene_pearson`。
- [ ] **Test 盲评零真实 RNA 输入**：三路打分只输入测试集 ATAC（和 PeakVI），真实 RNA 只作最终对照。
- [ ] **GPU Spearman 严格等价 SciPy**：基于 `{0,1}` 向量秩的正仿射不变性，在 `float64` 中计算。
- [ ] **动态 $K_g$ 与 AUROC/AUPRC 口径无偏差**：全局 `BH-FDR` 仅统计有效候选边，`K_g = 0` 基因不入分母。

---

## 一、[common_e3.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py)（766 行）逐条拆解

### 1.1 运行安全与哈希校验（L25–L45）
- **`assert_debug_enabled()`**（[L25–L28](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L25-L28)）：检查 `__debug__`，若用户带 `-O` 启动直接抛 `RuntimeError`，防止后续所有 `assert` 形同虚设。
- **`sha256_file(path)`**（[L31–L37](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L31-L37)）：按 `1MB` 分块流式计算文件哈希，供 `SparseGPUDataset` 校验基线元数据一致性。
- **`save_json(value, path)`**（[L40–L45](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L40-L45)）：强制 `allow_nan=False`，任何指标一旦出现 `NaN/Inf` 立即在落盘阶段拦截暴露。

### 1.2 分块只读 HDF5 / CSR 读取（L48–L271）
- **`H5SparseMatrix`**（[L48–L157](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L48-L157)）：
  - 直接读 h5ad 内的 `indptr / indices / data` 分块重建子矩阵，避免 `AnnData backed` 在二维花式索引时的已知缺陷；
  - `read(rows, columns)`（[L61–L98](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L61-L98)）返回顺序严格还原请求顺序的 `float32` 稠密块；
  - `read_csr(rows, columns)`（[L100–L157](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L100-L157)）仅把命中 `col_remap >= 0` 且有限正值保留下来组装成稀疏 `scipy.sparse.csr_matrix`（全量 `88,924 × 196,177` 仅占约 430 MB）。
- **`MatrixFile`**（[L160–L202](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L160-L202)）：构造时校验 `obs/var` ID 唯一性与矩阵尺寸；`read(cells, features)` 缺失任何 cell/gene 直接抛 `ValueError`，拒绝静默丢弃；校验非负与有限性。
- **`load_obsm_aligned(h5_path, key, cells)`**（[L230–L249](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L230-L249)）：读取 `obsm['X_peakvi']`，按 `cells` 顺序严格重排并校验无 `NaN/Inf`。
- **`load_selected_csr(matrix_file, rows, cols, chunk_size=1024)`**（[L252–L271](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L252-L271)）：按 `1024` 行分块读入选中的 union peaks 后 `vstack` 成 `CSR` 并执行 `eliminate_zeros()`。

### 1.3 干净 RNA Target 与纯 RNA 秩 Z-Score（L274–L341）
- **`prepare_clean_rna_target(...)`**（[L274–L330](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L274-L330)）：
  - **怎么修复旧 42× 尖峰 bug**：旧代码对共享数组视图连续 `log1p`，而此处第 295 行每次分块读取 `block = np.array(rna_file.read(sub_cells, genes), dtype=np.float32, copy=True)` 显式开辟独立数组；
  - `selected_mode == "auto"`：采样前 512 细胞×基因，检测到 `layers/scvi_normalized` 为概率单纯形（每细胞总和 $\approx 1.0$）时自动走 `scale_log1p`：先按全基因总和缩放至 `1e4`（`block *= 1e4 / totals`），再单次 `np.log1p` 并 `clip(0, 10.0)`；
  - **关键防泄露（L306–L310）**：仅用 `target[train_idx]` 计算 `train_mean` 和 `train_std`，并保存 `rna_target_scale_summary.json` 审计字段（实测 `E1/E3` 中 `target_max=7.41`、`legacy_double_transform=False`）。
- **`compute_rank_zscore_matrix(y_matrix)`**（[L333–L341](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L333-L341)）：
  - 用 `scipy.stats.rankdata(..., method="average", axis=0)` 沿细胞维计算每个基因的精确平均秩，再减去均值并除以标准差（常数列置 `0.0`），输出 `float32`。这为 Stage 1 提供了**100% 只依赖训练集真实 RNA 的排序对齐监督信号**。

### 1.4 纯 GPU 向量化精确 Spearman 引擎（L344–L418）
- **`gpu_fast_spearman_scores(...)`**（[L344–L418](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L344-L418)）：
  - **数学等价核心（可亲自核对）**：设二值向量 $x \in \{0, 1\}^N$ 中有 $n_0$ 个 `0` 与 $n_1$ 个 `1`。其平均秩函数 `average_rank` 把所有 `0` 映到 $\frac{n_0+1}{2}$，把所有 `1` 映到 $n_0 + \frac{n_1+1}{2}$。两者之差为常数 $\frac{N}{2} > 0$，即 $\text{rank}(x) = a \cdot x + b$（$a > 0$）。因为 Pearson 相关对正仿射变换完全不变，所以：
    $$\text{Spearman}(x, y) = \text{Pearson}\big(\text{rank}(x), \text{rank}(y)\big) = \text{Pearson}\big(x, \text{rank}(y)\big)$$
  - **实现逐行对应**：
    - [L373–L381](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L373-L381)：对每个基因 $g$ 计算表达秩 $\text{rank}(y_g)$，中心化并单位化为单位向量 `y_unit_t`（`float64`，驻留 GPU）；
    - [L383–L402](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L383-L402)：按 `batch_genes=128` 合并候选 peak 集合，从内存 CSC 切片转为二值 `x_t`（`float64`），直接由 `x_sum` 计算 `x_norm = sqrt(x_sum - N * x_mean^2)`，矩阵乘法 `dot_xy = x_t.T @ y_sub` 除以 `x_norm`（因 `y_unit` 已中心化且单位化，`x` 未中心化部分的均值项与已中心化 `y` 点积恒为 `0`！），即得精确 Spearman；
    - [L404–L416](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L404-L416)：将全 0 / 全 1 峰标为 `"constant_peak"`、常数基因标为 `"constant_gene"`、相关值置 `np.nan`，完全对齐 SnapATAC2 输出规范。

### 1.5 真实 SnapATAC2 调用与双口径评估（L421–L766）
- **`snap_scores`**（[L421–L459](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L421-L459)）与 **`compute_batched_snap_scores`**（[L462–L590](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L462-L590)）：调用真实 `snapatac2.tl.add_cor_scores`，其缓存 `provenance` 键名与 `experiments_E_peak_boost/common_io.py` 完全一致，保证 `shared_snap_cache/*.npz` 哈希校验 0 秒复用；无缓存时优先使用内存 `atac_csr` CSC 切片加速。
- **`evaluate_all_metrics`**（[L606–L766](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L606-L766)）：同台计算口径 A（固定参考集 `|ρ| >= 0.10` 同 $K_g$ 命中率与 1,000 次 gene bootstrap 95% CI）与口径 B（全基因固定 `Top-30`、全排序 Spearman、NDCG@30、符号一致率）。

---

## 二、[e3_model.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py)（533 行）逐条拆解

### 2.1 GPU 常驻数据集：`GPUSparseSplit` & `SparseGPUDataset`（L27–L212）
- **`GPUSparseSplit`**（[L27–L50](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L27-L50)）：
  - 将切分后的稀疏 ATAC 转为 `log1p(counts)` 并压缩为 `float16`（[L41](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L41)），连同 `indptr (int64)`、`indices (int32)`、`peakvi (fp32)`、`target (fp32)`、`rank_z (fp32)` 一次性 `.to(device)` 常驻显存（实测三套 split + 拓扑表总占用 **< 1.6 GB**）。
- **`SparseGPUDataset.__init__`**（[L56–L186](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L56-L186)）：
  - **一致性校验（L71–L87, L130–L134）**：校验 `metadata_sha256`、`candidate_csv_sha256`、`train/val/test` 无交集且并集等于全集 `0..N-1`，校验 ATAC `obs`/`var` 顺序与基线一字不差；
  - **扁平边表与 `peak -> edge` 查表（L92–L124）**：把 1,878 个基因的变长候选峰压平成长度 $E = 233,825$ 的扁平一维数组 `edge_gene`、`edge_peak`、`edge_dist`、`edge_prom`，并按 `edge_peak` 排序生成 CSR 反向索引 `p2e_ptr (P+1,)` 和 `p2e_edges (E,)`，使得某个峰开放时可在 $O(\text{deg})$ 内瞬间展开到所有受它影响的候选基因边；
  - **仅基于 `train_idx` 的统计估计（L140–L159）**：
    - `peakvi_mean / peakvi_std` 仅在 `train_idx` 估计；
    - `q_train` 仅由 `raw_csr[train_idx] > 0` 计算；
    - 阻尼逆标准差 `inv_std = 1 / sqrt(q*(1-q) + 1e-3)`（[L147](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L147)）与尺度因子 `edge_norm_factor = sqrt(q*(1-q)) * inv_std`（[L149–L151](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L149-L151)）。
  - **`get_snap_real_gold(split_name)`**（[L191–L212](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L191-L212)）：读取或命中真实 SnapATAC2 缓存，供日志观测与最终盲评基准对照使用。

### 2.2 `FastSparseCisA2R` 全量参数清单（L218–L303）

| 参数名 | 代码行 | 形状 / 维度 | 初始化方式 | 训练阶段 & 冻结控制 | 物理意义 |
|---|---|---|---|---|---|
| `gene_bias` | [L271](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L271) | `(1878,)` | `softplus_inverse(train_gene_mean)` | Stage 1 训练 · **Stage 2 冻结** | 每个基因的基线对数表达水平 |
| `cis_rank_scale`, `cis_rank_bias` | [L272–L273](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L272-L273) | `(1878,)` | `1.0` / `0.0` | Stage 1 训练 · **Stage 2 冻结** | `local_sum` 到 `rank_z` 的基因内线性缩放偏置 |
| `gene_embed` | [L275](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L275) | `(1878, 64)` | PyTorch 默认正态 | Stage 1 训练 · **Stage 2 冻结** | 基因低维顺式表征 $e_g$ |
| `peak_embed` | [L276](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L276) | `(196177, 64)` | PyTorch 默认正态 | Stage 1 训练 · **Stage 2 冻结** | 峰低维顺式表征 $k_p$ |
| `key_proj` | [L277](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L277) | `Linear(64→64)` | Xavier 均匀 | Stage 1 训练 · **Stage 2 冻结** | 峰向量双线性变换 $W$ |
| `edge_residual` | [L278](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L278) | `(233825,)` | **全 0** | Stage 1 训练 · **Stage 2 冻结** | 每条边独立残差，打破同峰共享导致的权重捆绑 |
| `dist_scale`, `promoter_scale` | [L279–L280](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L279-L280) | 标量 | `0.05` / `0.05` | Stage 1 训练 · **Stage 2 冻结** | TSS 距离偏置与启动子先验缩放系数 |
| `count_scale_raw` | [L281](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L281) | 标量 | `-2.0` (`softplus ≈ 0.127`) | Stage 1 训练 · **Stage 2 冻结** | 开放峰内部计数强度的轻微加权系数 |
| `global_encoder` | [L284–L292](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L284-L292) | `30→256→256` | Kaiming + LN | Stage 1 关闭 · **Stage 2 训练** | 替代 2,511 万线性层的低维 `PeakVI` 编码器 |
| `global_out` | [L293–L296](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L293-L296) | `Linear(256→1878)` | **权重偏置全 0** | Stage 1 关闭 · **Stage 2 训练** | 全局反式残差预测头（零初始化保证 Stage 2 无损起步） |
| `cell_gate_proj` | [L298–L300](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L298-L300) | `Linear(256→16)` | **权重偏置全 0** | Stage 1 关闭 · **`E3c` Stage 2 训练** | 细胞状态调制向量（零初始化使 $g_{c,p}$ 从 `1.0` 起步） |
| `peak_gate_u` | [L301–L303](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L301-L303) | `(196177, 16)` | $\mathcal{N}(0, 0.05^2)$ | Stage 1 关闭 · **`E3c` Stage 2 训练** | 峰的低秩细胞上下文因子矩阵 |

### 2.3 核心方法逐行拆解（L305–L533）
1. **`all_cis_edge_weights()` & `native_cis_scores()`**（[L336–L350](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L336-L350)）：
   - 全量 $E$ 条边一次向量化计算：
     $$w_e = \frac{\langle e_{g_e},\, W k_{p_e} \rangle}{\sqrt{d_{\text{model}}}} + \text{edge\_residual}_e + \alpha_{\text{dist}}\cdot d_e + \alpha_{\text{prom}}\cdot \text{prom}_e$$
   - `native_cis_scores` 再乘上 `edge_norm_factor`（即 $\frac{\sqrt{q(1-q)}}{\sqrt{q(1-q)+10^{-3}}}$），消除方差归一化带来的尺度差异后直接输出绝对值与有符号分数。
2. **`_gather_nonzero_peaks(...)`**（[L352–L381](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L352-L381)）：
   - **纯 GPU CSR 切片（L355–L369）**：通过 `starts = row_ptr[batch_idx]`、`lengths = row_ptr[batch_idx+1] - starts` 和两次 `repeat_interleave` 直接抽出一维非零三元组 `(cell_ids, p_ids, x_log)`；
   - **边界防护（L358–L361, L373–L376）**：如果全批或 Dropout 后非零峰数为 0，立即返回空张量，防止后续出错；
   - **方差归一化与随机 Peak Dropout（L369–L379）**：仅在开放位置计算 `x_mod = inv_std[p_ids] * (1 + softplus(count_scale_raw) * x_log)`；训练期按 `rand >= peak_dropout` 保留并除以 `(1 - peak_dropout)` 保持期望无偏。
3. **`_expand_peaks_to_edges(...)`**（[L383–L400](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L383-L400)）：利用 `p2e_ptr` 把每个开放峰 `(cell_id, p_id)` 展开为全部受影响的候选边 `(c_ids, e_ids, x_vals)`。
4. **`forward_sparse_batch(...)`**（[L402–L457](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L402-L457)）：
   - 若开启 `active_gate`，算出低秩门控 `gate = 1.0 + 0.5 * tanh(<peak_gate_u[p], cell_gate_h[c]> / sqrt(d_gate))` 并乘在 `contrib` 上；
   - 使用 FP32 的 `local_sum.index_add_(0, c_ids * G + edge_gene[e_ids], contrib.float())` 聚合为 `[B, G]`（避免 BF16/FP32 类型冲突与精度丢失）；
   - 输出 4 个张量供训练与归因复用：`local_pred_log`、`rank_pred`、`full_logit`、`y_pred_log`。
5. **`compute_exact_local_deletion_sparse(...)`**（[L460–L511](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L460-L511)）：
   - 只对真实开放的 `(c_ids, e_ids)` 计算单条边贡献 `contrib`，通过 `logit_wo = clamp(full_logit[c, g] - contrib, -20, 20)` 算出敲除该峰后的预测 `y_wo`，再用 `index_add_` 在 FP64 精度中累加 `|y_base - y_wo|` 与 `y_base - y_wo`，最后除以 `(train_gene_std + 1e-6) * n_cells`（未开放的峰贡献严格为 0，数学上与稠密逐峰敲除 100% 等价，但速度提升百倍）。

---

## 三、[e3_trainer.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py)（471 行）逐条拆解

### 3.1 损失与无泄露验证工具（L20–L115）
- **`pearson_loss(pred, target, dim)`**（[L20–L27](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L20-L27)）：在 FP32 中计算 $1 - \overline{\text{corr}}$，`dim=0` 度量跨细胞基因表达趋势一致性，`dim=1` 度量单细胞内部基因相对谱一致性。
- **`evaluate_split_e3`**（[L83–L115](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L83-L115)）：开启 `torch.amp.autocast("cuda", dtype=torch.bfloat16)` 执行无梯度评估；在 `split_name == "val"` 时利用 `dataset.val_target_rank_t` 计算 `val_cis_spearman = 1 - pearson_loss(rank_cat, val_target_rank_t, dim=0)`——**全程只接触真实 RNA，不碰 SnapATAC2**。

### 3.2 Stage 1：Pure-Cis 训练与选模（L175–L273）
- **优化器配置（L178–L179）**：仅传 `model.cis_parameters()` 给 `AdamW`（`lr=4e-3`，`CosineAnnealingLR` 至 `5%`），此时 Global 和 Gate 参数完全不激活（`use_global=False, use_context_gate=False`）。
- **单步混合精度损失（L195–L217）**：
  $$\mathcal{L}_{\text{S1}} = \text{SmoothL1}(\hat{y}_{\text{loc}}, y) + 0.5\cdot \mathcal{L}_{\text{gene}}(\hat{y}_{\text{loc}}, y) + 0.1\cdot \mathcal{L}_{\text{cell}}(\hat{y}_{\text{loc}}, y) + 0.6\cdot \text{MSE}(r_{\text{pred}}, z_{\text{rank}}) + 1.0\cdot \mathcal{L}_{\text{gene}}(r_{\text{pred}}, z_{\text{rank}}) + 0.02\cdot \overline{w^2} + 2\!\times\!10^{-4}\cdot \overline{|w|}$$
- **防泄露选模核对（L240–L273）**：
  - 注意 L240–L251 中记录的 `diag_val_native_ref_micro` 仅写入 `training_history.csv` 和终端打印作为事后诊断观察；
  - 真正决定 Stage 1 checkpoint 选模的是 [L256–L259](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L256-L259) 与 [L270](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L270)：`max(stage1_records, key=lambda r: (r["val_cis_spearman"], -r["val_recon"], -r["epoch"]))`，**100% 零 Snap 选模**。

### 3.3 Stage 2：严格冻结顺式 + 全局残差/门控（L275–L350）
- **冻结闸门（L279）**：调用 `model.freeze_cis_parameters()`，优化器 `opt2` 仅接收 `model.global_and_gate_parameters()`。
- **训练步（L298–L308）**：关闭 Peak Dropout（`peak_dropout=0.0`），开启 `use_global=True` 与 `use_context_gate=cfg.USE_CONTEXT_GATE`；损失为 `SmoothL1 + 0.3*GeneCorr + 0.2*CellCorr + 0.05*VarLoss + 1e-2*||peak_gate_u||^2`。
- **防泄露选模核对（L333–L349）**：仅按纯 RNA 重构指标 `val_full_gene_pearson`（兼顾 `-val_recon`）选取 Stage 2 最优模型并存为 `model_E3_best.pt`。

### 3.4 Test 集唯一一次盲评与耗秒采集（L354–L471）
- [L359–L385](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L359-L385)：在从未参与训练和选模的 `test` 集（8,893 细胞）上依次执行：① 前向重构 `test_pred`（~0.2s）；② `native_cis_scores`（~1.4ms）；③ `compute_exact_local_deletion_sparse`（~0.037s）；④ `gpu_fast_spearman_scores`（~6.2s）；
- [L388–L452](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L388-L452)：读取 `test` 真实 SnapATAC2 金标准（仅在此步评测对比），汇总 `val->test` 跨集上限与三路结果至 `peak_gene_ranking_E3_test.csv`、`E3_test_method_comparison.csv`、`E3_evaluation_report.md` 和 `training_summary.json`。

---

## 四、[run_E3_suite.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_E3_suite.py)（313 行）逐条拆解

- **`make_variant_config(...)`**（[L36–L106](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_E3_suite.py#L36-L106)）：统一定义默认超参并区分三组递增消融变体：
  - `E3a_pure_cis_dropout`：`STAGE1_EPOCHS=35`, `STAGE2_EPOCHS=0`, `USE_CONTEXT_GATE=False`；
  - `E3b_cis_first_two_stage`：`STAGE1_EPOCHS=30`, `STAGE2_EPOCHS=30`, `USE_CONTEXT_GATE=False`；
  - `E3c_context_gated_cis`：`STAGE1_EPOCHS=30`, `STAGE2_EPOCHS=30`, `USE_CONTEXT_GATE=True`。
  - 共同满载加速参数：`BATCH_SIZE=1024`、`EVAL_BATCH_SIZE=2048`、`USE_AMP_BF16=True`、`PEAK_DROPOUT=0.70`、`VAR_EPS=1e-3`。
- **`run_suite_foreground`**（[L167–L195](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_E3_suite.py#L167-L195)）：先调 `SparseGPUDataset` 一次性把全量数据常驻 GPU，然后通过 `shared_data` 依次共享给 `E3a / E3b / E3c`，省去 3 次重复 HDF5 加载；结束调用 `write_suite_summary` 生成 `E3_suite_comparison.csv` 和 `E3_suite_report.md`。
- **`launch_background` & `show_status`**（[L198–L266](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/run_E3_suite.py#L198-L266)）：POSIX 下通过 `fcntl.flock` 排他锁防重入、`start_new_session=True` + 忽略 `SIGHUP` 实现 SSH/Jupyter 断开后台不中断运行。

---

## 五、[export_peak_gene_tables.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/export_peak_gene_tables.py)（359 行）逐条拆解

- **`resolve_run_dir` & `load_gene_symbol_map`**（[L46–L79](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/export_peak_gene_tables.py#L46-L79)）：自动寻址 `runs/{E3c,E3b,E3a}/latest_run.txt`，并只读取 RNA `h5ad` 的 `var["feature_name"]`（不加载表达矩阵，支持 Ensembl 版本号剥离映射）。
- **`_score_gene_method`**（[L82–L154](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/export_peak_gene_tables.py#L82-L154)）：逐行复刻原项目 `Avalidate_peak_gene_cor_score.py` 的 `rank_and_compare` 口径：
  - 仅在 `true_cor_status == "ok"` 且有限候选上算 `abs_true` 并取前 `top_k` 为 `stat_top`；
  - 在全部候选上按模型打分降序（`NaN` 置尾，平局按 `peak` 字典序稳定打破）取前 `top_k` 为 `a2r_top`；
  - 准确率 = `|a2r_top ∩ stat_top| / len(a2r_top)`。
- **`export_tables`**（[L157–L331](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/export_peak_gene_tables.py#L157-L331)）：一次性零重训写出三张 `per_gene_top30_summary_*.csv`、`per_gene_side_by_side_summary.csv`、`peak_gene_full_comparison.csv`、`peak_gene_top30_union_comparison.csv` 及 `--genes` 指定的单基因对照明细 `gene_detail_*.csv`。

---

## 六、[evaluate_filtered_dynamic_k.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/evaluate_filtered_dynamic_k.py)（523 行）逐条拆解

- **`compute_spearman_p_and_bh_fdr`**（[L32–L59](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/evaluate_filtered_dynamic_k.py#L32-L59)）：
  - 在全部有效边总数 $M$ 上计算双侧 $t$ 检验 $p$ 值：$t = |\rho|\sqrt{\frac{N-2}{1-\rho^2}}$，$p = 2\cdot \text{sf}_{t_{N-2}}(t)$（$N=8,893$）；
  - 按 $p$ 升序排列后反向累积最小值：`q_sorted = np.minimum.accumulate((p_sub[order] * M / ranks)[::-1])[::-1]`，精确实现全局 Benjamini-Hochberg FDR 校正。
- **`_binary_auroc_auprc`**（[L62–L88](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/evaluate_filtered_dynamic_k.py#L62-L88)）：不依赖 `sklearn`，分别基于 Mann-Whitney U 平均秩公式与按分数降序的 Average Precision 公式精准计算单基因 AUROC 与 AUPRC。
- **`run_filtered_eval`**（[L101–L491](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/evaluate_filtered_dynamic_k.py#L101-L491)）：
  - 按每档阈值 $\tau \in \{0.05, 0.08, 0.10, 0.15, 0.20\}$ 过滤有效峰（`bh_fdr < 0.05 & |true_cor| >= tau`），得到动态 $K_g$；
  - 若 $K_g = 0$ 则标为 `"no_effective_peaks"` 不计入分母；否则在相同 `valid_df` 内取模型前 $K_g$ 个计算单基因命中、Micro/Macro 准确率、随机基线 `K_g / n_valid`、富集倍数与 AUROC/AUPRC；
  - 每档额外写出 **`gene_level_peaks_and_accuracy_rho{tag}.csv`**（含分号拼接的具体峰列表）和 **`gene_peak_filtered_detail_rho{tag}.csv`**（逐条 peak–gene 命中明细并附该基因动态准确率），全部汇总写入 `multi_threshold_summary.csv` 与 `multi_threshold_report.md`。

---

## 七、[test_e3.py](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/test_e3.py)（365 行）单元测试与等价证明矩阵

| 测试函数 | 行号 | 核心验证内容与误差门槛 |
|---|---|---|
| `test_all_python_files_parse` | [L160–L164](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/test_e3.py#L160-L164) | 用 `ast.parse` 检查目录全部 `.py` 语法完整性 |
| `test_sparse_forward_and_deletion_match_dense_reference` | [L166–L231](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/test_e3.py#L166-L231) | 验证 `forward_sparse_batch`（含 `context_gate=True`）及 `compute_exact_local_deletion_sparse` 与显式稠密逐细胞逐峰暴力循环完全等价（`atol=1e-5`） |
| `test_gpu_fast_spearman_matches_scipy` | [L233–L257](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/test_e3.py#L233-L257) | 构造含全零常数峰、大量相等数值 ties 与常数基因矩阵，验证 `gpu_fast_spearman_scores` 与 `scipy.stats.spearmanr` 完全一致（`places=5`） |
| `test_e3a_e3b_e3c_end_to_end_synthetic` | [L259–L304](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/test_e3.py#L259-L304) | 合成 h5ad 完整跑通 `E3a/E3b/E3c` 与 `export_peak_gene_tables`，断言 `zero_snap_*` 全 `True` 及逐基因表精确 12 列一致 |
| `test_evaluate_filtered_dynamic_k_synthetic` | [L306–L360](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/test_e3.py#L306-L360) | 校验 BH-FDR 单调性、AUROC/AUPRC=1.0、全过滤表及 `gene_level_peaks_and_accuracy_rho010.csv` / `gene_peak_filtered_detail_rho010.csv` |

---

## 八、导师/审稿人高频质疑源码定位速查表

| 常见质疑 | 直接回答与源码核对定位 |
|---|---|
| “训练或早停有没有偷看 SnapATAC2 分数？” | **绝对没有**。Stage 1/2 损失只用真实 RNA（`e3_trainer.py` [L196–L217](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L196-L217), [L298–L308](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L298-L308)）；选模分别只按 `val_cis_spearman`（[L270](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L270)）与 `val_full_gene_pearson`（[L346](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L346)）。 |
| “`inv_std` 或 `PeakVI` 标准化有没有泄露 test 信息？” | **没有**。`peakvi_mean/std`、`q_train`、`inv_std`、`train_gene_mean/std` 全只切片 `train_idx` 计算（`e3_model.py` [L140–L159](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_model.py#L140-L159)）。 |
| “Test 集推理时是不是还是需要真实 RNA？” | **不需要**。`native_cis_scores`、`compute_exact_local_deletion_sparse`、`gpu_fast_spearman_scores`（传入预测的 `test_pred`）全只依赖 Test ATAC 与已保存模型参数（`e3_trainer.py` [L359–L385](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/e3_trainer.py#L359-L385)）。 |
| “GPU 算的 Spearman 和 SnapATAC2 算法完全一致吗？” | **严格一致**。理论依据为二值向量平均秩正仿射不变性，代码用 `float64` 矩阵点积计算（`common_e3.py` [L344–L418](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/common_e3.py#L344-L418)），且经 `test_e3.py` [L233–L257](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/test_e3.py#L233-L257) 验证 `places=5`。 |
| “Sparse index_add_ 会不会算漏或者多算未开放的峰？” | **不会**。未开放位置特征值严格为 0，且 `test_e3.py` [L166–L231](file:///f:/antigravityProject/A2R/A2R/experiments_E3_pure_cis/test_e3.py#L166-L231) 已证明稀疏前向和稀疏局部删除均与显式稠密循环在 `atol=1e-5` 内完全重合。 |
| “为什么还保留原始基线文件不变？” | 所有改进全集中在独立目录 `experiments_E3_pure_cis/`（及第一代 `experiments_E_peak_boost/`），原有 `01_* / 02_* / a2r_model.py` 等基线文件零修改。 |
