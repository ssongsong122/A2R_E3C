# A2R-E3c LOBO 完整流程与结果审查包（Audit Bundle）

本审查包整理了 **A2R-E3c（Pure-Cis + PeakVI 残差正则 / 跨批次留一验证 LOBO）** 的完整源码、Consensus ATAC 重建流程、修复前（8-batch 原始数据）与修复后（6-batch 500 bp Consensus 数据）的 LOBO 验证结果、整理后的指标汇总表、逐行源码审查手册，以及全量文件 `SHA256` 校验清单，供独立审查智能体（Reviewing Agent）核查项目改动、指标计算口径与数据完整性。

---

## 1. 修复背景与核心问题定位

1. **修复前（8-batch 原始数据崩溃原因）**：
   - 原始 `atac_peakvi_processed.h5ad` 包含 `1,596,671` 个外连接（outer-joined）peaks，其中 `1,590,386`（`99.61%`）仅在单一 batch 中非零，`0` 个 peak 在全部 8 个 batch 共享；与此同时，RNA 数据（`rna_scvi_8batch_corrected.h5ad`）状态健康（`30,133 / 36,601` 基因在全部 8 个 batch 共享）。
   - 由于跨批次 cis-peak 坐标不对齐，8 折 LOBO 验证中 `train_real_rna_ceiling` Micro P@K 仅 `1.35% ± 0.26%`，`stage1_native_cis` Micro P@K 仅 `29.21% ± 10.81%`（S1 Gene Pearson mean `0.0041`）。
2. **Consensus ATAC 重建（6-batch 500 bp 统一特征空间）**：
   - 通过 `rebuild_consensus_atac.py` 从各样本 fragments 生成统一 500 bp 非重叠 Consensus peaks 并重训 PeakVI。
   - 在 GPU 服务器上完成 6 个匹配批次（`AK01`, `AK04`, `AK06`, `SCC01`, `SCC04`, `SCC06`）重建（`AK07`, `SCC07` 因缺少 `seekgene07` fragments 跳过），产出：
     - `70,093` 个细胞、`464,206` 个 Consensus peaks、`123,207` 个 union cis peaks、`1,877` 个有效基因（`1` 个丢弃）、`173,148` 条候选边，`has_peakvi: true`。
     - 跨批次共享质量：`463,683`（`99.89%`）个 peaks 在全部 6 个 batch 共享，仅在 1 个 batch 出现的 peak 为 `0`（`0.0%`）。
     - （注：`results/lobo_after_consensus_6batch/consensus_baseline_summary_server_record.json` 为用户提供的服务器端命令行标准输出记录，已标注来源 provenance。）

---

## 2. 压缩包目录结构

```text
A2R_E3c_LOBO_full_audit_bundle_20261201.zip
├── AUDIT_README.md                                      # 本审查总导航文档
├── MANIFEST_SHA256.txt                                  # 全包每个文件的字节大小与 SHA256 校验值
├── source/
│   └── experiments_E3_pure_cis/                         # E3、LOBO 与 Consensus 重建完整源码与单元测试（10 个文件）
│       ├── common_e3.py                                 # 公共指标与相关性/SNAP 计算（evaluate_all_metrics 等）
│       ├── e3_model.py                                  # E3 稀疏模型与局部精确删除
│       ├── e3_trainer.py                                # E3 训练与评估循环（evaluate_split_e3 等）
│       ├── run_E3_suite.py                              # E3a/E3b/E3c 超参配置与运行入口
│       ├── test_e3.py                                   # E3 核心模块单元测试
│       ├── run_lobo_validation.py                       # 跨批次留一验证（LOBO）完整流水线
│       ├── test_lobo.py                                 # LOBO 逻辑单元测试
│       ├── rebuild_consensus_atac.py                    # Consensus ATAC 重建与 PeakVI/Baseline 生成脚本
│       ├── test_rebuild_consensus.py                    # Consensus 重建逻辑单元测试
│       └── README.md                                    # 项目说明与 LOBO 文档（含第 7 节）
├── audit_tables/                                        # 针对 E3c gpu_pred_cor (all) 整理的可审阅表格与源码手册
│   ├── E3c_gpu_pred_cor_all_summary.csv                 # 6 折逐折与汇总统计表（10 行：6 folds + Mean/SD_ddof1/Min/Max）
│   ├── E3c_per_gene_lobo_metrics.csv                    # 1,877 个基因的跨折 LOBO 指标明细表
│   └── E3c_gpu_pred_cor_源码审查手册.md                  # 指标计算链路与逐函数/行号审查手册
└── results/
    ├── lobo_after_consensus_6batch/                     # 修复后 6-batch Consensus LOBO 全部轻量化结果（31 个源自压缩包的文件 + 1 个服务器输出记录 JSON）
    └── lobo_before_broken_8batch/                       # 修复前 8-batch 原始数据 LOBO 全部轻量化结果（39 个文件）
```

---

## 3. 修复前后 LOBO 核心指标对比

| 实验阶段 / 模型分支 | `all` Micro P@K | `20_250kb` Micro P@K | Gene Pearson Mean | 其他关键指标 |
| --- | --- | --- | --- | --- |
| **修复前 (8-batch 原始数据)** | | | | |
| `train_real_rna_ceiling` | `1.35% ± 0.26%` | - | - | - |
| `stage1_native_cis` | `29.21% ± 10.81%` | - | `0.0041` | - |
| `e3c_gpu_pred_cor (all)` | `62.99% ± 9.81%` | - | `0.2032` | - |
| `global_only_gpu_pred_cor (all)` | `66.03% ± 10.36%` | - | `0.2042` | - |
| `distance_baseline (all)` | `43.32% ± 7.35%` | - | - | - |
| **修复后 (6-batch Consensus)** | | | | |
| `train_real_rna_ceiling` | `60.71% ± 4.27%` | `58.47% ± 5.26%` | - | - |
| `stage1_native_cis` (零 PeakVI) | `57.49% ± 3.70%` | `54.93% ± 4.74%` | `0.1722` | - |
| `stage1_gpu_pred_cor` (零 PeakVI) | `57.86% ± 6.23%` | `58.83% ± 7.63%` | - | - |
| `e3c_exact_local_deletion` | `66.63% ± 3.50%` | `64.17% ± 3.97%` | - | - |
| **`e3c_gpu_pred_cor (all)`** | **`82.67% ± 2.66%`** (`82.666550%`) | **`82.29% ± 3.04%`** | **`0.6971`** (`0.697053`) | Macro `76.57% ± 4.83%`；Top-30 Macro `71.15% ± 2.64%`；Full Spearman `0.5866 ± 0.0384`；NDCG@30 `0.8617 ± 0.0147`；Sign Agreement `80.57% ± 4.00%`；Cell Pearson `0.8653` |
| `global_only_gpu_pred_cor` | `84.81% ± 2.03%` | `84.35% ± 1.99%` | `0.7004` | - |
| `distance_baseline` | `19.12% ± 3.13%` | `9.68%` | - | - |

### 科学边界声明（Scientific Boundary）

- **`Stage 1 Pure-Cis`**（`stage1_native_cis` / `stage1_gpu_pred_cor`）：完全不使用 `PeakVI`，也不使用任何测试批次（held-out test batch）统计量。
- **`Stage 2 (E3c)` 与 `Global-Only`**：所使用的 `obsm['X_peakvi']` 是在 6 个批次的 Consensus ATAC 上以**无监督方式（不接触 RNA 表达矩阵）**联合预训练得到的潜在表示；在每个 LOBO 折叠内，`peakvi_mean` 与 `peakvi_std` 严格仅基于训练集细胞索引 `fold_train_idx` 重新计算并用于标准化，未泄漏测试批次标签或测试集统计量。

---

## 4. 审查智能体建议核查流程

1. **校验文件完整性**：解压后对照根目录 `MANIFEST_SHA256.txt` 验证所有源码与结果文件哈希值。
2. **审查核心指标与源码口径**：
   - 先阅读 `audit_tables/E3c_gpu_pred_cor_源码审查手册.md`，对照 `source/experiments_E3_pure_cis/common_e3.py`、`e3_model.py`、`e3_trainer.py` 与 `run_lobo_validation.py` 核验所有数值、防泄漏划分（`build_lobo_splits`、`FoldDatasetView`）与指标公式。
   - 交叉比对 `audit_tables/E3c_gpu_pred_cor_all_summary.csv`、`audit_tables/E3c_per_gene_lobo_metrics.csv` 与 `results/lobo_after_consensus_6batch/` 中的原始汇总 CSV。
3. **运行单元测试（无 GPU / 无 PyTorch 环境亦可验证纯逻辑测试）**：
   ```bash
   cd source/experiments_E3_pure_cis
   python -B -m unittest discover -s . -p "test_*.py" -v
   ```
   （注：本地无 `torch` 环境下，依赖 `torch` 的端到端测试会自动跳过，纯逻辑测试全部可执行。）
