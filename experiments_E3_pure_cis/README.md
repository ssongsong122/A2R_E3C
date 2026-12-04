# E3 纯净零 SnapATAC2 标签加速实验套件（Pure-Cis + GPU 全常驻稀疏计算）

## 一、核心目标
在**完全不使用任何 SnapATAC2 相关性分数参与训练、损失函数或选模**的严格条件下：
1. **极致提速，充分压榨 8C CPU / 64GB RAM / 24GB RTX 4090 性能**：
   - 将 `train` / `val` / `test` 稀疏 ATAC CSR 矩阵、`PeakVI` 全局潜变量、干净 `scale_log1p` RNA target 及 `train` 秩标准化目标一次性全部常驻 GPU 显存（总计 < 1.6 GB）；
   - 通过 `peak -> edge` 静态查表与非零边 `index_add_` 彻底消除 CPU→GPU 批次拷贝和稀疏转稠密瓶颈，配合 `BF16` 混合精度与大 Batch (`1024`)，将单轮训练从 ~127 秒压降至数秒级别；
   - 新增 GPU 向量化 Spearman 推理层（`gpu_fast_spearman_scores`）：在旧 8-batch 测试集历史实测中端到端推理约 `6.39 s`（包含前向推理 `~0.09 s`），相对 `SnapATAC2` (`~90.32 s`) 提速约 `~14×`；其中 `fixed-PeakVI` 局部顺式删除（`compute_exact_local_deletion_sparse`）约 `0.04 s`（修复 N06 口径）。
2. **从模型架构本身拉高纯深度模型选峰准确率**：
   - **方差归一化稀疏输入** + **高比例随机 Peak Dropout (`p=0.70`)**：打破 128 个候选峰共线性竞争与正负权重抵消，迫使模型从“偏效应”对齐到真实边际调控贡献；
   - **顺式秩对齐监督（纯 RNA 秩 z-score）**：直接对齐相关性所关心的跨细胞相对排序；
   - **Cis-First 两阶段解耦训练（`E3b` / `E3c`）**：彻底根治 Global 支路“偷信号”导致的准确率倒退。

## 二、包含的三个递进对比实验
- **`E3a_pure_cis_dropout`**：纯顺式无 Global 基线（Stage 1 单独训练 35 epoch），检验纯局部模型自身选峰的独立上限。
- **`E3b_cis_first_two_stage`**：Stage 1（30 epoch）训好顺式分支后严格冻结权重，Stage 2（30 epoch）接入 `PeakVI` 高速全局残差，兼顾顺式高精度与高 RNA 重构。
- **`E3c_context_gated_cis`**：在 `E3b` 基础上，Stage 2 叠加零初始化的低秩细胞上下文门控顺式调制，检验细胞亚群动态交互是否进一步提升 `exact_local_deletion`。

## 三、远程服务器运行步骤

将 `experiments_E3_pure_cis.zip` 上传至 `/cloud/cloud-ssd1/A2R/` 后执行：

```bash
cd /cloud/cloud-ssd1/A2R
unzip -o experiments_E3_pure_cis.zip
cd experiments_E3_pure_cis

# 1. 运行全套单元测试（验证稀疏前向、精确删除与 GPU Spearman 与 SciPy/稠密参考完全一致）
python -B -m unittest test_e3 -v

# 2. 一键后台串行跑完 E3a + E3b + E3c（自动共用单份 GPU 显存数据 + 复用 shared_snap_cache）
python run_E3_suite.py --background --only all

# 3. 实时监控进度与日志
python run_E3_suite.py --status
tail -f background_runs/*/suite.log

# 4. 零重训导出与 Avalidate 同格式的逐基因准确率表及逐 peak-gene 对照明细
python export_peak_gene_tables.py --top-k 30 --genes IGHG1,KRT5,DSP

# 5. 零重训对 SnapATAC2 先按 BH-FDR<0.05 + 多档 |ρ| 阈值过滤有效 peak，再做逐基因动态 K_g 评测
python evaluate_filtered_dynamic_k.py --fdr 0.05 --thresholds 0.05,0.08,0.10,0.15,0.20

# 6. 零重训生成 E3c 测试集预测基因表达的 UMAP 对照图、坐标与轻量化回传压缩包
python export_e3_umap.py
# 如需同时导出全部 88,924 细胞的预测 UMAP：
# python export_e3_umap.py --include-all-cells

# 7. LOBO 留一批次跨样本（Leave-One-Batch-Out）严谨验证
# 7.1 先运行 LOBO 单元测试（在 GPU/PyTorch 环境下自动执行含端到端断点续跑在内的全部测试）
python -B -m unittest test_lobo -v

# 7.2 仅读取 obs 探测 8 个 batch 的列名（不加载全矩阵）
python run_lobo_validation.py --inspect-batches

# 7.3 先跑单折快验（例如第 0 折，确认 batch 列名与流程通畅；若自动识别有歧义则加 --batch-key <列名>）
python run_lobo_validation.py --folds 0

# 7.4 一键后台守护运行全 8 折 LOBO 验证（含 Stage 1 零 PeakVI / Stage 2 E3c / Global-Only 消融 / 分距离区间 / 跨批次真 RNA 上限）
python run_lobo_validation.py --background --folds all
python run_lobo_validation.py --status
tail -f lobo_background_runs/*/lobo.log
```

> 若全 8 折中途中断，可用 `--resume-dir runs/LOBO/lobo_<时间戳> --folds all` 断点续跑已完成折之外的剩余折；跑完后自动产出 `lobo_report.md`、`lobo_summary_plot.png` 与 `lobo_results_lightweight.tar.gz`（可直接回传本地查看）。

## 四、从原始 SeekGene Fragments 重建统一 Consensus Peak 并复跑 E3c & LOBO

```bash
# 1. 默认会递归扫描 /cloud/cloud-ssd1/data 下全部 seekgene* 子目录中的 *fragments.tsv.gz（也可逗号分隔显式指定多个目录，如 /cloud/cloud-ssd1/data/seekgene01,/cloud/cloud-ssd1/data/seekgene04,/cloud/cloud-ssd1/data/seekgene06）
cd /cloud/cloud-ssd1/A2R/experiments_E3_pure_cis
python -B -m unittest test_rebuild_consensus -v

# 2. 几秒钟快速核对 fragments 文件与 RNA batch 的 barcode 交集匹配率
# （缺少 seekgene07 的 AK07/SCC07 时加 --allow-partial-batches）
python rebuild_consensus_atac.py --allow-partial-batches --dry-run-match
# 如需仅扫描指定多个目录：
# python rebuild_consensus_atac.py --fragments-dir /cloud/cloud-ssd1/data/seekgene01,/cloud/cloud-ssd1/data/seekgene04,/cloud/cloud-ssd1/data/seekgene06 --allow-partial-batches --dry-run-match

# 3. 后台运行完整重建（默认 merge_existing 合并 + 6进程并行导入定量 + batch_size=512 PeakVI 重训，约 6-10 分钟）
python rebuild_consensus_atac.py --background --allow-partial-batches
python rebuild_consensus_atac.py --status
tail -f rebuild_background_runs/*/rebuild.log

# 4. 用全新共识 ATAC 矩阵重跑 E3c 与 LOBO 跨样本验证（输出目录与旧结果隔离）
python run_E3_suite.py --background --only E3c \
  --baseline-dir /cloud/cloud-ssd1/A2R/A2R_peak_gene/baseline_consensus \
  --atac /cloud/cloud-ssd1/data/atac_consensus_peakvi.h5ad

python run_lobo_validation.py --background --folds all \
  --baseline-dir /cloud/cloud-ssd1/A2R/A2R_peak_gene/baseline_consensus \
  --atac /cloud/cloud-ssd1/data/atac_consensus_peakvi.h5ad \
  --snap-cache-dir /cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_snap_cache_consensus
```

## 五、修复后 1 折先导可审计验证命令（2026-12-04 新增）

以下四条命令用于独立生成可审计的新 `run_id` 目录（自动导出逐轮 `train_eval/val` 曲线、三模型 `best/final` 权重、压缩预测 `.npz`、全边 `.csv.gz` 与均值基线）；加上 `--host-cache-dir` 后，同数据源的后续启动可直接秒级复用宿主预处理矩阵：

```bash
# 1) Fold 0 (AK01) + leave_one_val_batch 验证 + scvi_normalized 完整审计导出
python run_lobo_validation.py --folds 0 --val-mode leave_one_val_batch --export-audit-artifacts \
  --baseline-dir /cloud/cloud-ssd1/A2R/A2R_peak_gene/baseline_consensus \
  --atac /cloud/cloud-ssd1/data/atac_consensus_peakvi.h5ad \
  --output-root runs/LOBO_audit_pilot_scvi \
  --snap-cache-dir /cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_snap_cache_consensus_v2 \
  --host-cache-dir /cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_host_cache_consensus

# 2) 同划分下剥离 scVI 的原始 layers/counts (逐细胞 CP10K + log1p) 对照
python run_lobo_validation.py --folds 0 --val-mode leave_one_val_batch --rna-source counts --export-audit-artifacts \
  --baseline-dir /cloud/cloud-ssd1/A2R/A2R_peak_gene/baseline_consensus \
  --atac /cloud/cloud-ssd1/data/atac_consensus_peakvi.h5ad \
  --output-root runs/LOBO_audit_pilot_raw_counts \
  --snap-cache-dir /cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_snap_cache_consensus_v2 \
  --host-cache-dir /cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_host_cache_consensus

# 3) 同批次留出新细胞对照 (within_batch_new_cells)
python run_lobo_validation.py --split-scheme within_batch_new_cells --export-audit-artifacts \
  --baseline-dir /cloud/cloud-ssd1/A2R/A2R_peak_gene/baseline_consensus \
  --atac /cloud/cloud-ssd1/data/atac_consensus_peakvi.h5ad \
  --output-root runs/LOBO_audit_pilot_within_batch \
  --snap-cache-dir /cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_snap_cache_consensus_v2 \
  --host-cache-dir /cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_host_cache_consensus

# 4) 训练集批内配对打乱负对照 (shuffle-train-pairing within_batch)
python run_lobo_validation.py --folds 0 --val-mode leave_one_val_batch --shuffle-train-pairing within_batch --export-audit-artifacts \
  --baseline-dir /cloud/cloud-ssd1/A2R/A2R_peak_gene/baseline_consensus \
  --atac /cloud/cloud-ssd1/data/atac_consensus_peakvi.h5ad \
  --output-root runs/LOBO_audit_pilot_shuffle_wb \
  --snap-cache-dir /cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_snap_cache_consensus_v2 \
  --host-cache-dir /cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_host_cache_consensus
```
