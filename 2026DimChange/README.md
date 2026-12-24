# 2026DimChange — A2R-E3c 维度消融实验套件

本目录完整实现 [`A2R-E3c_维度消融实验计划.md`](../A2R-E3c_维度消融实验计划.md)，在不修改原 `experiments_E3_pure_cis/` 冻结源码的前提下，系统评估 `FastSparseCisA2R` 三个核心维度超参数：

- **Gene / Peak Embedding 维度 `d`**（基线 `64`）
- **Global MLP 隐藏维度 `H`**（基线 `256`）
- **Context Gate 低秩维度 `r`**（基线 `16`）

## 一、目录结构与模块职责

| 文件 | 职责 |
|---|---|
| `dim_config.py` | 六批数据默认路径、冻结训练超参数、理论参数量公式核算、四轮实验矩阵、Git/源码指纹 |
| `precheck_audit.py` | 第 2 节前置检查（无需训练）：数据对齐/泄露审计、纯稀疏训练集 Peak 检出率统计与固定分层、度数分布 |
| `dim_model.py` | 复用原 `FastSparseCisA2R`、参数实测与理论公式断言、Stage 1 checkpoint 兼容加载与 Cis 冻结位级校验、Gate 分布/饱和诊断 |
| `dim_metrics.py` | RNA 重构（MAE/MSE/SmoothL1/Pearson/Spearman）、Top-10/20/30 多 K 评价、检出率分层（不重排全局 Top-K）、多 seed Jaccard/Spearman 稳定性、第 6 节验证集守门引擎 |
| `dim_trainer.py` | 控制变量单组训练器（验证筛选期零 Test 接触、独立统计 Stage 1/2 耗时与峰值显存、NaN/OOM 防护）与最终冻结盲测评估器 |
| `dim_reporting.py` | 自动汇总 `summary.csv`（独立分列 `val_*` 与 `test_*`）、生成 4 张汇报图表与中文综合报告 `report.md` |
| `run_dim_ablation.py` | 统一 CLI 编排入口，支持分阶段运行、断点续跑与 Linux `--background` / `--status` 后台守护 |
| `test_dim_ablation.py` | 本机纯逻辑单元测试 + GPU 服务器 PyTorch 集成回归测试 |

---

## 二、按计划检查清单执行步骤（远程 GPU 服务器）

```bash
cd /cloud/cloud-ssd1/A2R_E3C/2026DimChange

# 0. 运行完整单元测试与小规模合成冒烟验证（含默认 64/256/16 与最小 4/32/4、冻结校验、Stage 1 复用）
python -B -m unittest test_dim_ablation -v
python run_dim_ablation.py --phase smoke

# 1. 前置检查与训练集 Peak 信息量统计（无需训练，核实实际 N/P/G/E/Dz 与无泄露）
python run_dim_ablation.py --phase precheck \
  --baseline-dir /cloud/cloud-ssd1/A2R/A2R_peak_gene/baseline_consensus \
  --rna /cloud/cloud-ssd1/data/rna_scvi_8batch_corrected.h5ad \
  --atac /cloud/cloud-ssd1/data/atac_consensus_peakvi.h5ad

# 核查 dimension_ablation/precheck_summary.md 确认数据与口径无误后再启动训练！

# 2. 第一轮：Embedding 维度 d 对照（E64 -> E16 -> E32 -> E08 -> E04，seed=0，仅用 val）
python run_dim_ablation.py --background --phase round1
python run_dim_ablation.py --status

# 3. 第二轮：固定 d*，Global 隐藏维度 H 对照（H256 复用 / H128 / H64 / H32，复用 d* 的 Stage 1 ckpt）
python run_dim_ablation.py --background --phase round2

# 4. 第三轮：固定 d*、H*，Context Gate 低秩维度 r 对照（R16 复用 / R08 / R04 / R32，复用同一 Stage 1 ckpt）
python run_dim_ablation.py --background --phase round3

# 5. 第四轮：原基线 (64,256,16) 与选出候选 (d*,H*,r*) 的三配对种子确认（seeds=0,1,2，仅用 val）
# （可选加 --backup-candidate 32,128,16 与 --interaction-check）
python run_dim_ablation.py --background --phase round4 --confirm-seeds 0,1,2

# 如需一次性串行跑完 precheck -> round1 -> round2 -> round3 -> round4（停在打开测试集之前）：
# python run_dim_ablation.py --background --phase all_val --confirm-seeds 0,1,2

# 6. 审阅 dimension_ablation/report.md 与多 seed 稳定性，确认冻结后执行唯一一次 Test 盲评：
python run_dim_ablation.py --phase freeze_test --confirm-freeze

# 7. 如需在去 scVI 的原始 counts 口径下独立运行一套（自动隔离输出目录）：
# python run_dim_ablation.py --phase precheck --rna-source counts --output-root dimension_ablation_raw_counts
```

---

## 三、主要输出产物（`dimension_ablation/`）

```text
dimension_ablation/
  plan_or_manifest.json          # 各轮实验记录、d*/H*/r* 决策依据与冻结状态
  precheck_summary.md            # 前置审计与训练集 Peak 检出率/度数统计报告
  precheck_audit.json            # 数据指纹、环境版本与理论参数量重算表
  peak_train_statistics.csv      # 训练集固化 Peak 检出率与分组（全模型共用）
  runs/
    d64_h256_r16_seed0/
      config_snapshot.json
      stage1_checkpoint_reference.json
      stage1_best.pt
      stage2_best.pt
      train.log
      training_history.csv
      val_metrics.json
      resource_metrics.json
      val_peak_gene_ranking.csv
      test_metrics.json          # 仅 freeze_test 后生成
      test_peak_gene_ranking.csv # 仅 freeze_test 后生成
  summary.csv                    # 全运行汇总表（严格分列 val_* 与 test_*）
  multiseed_stability.json       # 配对 seed Top-K Jaccard 与 Spearman 排序稳定性
  report.md                      # 综合中文报告（原模型 vs 最佳候选总表与局限声明）
  figures/
    precheck_peak_distribution.png
    fig1_dim_sensitivity_val_top30.png
    fig2_rna_reconstruction.png
    fig3_resource_tradeoff.png
    fig4_stratified_and_stability.png
```
