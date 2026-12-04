# A2R 长期开发规范

## 接管顺序与目标

先读 `HANDOVER.md`、`MIGRATION.md`、`TASKS.md`，再读 `A2R项目完整总结_内容架构与当前问题_20261124.md` 和目标模块 README。两阶段接口以 `A2R_two_stage_notes.md` 为依据；历史文档中的服务器状态不是当前状态。

本项目研究配对单细胞 ATAC→RNA 预测、候选 peak–gene 排序及细胞结构保留。代码实现、合成验证、真实数据结果、生物学解释必须分别表述；相关性和模型敏感性不能称为因果调控验证。

## 修改边界

- 最小改动，只修改任务所需文件；不顺手重构、不批量同步历史副本、不删除失败运行。提交和推送须有用户授权。
- `A2R_VAE.py` 是原始数值回归基准。未经明确任务授权，不修改它，也不改变 A 的预处理、训练目标、损失、split、候选筛选、模型层结构及随机数行为。
- 保留根目录、`experiments_BCD/`、`A2R_BCD_Slurm/` 与历史补丁目录的身份差异。根目录局部删除与 B/C/D 稳定实现不是可随意替换的同一版本。
- 原始 h5ad、checkpoint、metadata、候选 CSV、fixed_split、历史结果和日志只读。新运行使用新输出目录，不覆写、重新序列化或重排已有产物。
- 不导入顶层训练脚本做检查：其顶层会创建目录并执行流程。语法检查用 AST；原逻辑测试由现有测试提取 AST。

## 数据与数值约束

- RNA corrected 来源 `layers/scvi_normalized`；ATAC 特征 `X`；可及性 mask 是 `layers/counts > 0`。不得混用 corrected 特征、raw mask 与变换后 RNA target。
- checkpoint、metadata、gene/peak/barcode 顺序、原始列映射、候选 CSV 和 split 必须匹配。路径改变用已有覆盖接口；禁止重建映射来绕过校验。
- 历史稠密 HVG 原地变换影响旧 target。按 `experiments_BCD/RNA_TARGET_FIX.md` 核验回放；不能只用标准差匹配证明 target 身份，也不能悄悄修正 A 后继续比较旧实验。
- 推理须同时 `model.eval()` 和 deterministic latent；局部删除固定 z/global，完整输入扰动重算全部分支，两者不可混称。
- 保持数值检查门槛；禁止 Python `-O`。异常先查来源与实现，不为通过测试自动放宽阈值。
- train 用于训练和 teacher，val 用于选模，test 不用于调参。探索性 test 结论必须标注，正式泛化需独立数据。
- 人工审核前的皮肤候选注释与 Leiden 编号不是真实标签。MSE 必须使用经核验的实际训练 target。

## 工程与验收

- 遵循现有 Python 脚本、snake_case、四空格缩进及模块顶部配置风格；保留英文变量/公式、中文说明。不新建与现有环境文件冲突的依赖体系。
- 相关变更运行对应合成测试，真实数据/GPU 未运行即标记未验证。B/C/D 测试分进程运行，避免同名 `a2r_model` 导入串用。
- 根目录测试使用 `python -B -m unittest test_a2r test_pred_cor_score test_evaluate_pred_cor_agreement -v`；不要直接执行 `test_a2r.py` 覆盖历史 `validation_report.json`。
- 记录命令、版本、退出码、失败和 skip；保存新日志到独立目录。数据迁移按清单 SHA256 验证。
- 密钥只放私有环境/凭据管理，不写文档、源码或普通压缩包。`.env.example` 仅包含占位配置；当前代码不自动读取 `.env`。
