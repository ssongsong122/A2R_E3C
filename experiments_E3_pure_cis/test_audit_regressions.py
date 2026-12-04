"""针对 2026-12-04 独立复审报告确认的指标/模型/口径/文档缺陷的回归单元测试（无 GPU / 无 PyTorch 可直接运行）。"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

import common_e3 as ce3
import evaluate_filtered_dynamic_k as efdk
import export_peak_gene_tables as epg
import run_lobo_validation as rlv


class TestAuditRegressions(unittest.TestCase):
    def test_N01_strong_ref_preserves_model_ranking_and_row_order_invariance(self):
        # 复审反例：5 条边中只有 p4 是强边且分数最高，另有一条边预测分缺失（NaN），其余分低
        base_rows = [
            {"peak": "p0", "true_cor_score": np.nan, "true_cor_status": "constant_peak", "m": np.nan},
            {"peak": "p1", "true_cor_score": 0.02, "true_cor_status": "ok", "m": 0.10},
            {"peak": "p2", "true_cor_score": 0.03, "true_cor_status": "ok", "m": 0.20},
            {"peak": "p3", "true_cor_score": 0.01, "true_cor_status": "ok", "m": 0.30},
            {"peak": "p4", "true_cor_score": 0.50, "true_cor_status": "ok", "m": 0.95},
        ]
        df_fwd = pd.DataFrame(base_rows)
        df_rev = pd.DataFrame(list(reversed(base_rows))).reset_index(drop=True)

        res_fwd = epg._score_gene_method(df_fwd, "m", top_k=1, abs_rho_threshold=0.10)
        res_rev = epg._score_gene_method(df_rev, "m", top_k=1, abs_rho_threshold=0.10)

        self.assertEqual(res_fwd["k_ref_010"], 1)
        self.assertEqual(res_fwd["ref_010_hits"], 1)
        self.assertAlmostEqual(res_fwd["ref_010_accuracy_percent"], 100.0)
        self.assertEqual(res_rev["ref_010_hits"], res_fwd["ref_010_hits"])
        self.assertAlmostEqual(res_rev["ref_010_accuracy_percent"], res_fwd["ref_010_accuracy_percent"])

    def test_N02_top_k_excludes_nan_predictions_and_keeps_fixed_denom(self):
        # 复审反例：真值全有效，模型预测全为 NaN 时，禁止 Top-K 返回 100%
        df_all_nan = pd.DataFrame([
            {"peak": f"p{i}", "true_cor_score": 0.5 - 0.05 * i, "true_cor_status": "ok", "m": np.nan}
            for i in range(5)
        ])
        res_nan = epg._score_gene_method(df_all_nan, "m", top_k=30, abs_rho_threshold=0.10)
        self.assertEqual(res_nan["n_a2r_top_peaks"], 0)
        self.assertEqual(res_nan["n_top_peak_overlap"], 0)
        self.assertAlmostEqual(res_nan["a2r_top_peak_accuracy"], 0.0)
        self.assertEqual(res_nan["top_peak_status"], "no_valid_prediction")

        # 部分 NaN（5 条边仅 1 条有限预测且命中，其余 4 条 NaN）不得靠缩小分母获满分
        df_partial = pd.DataFrame([
            {"peak": "p0", "true_cor_score": 0.50, "true_cor_status": "ok", "m": 0.90},
            {"peak": "p1", "true_cor_score": 0.40, "true_cor_status": "ok", "m": np.nan},
            {"peak": "p2", "true_cor_score": 0.30, "true_cor_status": "ok", "m": np.nan},
            {"peak": "p3", "true_cor_score": 0.20, "true_cor_status": "ok", "m": np.nan},
            {"peak": "p4", "true_cor_score": 0.10, "true_cor_status": "ok", "m": np.nan},
        ])
        res_part = epg._score_gene_method(df_partial, "m", top_k=5, abs_rho_threshold=0.10)
        self.assertEqual(res_part["n_a2r_top_peaks"], 1)
        self.assertEqual(res_part["n_top_peak_overlap"], 1)
        self.assertAlmostEqual(res_part["a2r_top_peak_accuracy"], 0.2)

    def test_N03_binary_auprc_tie_handling_and_sklearn_equivalence(self):
        # 复审反例：全 0 同分预测，正例在前 vs 正例在后必须一致且等于 0.5
        s = np.zeros(4, dtype=np.float64)
        y1 = np.array([True, True, False, False])
        y2 = np.array([False, False, True, True])
        auc1, ap1 = efdk._binary_auroc_auprc(s, y1)
        auc2, ap2 = efdk._binary_auroc_auprc(s, y2)
        self.assertAlmostEqual(auc1, 0.5, places=12)
        self.assertAlmostEqual(auc2, 0.5, places=12)
        self.assertAlmostEqual(ap1, 0.5, places=12)
        self.assertAlmostEqual(ap2, 0.5, places=12)

        # 随机含大量同分矩阵与 sklearn 官方实现严格对齐
        rng = np.random.default_rng(123)
        for _ in range(10):
            scores = rng.choice([0.0, 0.1, 0.5, 0.9], size=50)
            y = rng.random(50) > 0.65
            if y.sum() == 0 or y.sum() == len(y):
                continue
            auc, ap = efdk._binary_auroc_auprc(scores, y)
            self.assertAlmostEqual(auc, float(roc_auc_score(y, scores)), places=12)
            self.assertAlmostEqual(ap, float(average_precision_score(y, scores)), places=12)

    def test_N04_stage1_proxy_metric_naming_and_no_stage2_constant_copy(self):
        # 源码与历史列契约检查：禁止再用 val_cis_spearman 命名代理相关性，Stage 2 不得复制常数
        trainer_txt = (SUITE_ROOT / "e3_trainer.py").read_text(encoding="utf-8")
        lobo_txt = (SUITE_ROOT / "run_lobo_validation.py").read_text(encoding="utf-8")
        self.assertNotIn("val_cis_spearman", trainer_txt)
        self.assertNotIn("val_cis_spearman", lobo_txt)
        self.assertIn("val_cis_rank_proxy", trainer_txt)
        self.assertIn("val_cis_rank_proxy", lobo_txt)

        # 顺序一致但非线性缩放的反例：真 Spearman 为 1，线性 Pearson 代理 < 1
        pred = np.array([1.0, 2.0, 3.0, 100.0])
        targ_rank = np.array([1.0, 2.0, 3.0, 4.0])
        true_sp = float(spearmanr(pred, targ_rank).statistic)
        proxy_pearson = float(np.corrcoef(pred, targ_rank)[0, 1])
        self.assertAlmostEqual(true_sp, 1.0, places=12)
        self.assertLess(proxy_pearson, 0.85)

    def test_F04_lobo_report_no_hardcoded_historical_constants(self):
        per_fold_df = pd.DataFrame([{
            "fold_index": 0, "test_batch": "B0",
            "n_train_cells": 60, "n_val_cells": 10, "n_test_cells": 10,
            "s1_mean_gene_pearson": 0.2, "e3c_mean_gene_pearson": 0.6,
            "global_only_mean_gene_pearson": 0.6, "e3c_mean_cell_pearson": 0.7,
        }])
        md = rlv.render_lobo_report(
            {"batch_key": "batch", "batch_source_used": "rna+atac", "n_batches": 2,
             "val_mode": "stratified_cell", "gold_engine": "snapatac2", "seed": 42},
            per_fold_df, pd.DataFrame(), pd.DataFrame(),
        )
        for bad_const in ("0.7917", "85.44%", "81.53%"):
            self.assertNotIn(bad_const, md)
        self.assertIn("0_2kb", md)
        self.assertIn("stage1_native_cis", md)

    def test_F05_exact_two_stage_deletion_saturation_formula_and_ast(self):
        # 复审反例：local_preclip=30, global=0, contrib=5 -> 删边前后局部均饱和到 20，真实差必须为 0
        delta_sat = ce3.exact_two_stage_deletion_delta(
            np.array([30.0]), np.array([0.0]), np.array([5.0])
        )
        self.assertAlmostEqual(float(delta_sat[0]), 0.0, places=12)

        # 未饱和区间校验：精确等于 softplus(2.0) - softplus(0.5)
        delta_lin = ce3.exact_two_stage_deletion_delta(
            np.array([2.0]), np.array([0.0]), np.array([1.5])
        )
        expected = math.log1p(math.exp(2.0)) - math.log1p(math.exp(0.5))
        self.assertAlmostEqual(float(delta_lin[0]), expected, places=10)

        # 核实 e3_model.py 已使用 local_logit_raw 与 global_logit 执行两层截断重算
        model_src = (SUITE_ROOT / "e3_model.py").read_text(encoding="utf-8")
        self.assertIn("local_logit_raw", model_src)
        self.assertIn("local_wo = torch.clamp(local_logit_raw[c_ids, g_ids] - contrib, -20.0, 20.0)", model_src)

    def test_F06_ndcg_all_nan_predictions_returns_zero(self):
        # 复审反例：5 条真值相等的有效边，预测全 NaN 时 NDCG 必须为 0（而非 1）
        df = pd.DataFrame([
            {
                "gene": "G0",
                "peak": f"p{i}",
                "true_cor_score": 0.25,
                "true_cor_status": "ok",
                "pred_nan": np.nan,
            }
            for i in range(5)
        ])
        summ, _, top_df = ce3.evaluate_all_metrics(df, "pred_nan", top_k=5, bootstrap_repeats=4, seed=42)
        self.assertAlmostEqual(float(top_df.iloc[0]["ndcg_at_k"]), 0.0, places=12)
        self.assertAlmostEqual(float(summ["ndcg_at_k_mean"]), 0.0, places=12)
        self.assertAlmostEqual(float(summ["top_macro_precision"]), 0.0, places=12)
        self.assertAlmostEqual(float(summ["finite_pred_fraction"]), 0.0, places=12)

    def test_F10_distance_bins_no_20000_overlap_and_counts_match_all(self):
        # 验证精确边界 0 / 2000 / 20000 / 250000 下三箱严格互斥且总边数求和等于 all
        rows = []
        for idx, dist in enumerate([0, 1999, 2000, 2001, 20000, 20001, 250000]):
            rows.append({
                "gene": "G0",
                "peak": f"p{idx}",
                "distance_to_tss": dist,
                "true_cor_score": 0.25,
                "true_cor_status": "ok",
                "m": 0.5 - 0.01 * idx,
            })
        edge_df = pd.DataFrame(rows)
        dist_df = rlv.evaluate_distance_bins(
            edge_df,
            [("m", "m", None)],
            top_k=30,
            bootstrap_repeats=4,
            seed=42,
            eval_fn=ce3.evaluate_all_metrics,
        )
        by_bin = dist_df.set_index("distance_bin")
        self.assertEqual(int(by_bin.loc["all", "n_edges"]), 7)
        self.assertEqual(int(by_bin.loc["0_2kb", "n_edges"]), 3)      # 0, 1999, 2000
        self.assertEqual(int(by_bin.loc["2_20kb", "n_edges"]), 2)     # 2001, 20000
        self.assertEqual(int(by_bin.loc["20_250kb", "n_edges"]), 2)   # 20001, 250000
        sub_sum = int(by_bin.loc["0_2kb", "n_edges"] + by_bin.loc["2_20kb", "n_edges"] + by_bin.loc["20_250kb", "n_edges"])
        self.assertEqual(sub_sum, int(by_bin.loc["all", "n_edges"]))
        self.assertEqual(int(by_bin.loc["0_2kb", "max_candidates_per_gene"]), 3)
        self.assertAlmostEqual(float(by_bin.loc["0_2kb", "frac_genes_le_topk"]), 1.0)

    def test_F11_resume_fingerprint_validates_all_dimensions(self):
        fp = rlv.build_resume_fingerprint(
            batch_key="batch",
            batches=["AK01", "AK04"],
            n_cells=100,
            cand_sha256="abc123",
            val_mode="stratified_cell",
            val_frac=0.1,
            gold_engine="snapatac2",
            skip_global_only=False,
            seed=42,
            stage1_epochs=30,
            stage2_epochs=30,
            batch_size=1024,
            rna_target_source="scvi_normalized",
            code_root=SUITE_ROOT,
        )
        rlv.validate_resume_fingerprint({"experiment_fingerprint": fp}, fp)

        # 缺失指纹必须报错
        with self.assertRaises(ValueError):
            rlv.validate_resume_fingerprint({}, fp)

        # 任一关键维度变化（如 seed / epochs / cand_sha256 / rna_target_source / code_sha256）必须报错
        for field, bad_val in [
            ("cand_sha256", "changed"),
            ("stage1_epochs", 25),
            ("seed", 43),
            ("gold_engine", "gpu_exact"),
            ("rna_target_source", "counts"),
            ("code_sha256", {"common_e3.py": "tampered"}),
        ]:
            prev_fp = dict(fp)
            prev_fp[field] = bad_val
            with self.assertRaises(ValueError, msg=f"Should reject mismatched {field}"):
                rlv.validate_resume_fingerprint({"experiment_fingerprint": prev_fp}, fp)

    def test_F15_plot_lobo_summary_preserves_negative_pearson(self):
        per_fold_df = pd.DataFrame([
            {
                "fold_index": 0, "test_batch": "B0",
                "n_train_cells": 60, "n_val_cells": 10, "n_test_cells": 10,
                "s1_mean_gene_pearson": -0.25,
                "e3c_mean_gene_pearson": 0.40,
                "global_only_mean_gene_pearson": 0.42,
                "e3c_mean_cell_pearson": 0.60,
            }
        ])
        captured_ylim = {}
        orig_subplots = rlv.plt.subplots

        def _capture_subplots(*args, **kwargs):
            fig, axes = orig_subplots(*args, **kwargs)
            orig_set_ylim = axes[0].set_ylim

            def _wrapped_ylim(*yl_args, **yl_kwargs):
                captured_ylim["panel_a"] = yl_args
                return orig_set_ylim(*yl_args, **yl_kwargs)

            axes[0].set_ylim = _wrapped_ylim
            return fig, axes

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "neg_test.png"
            with patch.object(rlv.plt, "subplots", side_effect=_capture_subplots):
                rlv.plot_lobo_summary(per_fold_df, pd.DataFrame(), out_png)
            self.assertTrue(out_png.is_file())
        self.assertIn("panel_a", captured_ylim)
        self.assertLess(float(captured_ylim["panel_a"][0]), -0.25)

    def test_within_batch_split_stratified_zero_leakage(self):
        labels = np.array(["AK01"] * 30 + ["SCC01"] * 40 + ["AK04"] * 30, dtype=object)
        splits = rlv.build_within_batch_split(labels, val_frac=0.1, test_frac=0.1, seed=42)
        self.assertEqual(len(splits), 1)
        sp = splits[0]
        self.assertEqual(sp["test_batch"], "within_batch_stratified_test")
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        self.assertEqual(len(set(tr) & set(va)), 0)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(len(set(va) & set(te)), 0)
        self.assertTrue(np.array_equal(np.sort(np.concatenate([tr, va, te])), np.arange(len(labels))))
        # 每个 batch 在 train / val / test 中均必须出现
        for b in ("AK01", "SCC01", "AK04"):
            self.assertIn(b, set(labels[tr]))
            self.assertIn(b, set(labels[va]))
            self.assertIn(b, set(labels[te]))

    def test_stratified_train_eval_subset_determinism(self):
        labels = np.array(["AK01"] * 50 + ["SCC01"] * 100 + ["AK04"] * 50, dtype=object)
        train_idx = np.arange(200, dtype=np.int64)
        l1, g1 = rlv.select_stratified_train_eval_indices(train_idx, labels, max_cells=40, seed=42)
        l2, g2 = rlv.select_stratified_train_eval_indices(train_idx, labels, max_cells=40, seed=42)
        self.assertEqual(len(l1), 40)
        self.assertTrue(np.array_equal(l1, l2))
        self.assertTrue(np.array_equal(g1, g2))
        self.assertTrue(np.array_equal(train_idx[l1], g1))
        # 验证抽样保持各 batch 大致比例 (10 : 20 : 10)
        sampled_batches = pd.Series(labels[g1]).value_counts().to_dict()
        self.assertEqual(sampled_batches, {"AK01": 10, "SCC01": 20, "AK04": 10})

        # 不超过 max_cells 时返回全集
        l_all, g_all = rlv.select_stratified_train_eval_indices(train_idx, labels, max_cells=500, seed=42)
        self.assertTrue(np.array_equal(g_all, train_idx))
        self.assertEqual(len(l_all), 200)

    def test_train_shuffle_permutation_global_and_within_batch(self):
        labels = np.array(["AK01"] * 15 + ["SCC01"] * 15 + ["AK04"] * 10, dtype=object)
        train_idx = np.arange(len(labels), dtype=np.int64)

        p_none = rlv.build_train_shuffle_permutation(train_idx, labels, mode="none", seed=42)
        self.assertTrue(np.array_equal(p_none, train_idx))

        p_glob = rlv.build_train_shuffle_permutation(train_idx, labels, mode="global", seed=42)
        self.assertFalse(np.array_equal(p_glob, train_idx))
        self.assertTrue(np.array_equal(np.sort(p_glob), train_idx))

        p_wb = rlv.build_train_shuffle_permutation(train_idx, labels, mode="within_batch", seed=42)
        self.assertFalse(np.array_equal(p_wb, train_idx))
        self.assertTrue(np.array_equal(np.sort(p_wb), train_idx))
        # 批内打乱必须严格保持每个细胞的批次归属不变
        self.assertTrue(np.array_equal(labels[p_wb], labels))

    def test_detailed_gene_metrics_and_train_mean_baseline_nan_status(self):
        rng = np.random.default_rng(7)
        yt = rng.normal(1.0, 0.5, size=(40, 3)).astype(np.float32)
        yt[:, 2] = 0.25  # 常数真值基因
        genes = ["G0", "G1", "G2"]

        # 常数训练集均值基线预测：方差为 0，Pearson 与 Spearman 必须全为 NaN，status='constant_prediction'
        mean_pred = np.broadcast_to(yt.mean(axis=0, keepdims=True), yt.shape).copy()
        df_mean, sum_mean = rlv.compute_detailed_gene_split_metrics(yt, mean_pred, genes)
        self.assertTrue(df_mean["pearson"].isna().all())
        self.assertTrue(df_mean["spearman"].isna().all())
        self.assertTrue((df_mean["status"] == "constant_prediction").all())
        self.assertIsNone(sum_mean["mean_gene_pearson"])
        self.assertEqual(sum_mean["n_defined_gene_pearson"], 0)

        # 线性加噪预测：G0/G1 应为 ok 且 Pearson > 0.8，G2 应为 constant_true
        noisy_pred = yt + rng.normal(0.0, 0.05, size=yt.shape)
        noisy_pred[:, 2] = yt[:, 2] + rng.normal(0.0, 0.05, size=40)
        df_ok, sum_ok = rlv.compute_detailed_gene_split_metrics(yt, noisy_pred, genes)
        self.assertEqual(df_ok.loc[0, "status"], "ok")
        self.assertEqual(df_ok.loc[2, "status"], "constant_true")
        self.assertGreater(float(df_ok.loc[0, "pearson"]), 0.95)
        self.assertTrue(np.isnan(df_ok.loc[2, "pearson"]))
        self.assertEqual(sum_ok["n_defined_gene_pearson"], 2)

    def test_cli_audit_flags_and_resume_fingerprint_new_fields(self):
        args = rlv.parse_args([
            "--folds", "0",
            "--split-scheme", "within_batch_new_cells",
            "--split-seed", "42",
            "--seed", "43",
            "--rna-source", "counts",
            "--rna-target-mode", "auto",
            "--shuffle-train-pairing", "within_batch",
            "--export-audit-artifacts",
            "--train-eval-max-cells", "2048",
        ])
        self.assertEqual(args.split_scheme, "within_batch_new_cells")
        self.assertEqual(args.split_seed, 42)
        self.assertEqual(args.seed, 43)
        self.assertEqual(args.rna_source, "counts")
        self.assertEqual(args.shuffle_train_pairing, "within_batch")
        self.assertTrue(args.export_audit_artifacts)
        self.assertEqual(args.train_eval_max_cells, 2048)

        fp1 = rlv.build_resume_fingerprint(
            batch_key="batch", batches=["AK01", "AK04"], n_cells=100, cand_sha256="abc",
            val_mode="stratified_cell", val_frac=0.1, gold_engine="snapatac2",
            skip_global_only=False, seed=42, stage1_epochs=30, stage2_epochs=30,
            batch_size=1024, rna_target_source="counts", split_scheme="lobo",
            split_seed=42, rna_target_mode="scale_log1p", shuffle_train_pairing="none",
            code_root=SUITE_ROOT,
        )
        fp2 = dict(fp1)
        fp2["shuffle_train_pairing"] = "within_batch"
        with self.assertRaises(ValueError):
            rlv.validate_resume_fingerprint({"experiment_fingerprint": fp1}, fp2)

    def test_evaluate_all_metrics_vectorized_matches_pandas_reference(self):
        # 构造故意包含非连续基因行、预测平分、abs_true 平分、NaN/inf/-inf、非 ok 状态、k_ref=0、
        # 小候选(n<=top_k)、常数预测、符号(0/正/负/NaN)、自定义 reference_col 等边界条件
        rows = [
            {"gene": "G_NORM", "peak": "p04", "m": 0.50, "m_sig": 0.50, "true_cor_score": 0.30, "true_cor_status": "ok", "custom_ref": True},
            {"gene": "G_SMALL", "peak": "s02", "m": 0.40, "m_sig": -0.40, "true_cor_score": -0.35, "true_cor_status": "ok", "custom_ref": True},
            {"gene": "G_NORM", "peak": "p01", "m": 0.50, "m_sig": -0.50, "true_cor_score": -0.45, "true_cor_status": "ok", "custom_ref": True},
            {"gene": "G_NORM", "peak": "p02", "m": 0.50, "m_sig": 0.00, "true_cor_score": 0.45, "true_cor_status": "ok", "custom_ref": True},
            {"gene": "G_NAN_PART", "peak": "n01", "m": np.nan, "m_sig": np.nan, "true_cor_score": 0.40, "true_cor_status": "ok", "custom_ref": True},
            {"gene": "G_NORM", "peak": "p03", "m": 0.20, "m_sig": 0.20, "true_cor_score": 0.05, "true_cor_status": "ok", "custom_ref": False},
            {"gene": "G_NORM", "peak": "p05", "m": np.nan, "m_sig": np.nan, "true_cor_score": 0.60, "true_cor_status": "constant_peak", "custom_ref": False},
            {"gene": "G_SMALL", "peak": "s01", "m": 0.40, "m_sig": 0.40, "true_cor_score": 0.35, "true_cor_status": "ok", "custom_ref": True},
            {"gene": "G_ZERO_REF", "peak": "z01", "m": 0.80, "m_sig": 0.80, "true_cor_score": 0.02, "true_cor_status": "ok", "custom_ref": False},
            {"gene": "G_ZERO_REF", "peak": "z02", "m": 0.10, "m_sig": -0.10, "true_cor_score": -0.05, "true_cor_status": "ok", "custom_ref": False},
            {"gene": "G_ALL_NAN", "peak": "a01", "m": np.nan, "m_sig": np.nan, "true_cor_score": 0.50, "true_cor_status": "ok", "custom_ref": True},
            {"gene": "G_ALL_NAN", "peak": "a02", "m": np.inf, "m_sig": np.inf, "true_cor_score": 0.20, "true_cor_status": "ok", "custom_ref": True},
            {"gene": "G_CONST_PRED", "peak": "c01", "m": 0.33, "m_sig": 0.33, "true_cor_score": 0.50, "true_cor_status": "ok", "custom_ref": True},
            {"gene": "G_CONST_PRED", "peak": "c02", "m": 0.33, "m_sig": -0.33, "true_cor_score": -0.20, "true_cor_status": "ok", "custom_ref": True},
            {"gene": "G_NAN_PART", "peak": "n02", "m": 0.70, "m_sig": 0.70, "true_cor_score": 0.05, "true_cor_status": "ok", "custom_ref": False},
            {"gene": "G_NO_OK", "peak": "x01", "m": 0.90, "m_sig": 0.90, "true_cor_score": np.nan, "true_cor_status": "constant_gene", "custom_ref": False},
        ]
        # 再追加一个较大的随机多基因块验证 tie 与秩均值完全一致
        rng = np.random.default_rng(123)
        for gi in range(8):
            gname = f"G_RAND_{gi}"
            for pi in range(45):
                sc = float(rng.choice([0.1, 0.2, 0.2, 0.5, 0.9]))
                if rng.random() < 0.05:
                    sc = np.nan
                tc = float(rng.uniform(-0.6, 0.6))
                st = "ok" if rng.random() > 0.05 else "constant_peak"
                rows.append({
                    "gene": gname,
                    "peak": f"rp_{gi}_{pi:02d}",
                    "m": sc,
                    "m_sig": sc * (1.0 if rng.random() > 0.3 else -1.0),
                    "true_cor_score": tc if st == "ok" else np.nan,
                    "true_cor_status": st,
                    "custom_ref": abs(tc) >= 0.25,
                })
        df = pd.DataFrame(rows)

        for ref_col in [None, "custom_ref"]:
            s_fast, r_fast, t_fast = ce3.evaluate_all_metrics(
                df, "m", signed_col="m_sig", reference_col=ref_col,
                abs_rho_threshold=0.10, top_k=3, bootstrap_repeats=50, seed=42,
            )
            s_ref, r_ref, t_ref = ce3._evaluate_all_metrics_pandas_fallback(
                df, "m", signed_col="m_sig", reference_col=ref_col,
                abs_rho_threshold=0.10, top_k=3, bootstrap_repeats=50, seed=42,
            )
            self.assertEqual(set(s_fast.keys()), set(s_ref.keys()))
            for k in s_ref:
                v1, v2 = s_fast[k], s_ref[k]
                if v2 is None or isinstance(v2, (str, int)):
                    self.assertEqual(v1, v2, msg=f"key={k}")
                else:
                    self.assertAlmostEqual(float(v1), float(v2), delta=1e-12, msg=f"key={k}")
            pd.testing.assert_frame_equal(r_fast, r_ref, rtol=1e-12, atol=1e-12)
            pd.testing.assert_frame_equal(t_fast, t_ref, rtol=1e-12, atol=1e-12)

    def test_evaluate_all_metrics_duplicate_peaks_fallback(self):
        df = pd.DataFrame([
            {"gene": "G1", "peak": "p1", "m": 0.9, "m_sig": 0.9, "true_cor_score": 0.4, "true_cor_status": "ok"},
            {"gene": "G1", "peak": "p1", "m": 0.2, "m_sig": 0.2, "true_cor_score": 0.1, "true_cor_status": "ok"},
            {"gene": "G1", "peak": "p2", "m": 0.5, "m_sig": -0.5, "true_cor_score": -0.3, "true_cor_status": "ok"},
        ])
        s_fast, r_fast, t_fast = ce3.evaluate_all_metrics(df, "m", signed_col="m_sig", top_k=2, bootstrap_repeats=10, seed=42)
        s_ref, r_ref, t_ref = ce3._evaluate_all_metrics_pandas_fallback(df, "m", signed_col="m_sig", top_k=2, bootstrap_repeats=10, seed=42)
        self.assertEqual(s_fast["ref_hits"], s_ref["ref_hits"])
        pd.testing.assert_frame_equal(r_fast, r_ref, rtol=1e-12, atol=1e-12)
        pd.testing.assert_frame_equal(t_fast, t_ref, rtol=1e-12, atol=1e-12)

    def test_compute_detailed_gene_split_metrics_skip_spearman_and_rankdata_equivalence(self):
        rng = np.random.default_rng(19)
        yt = rng.normal(1.5, 0.7, size=(64, 5)).astype(np.float64)
        yp = yt + rng.normal(0.0, 0.2, size=yt.shape)
        # 人为加入大量 ties 检验 average rank 一致性
        yt[:20, 0] = 0.0
        yp[:15, 0] = 0.0
        genes = [f"G{i}" for i in range(5)]

        df_full, sum_full = rlv.compute_detailed_gene_split_metrics(yt, yp, genes, compute_spearman=True)
        df_skip, sum_skip = rlv.compute_detailed_gene_split_metrics(yt, yp, genes, compute_spearman=False)

        np.testing.assert_allclose(df_full["pearson"].to_numpy(), df_skip["pearson"].to_numpy(), rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(sum_full["mean_gene_pearson"], sum_skip["mean_gene_pearson"], delta=1e-12)
        self.assertTrue(df_skip["spearman"].isna().all())
        self.assertIsNone(sum_skip["mean_gene_spearman"])
        self.assertEqual(sum_skip["n_defined_gene_spearman"], 0)

        # 与 pandas Series.corr(method="spearman") 精确对照
        for gi in range(len(genes)):
            ref_sp = float(pd.Series(yt[:, gi]).corr(pd.Series(yp[:, gi]), method="spearman"))
            self.assertAlmostEqual(float(df_full.loc[gi, "spearman"]), ref_sp, delta=1e-12)

    def test_host_cache_roundtrip_and_invalidation(self):
        from scipy import sparse

        rng = np.random.default_rng(2026)
        n_cells, n_genes, n_peaks = 12, 5, 7
        raw_csr = sparse.csr_matrix((rng.random((n_cells, n_peaks)) > 0.6).astype(np.float32))
        peakvi_all = rng.normal(size=(n_cells, 4)).astype(np.float32)
        target_all = rng.uniform(0.0, 3.0, size=(n_cells, n_genes)).astype(np.float32)
        raw_rna_genes_all = rng.uniform(0.0, 10.0, size=(n_cells, n_genes)).astype(np.float32)
        batch_info = {
            "batch_key": "batch",
            "source_used": "rna",
            "batches": ["AK01", "AK04"],
            "counts": {"AK01": 6, "AK04": 6},
            "labels": np.asarray(["AK01"] * 6 + ["AK04"] * 6, dtype=object),
        }
        base_kw = dict(
            artifact_id="art1", cand_sha256="cand1", atac_size=100, atac_mtime_ns=1000,
            atac_raw_counts_source="X", global_embed_key="X_peakvi",
            rna_size=200, rna_mtime_ns=2000, rna_source_used="scvi_normalized",
            effective_rna_mode="log1p", rna_target_scale=1e4, rna_target_clip_max=10.0,
            batch_key="batch", batch_source="auto",
            n_cells=n_cells, n_genes=n_genes, n_local_peaks=n_peaks,
        )
        h1, payload1 = rlv.build_host_cache_key(**base_kw)
        h2, _ = rlv.build_host_cache_key(**{**base_kw, "rna_source_used": "counts"})
        self.assertNotEqual(h1, h2)

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "host_cache"
            saved_p = rlv.save_host_cache(
                cache_dir, h1, payload1,
                raw_csr=raw_csr, peakvi_all=peakvi_all, target_all=target_all,
                raw_rna_genes_all=raw_rna_genes_all, target_audit={"selected_mode": "log1p"},
                batch_info=batch_info, rna_target_mode_used="log1p", has_raw_counts_layer=True,
            )
            self.assertTrue(saved_p.is_file())
            loaded = rlv.load_host_cache(
                cache_dir, h1,
                expected_n_cells=n_cells, expected_n_genes=n_genes, expected_n_local_peaks=n_peaks,
            )
            self.assertIsNotNone(loaded)
            np.testing.assert_allclose(loaded["raw_csr"].toarray(), raw_csr.toarray())
            np.testing.assert_allclose(loaded["peakvi_all"], peakvi_all)
            np.testing.assert_allclose(loaded["target_all"], target_all)
            np.testing.assert_allclose(loaded["raw_rna_genes_all"], raw_rna_genes_all)
            self.assertTrue(np.array_equal(loaded["batch_info"]["labels"], batch_info["labels"]))
            self.assertTrue(loaded["has_raw_counts_layer"])

            # 参数改变导致 key 变化 -> 必须自动失效返回 None
            self.assertIsNone(
                rlv.load_host_cache(
                    cache_dir, h2,
                    expected_n_cells=n_cells, expected_n_genes=n_genes, expected_n_local_peaks=n_peaks,
                )
            )
            # 期望维度不一致也必须失效返回 None
            self.assertIsNone(
                rlv.load_host_cache(
                    cache_dir, h1,
                    expected_n_cells=n_cells + 1, expected_n_genes=n_genes, expected_n_local_peaks=n_peaks,
                )
            )

    def test_cli_parses_host_cache_dir(self):
        args = rlv.parse_args(["--folds", "0", "--host-cache-dir", "/tmp/my_host_cache"])
        self.assertEqual(args.host_cache_dir, Path("/tmp/my_host_cache"))
        args_default = rlv.parse_args(["--folds", "0"])
        self.assertIsNone(args_default.host_cache_dir)


if __name__ == "__main__":
    unittest.main(verbosity=2)
