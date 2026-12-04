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


if __name__ == "__main__":
    unittest.main(verbosity=2)
