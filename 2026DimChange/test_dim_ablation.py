"""2026DimChange 维度消融实验套件单元测试。

覆盖两层测试：
1. 纯数学/逻辑/统计/守门/报告/画图测试（本机无 PyTorch/GPU 亦可 100% 运行通过）；
2. PyTorch 模型参数实测、前向/反向、Stage 1->2 复用、Cis 冻结校验、不兼容维度拒绝与端到端冒烟（有 torch 时自动运行）。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy import sparse

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

from dim_config import (
    AcceptanceThresholds,
    BASELINE_DIMS,
    EXPECTED_6BATCH_SPEC,
    DimAblationConfig,
    build_theoretical_ablation_table,
    make_run_id,
    parse_dim_triple,
    save_json_safe,
    theoretical_param_counts,
)
from dim_metrics import (
    check_acceptance_gate,
    compute_multiseed_ranking_stability,
    compute_rna_reconstruction_metrics,
    evaluate_peak_gene_multi_k,
    evaluate_stratified_by_peak_bin,
    select_round_winner,
    summarize_multiseed_values,
)
from dim_reporting import build_summary_and_report
from precheck_audit import (
    assign_peak_freq_bins,
    compute_train_peak_statistics,
    plot_precheck_peak_distribution,
    render_precheck_markdown,
)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestDimAblationCore(unittest.TestCase):
    def test_all_python_files_parse(self):
        py_files = sorted(SUITE_ROOT.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 6)
        for fp in py_files:
            ast.parse(fp.read_text(encoding="utf-8-sig"), filename=str(fp))

    def test_theoretical_param_formulas_match_plan_exact(self):
        """逐项核对《A2R-E3c_维度消融实验计划.md》第 3/4 节全部理论参数量数字。"""
        P = EXPECTED_6BATCH_SPEC["n_local_peaks"]  # 123,207
        G = EXPECTED_6BATCH_SPEC["n_genes"]        # 1,877
        E = EXPECTED_6BATCH_SPEC["n_edges"]        # 173,148
        Dz = EXPECTED_6BATCH_SPEC["peakvi_dim"]    # 20

        # 第一轮 Embedding d 对照表
        expected_r1 = {
            64: 10_718_323,
            32: 6_712_531,
            16: 4_710_403,
            8: 3_709_531,
            4: 3_209_143,
        }
        for d, exp_total in expected_r1.items():
            res = theoretical_param_counts(
                n_local_peaks=P, n_genes=G, n_edges=E, peakvi_dim=Dz,
                d_model=d, global_hidden=256, d_gate=16,
            )
            self.assertEqual(res["n_total"], exp_total, f"d={d} 理论总参数与计划不符")

        # 第二轮 Global 分支理论参数量表
        expected_global = {
            256: 554_581,
            128: 261_845,
            64: 127_765,
            32: 63_797,
        }
        for H, exp_g in expected_global.items():
            res = theoretical_param_counts(
                n_local_peaks=P, n_genes=G, n_edges=E, peakvi_dim=Dz,
                d_model=16, global_hidden=H, d_gate=16,
            )
            self.assertEqual(res["n_global"], exp_g, f"H={H} 理论 Global 参数与计划不符")

        # 候选压缩配置 d=16/H=128/r=16 理论总参数量 4,415,619（减少 ~58.80%）
        cand = theoretical_param_counts(
            n_local_peaks=P, n_genes=G, n_edges=E, peakvi_dim=Dz,
            d_model=16, global_hidden=128, d_gate=16,
        )
        self.assertEqual(cand["n_total"], 4_415_619)
        red_pct = (10_718_323 - cand["n_total"]) / 10_718_323 * 100.0
        self.assertAlmostEqual(red_pct, 58.80, places=2)

        # 验证维度三元组解析与 run_id
        self.assertEqual(parse_dim_triple("16,128,16"), (16, 128, 16))
        self.assertEqual(parse_dim_triple("d16_h128_r16"), (16, 128, 16))
        self.assertEqual(make_run_id(16, 128, 16, 2), "d16_h128_r16_seed2")
        tbl = build_theoretical_ablation_table(n_local_peaks=P, n_genes=G, n_edges=E, peakvi_dim=Dz)
        self.assertEqual(tbl[0]["n_total"], 10_718_323)

    def test_precheck_peak_statistics_and_freq_bins(self):
        """验证稀疏训练集 Peak 统计、单边峰比例、固定分层、按批次统计与绘图。"""
        rng = np.random.default_rng(7)
        n_train, n_peaks, n_genes = 400, 30, 8
        dense = np.zeros((n_train, n_peaks), dtype=np.float32)
        # 构造覆盖 5 个检出率档位的峰：0, (0,0.5%], (0.5%,1%], (1%,5%], >5%
        # Peak 0-1: 0%
        # Peak 2-5: 1 cell -> 0.25% in (0, 0.5%]
        dense[0, 2:6] = 2.0
        # Peak 6-9: 3 cells -> 0.75% in (0.5%, 1%]
        dense[:3, 6:10] = 1.0
        # Peak 10-17: 10 cells -> 2.5% in (1%, 5%]
        dense[:10, 10:18] = 1.0
        # Peak 18-29: >5%
        dense[:, 18:] = (rng.random((n_train, 12)) < 0.15).astype(np.float32) * 3.0

        train_csr = sparse.csr_matrix(dense)
        peaks = [f"chr1:{i*100}-{i*100+50}" for i in range(n_peaks)]
        # 构造候选边：每个峰至少连 1 个基因，前 6 个峰连 2 个基因
        edge_gene, edge_peak = [], []
        for pid in range(n_peaks):
            edge_gene.append(pid % n_genes)
            edge_peak.append(pid)
            if pid < 6:
                edge_gene.append((pid + 1) % n_genes)
                edge_peak.append(pid)
        batches = np.array(["B0"] * 100 + ["B1"] * 100 + ["B2"] * 100 + ["B3"] * 100)

        peak_df, stats = compute_train_peak_statistics(
            train_csr, peaks,
            np.asarray(edge_gene, dtype=np.int64),
            np.asarray(edge_peak, dtype=np.int64),
            n_genes=n_genes,
            peak_dropout=0.70,
            train_batch_labels=batches,
            seed=0,
        )
        self.assertEqual(stats["zero_detection_peaks"], 2)
        self.assertEqual(stats["single_edge_peaks"], n_peaks - 6)
        self.assertEqual(stats["freq_bin_meta"]["final_counts"]["0"], 2)
        self.assertEqual(stats["freq_bin_meta"]["final_counts"]["(0,0.5%]"], 4)
        self.assertEqual(stats["freq_bin_meta"]["final_counts"]["(0.5%,1%]"], 4)
        self.assertEqual(stats["freq_bin_meta"]["final_counts"]["(1%,5%]"], 8)
        self.assertEqual(stats["freq_bin_meta"]["final_counts"][">5%"], 12)
        # 低频峰 Peak 2-5 全部集中在 B0（单批次）
        self.assertEqual(stats["batch_concentration"]["low_freq_single_batch_only_count"], 4)

        # 验证小组合并规则（min_bin_peaks=5 时，(0,0.5%] 仅 4 个应与 (0.5%,1%] 合并）
        _, merge_meta = assign_peak_freq_bins(peak_df["train_detection_rate"].to_numpy(), min_bin_peaks=5)
        self.assertGreaterEqual(len(merge_meta["merge_actions"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            p_png = Path(tmp) / "precheck.png"
            plot_precheck_peak_distribution(peak_df, p_png)
            self.assertTrue(p_png.is_file() and p_png.stat().st_size > 1000)

    def test_metrics_stratified_multiseed_and_acceptance_gate(self):
        """验证 RNA 重构、多 K、检出率分层（不重排）、多 seed 稳定性与第 6 节验收守门。"""
        rng = np.random.default_rng(11)
        y_true = rng.normal(2.0, 0.8, size=(50, 6))
        y_pred = y_true + rng.normal(0.0, 0.1, size=(50, 6))
        _, r_sum = compute_rna_reconstruction_metrics(y_true, y_pred, [f"G{i}" for i in range(6)])
        self.assertGreater(r_sum["mean_gene_pearson"], 0.95)
        self.assertGreater(r_sum["mean_cell_pearson"], 0.95)
        self.assertGreater(r_sum["mae"], 0.0)

        # 构造模拟边表验证 multi-K、分层与跨 seed 稳定性
        rows = []
        peak_bin_map = {}
        bins = ["0", "(0,0.5%]", "(0.5%,1%]", "(1%,5%]", ">5%"]
        for gi in range(4):
            for pi in range(12):
                pk = f"chr1:{gi*1000 + pi*50}-{gi*1000 + pi*50 + 25}"
                peak_bin_map[pk] = bins[pi % len(bins)]
                rho = (12 - pi) * 0.03 * (1 if pi % 2 == 0 else -1)
                rows.append({
                    "gene": f"G{gi}",
                    "peak": pk,
                    "true_cor_score": rho,
                    "true_cor_status": "ok",
                    "exact_local_deletion": abs(rho) + 0.001 * pi,
                    "exact_local_deletion_signed": rho,
                })
        df0 = pd.DataFrame(rows)
        df1 = df0.copy()
        df1["exact_local_deletion"] = df0["exact_local_deletion"] + rng.normal(0, 0.005, size=len(df0))

        mk = evaluate_peak_gene_multi_k(df0, "exact_local_deletion", signed_col="exact_local_deletion_signed", ks=(3, 5, 10), bootstrap_repeats=10)
        self.assertIn("top3_macro_precision", mk)
        self.assertIn("top5_macro_precision", mk)
        self.assertIn("top10_macro_precision", mk)
        self.assertAlmostEqual(mk["sign_agreement_macro"], 1.0, places=6)

        strat = evaluate_stratified_by_peak_bin(df0, "exact_local_deletion", peak_bin_map, top_k=5)
        self.assertEqual(sum(r["n_edges"] for r in strat), len(df0))
        # 验证全局 Top-5 选中总边数严格等于 4 genes * 5 = 20
        self.assertEqual(sum(r["n_global_pred_topk"] for r in strat), 20)

        # 单 seed 统计不伪造 std=0
        s1 = summarize_multiseed_values([0.75])
        self.assertIsNone(s1["std"])
        s3 = summarize_multiseed_values([0.74, 0.75, 0.76])
        self.assertAlmostEqual(s3["std"], 0.01, places=6)

        # 跨 seed 稳定性
        stab = compute_multiseed_ranking_stability({0: df0, 1: df1}, "exact_local_deletion", top_ks=(3, 5))
        self.assertEqual(stab["n_seeds"], 2)
        self.assertGreater(stab["top5_jaccard_mean"], 0.8)
        self.assertGreater(stab["gene_rank_spearman_mean"], 0.9)

        # 验证第 6 节守门规则与防容忍度叠加
        thr = AcceptanceThresholds()
        base = {"d": 64, "H": 256, "r": 16, "params_total": 10_718_323, "val_top30": 0.650, "mean_gene_pearson": 0.700, "mean_cell_pearson": 0.860, "recon_value": 0.150, "status": "complete"}
        c_small_ok = {"d": 16, "H": 256, "r": 16, "params_total": 4_710_403, "val_top30": 0.643, "mean_gene_pearson": 0.695, "mean_cell_pearson": 0.856, "recon_value": 0.152, "status": "complete"}
        c_drop_top = {"d": 4, "H": 256, "r": 16, "params_total": 3_209_143, "val_top30": 0.635, "mean_gene_pearson": 0.695, "mean_cell_pearson": 0.856, "recon_value": 0.151, "status": "complete"}
        c_bad_mae = {"d": 8, "H": 256, "r": 16, "params_total": 3_709_531, "val_top30": 0.648, "mean_gene_pearson": 0.698, "mean_cell_pearson": 0.859, "recon_value": 0.155, "status": "complete"}

        self.assertTrue(check_acceptance_gate(c_small_ok, base, thr)["passed"])
        self.assertFalse(check_acceptance_gate(c_drop_top, base, thr)["passed"])
        self.assertFalse(check_acceptance_gate(c_bad_mae, base, thr)["passed"])  # +3.3% > 2%

        dec = select_round_winner([base, c_small_ok, c_drop_top, c_bad_mae], base, thresholds=thr)
        self.assertEqual(dec["winner"]["d"], 16)

        # 若某配置明显提升 (> +1pp)，优先选择该配置
        c_big_gain = {"d": 32, "H": 256, "r": 16, "params_total": 6_712_531, "val_top30": 0.665, "mean_gene_pearson": 0.701, "mean_cell_pearson": 0.861, "recon_value": 0.149, "status": "complete"}
        dec2 = select_round_winner([base, c_small_ok, c_big_gain], base, thresholds=thr)
        self.assertEqual(dec2["winner"]["d"], 32)
        self.assertEqual(dec2["selection_reason"], "significant_top30_gain_over_baseline_gt_1pp")

        # 防容忍度叠加：第二轮相对 round_control 只降 0.6pp，但相对原基线累计降 1.3pp 必须被拦截
        c_drift = {"d": 16, "H": 32, "r": 16, "params_total": 4_200_000, "val_top30": 0.637, "mean_gene_pearson": 0.694, "mean_cell_pearson": 0.855, "recon_value": 0.152, "status": "complete"}
        dec3 = select_round_winner([c_small_ok, c_drift], global_baseline=base, round_control=c_small_ok, thresholds=thr)
        self.assertEqual(dec3["winner"]["H"], 256)

    def test_reporting_and_figures_generation(self):
        """验证 summary.csv（严格分列 Val/Test）、4 张汇报图表与 report.md 生成。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dimension_ablation"
            runs = root / "runs"
            configs = [
                ("round1_d", 64, 256, 16, 0, False, 10_718_323, 0.650, 0.700, 0.860, 0.150, True),
                ("round1_d", 16, 256, 16, 0, False, 4_710_403, 0.646, 0.698, 0.858, 0.151, False),
                ("round2_H", 16, 128, 16, 0, True, 4_415_619, 0.645, 0.696, 0.857, 0.151, True),
                ("round3_r", 16, 128, 8, 0, True, 3_427_907, 0.632, 0.690, 0.852, 0.156, False),
                ("round4_baseline", 64, 256, 16, 1, False, 10_718_323, 0.652, 0.702, 0.861, 0.149, True),
                ("round4_candidate", 16, 128, 16, 1, False, 4_415_619, 0.647, 0.697, 0.858, 0.150, True),
            ]
            for rtag, d, h, r, seed, s1_reused, params, vtop, vgp, vcp, vmae, has_test in configs:
                rid = make_run_id(d, h, r, seed)
                rdir = runs / rid
                rdir.mkdir(parents=True, exist_ok=True)
                save_json_safe({
                    "run_id": rid, "exp_id": rid, "round_tag": rtag, "seed": seed,
                    "d_model": d, "global_hidden": h, "d_gate": r,
                    "dataset_id": "ds0", "split_id": "sp0", "checkpoint_id": "ck0",
                    "stage1_reused": s1_reused, "params_total": params,
                    "params_trainable_stage1": params // 2, "params_trainable_stage2": params // 3,
                    "params_cis": params // 2, "params_global": 200_000, "params_gate": 100_000,
                    "buffer_elements": 1000, "best_s1_epoch": 20, "best_s2_epoch": 48,
                    "stage1_wall_time_seconds": 0.0 if s1_reused else 40.0,
                    "stage2_wall_time_seconds": 25.0,
                    "stage1_epoch_time_seconds": None if s1_reused else 1.3,
                    "stage2_epoch_time_seconds": 0.8,
                    "total_run_wall_time_seconds": 25.0 if s1_reused else 65.0,
                    "peak_gpu_memory_mb": 2048.0, "stage1_peak_gpu_memory_mb": 1800.0,
                    "stage2_peak_gpu_memory_mb": 2048.0, "gpu_name": "RTX4090",
                    "status": "complete", "failure_reason": None,
                }, rdir / "resource_metrics.json")
                save_json_safe({
                    "primary_top30_method": "exact_local_deletion",
                    "primary_top30": vtop,
                    "recon_metric_name": "mae",
                    "recon_metric_value": vmae,
                    "best_s1_val_cis_rank_proxy": 0.55,
                    "rna_reconstruction_stage1_y_cis": {"mean_gene_pearson": 0.20, "mean_cell_pearson": 0.65, "mae": 0.25},
                    "rna_reconstruction_stage2_y_hat": {"mean_gene_pearson": vgp, "mean_cell_pearson": vcp, "mae": vmae, "mse": 0.04, "smooth_l1": 0.02},
                    "peak_gene_methods": {
                        "exact_local_deletion": {"top10_macro_precision": vtop - 0.02, "top20_macro_precision": vtop - 0.01, "top30_macro_precision": vtop, "ref_micro_precision": 0.72, "ref_macro_precision": 0.64},
                        "gpu_pred_cor": {"top30_macro_precision": vtop + 0.05, "ref_micro_precision": 0.80},
                        "native_cis": {"top30_macro_precision": vtop - 0.06, "ref_micro_precision": 0.60},
                    },
                    "stratified_by_peak_freq_bin": {
                        "exact_local_deletion": [
                            {"freq_bin": "(0,0.5%]", "n_edges": 100, "global_topk_recall_in_bin": 0.50},
                            {"freq_bin": ">5%", "n_edges": 300, "global_topk_recall_in_bin": 0.75},
                        ]
                    },
                    "gate_diagnostics": {"enabled": True, "mean": 1.01, "std": 0.08, "sat_tanh95_fraction": 0.01},
                }, rdir / "val_metrics.json")
                # 写入用于稳定性计算的排序表
                pd.DataFrame({
                    "gene": ["G0", "G0", "G0", "G1", "G1", "G1"],
                    "peak": ["p0", "p1", "p2", "p3", "p4", "p5"],
                    "exact_local_deletion": [0.9 - seed * 0.01, 0.6, 0.2, 0.8, 0.5 + seed * 0.02, 0.1],
                }).to_csv(rdir / "val_peak_gene_ranking.csv", index=False)

                if has_test:
                    save_json_safe({
                        "primary_top30_method": "exact_local_deletion",
                        "primary_top30": vtop - 0.005,
                        "rna_reconstruction_stage2_y_hat": {"mean_gene_pearson": vgp - 0.01, "mean_cell_pearson": vcp - 0.01, "mae": vmae + 0.002, "mse": 0.042},
                        "peak_gene_methods": {
                            "exact_local_deletion": {"top30_macro_precision": vtop - 0.005, "ref_micro_precision": 0.71},
                            "gpu_pred_cor": {"top30_macro_precision": vtop + 0.04, "ref_micro_precision": 0.79},
                            "native_cis": {"top30_macro_precision": vtop - 0.07},
                        },
                    }, rdir / "test_metrics.json")

            manifest = {"selected_d_star": 16, "selected_h_star": 128, "selected_r_star": 16}
            save_json_safe(manifest, root / "plan_or_manifest.json")
            out = build_summary_and_report(root, manifest)
            self.assertEqual(out["n_complete"], 6)
            self.assertEqual(len(out["figures"]), 4)
            for fp in out["figures"]:
                self.assertTrue(Path(fp).is_file())
            df = pd.read_csv(root / "summary.csv")
            # 确认计划第 7.1 节全部核心列存在，且 val 与 test 独立分列
            for req_col in (
                "run_id", "seed", "d", "H", "r", "dataset_id", "split_id", "checkpoint_id",
                "stage", "params_total", "params_trainable", "best_epoch",
                "val_top30", "test_top30", "mean_gene_pearson", "mean_cell_pearson",
                "recon_metric_name", "recon_metric_value", "wall_time", "epoch_time",
                "peak_gpu_memory", "status", "failure_reason",
            ):
                self.assertIn(req_col, df.columns)
            # 未做测试的运行 test_top30 必须为空，绝不混入 val 值
            untested = df.loc[df["run_id"] == "d16_h256_r16_seed0"].iloc[0]
            self.assertTrue(pd.isna(untested["test_top30"]))
            # 复用 Stage 1 的运行 stage1_wall_time 必须为空，绝不按 0 秒拉低全流程 Stage 1 均值
            reused_row = df.loc[df["run_id"] == "d16_h128_r16_seed0"].iloc[0]
            self.assertTrue(pd.isna(reused_row["stage1_wall_time"]))
            self.assertTrue((root / "report.md").is_file())


@unittest.skipUnless(HAS_TORCH, "本地环境未安装 PyTorch，跳过 GPU/Torch 模型集成测试（请在 GPU 服务器运行）")
class TestDimAblationTorchRuntime(unittest.TestCase):
    def test_default_and_min_dims_forward_freeze_and_reuse(self):
        from dim_model import build_fresh_model, collect_gate_diagnostics, count_model_parameters, load_stage1_for_stage2_reinit, verify_cis_frozen
        from dim_trainer import load_ablation_dataset, run_single_dim_experiment
        from run_dim_ablation import run_synthetic_smoke

        e3_root = SUITE_ROOT.parent / "experiments_E3_pure_cis"
        if str(e3_root) not in sys.path:
            sys.path.insert(0, str(e3_root))
        import test_e3

        test_e3._ensure_snapatac2_or_stub()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bdir, rna_path, atac_path = test_e3._build_synthetic_env(root, n_cells=48, n_genes=8, n_peaks=24)
            cfg = DimAblationConfig(
                baseline_dir=bdir, rna_path=rna_path, atac_path=atac_path,
                snap_cache_dir=root / "snap_cache", output_root=root / "out",
                device="cpu", use_amp_bf16=False, batch_size=12, eval_batch_size=12,
                stage1_epochs=2, stage1_sel_start=1, stage2_epochs=2, val_every=1,
                top_k=3, eval_top_ks=(2, 3), bootstrap_repeats=5, gold_engine="gpu_spearman",
            )
            ds = load_ablation_dataset(cfg)
            try:
                # 1. 默认维度与最小维度参数实测严格等于理论公式
                for dims in ((64, 256, 16), (16, 128, 16), (4, 32, 4)):
                    m = build_fresh_model(ds, d_model=dims[0], global_hidden=dims[1], d_gate=dims[2])
                    pinfo = count_model_parameters(m, assert_matches_theory=True)
                    self.assertTrue(pinfo["matches_theory"])
                    idx = torch.arange(8, dtype=torch.long)
                    out = m.forward_sparse_batch(ds.splits["train"], idx, peak_dropout=0.7)
                    self.assertEqual(tuple(out["y_pred_log"].shape), (8, ds.n_genes))
                    gdiag = collect_gate_diagnostics(m, ds.splits["val"], batch_size=8)
                    self.assertTrue(gdiag["enabled"])

                # 2. 训练一组最小维度，再验证 Stage 1 复用、不兼容 d_model 拦截与 Cis 冻结校验
                res_base = run_single_dim_experiment(cfg, d_model=4, global_hidden=32, d_gate=4, seed=0, shared_data=ds)
                self.assertEqual(res_base["status"], "complete")
                self.assertFalse((Path(res_base["run_dir"]) / "test_metrics.json").exists())

                s1_ckpt = Path(res_base["run_dir"]) / "stage1_best.pt"
                # 不兼容 d_model=8 加载 d_model=4 的 Stage 1 必须抛出 ValueError
                with self.assertRaises(ValueError):
                    load_stage1_for_stage2_reinit(s1_ckpt, ds, d_model=8, global_hidden=64, d_gate=8, expected_seed=0)

                # 兼容 d_model=4 加载并改变 H=64, r=8
                m_reinit, cis_snap, _ = load_stage1_for_stage2_reinit(s1_ckpt, ds, d_model=4, global_hidden=64, d_gate=8, expected_seed=0)
                ver = verify_cis_frozen(m_reinit, cis_snap)
                self.assertTrue(ver["verified"])
            finally:
                ds.close()

        # 3. 完整冒烟入口验证
        run_synthetic_smoke(device_str="cpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
