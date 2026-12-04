"""LOBO 留一批次跨样本验证单元测试：覆盖纯数据逻辑（本地必过）与全流程端到端（GPU/PyTorch 环境）。"""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
import uuid

import numpy as np
import pandas as pd
from scipy import sparse

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

import run_lobo_validation as rlv


def _has_torch_stack() -> bool:
    return all(
        importlib.util.find_spec(pkg) is not None
        for pkg in ("torch", "h5py", "anndata")
    )


HAS_TORCH_STACK = _has_torch_stack()


def _dummy_eval_fn(table, score_col, *, signed_col=None, abs_rho_threshold=0.10, top_k=30, bootstrap_repeats=10, seed=42):
    """纯 numpy/pandas 确定性评测桩函数，供无 torch 环境的纯逻辑测试使用。"""
    valid = table.loc[table["true_cor_status"].eq("ok") & np.isfinite(table["true_cor_score"])].copy()
    if len(valid) == 0:
        return {"ref_n_genes": 0, "ref_total_links": 0, "ref_micro_precision": np.nan}, pd.DataFrame(), pd.DataFrame()
    valid["abs_true"] = valid["true_cor_score"].abs()
    is_ref = valid["abs_true"] >= abs_rho_threshold
    k_ref = int(is_ref.sum())
    if k_ref == 0:
        micro = np.nan
    else:
        ordered = valid.sort_values(score_col, ascending=False, kind="stable")
        micro = float(is_ref.loc[ordered.index[:k_ref]].sum() / k_ref)
    top_n = min(top_k, len(valid))
    gold_top = set(valid.sort_values("abs_true", ascending=False, kind="stable").head(top_n)["peak"])
    pred_top = set(valid.sort_values(score_col, ascending=False, kind="stable").head(top_n)["peak"])
    top_p = float(len(gold_top & pred_top) / max(top_n, 1))
    sp = float(valid[score_col].corr(valid["abs_true"], method="spearman")) if valid[score_col].nunique() > 1 and valid["abs_true"].nunique() > 1 else np.nan
    return {
        "ref_n_genes": int(valid["gene"].nunique()),
        "ref_total_links": k_ref,
        "ref_micro_precision": micro,
        "ref_macro_precision": micro,
        "top_macro_precision": top_p,
        "full_spearman_mean": sp,
        "ndcg_at_k_mean": micro,
        "sign_agreement_macro": 1.0 if signed_col else np.nan,
    }, pd.DataFrame(), pd.DataFrame()


class TestLoboPureLogic(unittest.TestCase):
    def test_ast_parse_lobo_and_suite(self):
        for py_path in sorted(SUITE_ROOT.glob("*.py")):
            ast.parse(py_path.read_text(encoding="utf-8-sig"), filename=str(py_path))

    def test_resolve_batch_labels_auto_consistency_and_conflicts(self):
        cells = [f"C{i}" for i in range(16)]
        batches_8 = [f"B{i % 8}" for i in range(16)]
        samples_4 = [f"S{i % 4}" for i in range(16)]

        rna_obs = pd.DataFrame({"batch": batches_8, "sample": samples_4, "leiden": [f"L{i%3}" for i in range(16)]}, index=cells)
        atac_obs = rna_obs.loc[list(reversed(cells)), ["batch", "sample"]].copy()

        # 两个优先级列共存时，唯一 8 批次列 batch 被自动无歧义选中，且校验跨模态一致
        res = rlv.resolve_batch_labels(rna_obs, atac_obs, cells)
        self.assertEqual(res["batch_key"], "batch")
        self.assertEqual(res["source_used"], "rna+atac(verified)")
        self.assertEqual(len(res["batches"]), 8)
        self.assertEqual(res["labels"].tolist(), batches_8)

        # 双模态冲突必须立即报错
        atac_bad = atac_obs.copy()
        atac_bad.loc["C0", "batch"] = "B7"
        with self.assertRaisesRegex(ValueError, "双模态批次列"):
            rlv.resolve_batch_labels(rna_obs, atac_bad, cells, batch_key="batch")

        # 两个同级 8 批次列且不指定 batch_key 时必须报歧义错
        rna_ambig = pd.DataFrame({"batch": batches_8, "donor": batches_8}, index=cells)
        with self.assertRaisesRegex(ValueError, "无法无歧义"):
            rlv.resolve_batch_labels(rna_ambig, None, cells)

        # 缺失值必须报错
        rna_na = rna_obs.copy()
        rna_na.loc["C2", "batch"] = np.nan
        with self.assertRaisesRegex(ValueError, "缺失"):
            rlv.resolve_batch_labels(rna_na, None, cells, batch_key="batch")

    def test_build_lobo_splits_both_modes_zero_leakage(self):
        labels = np.array([f"B{i % 8}" for i in range(80)], dtype=object)

        for mode in ("stratified_cell", "leave_one_val_batch"):
            splits = rlv.build_lobo_splits(labels, val_mode=mode, val_frac=0.2, seed=42)
            self.assertEqual(len(splits), 8)
            seen_test = set()
            for sp in splits:
                tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
                self.assertEqual(len(set(tr) & set(va)), 0)
                self.assertEqual(len(set(tr) & set(te)), 0)
                self.assertEqual(len(set(va) & set(te)), 0)
                self.assertTrue(np.array_equal(np.sort(np.concatenate([tr, va, te])), np.arange(80)))
                self.assertEqual(set(labels[te].tolist()), {sp["test_batch"]})
                self.assertNotIn(sp["test_batch"], set(labels[tr].tolist()))
                self.assertNotIn(sp["test_batch"], set(labels[va].tolist()))
                if mode == "leave_one_val_batch":
                    self.assertIsNotNone(sp["val_batch"])
                    self.assertEqual(set(labels[va].tolist()), {sp["val_batch"]})
                    self.assertNotIn(sp["val_batch"], set(labels[tr].tolist()))
                seen_test.add(sp["test_batch"])
            self.assertEqual(len(seen_test), 8)

    def test_sanitize_for_json_handles_nan_and_inf(self):
        dirty = {
            "a": float("nan"),
            "b": [1.0, np.float32(np.inf), -np.inf, np.int64(7)],
            "nested": {"ok": np.float64(0.25), "bad": np.nan},
        }
        cleaned = rlv.sanitize_for_json(dirty)
        dumped = json.dumps(cleaned, allow_nan=False)
        parsed = json.loads(dumped)
        self.assertIsNone(parsed["a"])
        self.assertEqual(parsed["b"], [1.0, None, None, 7])
        self.assertEqual(parsed["nested"], {"ok": 0.25, "bad": None})

    def test_distance_bins_aggregation_plot_report_and_tarball(self):
        rows = []
        for gi, g in enumerate(["G0", "G1"]):
            for pk_i, dist in enumerate([500, 1500, 5000, 12000, 50000, 150000]):
                rho = 0.25 if pk_i % 2 == 0 else 0.02
                rows.append({
                    "gene": g,
                    "peak": f"chr1:{pk_i*100}-{pk_i*100+50}",
                    "distance_to_tss": dist,
                    "true_cor_score": rho,
                    "true_cor_status": "ok",
                    "e3c_gpu_pred_cor": rho + 0.05,
                    "e3c_gpu_pred_cor_signed": rho + 0.05,
                    "stage1_native_cis": rho + 0.03,
                    "stage1_native_cis_signed": rho + 0.03,
                    "distance_baseline": -float(dist),
                })
        edge_df = pd.DataFrame(rows)
        specs = [
            ("stage1_native_cis", "stage1_native_cis", "stage1_native_cis_signed"),
            ("e3c_gpu_pred_cor", "e3c_gpu_pred_cor", "e3c_gpu_pred_cor_signed"),
            ("distance_baseline", "distance_baseline", None),
        ]
        dist_df_0 = rlv.evaluate_distance_bins(edge_df, specs, eval_fn=_dummy_eval_fn)
        dist_df_0.insert(0, "test_batch", "B0")
        dist_df_0.insert(0, "fold_index", 0)
        dist_df_1 = dist_df_0.copy()
        dist_df_1["fold_index"] = 1
        dist_df_1["test_batch"] = "B1"
        dist_bins_df = pd.concat([dist_df_0, dist_df_1], ignore_index=True)

        self.assertEqual(set(dist_bins_df["distance_bin"]), {"all", "0_2kb", "2_20kb", "20_250kb"})

        per_fold_df = pd.DataFrame([
            {
                "fold_index": 0, "test_batch": "B0",
                "n_train_cells": 60, "n_val_cells": 10, "n_test_cells": 10,
                "s1_mean_gene_pearson": 0.45, "e3c_mean_gene_pearson": 0.75,
                "global_only_mean_gene_pearson": 0.65, "e3c_mean_cell_pearson": 0.80,
            },
            {
                "fold_index": 1, "test_batch": "B1",
                "n_train_cells": 60, "n_val_cells": 10, "n_test_cells": 10,
                "s1_mean_gene_pearson": 0.48, "e3c_mean_gene_pearson": 0.77,
                "global_only_mean_gene_pearson": 0.66, "e3c_mean_cell_pearson": 0.81,
            },
        ])
        agg_df = rlv.aggregate_lobo_results(per_fold_df, dist_bins_df)
        self.assertTrue((agg_df["category"] == "peak_gene").any())
        self.assertTrue((agg_df["category"] == "reconstruction").any())

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "lobo_run"
            run_dir.mkdir()
            per_fold_df.to_csv(run_dir / "lobo_per_fold_summary.csv", index=False)
            dist_bins_df.to_csv(run_dir / "lobo_per_fold_distance_bins.csv", index=False)
            agg_df.to_csv(run_dir / "lobo_aggregate_summary.csv", index=False)
            (run_dir / "big_weights.pt").write_bytes(b"0" * 1024)

            png_path = run_dir / "lobo_summary_plot.png"
            rlv.plot_lobo_summary(per_fold_df, dist_bins_df, png_path)
            self.assertTrue(png_path.is_file() and png_path.stat().st_size > 1000)

            md = rlv.render_lobo_report(
                {"batch_key": "batch", "batch_source_used": "rna+atac(verified)", "n_batches": 2,
                 "val_mode": "stratified_cell", "gold_engine": "snapatac2", "seed": 42},
                per_fold_df, dist_bins_df, agg_df,
            )
            (run_dir / "lobo_report.md").write_text(md, encoding="utf-8")
            self.assertIn("Stage 1（Pure-Cis）", md)
            self.assertIn("20_250kb", md)

            tar_path = rlv.package_lightweight_results(run_dir)
            self.assertTrue(tar_path.is_file())
            with tarfile.open(tar_path, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("lobo_per_fold_summary.csv", names)
            self.assertIn("lobo_report.md", names)
            self.assertIn("lobo_summary_plot.png", names)
            self.assertNotIn("big_weights.pt", names)


def _build_synthetic_4batch_env(root: Path, n_cells=80, n_genes=10, n_peaks=36):
    import anndata as ad
    import torch
    import common_e3 as ce3

    rng = np.random.default_rng(2026)
    cells = [f"C{i:04d}" for i in range(n_cells)]
    batches = [f"B{i % 4}" for i in range(n_cells)]
    genes = [f"ENSG{i:05d}" for i in range(n_genes)]
    peaks = [f"chr1:{1000 + i * 200}-{1100 + i * 200}" for i in range(n_peaks)]

    latent = rng.normal(0.0, 1.0, size=(n_cells, 6)).astype(np.float32)
    counts = np.zeros((n_cells, n_peaks), dtype=np.int64)
    rna = np.zeros((n_cells, n_genes), dtype=np.float32)

    for g in range(n_genes):
        p_main = (g * 3) % n_peaks
        m1 = (latent[:, g % 6] + rng.normal(0, 0.35, size=n_cells)) > 0.1
        counts[m1, p_main] = rng.integers(1, 4, size=m1.sum())
        for off in (1, 2):
            m2 = rng.random(n_cells) < 0.15
            counts[m2, (p_main + off) % n_peaks] = 1
        rna[:, g] = 0.002 * m1.astype(np.float32) + 0.0004 * np.maximum(latent[:, g % 6], 0.0) + 1e-4
    rna /= np.maximum(rna.sum(axis=1, keepdims=True), 1e-8)

    rna_ad = ad.AnnData(
        X=rna.copy(),
        obs=pd.DataFrame({"batch": batches}, index=cells),
        var=pd.DataFrame({"feature_name": [f"SYM{i}" for i in range(n_genes)]}, index=genes),
    )
    rna_ad.layers["scvi_normalized"] = rna.copy()
    rna_path = root / "rna.h5ad"
    rna_ad.write_h5ad(rna_path)

    atac_csr = sparse.csr_matrix(counts.astype(np.float32))
    atac_ad = ad.AnnData(
        X=atac_csr.copy(),
        obs=pd.DataFrame({"batch": batches}, index=cells),
        var=pd.DataFrame(index=peaks),
    )
    atac_ad.layers["counts"] = atac_csr.copy()
    atac_ad.obsm["X_peakvi"] = latent
    atac_path = root / "atac.h5ad"
    atac_ad.write_h5ad(atac_path)

    bdir = root / "baseline_run"
    bdir.mkdir(parents=True, exist_ok=True)
    gene_to_local_idx, gene_to_dist_bias, gene_to_promoter, rows = {}, {}, {}, []
    dists = [500, 3500, 15000, 45000, 120000]
    for gi, g in enumerate(genes):
        idxs = [(gi * 3 + k) % n_peaks for k in range(5)]
        gene_to_local_idx[g] = idxs
        gene_to_dist_bias[g] = np.array([-np.log1p(d / 1000.0) for d in dists], dtype=np.float32)
        gene_to_promoter[g] = np.array([1.0 if k == 0 else 0.0 for k in range(5)], dtype=np.float32)
        for pos, (pid, d) in enumerate(zip(idxs, dists)):
            rows.append({
                "gene": g, "peak": peaks[pid], "chrom": "chr1",
                "start": 1000 + pid * 200, "end": 1100 + pid * 200, "center": 1050 + pid * 200,
                "distance_to_tss": d, "promoter_flag": float(gene_to_promoter[g][pos]),
                "gene_index": gi, "local_peak_index": pid, "gene_candidate_position": pos,
                "union_peak_index": pid, "original_peak_index": pid,
            })
    cand_df = pd.DataFrame(rows)
    cand_path = bdir / "peak_gene_candidates.csv"
    cand_df.to_csv(cand_path, index=False)

    art_id = str(uuid.uuid4())
    metadata = {
        "format_version": 1, "artifact_id": art_id, "valid_genes": genes,
        "gene_to_local_idx": gene_to_local_idx,
        "gene_to_dist_bias": {g: v.tolist() for g, v in gene_to_dist_bias.items()},
        "gene_to_promoter": {g: v.tolist() for g, v in gene_to_promoter.items()},
        "union_peak_idx": list(range(n_peaks)),
        "union_peak_original_idx": np.arange(n_peaks, dtype=np.int64).tolist(),
        "local_peak_names": peaks, "barcodes": cells,
        "train_idx": list(range(0, 56)), "val_idx": list(range(56, 68)), "test_idx": list(range(68, n_cells)),
        "candidate_csv_sha256": ce3.sha256_file(cand_path),
        "atac_feature_source": "X", "atac_raw_counts_source": "counts",
        "atac_var_names": peaks, "atac_aligned_rows": list(range(n_cells)),
        "rna_target_source": "scvi_normalized",
    }
    meta_path = bdir / "attribution_metadata.pt"
    torch.save(metadata, meta_path)
    torch.save({"format_version": 1, "artifact_id": art_id, "metadata_sha256": ce3.sha256_file(meta_path)}, bdir / "model_for_attribution.pt")
    return bdir, rna_path, atac_path


@unittest.skipUnless(HAS_TORCH_STACK, "缺少 torch/h5py/anndata，跳过端到端 Torch LOBO 测试（仅在 GPU 服务器或完整环境运行）")
class TestLoboEndToEndTorch(unittest.TestCase):
    def test_fold_view_statistics_and_resume_end_to_end(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bdir, rna_path, atac_path = _build_synthetic_4batch_env(root)
            info = rlv.inspect_h5ad_obs_batches(rna_path, atac_path, bdir)
            self.assertEqual(info["n_cells"], 80)

            host = rlv.LoboSharedHostData(bdir, rna_path, atac_path, device=torch.device("cpu"))
            try:
                splits = rlv.build_lobo_splits(host.batch_info["labels"], val_mode="stratified_cell", seed=42)
                view0 = rlv.FoldDatasetView(host, splits[0])
                view1 = rlv.FoldDatasetView(host, splits[1])

                # 验证折内统计量严格只由本折 train_idx 算出
                tr0 = splits[0]["train_idx"]
                expected_pv_mean0 = host.peakvi_all[tr0].astype(np.float64).mean(axis=0).astype(np.float32)
                expected_q0 = (host.raw_csr[tr0] > 0).astype(np.float64).mean(axis=0).A1.astype(np.float32)
                expected_gm0 = host.target_all[tr0].astype(np.float64).mean(axis=0).astype(np.float32)
                self.assertTrue(np.allclose(view0.peakvi_mean, expected_pv_mean0, atol=1e-6))
                self.assertTrue(np.allclose(view0.q_train, expected_q0, atol=1e-6))
                self.assertTrue(np.allclose(view0.train_gene_mean, expected_gm0, atol=1e-6))
                self.assertFalse(np.allclose(view0.q_train, view1.q_train))
            finally:
                host.close()

            # 跑通前 2 折 -> 再用 --resume-dir 续跑剩余 2 折
            out_root = root / "lobo_out"
            args1 = rlv.parse_args([
                "--baseline-dir", str(bdir), "--rna", str(rna_path), "--atac", str(atac_path),
                "--snap-cache-dir", str(root / "snap_cache"), "--output-root", str(out_root),
                "--device", "cpu", "--folds", "0,1", "--gold-engine", "gpu_exact",
                "--epochs-s1", "2", "--epochs-s2", "2", "--batch-size", "16", "--eval-batch-size", "16",
                "--bootstrap-repeats", "5",
            ])
            run_dir = rlv.run_lobo_foreground(args1)
            df1 = pd.read_csv(run_dir / "lobo_per_fold_summary.csv")
            self.assertEqual(len(df1), 2)

            args2 = rlv.parse_args([
                "--baseline-dir", str(bdir), "--rna", str(rna_path), "--atac", str(atac_path),
                "--snap-cache-dir", str(root / "snap_cache"), "--output-root", str(out_root),
                "--resume-dir", str(run_dir), "--device", "cpu", "--folds", "all", "--gold-engine", "gpu_exact",
                "--epochs-s1", "2", "--epochs-s2", "2", "--batch-size", "16", "--eval-batch-size", "16",
                "--bootstrap-repeats", "5",
            ])
            rlv.run_lobo_foreground(args2)
            df_all = pd.read_csv(run_dir / "lobo_per_fold_summary.csv")
            self.assertEqual(len(df_all), 4)
            self.assertTrue((run_dir / "lobo_report.md").is_file())
            self.assertTrue((run_dir / "lobo_summary_plot.png").is_file())
            self.assertTrue((run_dir / "lobo_results_lightweight.tar.gz").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
