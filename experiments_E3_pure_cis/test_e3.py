"""experiments_E3_pure_cis 全套单元测试：语法检查、稀疏/稠密数学等价、精确局部删除等价、GPU Spearman 等价与端到端。"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
import uuid

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

import common_e3 as ce3
from e3_model import FastSparseCisA2R, SparseGPUDataset
from e3_trainer import run_e3_variant
import evaluate_filtered_dynamic_k as efdk
import export_peak_gene_tables as epg
from run_E3_suite import make_variant_config


def _ensure_snapatac2_or_stub():
    try:
        import snapatac2  # noqa: F401
        return False
    except ImportError:
        class _NodeData:
            def __init__(self, id_, type_):
                self.id = id_
                self.type = type_

        class _LinkData:
            def __init__(self):
                self.cor_score = None

        def _add_cor_scores(graph, *, peak_mat, gene_mat, select=None, overwrite=False):
            X = peak_mat.X.toarray() if sparse.issparse(peak_mat.X) else np.asarray(peak_mat.X)
            y = (gene_mat.X.toarray() if sparse.issparse(gene_mat.X) else np.asarray(gene_mat.X)).ravel()
            p_map = {name: i for i, name in enumerate(peak_mat.var_names)}
            for src, dst, edge in graph.edge_index_map().values():
                col = X[:, p_map[graph[src].id]]
                edge.cor_score = np.nan if (np.all(col == col[0]) or np.all(y == y[0])) else float(spearmanr(col, y).statistic)

        snap_mod = types.ModuleType("snapatac2")
        snap_mod.__version__ = "synthetic_stub_0.0"
        snap_mod.tl = types.SimpleNamespace(NodeData=_NodeData, LinkData=_LinkData, add_cor_scores=_add_cor_scores)
        rx_mod = types.ModuleType("rustworkx")

        class _PyDiGraph:
            def __init__(self):
                self._nodes, self._edges = [], []

            def add_node(self, obj):
                self._nodes.append(obj)
                return len(self._nodes) - 1

            def add_edge(self, u, v, obj):
                self._edges.append((u, v, obj))

            def edge_index_map(self):
                return {i: e for i, e in enumerate(self._edges)}

            def __getitem__(self, idx):
                return self._nodes[idx]

        rx_mod.PyDiGraph = _PyDiGraph
        sys.modules["snapatac2"] = snap_mod
        sys.modules["rustworkx"] = rx_mod
        return True


def _build_synthetic_env(root: Path, n_cells=60, n_genes=10, n_peaks=36):
    import anndata as ad

    rng = np.random.default_rng(123)
    cells = [f"C{i:04d}" for i in range(n_cells)]
    genes = [f"ENSG{i:05d}" for i in range(n_genes)]
    peaks = [f"chr1:{1000 + i * 200}-{1100 + i * 200}" for i in range(n_peaks)]

    latent = rng.normal(0.0, 1.0, size=(n_cells, 6)).astype(np.float32)
    counts = np.zeros((n_cells, n_peaks), dtype=np.int64)
    rna = np.zeros((n_cells, n_genes), dtype=np.float32)

    for g in range(n_genes):
        p_main = (g * 3) % n_peaks
        m1 = (latent[:, g % 6] + rng.normal(0, 0.4, size=n_cells)) > 0.2
        counts[m1, p_main] = rng.integers(1, 4, size=m1.sum())
        for off in (1, 2):
            m2 = rng.random(n_cells) < 0.15
            counts[m2, (p_main + off) % n_peaks] = 1
        rna[:, g] = 0.002 * m1.astype(np.float32) + 0.0004 * np.maximum(latent[:, g % 6], 0.0) + 1e-4
    rna /= np.maximum(rna.sum(axis=1, keepdims=True), 1e-8)

    rna_ad = ad.AnnData(X=rna.copy(), obs=pd.DataFrame(index=cells), var=pd.DataFrame({"feature_name": [f"SYM{i}" for i in range(n_genes)]}, index=genes))
    rna_ad.layers["scvi_normalized"] = rna.copy()
    rna_path = root / "rna.h5ad"
    rna_ad.write_h5ad(rna_path)

    atac_csr = sparse.csr_matrix(counts.astype(np.float32))
    atac_ad = ad.AnnData(X=atac_csr.copy(), obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=peaks))
    atac_ad.layers["counts"] = atac_csr.copy()
    atac_ad.obsm["X_peakvi"] = latent
    atac_path = root / "atac.h5ad"
    atac_ad.write_h5ad(atac_path)

    bdir = root / "baseline_run"
    bdir.mkdir(parents=True, exist_ok=True)
    gene_to_local_idx, gene_to_dist_bias, gene_to_promoter, rows = {}, {}, {}, []
    for gi, g in enumerate(genes):
        idxs = [(gi * 3 + k) % n_peaks for k in range(5)]
        gene_to_local_idx[g] = idxs
        gene_to_dist_bias[g] = np.array([-0.1 * (k + 1) for k in range(5)], dtype=np.float32)
        gene_to_promoter[g] = np.array([1.0 if k == 0 else 0.0 for k in range(5)], dtype=np.float32)
        for pos, pid in enumerate(idxs):
            rows.append({
                "gene": g, "peak": peaks[pid], "chrom": "chr1",
                "start": 1000 + pid * 200, "end": 1100 + pid * 200, "center": 1050 + pid * 200,
                "distance_to_tss": (pos + 1) * 500, "promoter_flag": float(gene_to_promoter[g][pos]),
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
        "train_idx": list(range(0, 36)), "val_idx": list(range(36, 48)), "test_idx": list(range(48, n_cells)),
        "candidate_csv_sha256": ce3.sha256_file(cand_path),
        "atac_feature_source": "X", "atac_raw_counts_source": "counts",
        "atac_var_names": peaks, "atac_aligned_rows": list(range(n_cells)),
        "rna_target_source": "scvi_normalized",
    }
    meta_path = bdir / "attribution_metadata.pt"
    torch.save(metadata, meta_path)
    torch.save({"format_version": 1, "artifact_id": art_id, "metadata_sha256": ce3.sha256_file(meta_path)}, bdir / "model_for_attribution.pt")
    return bdir, rna_path, atac_path


class TestE3Suite(unittest.TestCase):
    def test_all_python_files_parse(self):
        py_files = list(SUITE_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 5)
        for p in py_files:
            ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))

    def test_sparse_forward_and_deletion_match_dense_reference(self):
        _ensure_snapatac2_or_stub()
        with tempfile.TemporaryDirectory() as tmp:
            bdir, rna_path, atac_path = _build_synthetic_env(Path(tmp))
            data = SparseGPUDataset(bdir, rna_path, atac_path, device=torch.device("cpu"))
            try:
                model = FastSparseCisA2R(data, d_model=8, global_hidden=12, d_gate=4, use_global=True, use_context_gate=True)
                with torch.no_grad():
                    model.edge_residual.normal_(0.0, 0.2)
                    model.cell_gate_proj.weight.normal_(0.0, 0.2)
                    model.global_out.weight.normal_(0.0, 0.1)
                model.eval()

                sp = data.splits["test"]
                b_idx = torch.arange(sp.n_cells, dtype=torch.long)
                sparse_out = model.forward_sparse_batch(sp, b_idx, peak_dropout=0.0, use_global=True, use_context_gate=True)

                # 显式稠密循环对照（包含 float16 log1p 与方差归一化）
                csr_dense = data.raw_csr[data.test_idx].toarray()
                x_log_dense = np.log1p(np.maximum(csr_dense, 0.0)).astype(np.float16).astype(np.float32)
                is_open = (csr_dense > 0).astype(np.float32)
                x_mod_dense = is_open * data.inv_std_np[None, :] * (1.0 + F.softplus(model.count_scale_raw).item() * x_log_dense)
                w_all = model.all_cis_edge_weights().detach().numpy()
                g_ctx = model.global_encoder((sp.peakvi - model.peakvi_mean) / model.peakvi_std)
                g_logit = model.global_out(g_ctx).detach().numpy()
                c_gate_h = model.cell_gate_proj(g_ctx).detach().numpy()
                p_gate_u = model.peak_gate_u.detach().numpy()

                dense_y = np.zeros((sp.n_cells, data.n_genes), dtype=np.float32)
                bruteforce_del_abs = np.zeros(data.n_edges, dtype=np.float64)
                for c in range(sp.n_cells):
                    for gi in range(data.n_genes):
                        lo, hi = int(data.offsets[gi]), int(data.offsets[gi + 1])
                        loc_sum = 0.0
                        contribs = []
                        for ei in range(lo, hi):
                            pid = data.edge_peak_np[ei]
                            val = x_mod_dense[c, pid]
                            gate = 1.0 + model.context_gate_scale * math.tanh(float(np.dot(p_gate_u[pid], c_gate_h[c])) / math.sqrt(model.d_gate))
                            ct = float(val * w_all[ei] * gate)
                            contribs.append(ct)
                            loc_sum += ct
                        local_raw = float(model.gene_bias[gi].item()) + loc_sum
                        local_l = float(np.clip(local_raw, -20.0, 20.0))
                        full_l = float(np.clip(local_l + g_logit[c, gi], -20.0, 20.0))
                        base_y = float(np.clip(math.log1p(math.exp(full_l)) if full_l < 15 else full_l, 0.0, 20.0))
                        dense_y[c, gi] = base_y
                        for k_pos, ei in enumerate(range(lo, hi)):
                            if is_open[c, data.edge_peak_np[ei]] > 0:
                                local_wo = float(np.clip(local_raw - contribs[k_pos], -20.0, 20.0))
                                l_wo = float(np.clip(local_wo + g_logit[c, gi], -20.0, 20.0))
                                y_wo = float(np.clip(math.log1p(math.exp(l_wo)) if l_wo < 15 else l_wo, 0.0, 20.0))
                                bruteforce_del_abs[ei] += abs(base_y - y_wo)
                bruteforce_del_abs /= ((data.train_gene_std[data.edge_gene_np] + 1e-6) * sp.n_cells)

                self.assertTrue(np.allclose(sparse_out["y_pred_log"].detach().numpy(), dense_y, atol=1e-5))
                sparse_del_abs, _, _ = model.compute_exact_local_deletion_sparse(sp, batch_size=5, use_global=True, use_context_gate=True)
                self.assertTrue(np.allclose(sparse_del_abs, bruteforce_del_abs, atol=1e-5))

                # 饱和区间回归测试（F05）：当 local_logit_raw 删边前后均饱和到 +20 时，真实置零差值必须严格为 0
                with torch.no_grad():
                    model.gene_bias.fill_(30.0)
                    model.edge_residual.fill_(0.0)
                    model.edge_residual[0] = 5.0
                sat_del_abs, _, _ = model.compute_exact_local_deletion_sparse(sp, batch_size=5, use_global=False, use_context_gate=False)
                self.assertTrue(np.allclose(sat_del_abs[0], 0.0, atol=1e-6))
            finally:
                data.close()

    def test_gpu_fast_spearman_matches_scipy(self):
        rng = np.random.default_rng(99)
        n_cells, n_genes, n_peaks = 80, 6, 12
        raw_mat = (rng.random((n_cells, n_peaks)) < 0.25).astype(np.float32) * rng.integers(1, 5, size=(n_cells, n_peaks))
        raw_mat[:, 0] = 0.0  # 常数峰
        raw_csr = sparse.csr_matrix(raw_mat)
        peaks = [f"p{i}" for i in range(n_peaks)]
        genes = [f"g{i}" for i in range(n_genes)]
        peak_lists = [[peaks[(g * 2 + k) % n_peaks] for k in range(4)] for g in range(n_genes)]
        peak_lists[0][0] = peaks[0]  # 包含常数峰
        expr = rng.normal(0.0, 1.0, size=(n_cells, n_genes)).astype(np.float32)
        expr[:10, 1] = expr[0, 1]  # 故意制造大量相等数值（ties）
        expr[:, 2] = 3.14  # 常数基因

        row_idx = np.arange(n_cells, dtype=np.int64)
        sc, st, _ = ce3.gpu_fast_spearman_scores(raw_csr, row_idx, peaks, genes, peak_lists, expr, device=torch.device("cpu"), batch_genes=2)
        for gi in range(n_genes):
            for k, p in enumerate(peak_lists[gi]):
                col = (raw_mat[:, peaks.index(p)] > 0).astype(np.float64)
                y = expr[:, gi].astype(np.float64)
                if np.ptp(col) == 0 or np.ptp(y) == 0:
                    self.assertTrue(np.isnan(sc[gi, k]))
                    self.assertIn(st[gi, k], {"constant_peak", "constant_gene"})
                else:
                    ref = float(spearmanr(col, y).statistic)
                    self.assertAlmostEqual(float(sc[gi, k]), ref, places=5)
                    self.assertEqual(st[gi, k], "ok")

    def test_e3a_e3b_e3c_end_to_end_synthetic(self):
        _ensure_snapatac2_or_stub()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bdir, rna_path, atac_path = _build_synthetic_env(root)
            data = SparseGPUDataset(bdir, rna_path, atac_path, device=torch.device("cpu"), snap_cache_dir=root / "snap_cache")
            try:
                for key in ("E3a", "E3b", "E3c"):
                    cfg = make_variant_config(
                        key, baseline_dir=bdir, rna_path=rna_path, atac_path=atac_path,
                        output_root=root / "out", snap_cache_dir=root / "snap_cache", device="cpu",
                    )
                    cfg.STAGE1_EPOCHS = 3
                    cfg.STAGE1_SEL_START = 2
                    cfg.STAGE2_EPOCHS = 2 if key != "E3a" else 0
                    cfg.VAL_EVERY = 1
                    cfg.BATCH_SIZE = 12
                    cfg.EVAL_BATCH_SIZE = 12
                    cfg.BOOTSTRAP_REPEATS = 10
                    cfg.TOP_K = 3
                    run_dir, summary = run_e3_variant(cfg, shared_data=data)
                    self.assertEqual(summary["status"], "complete")
                    self.assertTrue(summary["zero_snap_training_labels"])
                    self.assertTrue(summary["zero_snap_model_selection"])
                    self.assertTrue((run_dir / "E3_evaluation_report.md").is_file())
                    self.assertTrue((run_dir / "E3_test_method_comparison.csv").is_file())

                    dest, written = epg.export_tables(
                        run_dir=run_dir, rna_path=rna_path, top_k=3, abs_rho_threshold=0.10, genes_filter=["SYM0"],
                    )
                    expected_cols = [
                        "gene", "gene_symbol", "top_k", "n_candidate_peaks", "n_valid_cor_scores",
                        "n_a2r_top_peaks", "n_stat_top_peaks", "n_top_peak_overlap",
                        "a2r_top_peak_accuracy", "a2r_top_peak_accuracy_percent",
                        "top_peak_status", "elapsed_seconds",
                    ]
                    per_gene = pd.read_csv(written["native_cis"])
                    self.assertEqual(list(per_gene.columns), expected_cols)
                    self.assertEqual(per_gene.iloc[0]["gene_symbol"], "SYM0")
                    self.assertTrue((dest / "gene_detail_SYM0.csv").is_file())
                    self.assertTrue(written["side_by_side"].is_file())
                    self.assertTrue(written["union_detail"].is_file())
            finally:
                data.close()

    def test_evaluate_filtered_dynamic_k_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 验证 p 值与 BH-FDR 单调性及 AUROC/AUPRC 完美排序=1.0
            cors = np.array([0.30, 0.20, 0.12, 0.02, -0.25, 0.01], dtype=np.float64)
            valid = np.ones(len(cors), dtype=bool)
            p_vals, q_vals = efdk.compute_spearman_p_and_bh_fdr(cors, valid, n_cells=1000)
            self.assertLess(p_vals[0], p_vals[1])
            self.assertLess(q_vals[0], 0.001)
            self.assertGreater(q_vals[3], 0.1)

            auroc_perf, auprc_perf = efdk._binary_auroc_auprc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([True, True, False, False]))
            self.assertAlmostEqual(auroc_perf, 1.0, places=6)
            self.assertAlmostEqual(auprc_perf, 1.0, places=6)

            run_dir = root / "E3c_run"
            run_dir.mkdir(parents=True)
            (run_dir / "training_summary.json").write_text(
                json.dumps({"test_reconstruction": {"n_cells": 1000}}), encoding="utf-8"
            )
            rows = []
            # 基因 G0 有 2 个强正峰 + 1 个强负峰 (|rho|>=0.15)；G1 无有效峰（仅微弱噪声）
            g0_cor = [0.28, -0.22, 0.16, 0.03, 0.01, -0.02]
            g1_cor = [0.02, -0.01, 0.01, 0.005, -0.004, 0.0]
            for gi, (g, cs) in enumerate([("G0", g0_cor), ("G1", g1_cor)]):
                for pk_i, rho in enumerate(cs):
                    rows.append({
                        "gene": g,
                        "peak": f"chr1:{pk_i*100}-{pk_i*100+50}",
                        "distance_to_tss": (pk_i + 1) * 1000,
                        "true_cor_score": rho,
                        "true_cor_status": "ok",
                        "native_cis_score": abs(rho) + 0.01 if gi == 0 else 0.05 * (6 - pk_i),
                        "exact_local_deletion": abs(rho),
                        "gpu_pred_cor_score": abs(rho) + 0.02,
                        "val_abs_true_cor_score": abs(rho),
                    })
            pd.DataFrame(rows).to_csv(run_dir / "peak_gene_ranking_E3_test.csv", index=False)

            dest, summ_df = efdk.run_filtered_eval(
                run_dir=run_dir, rna_path=None, fdr_threshold=0.05,
                thresholds=[0.05, 0.10, 0.15], bootstrap_repeats=10,
            )
            self.assertTrue((dest / "multi_threshold_summary.csv").is_file())
            self.assertTrue((dest / "multi_threshold_report.md").is_file())
            self.assertTrue((dest / "filtered_effective_peaks_fdr005_rho010.csv").is_file())
            self.assertTrue((dest / "gene_level_peaks_and_accuracy_rho010.csv").is_file())
            self.assertTrue((dest / "gene_peak_filtered_detail_rho010.csv").is_file())

            g_lvl = pd.read_csv(dest / "gene_level_peaks_and_accuracy_rho010.csv")
            self.assertEqual(len(g_lvl), 1)
            self.assertEqual(int(g_lvl.iloc[0]["k_effective_peaks"]), 3)
            self.assertAlmostEqual(float(g_lvl.iloc[0]["gpu_pred_accuracy_percent"]), 100.0, places=6)
            self.assertEqual(len(str(g_lvl.iloc[0]["snapatac2_effective_peaks"]).split(";")), 3)

            gp_det = pd.read_csv(dest / "gene_peak_filtered_detail_rho010.csv")
            for req_c in ("gene", "peak", "gene_k_effective_peaks", "gene_native_cis_accuracy_percent", "gene_gpu_pred_accuracy_percent"):
                self.assertIn(req_c, gp_det.columns)
            self.assertEqual(len(gp_det), 3)

            # 阈值 0.10 时仅 G0 有 3 个有效峰，完美排序命中率为 100%
            sub10 = summ_df.loc[(summ_df["abs_rho_threshold"] == 0.10) & (summ_df["method"] == "gpu_pred_cor_score")].iloc[0]
            self.assertEqual(int(sub10["n_effective_genes"]), 1)
            self.assertEqual(int(sub10["total_effective_peaks"]), 3)
            self.assertAlmostEqual(float(sub10["micro_accuracy"]), 1.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
