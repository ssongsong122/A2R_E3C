"""Consensus ATAC 重建流水线单元测试：覆盖纯逻辑（本地必过）与服务器 SnapATAC2/E3 集成检查。"""

from __future__ import annotations

import ast
import gzip
import importlib.util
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

import rebuild_consensus_atac as rca


def _has_server_stack() -> bool:
    return all(
        importlib.util.find_spec(pkg) is not None
        for pkg in ("torch", "h5py", "anndata", "snapatac2")
    )


HAS_SERVER_STACK = _has_server_stack()


def _write_frag_gz(path: Path, rows: list[tuple[str, int, int, str, int]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for chrom, start, end, bc, cnt in rows:
            fh.write(f"{chrom}\t{start}\t{end}\t{bc}\t{cnt}\n")


class TestRebuildPureLogic(unittest.TestCase):
    def test_ast_parse_all_scripts(self):
        for py_file in sorted(SUITE_ROOT.glob("*.py")):
            ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))

    def test_iterative_overlap_merge_prevents_chaining_and_filters_contigs(self):
        # 1) 差 3 bp 的峰应被合并为单个 500bp 峰；
        # 2) 一串首尾相接的峰（每步偏移 250bp）不得链式熔成 3000bp 巨无霸峰；
        # 3) GL000008.2 与 chrM 等非规范染色体必须被过滤
        peaks = [
            "chr14:105480666-105481166",
            "chr14:105480669-105481169",
            "GL000008.2:100-500",
            "chrM:100-600",
        ]
        scores = [100.0, 50.0, 999.0, 888.0]

        for k in range(10):
            s = 10000 + k * 250
            peaks.append(f"chr1:{s}-{s + 500}")
            scores.append(float(100 - k))

        df = rca.iterative_overlap_merge_peaks(peaks, np.array(scores), peak_width=500, canonical_only=True)
        self.assertTrue(all(c in rca.CANONICAL_CHROMS for c in df["chrom"]))
        self.assertTrue(all((df["end"] - df["start"]) == 500))
        self.assertEqual(int((df["chrom"] == "chr14").sum()), 1)

        chr1 = df.loc[df["chrom"] == "chr1"].sort_values("start")
        self.assertGreaterEqual(len(chr1), 2)
        for i in range(1, len(chr1)):
            self.assertLessEqual(int(chr1.iloc[i - 1]["end"]), int(chr1.iloc[i]["start"]))

    def test_match_fragments_to_batches_by_barcode_intersection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch_bcs = {
                "AK01": {f"BC_AK1_{i:03d}" for i in range(10)},
                "SCC04": {f"BC_SC4_{i:03d}" for i in range(10)},
                "AK06": {f"BC_AK6_{i:03d}" for i in range(10)},
            }
            # 故意使用与 batch 名不一致的文件名（AK_A / SSC04_A / extra）
            f_ak1 = root / "AK_A_fragments.tsv.gz"
            f_sc4 = root / "SSC04_A_fragments.tsv.gz"
            f_ak6 = root / "sample_x_fragments.tsv.gz"
            _write_frag_gz(f_ak1, [("chr1", 100, 200, bc, 1) for bc in batch_bcs["AK01"]])
            _write_frag_gz(f_sc4, [("chr1", 100, 200, bc, 1) for bc in batch_bcs["SCC04"]])
            _write_frag_gz(f_ak6, [("chr1", 100, 200, bc, 1) for bc in batch_bcs["AK06"]])

            res = rca.match_fragments_to_batches([f_ak1, f_sc4, f_ak6], batch_bcs, min_match_frac=0.80)
            self.assertEqual(Path(res["AK01"]["fragment_path"]), f_ak1)
            self.assertEqual(Path(res["SCC04"]["fragment_path"]), f_sc4)
            self.assertEqual(Path(res["AK06"]["fragment_path"]), f_ak6)
            self.assertAlmostEqual(res["SCC04"]["barcode_match_fraction"], 1.0)

            # 缺失一个匹配文件且 allow_partial=False 应立即报错
            _write_frag_gz(f_ak6, [("chr1", 100, 200, "UNRELATED_BC", 1)])
            with self.assertRaisesRegex(ValueError, "最高 barcode 匹配率"):
                rca.match_fragments_to_batches([f_ak1, f_sc4, f_ak6], batch_bcs, min_match_frac=0.80)

            # 仅给 2 个文件时：allow_partial=False 报错，allow_partial=True 精确匹配 2 个批次
            with self.assertRaisesRegex(ValueError, "少于批次数量"):
                rca.match_fragments_to_batches([f_ak1, f_sc4], batch_bcs, min_match_frac=0.80, allow_partial=False)
            partial_res = rca.match_fragments_to_batches([f_ak1, f_sc4], batch_bcs, min_match_frac=0.80, allow_partial=True)
            self.assertEqual(sorted(partial_res.keys()), ["AK01", "SCC04"])
            self.assertEqual(Path(partial_res["AK01"]["fragment_path"]), f_ak1)
            self.assertEqual(Path(partial_res["SCC04"]["fragment_path"]), f_sc4)

            # 模拟 SeekGene/10x 共享白名单空液滴背景：SCC04 文件里极低比例混入 1 条 AK01 的 barcode 背景读段，仍应无歧义匹配
            bg_rows = [("chr1", 100 + k, 200 + k, bc, 1) for k in range(30) for bc in batch_bcs["SCC04"]]
            bg_rows.extend([("chr1", 500, 600, bc, 1) for bc in batch_bcs["AK01"]])
            _write_frag_gz(f_sc4, bg_rows)
            bg_res = rca.match_fragments_to_batches([f_ak1, f_sc4], batch_bcs, min_match_frac=0.80, allow_partial=True)
            self.assertEqual(Path(bg_res["AK01"]["fragment_path"]), f_ak1)
            self.assertEqual(Path(bg_res["SCC04"]["fragment_path"]), f_sc4)
            self.assertGreater(bg_res["AK01"]["read_concentration_fraction"], 0.90)

    def test_discover_fragment_files_nested_and_multi_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d1 = root / "seekgene01" / "YS25060479_AK_arc"
            d2 = root / "seekgene04" / "data" / "fragments"
            d1.mkdir(parents=True)
            d2.mkdir(parents=True)
            f1 = d1 / "AK_A_fragments.tsv.gz"
            f2 = d2 / "AK04_A_fragments.tsv.gz"
            tbi = d1 / "AK_A_fragments.tsv.gz.tbi"
            h5 = root / "atac_peakvi_processed.h5ad"
            _write_frag_gz(f1, [("chr1", 10, 20, "BC1", 1)])
            _write_frag_gz(f2, [("chr1", 10, 20, "BC2", 1)])
            tbi.write_bytes(b"idx")
            h5.write_bytes(b"h5")

            # 扫描父目录应精准找到 2 个 gz，忽略 .tbi 和 .h5ad
            res_parent = rca.discover_fragment_files(root)
            self.assertEqual(res_parent, sorted([f1.resolve(), f2.resolve()]))

            # 逗号分隔多目录（含重复路径）应去重返回相同 2 个文件
            res_multi = rca.discover_fragment_files(f"{root / 'seekgene01'}, {root / 'seekgene04'}, {d1}")
            self.assertEqual(res_multi, sorted([f1.resolve(), f2.resolve()]))

    def test_summarize_batch_peak_sharing(self):
        # 4 个细胞（2 批），3 个峰：峰0仅批0，峰1仅批1，峰2两批共有
        mat = sparse.csr_matrix(
            np.array([
                [1, 0, 2],
                [3, 0, 0],
                [0, 2, 1],
                [0, 1, 0],
            ], dtype=np.float32)
        )
        batches = np.array(["B0", "B0", "B1", "B1"])
        audit = rca.summarize_batch_peak_sharing(mat, batches)
        self.assertEqual(audit["n_peaks"], 3)
        self.assertEqual(audit["n_batches"], 2)
        self.assertEqual(audit["peaks_in_1_batch_only"], 2)
        self.assertEqual(audit["peaks_in_all_batches"], 1)
        self.assertEqual(audit["batch_sharing_histogram"], {1: 2, 2: 1})

    def test_build_cis_candidates_pure_contract(self):
        peak_df = pd.DataFrame({
            "peak": [f"chr1:{10000 + i * 1000}-{10500 + i * 1000}" for i in range(10)],
            "chrom": ["chr1"] * 10,
            "start": [10000 + i * 1000 for i in range(10)],
            "end": [10500 + i * 1000 for i in range(10)],
        })
        gene_tss = pd.DataFrame({
            "gene": ["G_OK", "G_LOW"],
            "chrom": ["chr1", "chr2"],
            "tss": [13200, 50000],
        })
        res = rca.build_cis_candidates_pure(
            peak_df, gene_tss, ["G_OK", "G_LOW", "G_MISS"],
            cis_window=250_000, promoter_window=2_000, min_peaks_per_gene=5, max_peaks_per_gene=6,
        )
        self.assertEqual(res["valid_genes"], ["G_OK"])
        self.assertEqual(len(res["dropped_genes"]), 2)
        cand = res["candidates_df"]
        self.assertEqual(len(cand), 6)
        # promoter_flag=1 应排在最前面
        self.assertEqual(float(cand.iloc[0]["promoter_flag"]), 1.0)
        expected_db = -np.log1p(cand["distance_to_tss"].to_numpy() / 1000.0).astype(np.float32)
        np.testing.assert_allclose(expected_db, res["gene_to_dist_bias"]["G_OK"], rtol=0, atol=1e-6)

    def test_fast_pipeline_defaults(self):
        args = rca.parse_args([])
        self.assertEqual(args.peak_source, "merge_existing")
        self.assertEqual(args.n_jobs, 6)
        self.assertAlmostEqual(args.min_barcode_match_frac, 0.50)
        self.assertEqual(args.peakvi_epochs, 150)
        self.assertEqual(args.peakvi_batch_size, 512)
        self.assertAlmostEqual(args.peakvi_min_cell_frac, 0.02)


@unittest.skipUnless(HAS_SERVER_STACK, "缺少 torch/h5py/anndata/snapatac2，跳过服务器集成测试")
class TestRebuildServerIntegration(unittest.TestCase):
    def test_rebuild_pipeline_with_synthetic_fragments_loads_in_e3_and_lobo(self):
        import anndata as ad
        import common_e3 as ce3
        from e3_model import SparseGPUDataset
        import run_lobo_validation as rlv
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cells_b0 = [f"B0_A{i:04d}" for i in range(12)]
            cells_b1 = [f"B1_B{i:04d}" for i in range(12)]
            all_cells = cells_b0 + cells_b1
            batches = ["B0"] * 12 + ["B1"] * 12
            genes = ["G0", "G1"]

            rng = np.random.default_rng(7)
            rna_x = rng.random((len(all_cells), len(genes)), dtype=np.float32) + 0.01
            rna_x /= rna_x.sum(axis=1, keepdims=True)
            rna_ad = ad.AnnData(
                X=rna_x.copy(),
                obs=pd.DataFrame({"batch": batches}, index=all_cells),
                var=pd.DataFrame({"highly_variable": [True, True]}, index=genes),
            )
            rna_ad.layers["scvi_normalized"] = rna_x.copy()
            rna_path = root / "rna.h5ad"
            rna_ad.write_h5ad(rna_path)

            # 创建覆盖 6 个 chr1 位点的跨两批片段，验证两批都非零且可入 E3/LOBO
            frag_dir = root / "fragments"
            frag_dir.mkdir()
            old_peaks = []
            rows_b0, rows_b1 = [], []
            for k in range(6):
                s = 100_000 + k * 2_000
                old_peaks.append(f"chr1:{s}-{s+500}")
                old_peaks.append(f"chr1:{s+3}-{s+503}")
                for bc in [c.split("_", 1)[1] for c in cells_b0]:
                    rows_b0.append(("chr1", s + 50, s + 150, bc, 1))
                for bc in [c.split("_", 1)[1] for c in cells_b1]:
                    rows_b1.append(("chr1", s + 60, s + 160, bc, 1))
            _write_frag_gz(frag_dir / "sample0_fragments.tsv.gz", rows_b0)
            _write_frag_gz(frag_dir / "sample1_fragments.tsv.gz", rows_b1)

            old_counts = sparse.csr_matrix(np.ones((len(all_cells), len(old_peaks)), dtype=np.float32))
            old_atac = ad.AnnData(X=old_counts.copy(), obs=pd.DataFrame({"batch": batches}, index=all_cells), var=pd.DataFrame(index=old_peaks))
            old_atac.layers["counts"] = old_counts.copy()
            old_atac_path = root / "old_atac.h5ad"
            old_atac.write_h5ad(old_atac_path)

            tss_path = root / "tss.tsv"
            pd.DataFrame({"gene": genes, "chrom": ["chr1", "chr1"], "tss": [100_100, 102_100]}).to_csv(tss_path, sep="\t", index=False)

            out_atac = root / "atac_consensus.h5ad"
            bdir = root / "baseline_consensus"
            args = rca.parse_args([
                "--rna", str(rna_path), "--old-atac", str(old_atac_path), "--gene-annot", str(tss_path),
                "--fragments-dir", str(frag_dir), "--out-atac", str(out_atac), "--baseline-out", str(bdir),
                "--old-baseline-dir", str(root / "nonexistent_old_baseline"),
                "--peak-source", "merge_existing", "--min-cells-per-peak", "2", "--min-batches-per-peak", "2",
                "--n-jobs", "2", "--skip-peakvi",
            ])
            summary = rca.run_rebuild_pipeline(args)
            self.assertEqual(summary["qc_audit"]["peaks_in_all_batches"], 6)
            self.assertEqual(summary["qc_audit"]["peaks_in_1_batch_only"], 0)

            # 写入假 X_peakvi 检验 E3 SparseGPUDataset 与 LOBO Host 兼容性
            ad_new = ad.read_h5ad(out_atac)
            ad_new.obsm["X_peakvi"] = np.zeros((ad_new.n_obs, 4), dtype=np.float32)
            ad_new.write_h5ad(out_atac)

            ds = SparseGPUDataset(bdir, rna_path, out_atac, device=torch.device("cpu"))
            ds.close()
            host = rlv.LoboSharedHostData(bdir, rna_path, out_atac, device=torch.device("cpu"))
            host.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
