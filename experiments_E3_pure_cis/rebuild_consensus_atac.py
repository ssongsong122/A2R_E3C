#!/usr/bin/env python
"""SeekGene 8 样本 Consensus Peak 统一重建、原始 Fragments 重定量、PeakVI 重训与基线元数据构建流水线。

解决上游 8 个样本未做 Consensus Peak 对齐（99.61% 单批次专属峰）导致的跨批次失真问题：
1. 基于细胞 barcode 交集自动发现并验证 8 个样本的原始 fragments.tsv.gz（拒绝命名歧义错配）。
2. 利用 SnapATAC2 2.10.0 导入原始 fragments（sorted_by_barcode=False + RNA whitelist），
   支持 MACS3+merge_peaks（优先）或 ArchR 风格迭代无重叠合并（自动降级），再用 make_peak_matrix 统一定量。
3. 立即审计新共识矩阵的“1..8 批次共享峰分布”并落盘 consensus_qc_audit.json。
4. 在新共识矩阵上使用 scvi.model.PEAKVI 重训批校正潜空间 obsm['X_peakvi']。
5. 自动构建与 E3c (run_E3_suite.py) 及 LOBO (run_lobo_validation.py) 100% 兼容的 baseline_consensus/ 目录。
"""

from __future__ import annotations

import argparse
import bisect
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional
import uuid

import numpy as np
import pandas as pd
from scipy import sparse

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

# 延迟/容错导入重量级后端依赖，保证纯逻辑可在无 GPU/PyTorch 环境下被单元测试直接验证
_MISSING_SERVER_DEPS: list[str] = []
for _pkg in ("h5py", "torch", "anndata", "snapatac2"):
    try:
        globals()[_pkg] = __import__(_pkg)
    except ImportError:
        globals()[_pkg] = None
        _MISSING_SERVER_DEPS.append(_pkg)

try:
    import scvi
except ImportError:
    scvi = None

try:
    from anndata.io import read_elem
except ImportError:
    try:
        from anndata.experimental import read_elem
    except ImportError:
        read_elem = None


DEFAULT_RNA_PATH = Path("/cloud/cloud-ssd1/data/rna_scvi_8batch_corrected.h5ad")
DEFAULT_OLD_ATAC_PATH = Path("/cloud/cloud-ssd1/data/atac_peakvi_processed.h5ad")
DEFAULT_GENE_ANNOT_PATH = Path("/cloud/cloud-ssd1/data/gene_tss_ensembl.tsv")
DEFAULT_FRAGMENTS_DIR = Path("/cloud/cloud-ssd1/data")
DEFAULT_OUT_ATAC_PATH = Path("/cloud/cloud-ssd1/data/atac_consensus_peakvi.h5ad")
DEFAULT_OLD_BASELINE_DIR = Path("/cloud/cloud-ssd1/A2R/A2R_peak_gene/runs/run_003")
DEFAULT_BASELINE_OUT = Path("/cloud/cloud-ssd1/A2R/A2R_peak_gene/baseline_consensus")
REBUILD_QUEUE_ROOT = SUITE_ROOT / "rebuild_background_runs"

CANONICAL_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}


def canonical_chrom(chrom: Optional[str]) -> bool:
    return chrom in CANONICAL_CHROMS


def chrom_sort_key(chrom: Optional[str]) -> tuple[int, str]:
    if chrom is None:
        return (10**9, "")
    m = re.match(r"^chr(\d+)$", str(chrom))
    if m:
        return (int(m.group(1)), str(chrom))
    special = {"chrX": 23, "chrY": 24, "chrM": 25, "chrMT": 25}
    if chrom in special:
        return (special[chrom], str(chrom))
    return (10**8, str(chrom))


def parse_peak_interval(peak: str) -> tuple[Optional[str], Optional[int], Optional[int]]:
    """解析 'chr1:1000-1500' 或 'chr1_1000_1500' 等格式的基因组区间。"""
    if peak is None:
        return None, None, None
    s = str(peak).strip()
    if not s:
        return None, None, None
    m = re.match(r"^(?:chr)?([0-9A-Za-z._]+)[:_\-\s]+(\d+)[:_\-\s]+(\d+)$", s)
    if not m:
        return None, None, None
    raw_chr, s_str, e_str = m.group(1), m.group(2), m.group(3)
    chrom = raw_chr if raw_chr.startswith("chr") else f"chr{raw_chr}"
    start, end = int(s_str), int(e_str)
    if start > end:
        start, end = end, start
    if end <= start:
        return None, None, None
    return chrom, start, end


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json_safe(value: Any, path: Path) -> None:
    def _clean(obj):
        if obj is None or isinstance(obj, (bool, str)):
            return obj
        if isinstance(obj, (int, np.integer)):
            return int(obj)
        if isinstance(obj, (float, np.floating)):
            v = float(obj)
            return v if math.isfinite(v) else None
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, np.ndarray):
            return [_clean(x) for x in obj.tolist()]
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(x) for x in obj]
        return obj

    Path(path).write_text(
        json.dumps(_clean(value), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def prepare_h5ad_strings_compat(obj) -> None:
    """将新版 pandas StringDtype 转换为全版本 AnnData 兼容的 object/Categorical 格式。"""
    for frame in (obj.obs, obj.var):
        frame.index = pd.Index(np.asarray(frame.index, dtype=object), dtype=object, name=frame.index.name)
        frame.columns = pd.Index(np.asarray(frame.columns, dtype=object), dtype=object, name=frame.columns.name)
        for key in frame.columns:
            col = frame[key]
            if isinstance(col.dtype, pd.StringDtype):
                cat = pd.Categorical(col)
            elif isinstance(col.dtype, pd.CategoricalDtype):
                cat = col.array
                if not isinstance(cat.categories.dtype, pd.StringDtype):
                    continue
            else:
                continue
            cats = pd.Index(np.asarray(cat.categories, dtype=object), dtype=object)
            frame[key] = pd.Categorical.from_codes(cat.codes, categories=cats, ordered=cat.ordered)


def extract_raw_barcode_from_rna_id(cell_id: str, batch_name: str) -> str:
    """从 RNA obs_name（如 AK01_AAACCCAATGCCGATAG）剥离批次前缀还原 fragments 原始 barcode。"""
    cid = str(cell_id).strip()
    prefix = f"{batch_name}_"
    if cid.startswith(prefix):
        return cid[len(prefix):]
    if "_" in cid:
        return cid.split("_", 1)[1]
    return cid


def discover_fragment_files(fragments_dir_arg: str | Path) -> list[Path]:
    """递归扫描单个或逗号分隔多个目录，收集去重后的 *frag*.gz 文件（自动忽略 .tbi/.h5ad）。"""
    raw_items = [x.strip() for x in str(fragments_dir_arg).split(",") if x.strip()]
    if not raw_items:
        raise ValueError("--fragments-dir 不能为空")

    seen_resolved: set[Path] = set()
    found: list[Path] = []
    for item in raw_items:
        root_dir = Path(item)
        if not root_dir.is_dir():
            raise FileNotFoundError(f"fragments 目录不存在: {root_dir}")
        for p in sorted(root_dir.rglob("*")):
            if not p.is_file():
                continue
            lname = p.name.lower()
            if "frag" not in lname or not lname.endswith(".gz"):
                continue
            rp = p.resolve()
            if rp not in seen_resolved:
                seen_resolved.add(rp)
                found.append(rp)
    return sorted(found)


def _scan_fragment_barcode_counts(frag_path: Path, max_lines: Optional[int]) -> tuple[dict[str, int], int]:
    counts: dict[str, int] = {}
    opener = gzip.open if str(frag_path).endswith(".gz") else open
    total_lines = 0
    with opener(frag_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            bc = parts[3]
            counts[bc] = counts.get(bc, 0) + 1
            total_lines += 1
            if max_lines is not None and total_lines >= max_lines:
                break
    return counts, total_lines


def match_fragments_to_batches(
    fragment_files: list[Path],
    batch_to_raw_barcodes: dict[str, set[str]],
    *,
    min_match_frac: float = 0.50,
    min_read_frac: float = 0.15,
    allow_partial: bool = False,
    probe_lines: int = 300_000,
    deep_probe_lines: int = 2_000_000,
) -> dict[str, dict[str, Any]]:
    """结合细胞 barcode 覆盖率 (cell_cov) 与读段集中度 (read_frac)，并行快速一对一匹配 fragments 文件与 batch。"""
    files = sorted({Path(p) for p in fragment_files})
    batches = sorted(batch_to_raw_barcodes.keys())
    if len(files) == 0:
        raise ValueError("未找到任何 fragments 文件")
    if not allow_partial and len(files) < len(batches):
        raise ValueError(f"fragments 文件数 ({len(files)}) 少于批次数量 ({len(batches)})；如仅使用部分批次请加 --allow-partial-batches")

    def _eval_file(counts: dict[str, int], total_lines: int) -> dict[str, tuple[float, float]]:
        seen = set(counts.keys())
        denom_reads = max(total_lines, 1)
        out: dict[str, tuple[float, float]] = {}
        for b, bset in batch_to_raw_barcodes.items():
            cell_cov = len(seen & bset) / max(len(bset), 1)
            read_frac = sum(counts[bc] for bc in bset if bc in counts) / denom_reads
            out[b] = (cell_cov, read_frac)
        return out

    def _probe_single_file(fp: Path) -> tuple[Path, dict[str, tuple[float, float]]]:
        if not fp.is_file():
            raise FileNotFoundError(f"fragments 文件不存在: {fp}")
        counts, total_lines = _scan_fragment_barcode_counts(fp, probe_lines)
        metrics = _eval_file(counts, total_lines)
        has_clear_hit = any(cov >= min_match_frac and rf >= min_read_frac for cov, rf in metrics.values())
        if not has_clear_hit:
            counts, total_lines = _scan_fragment_barcode_counts(fp, deep_probe_lines)
            metrics = _eval_file(counts, total_lines)
            has_clear_hit = any(cov >= min_match_frac and rf >= min_read_frac for cov, rf in metrics.values())
        if not has_clear_hit:
            best_cov = max((m[0] for m in metrics.values()), default=0.0)
            if best_cov < min_match_frac:
                counts, total_lines = _scan_fragment_barcode_counts(fp, None)
                metrics = _eval_file(counts, total_lines)
        return fp, metrics

    score_matrix: dict[Path, dict[str, tuple[float, float]]] = {}
    if len(files) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(files))) as pool:
            for fp, metrics in pool.map(_probe_single_file, files):
                score_matrix[fp] = metrics
    else:
        fp, metrics = _probe_single_file(files[0])
        score_matrix[fp] = metrics

    assignments: dict[str, dict[str, Any]] = {}
    used_files: set[Path] = set()
    for b in batches:
        ranked = sorted(
            ((fp, score_matrix[fp][b][0], score_matrix[fp][b][1]) for fp in files),
            key=lambda kv: (-(kv[1] >= min_match_frac and kv[2] >= min_read_frac), -kv[2], -kv[1], str(kv[0])),
        )
        best_fp, best_cov, best_read = ranked[0]
        second_cov = ranked[1][1] if len(ranked) > 1 else 0.0
        second_read = ranked[1][2] if len(ranked) > 1 else 0.0
        if best_cov < min_match_frac or best_read < min_read_frac:
            if allow_partial:
                continue
            raise ValueError(
                f"批次 {b!r} 在所有 fragments 文件中的最高 barcode 匹配率不足 "
                f"(cell_cov={best_cov:.3f} vs {min_match_frac:.2f}, read_frac={best_read:.3f} vs {min_read_frac:.2f}): {ranked[:3]}"
            )
        if best_fp in used_files:
            raise ValueError(f"fragments 文件 {best_fp} 被多个批次同时匹配，存在冲突")
        if second_cov >= min_match_frac and second_read >= min_read_frac and best_read < 2.0 * second_read:
            raise ValueError(f"批次 {b!r} 同时高匹配多个 fragments 文件，存在歧义: {ranked[:2]}")
        used_files.add(best_fp)
        assignments[b] = {
            "batch": b,
            "fragment_path": str(best_fp),
            "n_rna_cells": len(batch_to_raw_barcodes[b]),
            "barcode_match_fraction": float(best_cov),
            "read_concentration_fraction": float(best_read),
            "second_best_fraction": float(second_cov),
            "second_best_read_fraction": float(second_read),
        }

    if len(assignments) < 2:
        raise ValueError(f"成功匹配的批次数仅 {len(assignments)} 个，至少需要 2 个批次才能构建共识峰")
    return assignments


def iterative_overlap_merge_peaks(
    peak_names: list[str] | np.ndarray,
    scores: np.ndarray,
    *,
    peak_width: int = 500,
    canonical_only: bool = True,
) -> pd.DataFrame:
    """ArchR 风格迭代重叠合并算法：按强度降序标准化为固定宽度、严格无重叠的 Consensus Peaks。"""
    if peak_width < 50:
        raise ValueError(f"peak_width 过小: {peak_width}")
    scores_arr = np.asarray(scores, dtype=np.float64)
    if len(peak_names) != len(scores_arr):
        raise ValueError("peak_names 与 scores 长度不一致")

    half_left = peak_width // 2
    candidates = []
    for idx, (pname, sc) in enumerate(zip(peak_names, scores_arr)):
        chrom, start, end = parse_peak_interval(pname)
        if chrom is None:
            continue
        if canonical_only and not canonical_chrom(chrom):
            continue
        if not np.isfinite(sc):
            continue
        mid = (start + end) // 2
        s_std = max(0, mid - half_left)
        e_std = s_std + peak_width
        candidates.append((chrom, s_std, e_std, float(sc), idx))

    # 按评分降序排列，确定性打破平局
    candidates.sort(key=lambda t: (-t[3], chrom_sort_key(t[0]), t[1], t[4]))

    accepted_by_chr: dict[str, tuple[list[int], list[int], list[tuple[str, int, int, float]]]] = {}
    for chrom, cs, ce, sc, _ in candidates:
        if chrom not in accepted_by_chr:
            accepted_by_chr[chrom] = ([], [], [])
        starts, ends, rows = accepted_by_chr[chrom]
        pos = bisect.bisect_right(starts, cs)
        if pos > 0 and ends[pos - 1] > cs:
            continue
        if pos < len(starts) and starts[pos] < ce:
            continue
        starts.insert(pos, cs)
        ends.insert(pos, ce)
        rows.append((chrom, cs, ce, sc))

    all_rows = []
    for chrom in sorted(accepted_by_chr.keys(), key=chrom_sort_key):
        starts, ends, rows = accepted_by_chr[chrom]
        # 按坐标排序并断言严格不重叠
        rows_sorted = sorted(rows, key=lambda r: (r[1], r[2]))
        for i in range(len(rows_sorted)):
            if i > 0:
                assert rows_sorted[i - 1][2] <= rows_sorted[i][1], f"{chrom} 出现重叠共识峰"
            c, s, e, sc = rows_sorted[i]
            all_rows.append({
                "peak": f"{c}:{s}-{e}",
                "chrom": c,
                "start": int(s),
                "end": int(e),
                "center": int((s + e) // 2),
                "score": float(sc),
            })

    return pd.DataFrame(all_rows)


def summarize_batch_peak_sharing(csr_mat: sparse.csr_matrix, batches: np.ndarray) -> dict[str, Any]:
    """统计每个 peak 在多少个 batch 中非零的分布，用于直接验证批次割裂是否消除。"""
    batches_arr = np.asarray(batches, dtype=str)
    uniq_batches = sorted(np.unique(batches_arr).tolist())
    n_peaks = int(csr_mat.shape[1])
    n_batches_open = np.zeros(n_peaks, dtype=np.int32)
    for b in uniq_batches:
        sub = csr_mat[batches_arr == b]
        n_batches_open += (np.asarray(sub.getnnz(axis=0)).ravel() > 0).astype(np.int32)
    vc = pd.Series(n_batches_open).value_counts().sort_index()
    dist = {int(k): int(v) for k, v in vc.items()}
    n_all_batches = int(np.sum(n_batches_open == len(uniq_batches)))
    n_single_batch = int(np.sum(n_batches_open == 1))
    return {
        "n_peaks": n_peaks,
        "n_cells": int(csr_mat.shape[0]),
        "n_batches": len(uniq_batches),
        "nonzero_fraction": float(csr_mat.nnz / max(csr_mat.shape[0] * csr_mat.shape[1], 1)),
        "mean_open_peaks_per_cell": float(csr_mat.nnz / max(csr_mat.shape[0], 1)),
        "peaks_in_1_batch_only": n_single_batch,
        "peaks_in_1_batch_only_frac": float(n_single_batch / max(n_peaks, 1)),
        "peaks_in_all_batches": n_all_batches,
        "peaks_in_all_batches_frac": float(n_all_batches / max(n_peaks, 1)),
        "batch_sharing_histogram": dist,
    }


def build_cis_candidates_pure(
    peak_df: pd.DataFrame,
    gene_tss_df: pd.DataFrame,
    candidate_genes: list[str],
    *,
    cis_window: int = 250_000,
    promoter_window: int = 2_000,
    min_peaks_per_gene: int = 5,
    max_peaks_per_gene: int = 128,
) -> dict[str, Any]:
    """按与基线完全一致的窗口、启动子、排序与距离偏置规则构建候选 peak-gene 映射表。"""
    p_df = peak_df.copy().reset_index(drop=True)
    if "center" not in p_df.columns:
        p_df["center"] = ((p_df["start"] + p_df["end"]) // 2).astype(np.int64)
    p_df["chrom_rank"] = p_df["chrom"].map(lambda c: chrom_sort_key(c)[0])
    p_df = p_df.sort_values(["chrom_rank", "chrom", "start", "end", "peak"], kind="stable").reset_index(drop=True)
    if "old_idx" not in p_df.columns:
        p_df["old_idx"] = np.arange(len(p_df), dtype=np.int64)

    # 按染色体分桶并用 searchsorted 极速切片，避免 2500 次全表扫描
    by_chr: dict[str, dict[str, np.ndarray]] = {}
    for chrom, grp in p_df.groupby("chrom", sort=False):
        centers = grp["center"].to_numpy(dtype=np.int64)
        order = np.argsort(centers, kind="stable")
        by_chr[str(chrom)] = {
            "sorted_pos": grp.index.to_numpy(dtype=np.int64)[order],
            "centers": centers[order],
            "starts": grp["start"].to_numpy(dtype=np.int64)[order],
            "ends": grp["end"].to_numpy(dtype=np.int64)[order],
        }

    tss_clean = gene_tss_df[["gene", "chrom", "tss"]].drop_duplicates(subset=["gene"], keep="first")
    tss_map = {
        str(r["gene"]): (str(r["chrom"]), int(r["tss"]))
        for _, r in tss_clean.iterrows()
    }

    gene_to_peak_idx: dict[str, list[int]] = {}
    gene_to_dist_bias: dict[str, np.ndarray] = {}
    gene_to_promoter: dict[str, np.ndarray] = {}
    gene_peak_tables: dict[str, pd.DataFrame] = {}
    valid_genes: list[str] = []
    dropped_genes: list[dict[str, Any]] = []

    for gene in candidate_genes:
        if gene not in tss_map:
            dropped_genes.append({"gene": gene, "reason": "missing_tss_annotation", "n_cis": 0})
            continue
        chrom, tss = tss_map[gene]
        if chrom not in by_chr:
            dropped_genes.append({"gene": gene, "reason": "no_peaks_on_chrom", "n_cis": 0})
            continue
        bucket = by_chr[chrom]
        lo = bisect.bisect_left(bucket["centers"], tss - cis_window)
        hi = bisect.bisect_right(bucket["centers"], tss + cis_window)
        n_cis = hi - lo
        if n_cis < min_peaks_per_gene:
            dropped_genes.append({"gene": gene, "reason": f"below_min_peaks({n_cis}<{min_peaks_per_gene})", "n_cis": int(n_cis)})
            continue

        pos_slice = bucket["sorted_pos"][lo:hi]
        dists = np.abs(bucket["centers"][lo:hi] - tss).astype(np.int64)
        proms = ((bucket["starts"][lo:hi] <= tss + promoter_window) & (bucket["ends"][lo:hi] >= tss - promoter_window)).astype(np.float32)

        # 按 promoter_flag desc, dist asc, peak_pos asc 确定性排序并截取 top max_peaks_per_gene
        sort_idx = np.lexsort((pos_slice, dists, -proms))[:max_peaks_per_gene]
        chosen_pos = pos_slice[sort_idx]
        chosen_dists = dists[sort_idx]
        chosen_proms = proms[sort_idx]

        sub = p_df.iloc[chosen_pos]
        gene_to_peak_idx[gene] = chosen_pos.tolist()
        gene_to_dist_bias[gene] = (-np.log1p(chosen_dists / 1000.0)).astype(np.float32)
        gene_to_promoter[gene] = chosen_proms
        gene_peak_tables[gene] = pd.DataFrame({
            "peak": sub["peak"].astype(str).tolist(),
            "chrom": sub["chrom"].astype(str).tolist(),
            "start": sub["start"].to_numpy(dtype=np.int64),
            "end": sub["end"].to_numpy(dtype=np.int64),
            "center": sub["center"].to_numpy(dtype=np.int64),
            "distance_to_tss": chosen_dists,
            "promoter_flag": chosen_proms,
        })
        valid_genes.append(gene)

    union_peak_idx = sorted({pid for g in valid_genes for pid in gene_to_peak_idx[g]})
    union_map = {pid: li for li, pid in enumerate(union_peak_idx)}
    gene_to_local_idx = {g: [union_map[pid] for pid in gene_to_peak_idx[g]] for g in valid_genes}
    local_peak_names = p_df.iloc[union_peak_idx]["peak"].astype(str).tolist()
    union_peak_original_idx = p_df.iloc[union_peak_idx]["old_idx"].to_numpy(dtype=np.int64)

    cand_frames = []
    for gi, gene in enumerate(valid_genes):
        tbl = gene_peak_tables[gene].copy()
        tbl.insert(0, "gene", gene)
        tbl["gene_index"] = gi
        tbl["local_peak_index"] = gene_to_local_idx[gene]
        tbl["gene_candidate_position"] = np.arange(len(tbl), dtype=np.int64)
        tbl["union_peak_index"] = gene_to_peak_idx[gene]
        tbl["original_peak_index"] = union_peak_original_idx[gene_to_local_idx[gene]]
        cand_frames.append(tbl)
    candidates_df = pd.concat(cand_frames, ignore_index=True) if cand_frames else pd.DataFrame()

    return {
        "sorted_peak_df": p_df,
        "valid_genes": valid_genes,
        "dropped_genes": dropped_genes,
        "gene_to_peak_idx": gene_to_peak_idx,
        "gene_to_local_idx": gene_to_local_idx,
        "gene_to_dist_bias": gene_to_dist_bias,
        "gene_to_promoter": gene_to_promoter,
        "union_peak_idx": union_peak_idx,
        "union_peak_original_idx": union_peak_original_idx,
        "local_peak_names": local_peak_names,
        "candidates_df": candidates_df,
    }


def _require_server_deps() -> None:
    if _MISSING_SERVER_DEPS or read_elem is None:
        raise RuntimeError(f"运行共识重建需要服务器依赖: {_MISSING_SERVER_DEPS}")


def _call_snap_import_fragments(frag_path: Path, raw_whitelist: list[str], out_h5ad: Optional[Path] = None):
    snap = snapatac2
    sig = inspect.signature(snap.pp.import_fragments)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "fragment_file" in params:
        kwargs["fragment_file"] = str(frag_path)
    if "chrom_sizes" in params:
        # 仅保留规范染色体以提高速度并自动过滤 GL000008.2 等 unplaced contig
        hg38 = snap.genome.hg38
        cs = getattr(hg38, "chrom_sizes", hg38)
        if isinstance(cs, dict):
            kwargs["chrom_sizes"] = {k: v for k, v in cs.items() if canonical_chrom(k)}
        else:
            kwargs["chrom_sizes"] = hg38
    if "sorted_by_barcode" in params:
        kwargs["sorted_by_barcode"] = False
    if "whitelist" in params:
        kwargs["whitelist"] = list(raw_whitelist)
    if "min_num_fragments" in params:
        kwargs["min_num_fragments"] = 1
    if "file" in params and out_h5ad is not None:
        kwargs["file"] = str(out_h5ad)
    if "tempdir" in params and out_h5ad is not None:
        kwargs["tempdir"] = str(out_h5ad.parent)

    if "fragment_file" in kwargs:
        return snap.pp.import_fragments(**kwargs)
    return snap.pp.import_fragments(str(frag_path), **kwargs)


def _call_snap_make_peak_matrix(frag_adata, peak_names: list[str], bed_path: Path):
    snap = snapatac2
    sig = inspect.signature(snap.pp.make_peak_matrix)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "peak_file" in params:
        kwargs["peak_file"] = str(bed_path)
    elif "use_rep" in params:
        kwargs["use_rep"] = list(peak_names)
    elif "peaks" in params:
        kwargs["peaks"] = list(peak_names)
    return snap.pp.make_peak_matrix(frag_adata, **kwargs)


def _generate_consensus_peaks_from_macs3(frag_adatas: dict[str, Any], peak_width: int, n_jobs: int = 1) -> pd.DataFrame:
    snap = snapatac2
    half_w = peak_width // 2
    sig = inspect.signature(snap.tl.macs3)
    params = sig.parameters
    peak_tables: dict[str, Any] = {}
    for b, fad in frag_adatas.items():
        print(f"[MACS3] 正在为 {b} 召回 peaks ...", flush=True)
        kw: dict[str, Any] = {}
        if "replicate" in params:
            kw["replicate"] = None
        if "n_jobs" in params:
            kw["n_jobs"] = max(1, int(n_jobs))
        if "inplace" in params:
            kw["inplace"] = False
        ret = snap.tl.macs3(fad, **kw)
        if ret is not None:
            peak_tables[b] = ret
        elif "macs3_pseudobulk" in fad.uns:
            peak_tables[b] = fad.uns["macs3_pseudobulk"]
        elif "macs3" in fad.uns:
            peak_tables[b] = fad.uns["macs3"]
        else:
            raise KeyError(f"无法从 snap.tl.macs3 输出中获取峰表，uns keys={list(fad.uns.keys())}")
    merged = snap.tl.merge_peaks(
        peak_tables,
        chrom_sizes=snap.genome.hg38,
        half_width=half_w,
    )
    if hasattr(merged, "to_pandas"):
        mdf = merged.to_pandas()
    else:
        mdf = pd.DataFrame(merged)
    peak_col = "Peaks" if "Peaks" in mdf.columns else mdf.columns[0]
    rows = []
    for p_str in mdf[peak_col].astype(str):
        c, s, e = parse_peak_interval(p_str)
        if c is not None and canonical_chrom(c):
            rows.append({"peak": f"{c}:{s}-{e}", "chrom": c, "start": s, "end": e, "center": (s + e) // 2})
    df = pd.DataFrame(rows)
    df["chrom_rank"] = df["chrom"].map(lambda c: chrom_sort_key(c)[0])
    return df.sort_values(["chrom_rank", "chrom", "start", "end"], kind="stable").drop(columns=["chrom_rank"]).reset_index(drop=True)


def _quantify_single_batch_matrix(
    fad,
    batch_name: str,
    raw_to_full: dict[str, str],
    peak_names: list[str],
    bed_path: Path,
):
    pmat = _call_snap_make_peak_matrix(fad, peak_names, bed_path)
    obs_raw = [str(x) for x in pmat.obs_names]
    full_ids = [raw_to_full[x] for x in obs_raw if x in raw_to_full]
    keep_mask = [x in raw_to_full for x in obs_raw]
    pmat_vars = [str(v) for v in pmat.var_names]
    X_b = pmat.X
    if hasattr(X_b, "to_memory"):
        X_b = X_b.to_memory()
    if not sparse.issparse(X_b):
        X_b = sparse.csr_matrix(X_b)
    else:
        X_b = X_b.tocsr()
    if pmat_vars != peak_names:
        p_map = {}
        for col_i, pv in enumerate(pmat_vars):
            c_p, s_p, e_p = parse_peak_interval(pv)
            norm_pv = f"{c_p}:{s_p}-{e_p}" if c_p is not None else pv
            p_map[norm_pv] = col_i
        col_order = np.asarray([p_map[pn] for pn in peak_names], dtype=np.int64)
        X_b = X_b[:, col_order].tocsr()
    if not all(keep_mask):
        X_b = X_b[np.asarray(keep_mask, dtype=bool)]
    X_b = X_b.astype(np.float32)
    X_b.eliminate_zeros()
    if hasattr(pmat, "close"):
        pmat.close()
    del pmat
    return X_b, full_ids


def _worker_import_and_quantify_batch(task: dict[str, Any]) -> dict[str, Any]:
    """供多进程并行调用的顶层 worker：单批 import_fragments + make_peak_matrix，写出轻量 CSR .npz。"""
    b = task["batch"]
    tmp_dir = Path(task["tmp_dir"])
    f_h5 = tmp_dir / f"{b}_frags.h5ad"
    npz_path = tmp_dir / f"{b}_counts.npz"
    t0 = time.perf_counter()
    fad = _call_snap_import_fragments(Path(task["frag_path"]), list(task["raw_whitelist"]), out_h5ad=f_h5)
    X_b, full_ids = _quantify_single_batch_matrix(
        fad, b, task["raw_to_full"], task["peak_names"], Path(task["bed_path"]),
    )
    if hasattr(fad, "close"):
        fad.close()
    del fad
    f_h5.unlink(missing_ok=True)
    sparse.save_npz(npz_path, X_b, compressed=False)
    del X_b
    gc.collect()
    return {
        "batch": b,
        "npz_path": str(npz_path),
        "full_ids": full_ids,
        "elapsed": time.perf_counter() - t0,
    }


def _generate_consensus_peaks_from_existing(old_atac_path: Path, peak_width: int) -> pd.DataFrame:
    print(f"[Merge Existing] 正在读取旧 ATAC 峰评分以执行无重叠迭代合并: {old_atac_path}", flush=True)
    with h5py.File(old_atac_path, "r") as hf:
        var = read_elem(hf["var"])
        peak_names = var.index.astype(str).tolist()
        grp = hf["layers/counts"] if ("layers" in hf and "counts" in hf["layers"]) else hf["X"]
        if isinstance(grp, h5py.Group):
            n_peaks = int(grp.attrs["shape"][1])
            scores = np.zeros(n_peaks, dtype=np.float64)
            indices_ds = grp["indices"]
            n_entries = len(indices_ds)
            for lo in range(0, n_entries, 2_000_000):
                hi = min(lo + 2_000_000, n_entries)
                idx_chunk = np.asarray(indices_ds[lo:hi], dtype=np.int64)
                scores += np.bincount(idx_chunk, minlength=n_peaks)
        else:
            arr = grp[:]
            scores = np.count_nonzero(arr > 0, axis=0).astype(np.float64)
    consensus_df = iterative_overlap_merge_peaks(peak_names, scores, peak_width=peak_width, canonical_only=True)
    print(f"[Merge Existing] 合并完成: {len(peak_names)} -> {len(consensus_df)} 个严格无重叠共识峰", flush=True)
    return consensus_df


def run_rebuild_pipeline(args) -> dict[str, Any]:
    _require_server_deps()
    t_start = time.perf_counter()

    # 1. 读取 RNA obs 获取精确 8 批次细胞及 raw barcode 集合
    with h5py.File(args.rna, "r") as hf:
        rna_obs = read_elem(hf["obs"])
        rna_var = read_elem(hf["var"])
    rna_obs.index = rna_obs.index.astype(str)
    rna_var.index = rna_var.index.astype(str)
    if args.batch_key not in rna_obs.columns:
        raise KeyError(f"RNA.obs 缺少批次列 {args.batch_key!r}")

    rna_cells = rna_obs.index.tolist()
    rna_batches = rna_obs[args.batch_key].astype(str).tolist()
    batch_to_full_cells: dict[str, list[str]] = {}
    batch_to_raw_map: dict[str, dict[str, str]] = {}
    for cid, b in zip(rna_cells, rna_batches):
        batch_to_full_cells.setdefault(b, []).append(cid)
        raw_bc = extract_raw_barcode_from_rna_id(cid, b)
        batch_to_raw_map.setdefault(b, {})[raw_bc] = cid
    batch_to_raw_sets = {b: set(m.keys()) for b, m in batch_to_raw_map.items()}
    if args.batches:
        wanted = [x.strip() for x in args.batches.split(",") if x.strip()]
        unknown = [b for b in wanted if b not in batch_to_raw_sets]
        if unknown:
            raise ValueError(f"--batches 包含不存在的批次: {unknown}；可选: {sorted(batch_to_raw_sets)}")
        batch_to_raw_sets = {b: batch_to_raw_sets[b] for b in wanted}

    # 2. 扫描并验证 fragments 文件（支持父目录如 /cloud/cloud-ssd1/data 或逗号分隔多个目录）
    frag_files = discover_fragment_files(args.fragments_dir)
    assignments = match_fragments_to_batches(
        frag_files,
        batch_to_raw_sets,
        min_match_frac=args.min_barcode_match_frac,
        allow_partial=bool(args.allow_partial_batches),
    )
    matched_batches = sorted(assignments.keys())
    skipped_batches = sorted(set(batch_to_full_cells.keys()) - set(matched_batches))
    rna_cells = [cid for cid, b in zip(rna_cells, rna_batches) if b in assignments]
    print(
        f"[Fragments 匹配校验通过] 匹配 {len(matched_batches)} 批={matched_batches} | 跳过缺失批次={skipped_batches}",
        json.dumps(assignments, ensure_ascii=False, indent=2),
        flush=True,
    )

    out_atac = Path(args.out_atac)
    out_atac.parent.mkdir(parents=True, exist_ok=True)
    baseline_out = Path(args.baseline_out)
    baseline_out.mkdir(parents=True, exist_ok=True)
    save_json_safe(
        {"matched_batches": matched_batches, "skipped_batches": skipped_batches, "assignments": assignments},
        baseline_out / "fragment_batch_mapping.json",
    )

    if args.dry_run_match:
        print(f"[Dry-Run Match] {len(matched_batches)} 样本 barcode 匹配校验通过，按要求提前退出。", flush=True)
        return {
            "status": "dry_run_match_ok",
            "matched_batches": matched_batches,
            "skipped_batches": skipped_batches,
            "assignments": assignments,
        }

    # 3. 导入 fragments，生成共识峰并重定量
    tmp_dir = Path(tempfile.mkdtemp(prefix="a2r_consensus_", dir=str(out_atac.parent)))
    try:
        peak_source = args.peak_source
        if peak_source == "auto":
            has_macs3 = shutil.which("macs3") is not None
            if not has_macs3:
                try:
                    import MACS3  # noqa: F401
                    has_macs3 = True
                except ImportError:
                    has_macs3 = False
            peak_source = "macs3" if has_macs3 else "merge_existing"
        n_jobs = max(1, min(int(args.n_jobs), len(assignments), os.cpu_count() or 1))
        print(f"[Consensus Peak 策略] 使用模式: {peak_source} | 并行进程数 n_jobs={n_jobs}", flush=True)

        csr_blocks = []
        cell_ids_all: list[str] = []
        cell_batches_all: list[str] = []

        if peak_source == "merge_existing":
            consensus_df = _generate_consensus_peaks_from_existing(args.old_atac, args.peak_width)
            bed_path = tmp_dir / "consensus_peaks.bed"
            consensus_df[["chrom", "start", "end"]].to_csv(bed_path, sep="\t", header=False, index=False)
            peak_names = consensus_df["peak"].astype(str).tolist()
            print(f"[Quantify] 统一共识峰数={len(peak_names)}，并行执行原始 fragments 导入与定量...", flush=True)

            tasks = [
                {
                    "batch": b,
                    "frag_path": assignments[b]["fragment_path"],
                    "raw_whitelist": list(batch_to_raw_sets[b]),
                    "raw_to_full": batch_to_raw_map[b],
                    "peak_names": peak_names,
                    "bed_path": str(bed_path),
                    "tmp_dir": str(tmp_dir),
                }
                for b in sorted(assignments.keys())
            ]
            if n_jobs > 1:
                with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                    worker_results = list(pool.map(_worker_import_and_quantify_batch, tasks))
            else:
                worker_results = [_worker_import_and_quantify_batch(t) for t in tasks]

            for wr in worker_results:
                b = wr["batch"]
                X_b = sparse.load_npz(wr["npz_path"]).tocsr()
                Path(wr["npz_path"]).unlink(missing_ok=True)
                csr_blocks.append(X_b)
                cell_ids_all.extend(wr["full_ids"])
                cell_batches_all.extend([b] * len(wr["full_ids"]))
                print(f"[Quantify Done] {b}: cells={len(wr['full_ids'])}, nnz={X_b.nnz} ({wr['elapsed']:.1f}s)", flush=True)
        elif peak_source == "macs3":
            frag_adatas: dict[str, Any] = {}
            frag_h5ads: list[Path] = []
            for b, info in sorted(assignments.items()):
                f_h5 = tmp_dir / f"{b}_frags.h5ad"
                frag_h5ads.append(f_h5)
                print(f"[Import] 导入 {b}: {info['fragment_path']} ...", flush=True)
                frag_adatas[b] = _call_snap_import_fragments(Path(info["fragment_path"]), list(batch_to_raw_sets[b]), out_h5ad=f_h5)

            consensus_df = _generate_consensus_peaks_from_macs3(frag_adatas, args.peak_width, n_jobs=n_jobs)
            bed_path = tmp_dir / "consensus_peaks.bed"
            consensus_df[["chrom", "start", "end"]].to_csv(bed_path, sep="\t", header=False, index=False)
            peak_names = consensus_df["peak"].astype(str).tolist()
            print(f"[Quantify] 统一共识峰数={len(peak_names)}，开始逐样本原始 fragments 定量...", flush=True)

            for b in sorted(assignments.keys()):
                fad = frag_adatas[b]
                X_b, full_ids = _quantify_single_batch_matrix(fad, b, batch_to_raw_map[b], peak_names, bed_path)
                csr_blocks.append(X_b)
                cell_ids_all.extend(full_ids)
                cell_batches_all.extend([b] * len(full_ids))
                if hasattr(fad, "close"):
                    fad.close()
                del fad
                gc.collect()
            frag_adatas.clear()
            for fh in frag_h5ads:
                fh.unlink(missing_ok=True)
        else:
            raise ValueError(f"不支持的 peak_source: {peak_source!r}")

        full_csr = sparse.vstack(csr_blocks, format="csr", dtype=np.float32)
        del csr_blocks
        gc.collect()

        # 按 RNA 顺序重排并保留交集细胞（以及至少有 1 个开放共识峰的细胞）
        cell_pos = {cid: i for i, cid in enumerate(cell_ids_all)}
        aligned_order = [cell_pos[cid] for cid in rna_cells if cid in cell_pos]
        aligned_cells = [cell_ids_all[i] for i in aligned_order]
        aligned_batches = np.asarray([cell_batches_all[i] for i in aligned_order], dtype=str)
        full_csr = full_csr[aligned_order].tocsr()

        # 细胞与峰过滤
        peaks_per_cell = np.asarray(full_csr.getnnz(axis=1)).ravel()
        cell_keep = peaks_per_cell >= int(args.min_peaks_per_cell)
        if not np.all(cell_keep):
            full_csr = full_csr[cell_keep].tocsr()
            aligned_cells = [c for c, k in zip(aligned_cells, cell_keep) if k]
            aligned_batches = aligned_batches[cell_keep]

        cells_per_peak = np.asarray(full_csr.getnnz(axis=0)).ravel()
        batches_per_peak = np.zeros(full_csr.shape[1], dtype=np.int32)
        for b in sorted(assignments.keys()):
            batches_per_peak += (np.asarray(full_csr[aligned_batches == b].getnnz(axis=0)).ravel() > 0).astype(np.int32)

        peak_keep = (cells_per_peak >= int(args.min_cells_per_peak)) & (batches_per_peak >= int(args.min_batches_per_peak))
        full_csr = full_csr[:, peak_keep].tocsr()
        full_csr.eliminate_zeros()
        consensus_df = consensus_df.loc[peak_keep].reset_index(drop=True)

        qc_audit = summarize_batch_peak_sharing(full_csr, aligned_batches)
        qc_audit["peak_source"] = peak_source
        qc_audit["peak_width"] = int(args.peak_width)
        qc_audit["min_cells_per_peak"] = int(args.min_cells_per_peak)
        qc_audit["min_batches_per_peak"] = int(args.min_batches_per_peak)
        save_json_safe(qc_audit, baseline_out / "consensus_qc_audit.json")
        print("[Consensus QC 体检完成]", json.dumps(qc_audit, ensure_ascii=False, indent=2), flush=True)

        # 4. 构造 AnnData 并训练 PeakVI
        obs_df = rna_obs.reindex(aligned_cells).copy()
        obs_df.index.name = None
        obs_df[args.batch_key] = pd.Categorical(aligned_batches)
        var_df = consensus_df.set_index("peak", drop=False)
        var_df.index = pd.Index(var_df.index.astype(str).tolist(), name=None)
        atac_ad = anndata.AnnData(X=full_csr.copy(), obs=obs_df, var=var_df)
        atac_ad.layers["counts"] = full_csr.copy()
        del full_csr
        gc.collect()

        if not args.skip_peakvi:
            if scvi is None:
                raise RuntimeError("未安装 scvi-tools，无法重训 PeakVI（可先传 --skip-peakvi）")
            min_cells_pv = max(50, int(round(atac_ad.n_obs * float(args.peakvi_min_cell_frac))))
            pv_mask = np.asarray((atac_ad.layers["counts"] > 0).sum(axis=0)).ravel() >= min_cells_pv
            if int(pv_mask.sum()) < 5000:
                order_top = np.argsort(-np.asarray((atac_ad.layers["counts"] > 0).sum(axis=0)).ravel())
                pv_mask = np.zeros(atac_ad.n_vars, dtype=bool)
                pv_mask[order_top[:min(50000, atac_ad.n_vars)]] = True

            print(f"[PeakVI] 使用 {int(pv_mask.sum())}/{atac_ad.n_vars} 个共识峰训练 PeakVI (epochs={args.peakvi_epochs}, batch_size={args.peakvi_batch_size})...", flush=True)
            pv_ad = atac_ad[:, pv_mask].copy()
            pv_ad.X = (pv_ad.layers["counts"] > 0).astype(np.float32)
            scvi.settings.seed = int(args.seed)
            scvi.model.PEAKVI.setup_anndata(pv_ad, batch_key=args.batch_key)
            pv_model = scvi.model.PEAKVI(pv_ad, n_latent=int(args.peakvi_latent_dim))
            train_sig = inspect.signature(pv_model.train).parameters
            train_kw: dict[str, Any] = {"max_epochs": int(args.peakvi_epochs), "early_stopping": True}
            if "batch_size" in train_sig:
                train_kw["batch_size"] = int(args.peakvi_batch_size)
            if "early_stopping_patience" in train_sig:
                train_kw["early_stopping_patience"] = 15
            pv_model.train(**train_kw)
            atac_ad.obsm["X_peakvi"] = pv_model.get_latent_representation().astype(np.float32)
            del pv_ad, pv_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        prepare_h5ad_strings_compat(atac_ad)
        print(f"[保存新 ATAC] 写出 {out_atac} ...", flush=True)
        atac_ad.write_h5ad(out_atac)

        # 5. 自动生成新 baseline_consensus/
        gene_tss_df = pd.read_csv(args.gene_annot, sep="\t")
        candidate_genes: list[str]
        old_bdir = Path(args.old_baseline_dir) if args.old_baseline_dir else None
        if old_bdir is not None and (old_bdir / "attribution_metadata.pt").is_file():
            old_meta = torch.load(old_bdir / "attribution_metadata.pt", map_location="cpu", weights_only=True)
            candidate_genes = [g for g in old_meta["valid_genes"] if g in set(rna_var.index)]
            print(f"[Baseline] 沿用旧基线目标基因列表 ({len(candidate_genes)} 个在 RNA 中命中)", flush=True)
        elif "highly_variable" in rna_var.columns and int(rna_var["highly_variable"].fillna(False).sum()) >= 500:
            candidate_genes = rna_var.index[rna_var["highly_variable"].fillna(False).to_numpy()].tolist()[:2500]
        else:
            candidate_genes = rna_var.index.tolist()[:2000]

        peak_for_cand = pd.DataFrame({
            "peak": atac_ad.var.index.astype(str).tolist(),
            "chrom": atac_ad.var["chrom"].astype(str).tolist(),
            "start": atac_ad.var["start"].to_numpy(dtype=np.int64),
            "end": atac_ad.var["end"].to_numpy(dtype=np.int64),
            "center": atac_ad.var["center"].to_numpy(dtype=np.int64),
            "old_idx": np.arange(atac_ad.n_vars, dtype=np.int64),
        })
        cand_res = build_cis_candidates_pure(
            peak_for_cand,
            gene_tss_df,
            candidate_genes,
            cis_window=250_000,
            promoter_window=2_000,
            min_peaks_per_gene=5,
            max_peaks_per_gene=128,
        )
        cand_df = cand_res["candidates_df"]
        assert len(cand_res["valid_genes"]) > 0 and len(cand_df) > 0, "未找到任何满足 cis 条件的有效基因"
        cand_path = baseline_out / "peak_gene_candidates.csv"
        cand_df.to_csv(cand_path, index=False)

        n_cells = len(aligned_cells)
        rng = np.random.default_rng(int(args.seed))
        perm = rng.permutation(n_cells)
        n_test = max(1, int(round(n_cells * 0.10)))
        n_val = max(1, int(round(n_cells * 0.10)))
        test_idx = np.sort(perm[:n_test]).astype(np.int64)
        val_idx = np.sort(perm[n_test:n_test + n_val]).astype(np.int64)
        train_idx = np.sort(perm[n_test + n_val:]).astype(np.int64)

        artifact_id = str(uuid.uuid4())
        metadata = {
            "format_version": 1,
            "artifact_id": artifact_id,
            "valid_genes": cand_res["valid_genes"],
            "gene_to_local_idx": cand_res["gene_to_local_idx"],
            "gene_to_dist_bias": {g: v.tolist() for g, v in cand_res["gene_to_dist_bias"].items()},
            "gene_to_promoter": {g: v.tolist() for g, v in cand_res["gene_to_promoter"].items()},
            "union_peak_idx": cand_res["union_peak_idx"],
            "union_peak_original_idx": cand_res["union_peak_original_idx"].tolist(),
            "local_peak_names": cand_res["local_peak_names"],
            "barcodes": aligned_cells,
            "train_idx": train_idx.tolist(),
            "val_idx": val_idx.tolist(),
            "test_idx": test_idx.tolist(),
            "candidate_csv_sha256": sha256_file(cand_path),
            "atac_feature_source": "X",
            "atac_raw_counts_source": "counts",
            "atac_var_names": atac_ad.var.index.astype(str).tolist(),
            "atac_aligned_rows": list(range(n_cells)),
            "rna_target_source": "scvi_normalized",
            "seed": int(args.seed),
            "consensus_rebuild": True,
        }
        meta_path = baseline_out / "attribution_metadata.pt"
        torch.save(metadata, meta_path)
        ckpt_path = baseline_out / "model_for_attribution.pt"
        torch.save(
            {"format_version": 1, "artifact_id": artifact_id, "metadata_sha256": sha256_file(meta_path)},
            ckpt_path,
        )

        summary = {
            "status": "complete",
            "elapsed_seconds": time.perf_counter() - t_start,
            "out_atac": str(out_atac.resolve()),
            "baseline_out": str(baseline_out.resolve()),
            "matched_batches": matched_batches,
            "skipped_batches": skipped_batches,
            "n_cells": n_cells,
            "n_consensus_peaks": int(atac_ad.n_vars),
            "n_union_cis_peaks": len(cand_res["local_peak_names"]),
            "n_valid_genes": len(cand_res["valid_genes"]),
            "n_dropped_genes": len(cand_res["dropped_genes"]),
            "n_candidate_edges": int(len(cand_df)),
            "has_peakvi": "X_peakvi" in atac_ad.obsm,
            "qc_audit": qc_audit,
        }
        save_json_safe(summary, baseline_out / "consensus_baseline_summary.json")
        save_json_safe({"dropped_genes": cand_res["dropped_genes"]}, baseline_out / "dropped_genes.json")
        print(
            f"\n[全部重建完成] 新 ATAC={out_atac}\n新基线目录={baseline_out}\n"
            f"有效基因={summary['n_valid_genes']}, 候选边={summary['n_candidate_edges']}, 用时={summary['elapsed_seconds']:.1f}s",
            flush=True,
        )
        return summary
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def show_status():
    ptr = REBUILD_QUEUE_ROOT / "latest_queue.txt"
    if not ptr.exists():
        print("尚无共识 ATAC 重建后台记录。")
        return
    folder = Path(ptr.read_text(encoding="utf-8").strip())
    status_path = folder / "status.json"
    print(f"队列目录: {folder}")
    print(status_path.read_text(encoding="utf-8") if status_path.exists() else "正在初始化...")
    if os.name == "posix":
        import fcntl
        with (REBUILD_QUEUE_ROOT / ".rebuild.lock").open("a+") as h:
            try:
                fcntl.flock(h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("后台重建进程仍在运行。")
            else:
                print("当前没有运行中的后台重建进程。")


def launch_background(args):
    if os.name != "posix":
        raise RuntimeError("--background 仅支持远程 Linux GPU 服务器。")
    import fcntl

    REBUILD_QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
    lock_h = (REBUILD_QUEUE_ROOT / ".rebuild.lock").open("a+")
    try:
        fcntl.flock(lock_h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("已有共识 ATAC 重建任务在运行，请执行 --status 查看。")

    folder = REBUILD_QUEUE_ROOT / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    folder.mkdir(parents=True, exist_ok=False)
    (REBUILD_QUEUE_ROOT / "latest_queue.txt").write_text(str(folder), encoding="utf-8")
    log_path = folder / "rebuild.log"
    status_path = folder / "status.json"

    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--rna", str(args.rna),
        "--old-atac", str(args.old_atac),
        "--gene-annot", str(args.gene_annot),
        "--fragments-dir", str(args.fragments_dir),
        "--out-atac", str(args.out_atac),
        "--baseline-out", str(args.baseline_out),
        "--batch-key", str(args.batch_key),
        "--peak-source", str(args.peak_source),
        "--peak-width", str(args.peak_width),
        "--min-cells-per-peak", str(args.min_cells_per_peak),
        "--min-batches-per-peak", str(args.min_batches_per_peak),
        "--min-peaks-per-cell", str(args.min_peaks_per_cell),
        "--min-barcode-match-frac", str(args.min_barcode_match_frac),
        "--n-jobs", str(args.n_jobs),
        "--peakvi-epochs", str(args.peakvi_epochs),
        "--peakvi-batch-size", str(args.peakvi_batch_size),
        "--peakvi-latent-dim", str(args.peakvi_latent_dim),
        "--peakvi-min-cell-frac", str(args.peakvi_min_cell_frac),
        "--seed", str(args.seed),
        "--worker-status-file", str(status_path),
    ]
    if args.old_baseline_dir is not None:
        cmd.extend(["--old-baseline-dir", str(args.old_baseline_dir)])
    if args.batches:
        cmd.extend(["--batches", str(args.batches)])
    if args.allow_partial_batches:
        cmd.append("--allow-partial-batches")
    if args.skip_peakvi:
        cmd.append("--skip-peakvi")

    with log_path.open("ab", buffering=0) as out:
        proc = subprocess.Popen(
            cmd, cwd=SUITE_ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            close_fds=True, pass_fds=(lock_h.fileno(),),
        )
    save_json_safe({"status": "running", "pid": proc.pid, "log": str(log_path)}, status_path)
    time.sleep(1.0)
    print(f"已启动共识 ATAC 后台重建任务 (PID={proc.pid})")
    print(f"实时查看日志: tail -f {log_path}")
    print(f"查看运行状态: python {Path(__file__).name} --status")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rna", type=Path, default=DEFAULT_RNA_PATH)
    p.add_argument("--old-atac", type=Path, default=DEFAULT_OLD_ATAC_PATH)
    p.add_argument("--gene-annot", type=Path, default=DEFAULT_GENE_ANNOT_PATH)
    p.add_argument("--fragments-dir", type=str, default=str(DEFAULT_FRAGMENTS_DIR),
                   help="fragments 根目录或逗号分隔多目录（默认递归扫描 /cloud/cloud-ssd1/data）")
    p.add_argument("--out-atac", type=Path, default=DEFAULT_OUT_ATAC_PATH)
    p.add_argument("--old-baseline-dir", type=Path, default=DEFAULT_OLD_BASELINE_DIR)
    p.add_argument("--baseline-out", type=Path, default=DEFAULT_BASELINE_OUT)
    p.add_argument("--batch-key", type=str, default="batch")
    p.add_argument("--batches", type=str, default=None, help="可选逗号分隔指定使用的批次，如 AK01,SCC01,AK04,SCC04,AK06,SCC06")
    p.add_argument("--allow-partial-batches", action="store_true", help="允许 fragments 仅覆盖部分批次（自动跳过无 fragments 的批次）")
    p.add_argument("--peak-source", choices=["merge_existing", "macs3", "auto"], default="merge_existing")
    p.add_argument("--peak-width", type=int, default=500)
    p.add_argument("--min-cells-per-peak", type=int, default=20)
    p.add_argument("--min-batches-per-peak", type=int, default=2)
    p.add_argument("--min-peaks-per-cell", type=int, default=1)
    p.add_argument("--min-barcode-match-frac", type=float, default=0.50)
    p.add_argument("--n-jobs", type=int, default=6, help="并行导入与定量 fragments 的进程数（默认 6）")
    p.add_argument("--peakvi-epochs", type=int, default=150)
    p.add_argument("--peakvi-batch-size", type=int, default=512)
    p.add_argument("--peakvi-latent-dim", type=int, default=20)
    p.add_argument("--peakvi-min-cell-frac", type=float, default=0.02)
    p.add_argument("--skip-peakvi", action="store_true")
    p.add_argument("--dry-run-match", action="store_true", help="仅验证 8 个 fragments 文件与 RNA 批次的 barcode 匹配")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--background", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--worker-status-file", type=Path, default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.status:
        show_status()
        return
    if args.background:
        launch_background(args)
        return
    if args.worker_status_file is not None and os.name == "posix":
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        summary = run_rebuild_pipeline(args)
        if args.worker_status_file is not None:
            save_json_safe(
                {"status": "completed", "pid": os.getpid(), "summary": summary, "finished_at": datetime.now(timezone.utc).isoformat()},
                args.worker_status_file,
            )
    except Exception as exc:
        if args.worker_status_file is not None:
            save_json_safe(
                {"status": "failed", "pid": os.getpid(), "error": f"{type(exc).__name__}: {exc}"},
                args.worker_status_file,
            )
        raise


if __name__ == "__main__":
    main()
