"""E3 纯顺式加速套件共享工具：安全 HDF5/CSR 加载、干净 RNA target、GPU 向量化 Spearman 与双口径评测。"""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

try:
    import h5py
except ImportError:
    h5py = None

try:
    import torch
except ImportError:
    torch = None

try:
    from anndata.io import read_elem
except ImportError:
    try:
        from anndata.experimental import read_elem
    except ImportError:
        read_elem = None


def exact_two_stage_deletion_delta(local_logit_raw, global_logit, contrib):
    """按前向真实两层 [-20, 20] 截断顺序计算 fixed-PeakVI 单边置零后的预测差值 y_base - y_wo（修复 F05）。"""
    def _softplus(x):
        return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0))))

    if torch is not None and isinstance(local_logit_raw, torch.Tensor):
        local_base = torch.clamp(local_logit_raw, -20.0, 20.0)
        full_base = torch.clamp(local_base + global_logit, -20.0, 20.0)
        y_base = torch.clamp(torch.nn.functional.softplus(full_base), 0.0, 20.0)

        local_wo = torch.clamp(local_logit_raw - contrib, -20.0, 20.0)
        full_wo = torch.clamp(local_wo + global_logit, -20.0, 20.0)
        y_wo = torch.clamp(torch.nn.functional.softplus(full_wo), 0.0, 20.0)
        return y_base - y_wo

    lr = np.asarray(local_logit_raw, dtype=np.float64)
    gl = np.asarray(global_logit, dtype=np.float64)
    ct = np.asarray(contrib, dtype=np.float64)
    local_base = np.clip(lr, -20.0, 20.0)
    full_base = np.clip(local_base + gl, -20.0, 20.0)
    y_base = np.clip(_softplus(full_base), 0.0, 20.0)

    local_wo = np.clip(lr - ct, -20.0, 20.0)
    full_wo = np.clip(local_wo + gl, -20.0, 20.0)
    y_wo = np.clip(_softplus(full_wo), 0.0, 20.0)
    return y_base - y_wo


def assert_debug_enabled():
    """关键数值与映射校验依赖 assert，禁止以 python -O 运行。"""
    if not __debug__:
        raise RuntimeError("禁止使用 python -O 运行：模型与映射完整性检查依赖 assert。")


def sha256_file(path):
    """分块计算文件 SHA256，避免大文件一次性读入内存。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(value, path):
    """写出规范化 JSON（不允许 NaN/Inf）。"""
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


class H5SparseMatrix:
    """直接按 HDF5 CSR/CSC 结构分块读取，避开 AnnData backed 二维花式索引缺陷。"""

    def __init__(self, group):
        encoding = group.attrs.get("encoding-type", "")
        if isinstance(encoding, bytes):
            encoding = encoding.decode()
        if encoding not in ("csr_matrix", "csc_matrix"):
            raise ValueError(f"不支持的稀疏矩阵编码类型: {encoding!r}")
        self.is_csr = encoding == "csr_matrix"
        self.shape = tuple(int(x) for x in group.attrs["shape"])
        self.data, self.indices, self.indptr = (group[k] for k in ("data", "indices", "indptr"))

    def read(self, rows, columns):
        """返回指定行列对应的 float32 稠密子矩阵，保持请求顺序。"""
        rows = np.asarray(rows, dtype=np.int64)
        columns = np.asarray(columns, dtype=np.int64)
        for ids, size in ((rows, self.shape[0]), (columns, self.shape[1])):
            if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
                raise ValueError("稀疏矩阵切片要求唯一的一维索引")
            if np.any(ids < 0) or np.any(ids >= size):
                raise IndexError("稀疏矩阵索引越界")
        major_ids, minor_ids = (rows, columns) if self.is_csr else (columns, rows)
        major_order, minor_order = np.argsort(major_ids), np.argsort(minor_ids)
        major, minor = major_ids[major_order], minor_ids[minor_order]
        output = np.zeros((len(major), len(minor)), dtype=np.float32)
        if len(major) and len(minor):
            boundaries = np.r_[0, np.flatnonzero(np.diff(major) != 1) + 1, len(major)]
            for first, last in zip(boundaries[:-1], boundaries[1:]):
                for begin in range(int(first), int(last), 256):
                    end = min(begin + 256, int(last))
                    pointers = np.asarray(
                        self.indptr[int(major[begin]):int(major[end - 1]) + 2],
                        dtype=np.int64,
                    )
                    for lo in range(int(pointers[0]), int(pointers[-1]), 262144):
                        hi = min(lo + 262144, int(pointers[-1]))
                        stored_indices = np.asarray(self.indices[lo:hi], dtype=np.int64)
                        positions = np.searchsorted(minor, stored_indices)
                        match = positions < len(minor)
                        match[match] &= minor[positions[match]] == stored_indices[match]
                        if not np.any(match):
                            continue
                        compressed_positions = np.arange(lo, hi, dtype=np.int64)[match]
                        major_positions = (
                            np.searchsorted(pointers[1:], compressed_positions, side="right") + begin
                        )
                        values = np.asarray(self.data[lo:hi], dtype=np.float32)[match]
                        np.add.at(output, (major_positions, positions[match]), values)
        output = output[np.argsort(major_order)][:, np.argsort(minor_order)]
        return output if self.is_csr else output.T

    def read_csr(self, rows, columns):
        """直接返回稀疏 CSR 子矩阵，高效加载极稀疏 ATAC 到内存。"""
        rows = np.asarray(rows, dtype=np.int64)
        columns = np.asarray(columns, dtype=np.int64)
        if len(rows) == 0 or len(columns) == 0:
            return sparse.csr_matrix((len(rows), len(columns)), dtype=np.float32)
        if self.is_csr and len(np.unique(columns)) == len(columns):
            order_r = np.argsort(rows, kind="stable")
            sorted_r = rows[order_r]
            col_remap = np.full(self.shape[1], -1, dtype=np.int64)
            col_remap[columns] = np.arange(len(columns), dtype=np.int64)
            indptr_out = [0]
            indices_chunks = []
            data_chunks = []
            boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_r) != 1) + 1, len(sorted_r)]
            for first, last in zip(boundaries[:-1], boundaries[1:]):
                for begin in range(int(first), int(last), 512):
                    end = min(begin + 512, int(last))
                    ptrs = np.asarray(
                        self.indptr[int(sorted_r[begin]):int(sorted_r[end - 1]) + 2],
                        dtype=np.int64,
                    )
                    lo, hi = int(ptrs[0]), int(ptrs[-1])
                    if hi > lo:
                        raw_idx = np.asarray(self.indices[lo:hi], dtype=np.int64)
                        raw_val = np.asarray(self.data[lo:hi], dtype=np.float32)
                        mapped = col_remap[raw_idx]
                        keep = (mapped >= 0) & np.isfinite(raw_val) & (raw_val > 0)
                        kept_pos = np.arange(lo, hi, dtype=np.int64)[keep]
                        kept_cols = mapped[keep]
                        kept_vals = raw_val[keep]
                        row_counts = np.bincount(
                            np.searchsorted(ptrs[1:], kept_pos, side="right"),
                            minlength=end - begin,
                        )
                        indices_chunks.append(kept_cols.astype(np.int32, copy=False))
                        data_chunks.append(kept_vals.astype(np.float32, copy=False))
                    else:
                        row_counts = np.zeros(end - begin, dtype=np.int64)
                    for cnt in row_counts:
                        indptr_out.append(indptr_out[-1] + int(cnt))
            all_idx = np.concatenate(indices_chunks) if indices_chunks else np.empty(0, dtype=np.int32)
            all_val = np.concatenate(data_chunks) if data_chunks else np.empty(0, dtype=np.float32)
            mat = sparse.csr_matrix(
                (all_val, all_idx, np.asarray(indptr_out, dtype=np.int64)),
                shape=(len(sorted_r), len(columns)),
                dtype=np.float32,
            )
            mat.sum_duplicates()
            if not np.array_equal(order_r, np.arange(len(order_r))):
                inv_r = np.empty_like(order_r)
                inv_r[order_r] = np.arange(len(order_r))
                mat = mat[inv_r]
            return mat.tocsr()
        block = self.read(rows, columns)
        np.nan_to_num(block, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(block, 0.0, out=block)
        return sparse.csr_matrix(block, dtype=np.float32)


class MatrixFile:
    """只读方式打开 h5ad，按需分块读取指定矩阵，不一次性加载全矩阵。"""

    def __init__(self, path, source, stack):
        self.path = Path(path)
        self.source = source
        self.handle = stack.enter_context(h5py.File(self.path, "r"))
        self.obs = read_elem(self.handle["obs"])
        self.var = read_elem(self.handle["var"])
        for axis in (self.obs, self.var):
            axis.index = axis.index.astype(str)
            if not axis.index.is_unique:
                raise ValueError(f"细胞或特征 ID 存在重复: {self.path}")
        key = "X" if source == "X" else f"layers/{source}"
        if key not in self.handle:
            raise KeyError(f"{self.path} 缺少所需矩阵 {key}，不允许回退")
        element = self.handle[key]
        self.matrix = H5SparseMatrix(element) if isinstance(element, h5py.Group) else element
        if self.matrix.shape != (len(self.obs), len(self.var)):
            raise ValueError(f"矩阵维度与 obs/var 不一致: {self.path}")

    def read(self, cells, features, block_size=1024):
        """按细胞 ID 和特征 ID 精确读取 float32 稠密子矩阵。"""
        rows = self.obs.index.get_indexer(cells)
        cols = self.var.index.get_indexer(features)
        if np.any(rows < 0) or np.any(cols < 0):
            raise ValueError("请求的细胞或特征在 h5ad 中缺失，拒绝静默求交")
        order = np.argsort(cols)
        sorted_cols = cols[order]
        is_identity_order = bool(np.array_equal(order, np.arange(len(cols))))
        restore = None if is_identity_order else np.argsort(order)
        all_cols_contiguous = bool(
            len(cols) == len(self.var) and np.array_equal(sorted_cols, np.arange(len(self.var)))
        )
        out = np.empty((len(rows), len(cols)), dtype=np.float32)
        for block in np.unique(rows // block_size):
            start = int(block) * block_size
            stop = min(start + block_size, len(self.obs))
            loc = np.flatnonzero(rows // block_size == block)
            if isinstance(self.matrix, h5py.Dataset):
                chunk = self.matrix[start:stop, :] if all_cols_contiguous else self.matrix[start:stop, sorted_cols]
            else:
                chunk = self.matrix.read(np.arange(start, stop), sorted_cols)
            chunk = chunk.toarray() if sparse.issparse(chunk) else np.asarray(chunk)
            sub_rows = chunk[rows[loc] - start]
            out[loc] = sub_rows if restore is None else sub_rows[:, restore]
        if not np.isfinite(out).all() or np.any(out < 0):
            raise ValueError("读取的矩阵数据含 NaN/Inf 或负值")
        return out


def read_batch(matrix, rows, columns):
    """按原始行号与列号分批读取稀疏或稠密块，并做非负有限清洗。"""
    rows = np.asarray(rows, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    row_order = np.argsort(rows, kind="stable")
    col_order = np.argsort(columns, kind="stable")
    sorted_rows, sorted_cols = rows[row_order], columns[col_order]
    row_selector = sorted_rows
    if len(sorted_rows) and np.all(np.diff(sorted_rows) == 1):
        row_selector = slice(int(sorted_rows[0]), int(sorted_rows[-1]) + 1)
    if isinstance(matrix, H5SparseMatrix):
        block = matrix.read(sorted_rows, sorted_cols)
    else:
        try:
            block = matrix[row_selector, sorted_cols]
        except (TypeError, ValueError, IndexError):
            block = matrix[row_selector, :][:, sorted_cols]
    block = block[np.argsort(row_order)][:, np.argsort(col_order)]
    block = block.toarray() if sparse.issparse(block) else np.asarray(block)
    block = block.astype(np.float32, copy=False)
    np.nan_to_num(block, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(block, 0.0, out=block)
    return block


def load_obsm_aligned(h5_path, key, cells):
    """从 h5ad 读取 obsm[key] 并严格按 cells barcode 顺序对齐返回 float32 数组。"""
    with h5py.File(h5_path, "r") as handle:
        obs = read_elem(handle["obs"])
        obs.index = obs.index.astype(str)
        if not obs.index.is_unique:
            raise ValueError(f"obs.index 存在重复 barcode: {h5_path}")
        if "obsm" not in handle or key not in handle["obsm"]:
            raise KeyError(f"{h5_path} 缺少 obsm/{key}，无法启用低维全局表征")
        raw = read_elem(handle["obsm"][key])
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(obs):
        raise ValueError(f"obsm/{key} 形状异常: {arr.shape} vs n_obs={len(obs)}")
    rows = obs.index.get_indexer(cells)
    if np.any(rows < 0):
        raise ValueError(f"{h5_path} 的 obs 缺少基线细胞，共 {int((rows < 0).sum())} 个")
    aligned = np.ascontiguousarray(arr[rows], dtype=np.float32)
    if not np.isfinite(aligned).all():
        raise ValueError(f"obsm/{key} 存在 NaN 或 Inf")
    return aligned


def load_selected_csr(matrix_file, rows, cols, chunk_size=4096):
    """将选中的 (N_cells, P_union) 矩阵分块加载并拼接为内存 CSR 矩阵。"""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if isinstance(matrix_file.matrix, H5SparseMatrix):
        blocks = []
        for start in range(0, len(rows), chunk_size):
            stop = min(start + chunk_size, len(rows))
            blocks.append(matrix_file.matrix.read_csr(rows[start:stop], cols))
        result = sparse.vstack(blocks, format="csr", dtype=np.float32)
        result.eliminate_zeros()
        return result
    blocks = []
    for start in range(0, len(rows), chunk_size):
        stop = min(start + chunk_size, len(rows))
        dense = read_batch(matrix_file.matrix, rows[start:stop], cols)
        blocks.append(sparse.csr_matrix(dense, dtype=np.float32))
    result = sparse.vstack(blocks, format="csr", dtype=np.float32)
    result.eliminate_zeros()
    return result


def prepare_clean_rna_target(
    rna_file,
    cells,
    genes,
    train_idx,
    mode="auto",
    scale=1e4,
    clip_max=10.0,
    chunk_size=1024,
    return_raw_genes=False,
):
    """构建严格无原地二次变换污染的干净 RNA target（每个细胞只执行一次变换）。"""
    all_genes = list(rna_file.var.index)
    gene_col_idx = rna_file.var.index.get_indexer(genes)
    if np.any(gene_col_idx < 0):
        raise ValueError("请求的基因在 RNA h5ad 中缺失，拒绝静默求交")
    n_cells, n_genes = len(cells), len(genes)

    selected_mode = str(mode).lower()
    if selected_mode == "auto":
        probe_cells = cells[:min(512, n_cells)]
        probe_block = rna_file.read(probe_cells, genes[:min(512, n_genes)])
        nz = probe_block[probe_block > 0]
        med_nz = float(np.median(nz)) if nz.size else 0.0
        max_val = float(np.max(probe_block)) if probe_block.size else 0.0
        selected_mode = "scale_log1p" if (med_nz < 1e-3 or max_val < 1.0) else "log1p"
    if selected_mode not in {"log1p", "scale_log1p"}:
        raise ValueError(f"E3 仅支持 log1p/scale_log1p 干净回归目标，收到: {selected_mode}")

    target = np.empty((n_cells, n_genes), dtype=np.float32)
    raw_genes = np.empty((n_cells, n_genes), dtype=np.float32) if return_raw_genes else None
    cell_sums = np.empty(n_cells, dtype=np.float64)
    for start in range(0, n_cells, chunk_size):
        stop = min(start + chunk_size, n_cells)
        sub_cells = cells[start:stop]
        if selected_mode == "scale_log1p":
            # 一次读取全基因块并复用切片，避免 scale_log1p 下重复读取目标基因
            full_block = rna_file.read(sub_cells, all_genes)
            totals = full_block.sum(axis=1, dtype=np.float64)
            cell_sums[start:stop] = totals
            block = np.array(full_block[:, gene_col_idx], dtype=np.float32, copy=True)
            if raw_genes is not None:
                raw_genes[start:stop] = block
            block *= (float(scale) / np.maximum(totals, 1e-8))[:, None].astype(np.float32)
        else:
            block = np.array(rna_file.read(sub_cells, genes), dtype=np.float32, copy=True)
            if raw_genes is not None:
                raw_genes[start:stop] = block
            cell_sums[start:stop] = block.sum(axis=1, dtype=np.float64)
        np.log1p(block, out=block)
        np.clip(block, 0.0, float(clip_max), out=block)
        target[start:stop] = block

    train_block = target[train_idx].astype(np.float64)
    train_mean = train_block.mean(axis=0).astype(np.float32)
    train_std = np.sqrt(
        np.maximum(np.mean(np.square(train_block), axis=0) - np.square(train_mean.astype(np.float64)), 0.0)
    ).astype(np.float32)

    audit = {
        "target_bug_fixed": True,
        "legacy_double_transform": False,
        "requested_mode": mode,
        "selected_mode": selected_mode,
        "scale": float(scale),
        "clip_max": float(clip_max),
        "raw_cell_sum_min": float(cell_sums.min()),
        "raw_cell_sum_median": float(np.median(cell_sums)),
        "raw_cell_sum_max": float(cell_sums.max()),
        "target_min": float(target.min()),
        "target_max": float(target.max()),
        "target_mean": float(target.mean()),
        "target_cell_sum_median": float(np.median(target.sum(axis=1))),
        "target_cell_sum_max": float(np.max(target.sum(axis=1))),
        "train_gene_std_mean": float(train_std.mean()),
        "train_gene_std_median": float(np.median(train_std)),
    }
    if return_raw_genes:
        return target, train_mean, train_std, audit, raw_genes
    return target, train_mean, train_std, audit


def compute_rank_zscore_matrix(y_matrix: np.ndarray) -> np.ndarray:
    """沿细胞维对每个基因计算精确平均秩并做 z-score 标准化（常数列置 0）。"""
    ranks = rankdata(np.asarray(y_matrix, dtype=np.float64), method="average", axis=0)
    ranks -= ranks.mean(axis=0, keepdims=True)
    stds = np.sqrt(np.mean(ranks * ranks, axis=0, keepdims=True))
    out = np.zeros_like(ranks, dtype=np.float32)
    valid = stds.ravel() > 1e-12
    out[:, valid] = (ranks[:, valid] / stds[:, valid]).astype(np.float32)
    return out


def gpu_fast_spearman_scores(
    raw_csr: sparse.csr_matrix,
    row_indices: np.ndarray,
    local_peak_names: list[str],
    genes: list[str],
    peak_lists: list[list[str]],
    expr_matrix: np.ndarray,
    device,
    batch_genes: int = 128,
):
    """纯 GPU 向量化计算二值 ATAC 与基因表达矩阵的精确 Spearman 相关系数。

    原理：对二值 {0, 1} 向量，average_rank 是原向量的严格正仿射变换，因此与连续表达的
    average_rank 直接在 float64 中计算 Pearson 相关即严格等价于 SciPy spearmanr。
    返回 [G, Lmax] 分数、状态数组与纯计算耗时（秒）。
    """
    t0 = time.perf_counter()
    n_cells = len(row_indices)
    n_genes = len(genes)
    if expr_matrix.shape != (n_cells, n_genes):
        raise ValueError(f"expr_matrix 形状 {expr_matrix.shape} 与 ({n_cells}, {n_genes}) 不匹配")
    max_len = max(len(p) for p in peak_lists)
    scores = np.full((n_genes, max_len), np.nan, dtype=np.float64)
    statuses = np.full((n_genes, max_len), "", dtype=object)

    peak_to_col = {str(p): i for i, p in enumerate(local_peak_names)}
    split_csc = (raw_csr[np.asarray(row_indices, dtype=np.int64)] > 0).astype(np.float64).tocsc()

    # 预先一次性计算所有峰列的统计量（常数峰直接判别）与全部基因的秩中心化向量
    y_mat = np.asarray(expr_matrix, dtype=np.float64)
    is_const_gene = np.ptp(y_mat, axis=0) == 0
    y_ranks = rankdata(y_mat, method="average", axis=0)
    y_centered = y_ranks - y_ranks.mean(axis=0, keepdims=True)
    y_norm = np.sqrt(np.sum(y_centered * y_centered, axis=0))
    y_unit = np.zeros_like(y_centered)
    valid_g = (~is_const_gene) & (y_norm > 1e-12)
    y_unit[:, valid_g] = y_centered[:, valid_g] / y_norm[valid_g]
    y_unit_t = torch.from_numpy(y_unit).to(device=device, dtype=torch.float64)

    for first in range(0, n_genes, batch_genes):
        stop = min(first + batch_genes, n_genes)
        union = {}
        for gi in range(first, stop):
            for p in peak_lists[gi]:
                if p not in union:
                    union[p] = len(union)
        col_ids = np.fromiter((peak_to_col[p] for p in union), dtype=np.int64, count=len(union))
        x_dense = split_csc[:, col_ids].toarray()
        x_t = torch.from_numpy(x_dense).to(device=device, dtype=torch.float64)
        # 仅在 GPU 上计算二值矩阵的标准差与中心化点积
        x_sum = x_t.sum(dim=0)
        is_const_p = (x_sum <= 0.0) | (x_sum >= float(n_cells))
        x_mean = x_sum / float(n_cells)
        x_norm = torch.sqrt(torch.clamp(x_sum - float(n_cells) * x_mean * x_mean, min=0.0))
        y_sub = y_unit_t[:, first:stop]
        dot_xy = x_t.T @ y_sub
        denom = torch.clamp(x_norm[:, None], min=1e-12)
        corr_block = (dot_xy / denom).clamp(-1.0, 1.0).cpu().numpy()
        const_p_np = is_const_p.cpu().numpy()

        for gi in range(first, stop):
            peaks = peak_lists[gi]
            c_idx = np.fromiter((union[p] for p in peaks), dtype=np.int64, count=len(peaks))
            vals = corr_block[c_idx, gi - first].copy()
            st = np.full(len(peaks), "ok", dtype=object)
            st[const_p_np[c_idx]] = "constant_peak"
            if is_const_gene[gi]:
                st[:] = "constant_gene"
            vals[st != "ok"] = np.nan
            st[(st == "ok") & ~np.isfinite(vals)] = "nonfinite_score"
            vals[~np.isfinite(vals)] = np.nan
            scores[gi, :len(peaks)] = vals
            statuses[gi, :len(peaks)] = st

    return scores, statuses, time.perf_counter() - t0


def snap_scores(binary_atac, expression_vec, cells, gene, peaks):
    """调用真实 SnapATAC2 API 计算单基因与其候选 peaks 的 Spearman 相关系数。"""
    import anndata as ad
    import rustworkx as rx
    import snapatac2 as snap

    graph = rx.PyDiGraph()
    target = graph.add_node(snap.tl.NodeData(gene.upper(), "gene"))
    for peak in peaks:
        source = graph.add_node(snap.tl.NodeData(peak, "region"))
        graph.add_edge(source, target, snap.tl.LinkData())
    obs = pd.DataFrame(index=pd.Index(cells))
    atac = ad.AnnData(X=binary_atac, obs=obs.copy(), var=pd.DataFrame(index=peaks))
    rna = ad.AnnData(
        X=expression_vec.reshape(-1, 1),
        obs=obs.copy(),
        var=pd.DataFrame(index=[gene.upper()]),
    )
    snap.tl.add_cor_scores(
        graph, peak_mat=atac, gene_mat=rna, select=[gene.upper()], overwrite=True
    )
    scores = {}
    for source, dest, edge in graph.edge_index_map().values():
        if dest != target or graph[source].id in scores:
            raise RuntimeError("SnapATAC2 返回了异常或重复边")
        scores[graph[source].id] = np.nan if edge.cor_score is None else float(edge.cor_score)
    if set(scores) != set(peaks):
        raise RuntimeError("SnapATAC2 返回的候选集合不完整")
    values = np.array([scores[p] for p in peaks], dtype=np.float64)
    status = np.full(len(peaks), "ok", dtype=object)
    status[np.all(binary_atac == binary_atac[:1], axis=0)] = "constant_peak"
    if np.all(expression_vec == expression_vec[0]):
        status[:] = "constant_gene"
    values[status != "ok"] = np.nan
    status[(status == "ok") & ~np.isfinite(values)] = "nonfinite_score"
    values[~np.isfinite(values)] = np.nan
    if np.any(np.abs(values[np.isfinite(values)]) > 1 + 1e-5):
        raise ValueError("SnapATAC2 相关系数超出 [-1, 1] 合法范围")
    return values, status


def compute_batched_snap_scores(
    raw_atac_file,
    cells,
    genes,
    peak_lists,
    expr_matrix,
    *,
    split_name,
    label,
    candidates_sha256,
    cache_dir=None,
    expr_identity_sha256=None,
    rna_source_tag="memory_expr",
    gene_batch_size=32,
    read_budget_mb=256,
    atac_csr=None,
    row_indices=None,
    atac_peak_names=None,
):
    """调用真实 SnapATAC2 并保持与 shared_snap_cache 100% 兼容的 provenance，优先命中缓存或内存 CSC。"""
    import snapatac2 as snap

    if len(genes) != len(peak_lists) or expr_matrix.shape != (len(cells), len(genes)):
        raise ValueError("expr_matrix 维度与 cells/genes 不匹配")
    max_len = max(len(p) for p in peak_lists)
    scores = np.full((len(genes), max_len), np.nan, dtype=np.float64)
    statuses = np.full((len(genes), max_len), "", dtype=object)

    atac_path = Path(raw_atac_file.path).resolve()
    atac_stat = atac_path.stat()
    provenance = {
        "cache_format": "batched_snap_v2",
        "split": split_name,
        "label": label,
        "n_cells": len(cells),
        "cells_sha256": hashlib.sha256("\n".join(cells).encode()).hexdigest(),
        "genes_sha256": hashlib.sha256(json.dumps(list(genes), ensure_ascii=False).encode()).hexdigest(),
        "candidate_sha256": candidates_sha256,
        "snapatac2_version": getattr(snap, "__version__", "unknown"),
        "rna_source": rna_source_tag,
        "expr_sha256": expr_identity_sha256,
        "raw_atac_source": raw_atac_file.source,
        "atac_file": {
            "path": str(atac_path),
            "size": atac_stat.st_size,
            "mtime_ns": atac_stat.st_mtime_ns,
        },
    }
    identity = json.dumps(provenance, sort_keys=True, ensure_ascii=False)
    cache_path = None
    if cache_dir is not None and expr_identity_sha256 is not None:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path = cache_root / f"{label}_{split_name}_{hashlib.sha256(identity.encode()).hexdigest()}.npz"
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as saved:
                if str(saved["provenance"].item()) != identity or saved["scores"].shape != scores.shape:
                    raise ValueError(f"Snap 共享缓存身份校验失败: {cache_path}")
                scores = saved["scores"]
                statuses = saved["statuses"].astype(object)
            meta_json = cache_path.with_suffix(".json")
            if meta_json.is_file():
                saved_prov = json.loads(meta_json.read_text(encoding="utf-8"))
                provenance.update({k: saved_prov[k] for k in ("read_seconds", "snap_seconds", "elapsed_seconds") if k in saved_prov})
            print(f"[Snap {label}/{split_name}] 命中共享缓存: {cache_path.name}", flush=True)
            return scores, statuses, provenance

    budget_bytes = float(read_budget_mb) * 1024 ** 2
    started = time.perf_counter()
    first, read_seconds, snap_seconds = 0, 0.0, 0.0
    split_csc = None
    peak_to_col = None
    if atac_csr is not None and atac_peak_names is not None:
        if row_indices is not None:
            split_csc = atac_csr[np.asarray(row_indices, dtype=np.int64)].tocsc()
        else:
            split_csc = atac_csr.tocsc()
        peak_to_col = {str(p): i for i, p in enumerate(atac_peak_names)}

    print(f"[Snap {label}/{split_name}] 启动真实 SnapATAC2 计算 (cells={len(cells)}, genes={len(genes)})...", flush=True)
    while first < len(genes):
        union = {}
        stop = first
        while stop < min(first + gene_batch_size, len(genes)):
            extra = sum(p not in union for p in peak_lists[stop])
            if stop > first and 4 * len(cells) * (len(union) + extra) > budget_bytes:
                break
            for peak in peak_lists[stop]:
                if peak not in union:
                    union[peak] = len(union)
            stop += 1
        t0 = time.perf_counter()
        if split_csc is not None:
            col_ids = np.fromiter((peak_to_col[p] for p in union), dtype=np.int64, count=len(union))
            binary = split_csc[:, col_ids].toarray().astype(np.float32, copy=False)
        else:
            binary = raw_atac_file.read(cells, list(union))
        np.greater(binary, 0, out=binary)
        read_elapsed = time.perf_counter() - t0
        t1 = time.perf_counter()
        for gi in range(first, stop):
            peaks = peak_lists[gi]
            cols = [union[p] for p in peaks]
            vals, st = snap_scores(binary[:, cols], expr_matrix[:, gi], cells, genes[gi], peaks)
            scores[gi, :len(peaks)] = vals
            statuses[gi, :len(peaks)] = st
        snap_elapsed = time.perf_counter() - t1
        read_seconds += read_elapsed
        snap_seconds += snap_elapsed
        first = stop
        del binary
    del split_csc

    provenance.update(
        read_seconds=read_seconds,
        snap_seconds=snap_seconds,
        elapsed_seconds=time.perf_counter() - started,
    )
    if cache_path is not None:
        temporary = cache_path.with_name(f".{cache_path.stem}.{uuid.uuid4().hex}.npz")
        np.savez_compressed(
            temporary,
            scores=scores,
            statuses=statuses.astype("U32"),
            provenance=np.array(identity),
        )
        temporary.replace(cache_path)
        save_json(provenance, cache_path.with_suffix(".json"))
    return scores, statuses, provenance


def _rng_for(seed, *parts):
    joined = "|".join(str(x) for x in parts)
    digest = hashlib.sha256(f"{seed}:{joined}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _ndcg_at_k(gains_sorted, ideal_gains, k):
    denom = np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains_sorted[:k] / denom))
    idcg = float(np.sum(ideal_gains[:k] / denom))
    return (dcg / idcg) if idcg > 0 else np.nan


def _summarize_eval_rows(ref_rows, top_rows, score_col, top_k, bootstrap_repeats, seed):
    ref_df = pd.DataFrame(ref_rows)
    top_df = pd.DataFrame(top_rows)
    summary = {"score_col": score_col}
    if len(ref_df) > 0:
        hits_arr = ref_df["hits"].to_numpy(dtype=np.float64)
        k_arr = ref_df["k_reference"].to_numpy(dtype=np.float64)
        p_arr = ref_df["precision_at_k"].to_numpy(dtype=np.float64)
        boot_rng = _rng_for(seed, "bootstrap", score_col)
        idx = boot_rng.integers(0, len(ref_df), size=(max(2, bootstrap_repeats), len(ref_df)))
        boot_micro = hits_arr[idx].sum(axis=1) / k_arr[idx].sum(axis=1)
        boot_macro = p_arr[idx].mean(axis=1)
        summary.update(
            {
                "ref_n_genes": int(len(ref_df)),
                "ref_total_links": int(k_arr.sum()),
                "ref_hits": int(hits_arr.sum()),
                "ref_micro_precision": float(hits_arr.sum() / k_arr.sum()),
                "ref_macro_precision": float(p_arr.mean()),
                "ref_micro_ci_low": float(np.quantile(boot_micro, 0.025)),
                "ref_micro_ci_high": float(np.quantile(boot_micro, 0.975)),
                "ref_macro_ci_low": float(np.quantile(boot_macro, 0.025)),
                "ref_macro_ci_high": float(np.quantile(boot_macro, 0.975)),
            }
        )
    else:
        summary.update({"ref_n_genes": 0, "ref_total_links": 0, "ref_hits": 0, "ref_micro_precision": None, "ref_macro_precision": None})

    if len(top_df) > 0:
        total_cand = float(top_df["n_candidates"].sum())
        total_fin = float(top_df["n_finite_predictions"].sum())
        summary.update(
            {
                "top_k": int(top_k),
                "top_n_genes": int(len(top_df)),
                "finite_pred_fraction": (total_fin / total_cand) if total_cand > 0 else 0.0,
                "frac_genes_candidates_le_topk": float((top_df["n_candidates"] <= int(top_k)).mean()),
                "top_macro_precision": float(top_df["precision_at_k"].mean()),
                "top_micro_precision": float(top_df["overlap"].sum() / top_df["denom"].sum()),
                "full_spearman_mean": float(top_df["spearman_full"].dropna().mean()) if top_df["spearman_full"].notna().any() else None,
                "ndcg_at_k_mean": float(top_df["ndcg_at_k"].dropna().mean()) if top_df["ndcg_at_k"].notna().any() else None,
                "sign_agreement_macro": float(top_df["sign_agreement"].dropna().mean()) if top_df["sign_agreement"].notna().any() else None,
            }
        )
    else:
        summary.update({"top_k": int(top_k), "top_n_genes": 0, "top_macro_precision": None})

    return summary, ref_df, top_df


def _evaluate_all_metrics_pandas_fallback(
    table,
    score_col,
    *,
    signed_col=None,
    true_cor_col="true_cor_score",
    true_status_col="true_cor_status",
    reference_col=None,
    abs_rho_threshold=0.10,
    top_k=30,
    bootstrap_repeats=1000,
    seed=42,
):
    """Pandas 参照评测实现（用于重复 (gene, peak) 退化表的后备与等价性校验）。"""
    ref_rows = []
    top_rows = []
    has_signed = signed_col is not None and signed_col in table.columns

    for gene, group in table.groupby("gene", sort=False):
        n_total = len(group)
        true_ok = group[true_status_col].eq("ok") & np.isfinite(group[true_cor_col])
        valid = group.loc[true_ok].copy()
        valid["abs_true"] = valid[true_cor_col].abs()

        if len(valid) > 0:
            is_ref = valid[reference_col].astype(bool) if (reference_col is not None and reference_col in valid.columns) else (valid["abs_true"] >= abs_rho_threshold)
            k_ref = int(is_ref.sum())
            if k_ref > 0:
                valid["is_ref"] = is_ref
                valid["tie_order"] = _rng_for(seed, gene, "ref_tie").permutation(len(valid))
                raw_score = pd.to_numeric(valid[score_col], errors="coerce").to_numpy(dtype=np.float64)
                valid["score_finite"] = np.isfinite(raw_score)
                valid["score_val"] = np.where(valid["score_finite"], raw_score, -np.inf)
                ordered = valid.sort_values(
                    ["score_finite", "score_val", "tie_order", "peak"],
                    ascending=[False, False, True, True],
                    kind="stable",
                )
                chosen = ordered.iloc[:k_ref]
                hits = int((chosen["is_ref"] & chosen["score_finite"]).sum())
                ref_rows.append(
                    {
                        "gene": gene,
                        "k_reference": k_ref,
                        "hits": hits,
                        "precision_at_k": hits / k_ref,
                        "random_expected": k_ref / len(valid),
                    }
                )

        if len(valid) > 0 and n_total > 0:
            denom = min(top_k, n_total)
            gold_sorted = valid.sort_values(["abs_true", "peak"], ascending=[False, True], kind="stable")
            gold_k = min(denom, len(gold_sorted))
            gold_top = set(gold_sorted.iloc[:gold_k]["peak"])

            g_copy = group.copy()
            g_copy["tie_order"] = _rng_for(seed, gene, "top_tie").permutation(n_total)
            raw_pred = pd.to_numeric(g_copy[score_col], errors="coerce").to_numpy(dtype=np.float64)
            g_copy["score_finite"] = np.isfinite(raw_pred)
            g_copy["score_val"] = np.where(g_copy["score_finite"], raw_pred, -np.inf)
            pred_ordered = g_copy.sort_values(
                ["score_finite", "score_val", "tie_order", "peak"],
                ascending=[False, False, True, True],
                kind="stable",
            )
            pred_top = set(pred_ordered.loc[pred_ordered["score_finite"]].iloc[:denom]["peak"])
            overlap = len(pred_top & gold_top)

            merged = pred_ordered.merge(valid[["peak", "abs_true"]], on="peak", how="inner")
            spearman_val = np.nan
            if len(merged) >= 2 and merged["score_finite"].all() and merged["score_val"].nunique() > 1 and merged["abs_true"].nunique() > 1:
                spearman_val = float(merged["score_val"].corr(merged["abs_true"], method="spearman"))

            # 仅允许有限预测参与 NDCG 排序，不足 denom 的位置以 0 增益填充（修复 F06）
            pred_gains = (
                pred_ordered.loc[pred_ordered["score_finite"]]
                .head(denom)
                .merge(valid[["peak", "abs_true"]], on="peak", how="left")["abs_true"]
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
            if len(pred_gains) < denom:
                pred_gains = np.pad(pred_gains, (0, denom - len(pred_gains)), constant_values=0.0)
            ideal_gains = gold_sorted["abs_true"].head(denom).to_numpy(dtype=np.float64)
            if len(ideal_gains) < denom:
                ideal_gains = np.pad(ideal_gains, (0, denom - len(ideal_gains)), constant_values=0.0)
            ndcg_val = _ndcg_at_k(pred_gains, ideal_gains, denom)

            sign_acc = np.nan
            if has_signed:
                signed_raw = pd.to_numeric(g_copy[signed_col], errors="coerce").to_numpy(dtype=np.float64)
                sign_mask = true_ok.to_numpy() & np.isfinite(signed_raw) & (signed_raw != 0.0) & (g_copy[true_cor_col].to_numpy(dtype=np.float64) != 0.0)
                if np.any(sign_mask):
                    sign_acc = float(
                        np.mean(
                            np.sign(signed_raw[sign_mask])
                            == np.sign(g_copy.loc[sign_mask, true_cor_col].to_numpy(dtype=np.float64))
                        )
                    )

            top_rows.append(
                {
                    "gene": gene,
                    "n_candidates": n_total,
                    "n_finite_predictions": int(g_copy["score_finite"].sum()),
                    "denom": denom,
                    "overlap": overlap,
                    "precision_at_k": overlap / denom,
                    "spearman_full": spearman_val,
                    "ndcg_at_k": ndcg_val,
                    "sign_agreement": sign_acc,
                    "random_expected": gold_k / n_total,
                }
            )

    return _summarize_eval_rows(ref_rows, top_rows, score_col, top_k, bootstrap_repeats, seed)


def _fast_spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 0.0:
        return np.nan
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def evaluate_all_metrics(
    table,
    score_col,
    *,
    signed_col=None,
    true_cor_col="true_cor_score",
    true_status_col="true_cor_status",
    reference_col=None,
    abs_rho_threshold=0.10,
    top_k=30,
    bootstrap_repeats=1000,
    seed=42,
):
    """按口径 A（固定参考集 |rho|>=0.10）和口径 B（全基因 Top-30）统一评测候选排序（纯 NumPy 向量化实现）。"""
    required = {"gene", "peak", score_col, true_cor_col, true_status_col}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"评测表缺少必需列: {sorted(missing)}")

    if len(table) == 0:
        return _summarize_eval_rows([], [], score_col, top_k, bootstrap_repeats, seed)

    # 极罕见退化情况（同一基因下存在重复 peak 名）回退至 Pandas merge 参照实现以保持 100% 行为一致
    if table.duplicated(subset=["gene", "peak"]).any():
        return _evaluate_all_metrics_pandas_fallback(
            table,
            score_col,
            signed_col=signed_col,
            true_cor_col=true_cor_col,
            true_status_col=true_status_col,
            reference_col=reference_col,
            abs_rho_threshold=abs_rho_threshold,
            top_k=top_k,
            bootstrap_repeats=bootstrap_repeats,
            seed=seed,
        )

    codes, uniques = pd.factorize(table["gene"], sort=False)
    valid_row_mask = codes >= 0
    if not bool(valid_row_mask.all()):
        sub_table = table.loc[valid_row_mask]
        codes, uniques = pd.factorize(sub_table["gene"], sort=False)
    else:
        sub_table = table

    if len(uniques) == 0:
        return _summarize_eval_rows([], [], score_col, top_k, bootstrap_repeats, seed)

    # 按基因首次出现顺序稳定聚集行，保证基因遍历顺序及组内行顺序与 groupby(sort=False) 严格一致
    is_grouped = bool(np.all(np.diff(codes) >= 0)) if len(codes) > 1 else True
    if is_grouped:
        peaks_all = sub_table["peak"].to_numpy()
        raw_score_all = pd.to_numeric(sub_table[score_col], errors="coerce").to_numpy(dtype=np.float64)
        true_cor_all = pd.to_numeric(sub_table[true_cor_col], errors="coerce").to_numpy(dtype=np.float64)
        true_status_ok = (sub_table[true_status_col].to_numpy() == "ok")
        has_ref_col = reference_col is not None and reference_col in sub_table.columns
        ref_col_all = sub_table[reference_col].to_numpy(dtype=bool) if has_ref_col else None
        has_signed = signed_col is not None and signed_col in sub_table.columns
        signed_all = pd.to_numeric(sub_table[signed_col], errors="coerce").to_numpy(dtype=np.float64) if has_signed else None
    else:
        order = np.argsort(codes, kind="stable")
        peaks_all = sub_table["peak"].to_numpy()[order]
        raw_score_all = pd.to_numeric(sub_table[score_col], errors="coerce").to_numpy(dtype=np.float64)[order]
        true_cor_all = pd.to_numeric(sub_table[true_cor_col], errors="coerce").to_numpy(dtype=np.float64)[order]
        true_status_ok = (sub_table[true_status_col].to_numpy() == "ok")[order]
        has_ref_col = reference_col is not None and reference_col in sub_table.columns
        ref_col_all = sub_table[reference_col].to_numpy(dtype=bool)[order] if has_ref_col else None
        has_signed = signed_col is not None and signed_col in sub_table.columns
        signed_all = (
            pd.to_numeric(sub_table[signed_col], errors="coerce").to_numpy(dtype=np.float64)[order]
            if has_signed
            else None
        )

    true_ok_all = true_status_ok & np.isfinite(true_cor_all)
    abs_true_all = np.abs(true_cor_all)
    score_finite_all = np.isfinite(raw_score_all)
    neg_score_all = np.where(score_finite_all, -raw_score_all, 0.0)

    counts = np.bincount(codes, minlength=len(uniques))
    starts = np.empty(len(counts) + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(counts, out=starts[1:])

    inv_log2 = 1.0 / np.log2(np.arange(2, max(int(top_k), 1) + 2, dtype=np.float64))
    uniques_list = uniques.tolist()

    ref_rows = []
    top_rows = []

    for gi, gene in enumerate(uniques_list):
        lo = int(starts[gi])
        hi = int(starts[gi + 1])
        n_total = hi - lo
        if n_total <= 0:
            continue

        g_true_ok = true_ok_all[lo:hi]
        valid_idx = np.flatnonzero(g_true_ok)
        n_valid = len(valid_idx)
        if n_valid == 0:
            continue

        v_abs = abs_true_all[lo:hi][valid_idx]
        v_fin = score_finite_all[lo:hi][valid_idx]
        v_neg = neg_score_all[lo:hi][valid_idx]

        # 口径 A：固定参考集 Precision@K_ref
        is_ref = ref_col_all[lo:hi][valid_idx] if ref_col_all is not None else (v_abs >= abs_rho_threshold)
        k_ref = int(is_ref.sum())
        if k_ref > 0:
            ref_tie = _rng_for(seed, gene, "ref_tie").permutation(n_valid)
            # np.lexsort 最后一维为主键：score_finite 降序 (~v_fin 升序) -> score 降序 (v_neg 升序) -> tie_order 升序
            ref_ord = np.lexsort((ref_tie, v_neg, ~v_fin))
            chosen = ref_ord[:k_ref]
            hits = int((is_ref[chosen] & v_fin[chosen]).sum())
            ref_rows.append(
                {
                    "gene": gene,
                    "k_reference": k_ref,
                    "hits": hits,
                    "precision_at_k": hits / k_ref,
                    "random_expected": k_ref / n_valid,
                }
            )

        # 口径 B：全候选 Top-K / Spearman / NDCG / 方向一致率
        denom = min(int(top_k), n_total)
        v_peaks = peaks_all[lo:hi][valid_idx]
        gold_ord = np.lexsort((v_peaks, -v_abs))
        gold_k = min(denom, n_valid)
        gold_top_local = valid_idx[gold_ord[:gold_k]]

        top_tie = _rng_for(seed, gene, "top_tie").permutation(n_total)
        g_fin = score_finite_all[lo:hi]
        g_neg = neg_score_all[lo:hi]
        pred_ord = np.lexsort((top_tie, g_neg, ~g_fin))
        n_fin = int(g_fin.sum())
        pred_top_local = pred_ord[:min(denom, n_fin)]

        in_gold = np.zeros(n_total, dtype=bool)
        in_gold[gold_top_local] = True
        overlap = int(in_gold[pred_top_local].sum())

        spearman_val = np.nan
        if n_valid >= 2 and bool(v_fin.all()):
            m_score = raw_score_all[lo:hi][valid_idx]
            if float(m_score.max()) > float(m_score.min()) and float(v_abs.max()) > float(v_abs.min()):
                spearman_val = _fast_spearman_1d(m_score, v_abs)

        # 仅允许有限预测参与 NDCG 排序，不足 denom 的位置增益等价为 0（修复 F06）
        if len(pred_top_local) > 0:
            g_gain = np.where(g_true_ok, abs_true_all[lo:hi], 0.0)
            pred_g = g_gain[pred_top_local]
            dcg = float(np.dot(pred_g, inv_log2[:len(pred_g)]))
        else:
            dcg = 0.0
        ideal_g = v_abs[gold_ord[:gold_k]]
        idcg = float(np.dot(ideal_g, inv_log2[:len(ideal_g)]))
        ndcg_val = (dcg / idcg) if idcg > 0.0 else np.nan

        sign_acc = np.nan
        if has_signed and signed_all is not None:
            g_sig = signed_all[lo:hi]
            g_tc = true_cor_all[lo:hi]
            sign_mask = g_true_ok & np.isfinite(g_sig) & (g_sig != 0.0) & (g_tc != 0.0)
            if np.any(sign_mask):
                sign_acc = float(np.mean(np.sign(g_sig[sign_mask]) == np.sign(g_tc[sign_mask])))

        top_rows.append(
            {
                "gene": gene,
                "n_candidates": n_total,
                "n_finite_predictions": n_fin,
                "denom": denom,
                "overlap": overlap,
                "precision_at_k": overlap / denom,
                "spearman_full": spearman_val,
                "ndcg_at_k": ndcg_val,
                "sign_agreement": sign_acc,
                "random_expected": gold_k / n_total,
            }
        )

    return _summarize_eval_rows(ref_rows, top_rows, score_col, top_k, bootstrap_repeats, seed)
