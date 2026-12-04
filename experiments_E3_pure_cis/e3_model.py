"""全 GPU 常驻稀疏 CSR 数据集与纯顺式/两阶段高速模型 FastSparseCisA2R。"""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import math
from pathlib import Path
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import common_e3 as ce3

exact_two_stage_deletion_delta = ce3.exact_two_stage_deletion_delta


def softplus_inverse(values: np.ndarray, min_val: float = 1e-4, max_val: float = 15.0) -> np.ndarray:
    """softplus(x) 的精确反函数，用于锚定基因基础表达水平。"""
    clipped = np.clip(np.asarray(values, dtype=np.float64), min_val, max_val)
    return np.log(np.expm1(clipped)).astype(np.float32)


class GPUSparseSplit:
    """单个数据切分（train / val / test）的全 GPU 常驻 CSR 与上下文张量。"""

    def __init__(self, split_name: str, csr_mat, peakvi: np.ndarray, target: np.ndarray,
                 rank_z: Optional[np.ndarray], cells: list[str], raw_row_indices: np.ndarray, device):
        self.split_name = split_name
        self.n_cells = int(csr_mat.shape[0])
        self.cells = cells
        self.raw_row_indices = np.asarray(raw_row_indices, dtype=np.int64)

        csr_sorted = csr_mat.tocsr()
        csr_sorted.sum_duplicates()
        csr_sorted.sort_indices()
        # ATAC 稀疏矩阵转存为 log1p(counts) float16 + int32 列索引 + int64 行指针常驻 GPU
        vals_log = np.log1p(np.maximum(csr_sorted.data, 0.0)).astype(np.float16)
        self.row_ptr = torch.from_numpy(csr_sorted.indptr.astype(np.int64)).to(device)
        self.col_idx = torch.from_numpy(csr_sorted.indices.astype(np.int32)).to(device)
        self.vals_log = torch.from_numpy(vals_log).to(device)
        self.peakvi = torch.from_numpy(np.ascontiguousarray(peakvi, dtype=np.float32)).to(device)
        self.target = torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32)).to(device)
        self.rank_z = (
            torch.from_numpy(np.ascontiguousarray(rank_z, dtype=np.float32)).to(device)
            if rank_z is not None else None
        )


class SparseGPUDataset:
    """一次性加载全量稀疏 ATAC / PeakVI / 干净 RNA target，并将计算数据常驻 GPU。"""

    def __init__(self, baseline_dir: Path, rna_path: Path, atac_path: Path, *,
                 device, snap_cache_dir: Optional[Path] = None, global_embed_key: str = "X_peakvi",
                 rna_target_mode: str = "auto", rna_target_scale: float = 1e4, rna_target_clip_max: float = 10.0,
                 var_eps: float = 1e-3):
        self.baseline_dir = Path(baseline_dir)
        self.rna_path = Path(rna_path)
        self.atac_path = Path(atac_path)
        self.device = torch.device(device)
        self.snap_cache_dir = snap_cache_dir
        self.var_eps = float(var_eps)

        t_start = time.perf_counter()
        ckpt_path = self.baseline_dir / "model_for_attribution.pt"
        meta_path = self.baseline_dir / "attribution_metadata.pt"
        cand_path = self.baseline_dir / "peak_gene_candidates.csv"
        baseline_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.metadata = torch.load(meta_path, map_location="cpu", weights_only=True)
        assert ce3.sha256_file(meta_path) == baseline_ckpt["metadata_sha256"], "基线 metadata 与 checkpoint 哈希不一致"
        self.candidates = pd.read_csv(cand_path, dtype={"gene": str, "peak": str, "chrom": str}, keep_default_na=False)
        assert ce3.sha256_file(cand_path) == self.metadata["candidate_csv_sha256"], "候选集 CSV 哈希不一致"
        self.cand_sha256 = self.metadata["candidate_csv_sha256"]

        self.cells = list(self.metadata["barcodes"])
        self.genes = list(self.metadata["valid_genes"])
        self.local_peak_names = list(self.metadata["local_peak_names"])
        self.n_genes = len(self.genes)
        self.n_local_peaks = len(self.local_peak_names)

        self.train_idx = np.asarray(self.metadata["train_idx"], dtype=np.int64)
        self.val_idx = np.asarray(self.metadata["val_idx"], dtype=np.int64)
        self.test_idx = np.asarray(self.metadata["test_idx"], dtype=np.int64)
        assert np.array_equal(np.sort(np.concatenate([self.train_idx, self.val_idx, self.test_idx])), np.arange(len(self.cells)))

        self.offsets = np.r_[0, np.cumsum([len(self.metadata["gene_to_local_idx"][g]) for g in self.genes])]
        self.peak_lists = [self.candidates.iloc[self.offsets[i]:self.offsets[i + 1]]["peak"].tolist() for i in range(self.n_genes)]

        # 构造扁平候选边列表（长度 E = sum_g L_g）以及 peak -> edge CSR 查表结构
        edge_gene, edge_pos, edge_peak, edge_dist, edge_prom = [], [], [], [], []
        for gi, g in enumerate(self.genes):
            idxs = np.asarray(self.metadata["gene_to_local_idx"][g], dtype=np.int64)
            db = np.asarray(self.metadata["gene_to_dist_bias"][g], dtype=np.float32)
            pr = np.asarray(self.metadata["gene_to_promoter"][g], dtype=np.float32)
            assert len(idxs) == len(db) == len(pr)
            for pos, (pid, d_val, p_val) in enumerate(zip(idxs, db, pr)):
                edge_gene.append(gi)
                edge_pos.append(pos)
                edge_peak.append(int(pid))
                edge_dist.append(float(d_val))
                edge_prom.append(float(p_val))

        self.n_edges = len(edge_gene)
        self.edge_gene_np = np.asarray(edge_gene, dtype=np.int64)
        self.edge_pos_np = np.asarray(edge_pos, dtype=np.int64)
        self.edge_peak_np = np.asarray(edge_peak, dtype=np.int64)
        self.edge_dist_np = np.asarray(edge_dist, dtype=np.float32)
        self.edge_prom_np = np.asarray(edge_prom, dtype=np.float32)

        order = np.argsort(self.edge_peak_np, kind="stable")
        sorted_peaks = self.edge_peak_np[order]
        p_counts = np.bincount(sorted_peaks, minlength=self.n_local_peaks)
        p2e_ptr = np.r_[0, np.cumsum(p_counts, dtype=np.int64)]
        p2e_edges = order.astype(np.int64)

        self.edge_gene_t = torch.from_numpy(self.edge_gene_np).to(self.device)
        self.edge_peak_t = torch.from_numpy(self.edge_peak_np).to(self.device)
        self.edge_dist_t = torch.from_numpy(self.edge_dist_np).to(self.device)
        self.edge_prom_t = torch.from_numpy(self.edge_prom_np).to(self.device)
        self.p2e_ptr_t = torch.from_numpy(p2e_ptr).to(self.device)
        self.p2e_edges_t = torch.from_numpy(p2e_edges).to(self.device)

        self.stack = ExitStack()
        try:
            self.atac_raw = ce3.MatrixFile(self.atac_path, self.metadata["atac_raw_counts_source"], self.stack)
            self.rna_file = ce3.MatrixFile(self.rna_path, self.metadata["rna_target_source"], self.stack)
            assert list(self.atac_raw.var.index) == self.metadata["atac_var_names"]
            rows = np.asarray(self.metadata["atac_aligned_rows"], dtype=np.int64)
            assert list(self.atac_raw.obs.index[rows]) == self.cells
            cols = np.asarray(self.metadata["union_peak_original_idx"], dtype=np.int64)
            assert list(self.atac_raw.var.index[cols]) == self.local_peak_names

            print(f"[Dataset] 加载全量 CSR ATAC ({len(self.cells)} x {self.n_local_peaks})...", flush=True)
            self.raw_csr = ce3.load_selected_csr(self.atac_raw, rows, cols)
            print(f"[Dataset] 加载低维嵌入 obsm/{global_embed_key} 与干净 RNA target...", flush=True)
            self.peakvi_all = ce3.load_obsm_aligned(self.atac_path, global_embed_key, self.cells)
            pv_train = self.peakvi_all[self.train_idx].astype(np.float64)
            self.peakvi_mean = pv_train.mean(axis=0).astype(np.float32)
            self.peakvi_std = np.maximum(pv_train.std(axis=0), 1e-6).astype(np.float32)

            # 仅基于 train_idx 计算每峰开放比例 q_train 与阻尼逆标准差（防止极稀有峰放大噪声）
            train_bin = (self.raw_csr[self.train_idx] > 0).astype(np.float64)
            self.q_train = np.clip(np.asarray(train_bin.mean(axis=0)).ravel(), 0.0, 1.0).astype(np.float32)
            self.inv_std_np = (1.0 / np.sqrt(self.q_train * (1.0 - self.q_train) + self.var_eps)).astype(np.float32)
            self.edge_env_np = np.sqrt(np.maximum(self.q_train[self.edge_peak_np] * (1.0 - self.q_train[self.edge_peak_np]), 0.0)).astype(np.float32)
            self.edge_norm_factor_np = (
                self.edge_env_np * self.inv_std_np[self.edge_peak_np]
            ).astype(np.float32)

            self.inv_std_t = torch.from_numpy(self.inv_std_np).to(self.device)
            self.edge_norm_factor_t = torch.from_numpy(self.edge_norm_factor_np).to(self.device)

            target, self.train_gene_mean, self.train_gene_std, self.target_audit = ce3.prepare_clean_rna_target(
                self.rna_file, self.cells, self.genes, self.train_idx,
                mode=rna_target_mode, scale=rna_target_scale, clip_max=rna_target_clip_max,
            )
            train_rank_z = ce3.compute_rank_zscore_matrix(target[self.train_idx])

            self.splits = {
                "train": GPUSparseSplit(
                    "train", self.raw_csr[self.train_idx], self.peakvi_all[self.train_idx],
                    target[self.train_idx], train_rank_z, [self.cells[i] for i in self.train_idx],
                    self.train_idx, self.device,
                ),
                "val": GPUSparseSplit(
                    "val", self.raw_csr[self.val_idx], self.peakvi_all[self.val_idx],
                    target[self.val_idx], None, [self.cells[i] for i in self.val_idx],
                    self.val_idx, self.device,
                ),
                "test": GPUSparseSplit(
                    "test", self.raw_csr[self.test_idx], self.peakvi_all[self.test_idx],
                    target[self.test_idx], None, [self.cells[i] for i in self.test_idx],
                    self.test_idx, self.device,
                ),
            }
            self.val_target_spearman = ce3.compute_rank_zscore_matrix(target[self.val_idx])
            self.val_target_rank_t = torch.from_numpy(self.val_target_spearman).to(self.device)
            self._snap_cache = {}
            mem_msg = f", GPU 显存占用={torch.cuda.memory_allocated(self.device) / 1024**2:.1f} MB" if self.device.type == "cuda" else ""
            print(f"[Dataset] 全数据已常驻 {self.device} ({time.perf_counter() - t_start:.1f}s){mem_msg}", flush=True)
        except Exception:
            self.close()
            raise

    def close(self):
        self.stack.close()

    def get_snap_real_gold(self, split_name: str):
        """读取或命中 shared_snap_cache 中的真实 RNA SnapATAC2 金标准（仅用于事后评测）。"""
        if split_name in self._snap_cache:
            return self._snap_cache[split_name]
        sp = self.splits[split_name]
        y_real = self.rna_file.read(sp.cells, self.genes)
        rna_stat = self.rna_path.resolve().stat()
        id_hash = hashlib.sha256(
            f"{rna_stat.st_size}:{rna_stat.st_mtime_ns}:{self.metadata['rna_target_source']}:{split_name}".encode()
        ).hexdigest()
        res = ce3.compute_batched_snap_scores(
            self.atac_raw, sp.cells, self.genes, self.peak_lists, y_real,
            split_name=split_name, label="true_rna",
            candidates_sha256=self.cand_sha256,
            cache_dir=self.snap_cache_dir,
            expr_identity_sha256=id_hash,
            rna_source_tag=self.metadata["rna_target_source"],
            gene_batch_size=32, read_budget_mb=256,
            atac_csr=self.raw_csr, row_indices=sp.raw_row_indices, atac_peak_names=self.local_peak_names,
        )
        self._snap_cache[split_name] = res
        return res


class FastSparseCisA2R(nn.Module):
    """纯非零边稀疏 GPU 前向的高速加性顺式 + 可选 PeakVI 全局残差模型（100% 零 Snap 标签训练）。"""

    def __init__(
        self,
        dataset: SparseGPUDataset,
        *,
        d_model: int = 64,
        global_hidden: int = 256,
        d_gate: int = 16,
        global_dropout: float = 0.25,
        use_global: bool = False,
        use_context_gate: bool = False,
        context_gate_scale: float = 0.5,
        init_dist_scale: float = 0.05,
        init_promoter_scale: float = 0.05,
    ):
        super().__init__()
        self.n_genes = dataset.n_genes
        self.n_local_peaks = dataset.n_local_peaks
        self.n_edges = dataset.n_edges
        self.peakvi_dim = dataset.peakvi_all.shape[1]
        self.d_model = int(d_model)
        self.global_hidden = int(global_hidden)
        self.d_gate = int(d_gate)
        self.use_global = bool(use_global)
        self.use_context_gate = bool(use_context_gate)
        self.context_gate_scale = float(context_gate_scale)

        self.model_config = {
            "d_model": self.d_model,
            "global_hidden": self.global_hidden,
            "d_gate": self.d_gate,
            "global_dropout": float(global_dropout),
            "use_global": self.use_global,
            "use_context_gate": self.use_context_gate,
            "context_gate_scale": self.context_gate_scale,
            "init_dist_scale": float(init_dist_scale),
            "init_promoter_scale": float(init_promoter_scale),
        }

        # 注册不可训练拓扑与统计缓冲区（全常驻同设备）
        self.register_buffer("edge_gene", dataset.edge_gene_t)
        self.register_buffer("edge_peak", dataset.edge_peak_t)
        self.register_buffer("edge_dist", dataset.edge_dist_t)
        self.register_buffer("edge_prom", dataset.edge_prom_t)
        self.register_buffer("p2e_ptr", dataset.p2e_ptr_t)
        self.register_buffer("p2e_edges", dataset.p2e_edges_t)
        self.register_buffer("inv_std", dataset.inv_std_t)
        self.register_buffer("edge_norm_factor", dataset.edge_norm_factor_t)
        self.register_buffer("peakvi_mean", torch.from_numpy(dataset.peakvi_mean).to(dataset.device))
        self.register_buffer("peakvi_std", torch.from_numpy(dataset.peakvi_std).to(dataset.device))
        self.register_buffer("train_gene_std", torch.from_numpy(dataset.train_gene_std).to(dataset.device))

        # 1) 顺式局部分支参数
        init_bias = softplus_inverse(dataset.train_gene_mean)
        self.gene_bias = nn.Parameter(torch.from_numpy(init_bias).to(dataset.device))
        self.cis_rank_scale = nn.Parameter(torch.ones(self.n_genes, dtype=torch.float32, device=dataset.device))
        self.cis_rank_bias = nn.Parameter(torch.zeros(self.n_genes, dtype=torch.float32, device=dataset.device))

        self.gene_embed = nn.Embedding(self.n_genes, self.d_model, device=dataset.device)
        self.peak_embed = nn.Embedding(self.n_local_peaks, self.d_model, device=dataset.device)
        self.key_proj = nn.Linear(self.d_model, self.d_model, device=dataset.device)
        self.edge_residual = nn.Parameter(torch.zeros(self.n_edges, dtype=torch.float32, device=dataset.device))
        self.dist_scale = nn.Parameter(torch.tensor(float(init_dist_scale), dtype=torch.float32, device=dataset.device))
        self.promoter_scale = nn.Parameter(torch.tensor(float(init_promoter_scale), dtype=torch.float32, device=dataset.device))
        self.count_scale_raw = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32, device=dataset.device))

        # 2) 高速 Factorized PeakVI 全局残差编码器 + 低秩上下文门控参数
        self.global_encoder = nn.Sequential(
            nn.Linear(self.peakvi_dim, self.global_hidden),
            nn.LayerNorm(self.global_hidden),
            nn.SiLU(),
            nn.Dropout(global_dropout),
            nn.Linear(self.global_hidden, self.global_hidden),
            nn.LayerNorm(self.global_hidden),
            nn.SiLU(),
        ).to(dataset.device)
        self.global_out = nn.Linear(self.global_hidden, self.n_genes, device=dataset.device)
        # 全局输出零初始化，防止阶段 2 初期突跳破坏阶段 1 顺式预测
        nn.init.zeros_(self.global_out.weight)
        nn.init.zeros_(self.global_out.bias)

        self.cell_gate_proj = nn.Linear(self.global_hidden, self.d_gate, device=dataset.device)
        nn.init.zeros_(self.cell_gate_proj.weight)
        nn.init.zeros_(self.cell_gate_proj.bias)
        self.peak_gate_u = nn.Parameter(
            torch.randn(self.n_local_peaks, self.d_gate, dtype=torch.float32, device=dataset.device) * 0.05
        )

    def cis_parameters(self):
        return [
            self.gene_bias,
            self.cis_rank_scale,
            self.cis_rank_bias,
            self.gene_embed.weight,
            self.peak_embed.weight,
            self.key_proj.weight,
            self.key_proj.bias,
            self.edge_residual,
            self.dist_scale,
            self.promoter_scale,
            self.count_scale_raw,
        ]

    def global_and_gate_parameters(self):
        return (
            list(self.global_encoder.parameters())
            + list(self.global_out.parameters())
            + list(self.cell_gate_proj.parameters())
            + [self.peak_gate_u]
        )

    def freeze_cis_parameters(self):
        for p in self.cis_parameters():
            p.requires_grad_(False)

    def unfreeze_cis_parameters(self):
        for p in self.cis_parameters():
            p.requires_grad_(True)

    def all_cis_edge_weights(self) -> torch.Tensor:
        """一次计算全部 E 条候选边的基础加性权重 w_e（GPU < 0.2ms）。"""
        dot = (self.gene_embed.weight[self.edge_gene] * self.key_proj(self.peak_embed.weight)[self.edge_peak]).sum(dim=-1) / math.sqrt(self.d_model)
        return (
            dot
            + self.edge_residual
            + self.dist_scale * self.edge_dist
            + self.promoter_scale * self.edge_prom
        )

    def native_cis_scores(self) -> tuple[np.ndarray, np.ndarray]:
        """返回与二值 Spearman 尺度对齐的原生顺式分数 (abs_score, signed_score)。"""
        with torch.no_grad():
            signed = (self.all_cis_edge_weights() * self.edge_norm_factor).detach().cpu().numpy().astype(np.float64)
            return np.abs(signed), signed

    def _gather_nonzero_peaks(self, split_data: GPUSparseSplit, batch_idx: torch.Tensor, peak_dropout: float):
        B = int(batch_idx.shape[0])
        device = batch_idx.device
        starts = split_data.row_ptr[batch_idx]
        lengths = split_data.row_ptr[batch_idx + 1] - starts
        total_nnz = int(lengths.sum().item())
        if total_nnz == 0:
            empty_i = torch.empty(0, dtype=torch.long, device=device)
            empty_f = torch.empty(0, dtype=torch.float32, device=device)
            return empty_i, empty_i, empty_f

        cell_ids = torch.repeat_interleave(torch.arange(B, device=device, dtype=torch.long), lengths)
        cum = torch.cumsum(lengths, dim=0) - lengths
        offsets = torch.arange(total_nnz, device=device, dtype=torch.long) - torch.repeat_interleave(cum, lengths)
        nz_idx = torch.repeat_interleave(starts, lengths) + offsets
        p_ids = split_data.col_idx[nz_idx].long()
        x_log = split_data.vals_log[nz_idx].float()
        x_mod = self.inv_std[p_ids] * (1.0 + F.softplus(self.count_scale_raw) * x_log)

        if self.training and peak_dropout > 0.0:
            keep = torch.rand(total_nnz, device=device) >= peak_dropout
            if not keep.any():
                empty_i = torch.empty(0, dtype=torch.long, device=device)
                empty_f = torch.empty(0, dtype=torch.float32, device=device)
                return empty_i, empty_i, empty_f
            cell_ids = cell_ids[keep]
            p_ids = p_ids[keep]
            x_mod = x_mod[keep] / (1.0 - peak_dropout)

        return cell_ids, p_ids, x_mod

    def _expand_peaks_to_edges(self, cell_ids: torch.Tensor, p_ids: torch.Tensor, x_mod: torch.Tensor):
        if len(p_ids) == 0:
            empty_i = torch.empty(0, dtype=torch.long, device=cell_ids.device)
            empty_f = torch.empty(0, dtype=torch.float32, device=cell_ids.device)
            return empty_i, empty_i, empty_f
        e_starts = self.p2e_ptr[p_ids]
        e_lens = self.p2e_ptr[p_ids + 1] - e_starts
        total_e = int(e_lens.sum().item())
        if total_e == 0:
            empty_i = torch.empty(0, dtype=torch.long, device=cell_ids.device)
            empty_f = torch.empty(0, dtype=torch.float32, device=cell_ids.device)
            return empty_i, empty_i, empty_f
        c_ids = torch.repeat_interleave(cell_ids, e_lens)
        x_vals = torch.repeat_interleave(x_mod, e_lens)
        e_cum = torch.cumsum(e_lens, dim=0) - e_lens
        e_off = torch.arange(total_e, device=cell_ids.device, dtype=torch.long) - torch.repeat_interleave(e_cum, e_lens)
        e_ids = self.p2e_edges[torch.repeat_interleave(e_starts, e_lens) + e_off]
        return c_ids, e_ids, x_vals

    def forward_sparse_batch(
        self,
        split_data: GPUSparseSplit,
        batch_idx: torch.Tensor,
        *,
        peak_dropout: float = 0.0,
        compute_cis: bool = True,
        use_global: Optional[bool] = None,
        use_context_gate: Optional[bool] = None,
    ):
        """纯非零边稀疏 GPU 前向传播。"""
        B = int(batch_idx.shape[0])
        device = batch_idx.device
        active_global = self.use_global if use_global is None else bool(use_global)
        active_gate = self.use_context_gate if use_context_gate is None else bool(use_context_gate)

        global_ctx = None
        global_logit = torch.zeros((B, self.n_genes), dtype=torch.float32, device=device)
        if active_global or active_gate:
            pv_norm = (split_data.peakvi[batch_idx] - self.peakvi_mean) / self.peakvi_std
            global_ctx = self.global_encoder(pv_norm)
            if active_global:
                global_logit = self.global_out(global_ctx).float()

        local_sum = torch.zeros(B * self.n_genes, dtype=torch.float32, device=device)
        if compute_cis:
            cell_ids, p_ids, x_mod = self._gather_nonzero_peaks(split_data, batch_idx, peak_dropout)
            c_ids, e_ids, x_vals = self._expand_peaks_to_edges(cell_ids, p_ids, x_mod)
            if len(e_ids) > 0:
                w_all = self.all_cis_edge_weights()
                contrib = x_vals * w_all[e_ids]
                if active_gate and global_ctx is not None:
                    cell_gate_h = self.cell_gate_proj(global_ctx)
                    dot_g = (self.peak_gate_u[self.edge_peak[e_ids]] * cell_gate_h[c_ids]).sum(dim=-1) / math.sqrt(self.d_gate)
                    gate = 1.0 + self.context_gate_scale * torch.tanh(dot_g)
                    contrib = contrib * gate
                flat_target = c_ids * self.n_genes + self.edge_gene[e_ids]
                local_sum.index_add_(0, flat_target, contrib.float())
        local_sum = local_sum.view(B, self.n_genes)

        local_logit_raw = self.gene_bias.unsqueeze(0) + local_sum
        local_logit = torch.clamp(local_logit_raw, -20.0, 20.0)
        local_pred_log = torch.clamp(F.softplus(local_logit), 0.0, 20.0)
        rank_pred = self.cis_rank_scale.unsqueeze(0) * local_sum + self.cis_rank_bias.unsqueeze(0)

        full_logit = torch.clamp(local_logit + global_logit, -20.0, 20.0)
        y_pred_log = torch.clamp(F.softplus(full_logit), 0.0, 20.0)

        return {
            "y_pred_log": y_pred_log,
            "local_pred_log": local_pred_log,
            "rank_pred": rank_pred,
            "local_logit_raw": local_logit_raw,
            "local_logit": local_logit,
            "global_logit": global_logit,
            "full_logit": full_logit,
            "global_ctx": global_ctx,
        }

    @torch.no_grad()
    def compute_exact_local_deletion_sparse(
        self,
        split_data: GPUSparseSplit,
        batch_size: int = 2048,
        *,
        use_global: Optional[bool] = None,
        use_context_gate: Optional[bool] = None,
    ):
        """fixed-PeakVI 局部顺式删边归因：保持全局 PeakVI 潜变量不变，按前向真实两层 [-20, 20] 截断重算单边置零差值（修复 F05）。"""
        self.eval()
        t0 = time.perf_counter()
        active_global = self.use_global if use_global is None else bool(use_global)
        active_gate = self.use_context_gate if use_context_gate is None else bool(use_context_gate)

        w_all = self.all_cis_edge_weights()
        sum_abs = torch.zeros(self.n_edges, dtype=torch.float64, device=self.edge_gene.device)
        sum_signed = torch.zeros(self.n_edges, dtype=torch.float64, device=self.edge_gene.device)

        n_cells = split_data.n_cells
        for start in range(0, n_cells, batch_size):
            stop = min(start + batch_size, n_cells)
            batch_idx = torch.arange(start, stop, device=self.edge_gene.device, dtype=torch.long)
            out = self.forward_sparse_batch(
                split_data, batch_idx, peak_dropout=0.0,
                use_global=active_global, use_context_gate=active_gate,
            )
            local_logit_raw = out["local_logit_raw"]
            global_logit = out["global_logit"]
            y_base = out["y_pred_log"]
            global_ctx = out["global_ctx"]

            cell_ids, p_ids, x_mod = self._gather_nonzero_peaks(split_data, batch_idx, 0.0)
            c_ids, e_ids, x_vals = self._expand_peaks_to_edges(cell_ids, p_ids, x_mod)
            if len(e_ids) == 0:
                continue
            contrib = x_vals * w_all[e_ids]
            if active_gate and global_ctx is not None:
                cell_gate_h = self.cell_gate_proj(global_ctx)
                dot_g = (self.peak_gate_u[self.edge_peak[e_ids]] * cell_gate_h[c_ids]).sum(dim=-1) / math.sqrt(self.d_gate)
                contrib = contrib * (1.0 + self.context_gate_scale * torch.tanh(dot_g))

            g_ids = self.edge_gene[e_ids]
            local_wo = torch.clamp(local_logit_raw[c_ids, g_ids] - contrib, -20.0, 20.0)
            logit_wo = torch.clamp(local_wo + global_logit[c_ids, g_ids], -20.0, 20.0)
            y_wo = torch.clamp(F.softplus(logit_wo), 0.0, 20.0)
            delta = y_base[c_ids, g_ids] - y_wo

            sum_abs.index_add_(0, e_ids, delta.abs().double())
            sum_signed.index_add_(0, e_ids, delta.double())

        std_denom = (self.train_gene_std[self.edge_gene].double() + 1e-6) * float(max(n_cells, 1))
        abs_scores = (sum_abs / std_denom).cpu().numpy()
        signed_scores = (sum_signed / std_denom).cpu().numpy()
        return abs_scores, signed_scores, time.perf_counter() - t0


def save_e3_checkpoint(model: FastSparseCisA2R, dataset: SparseGPUDataset, path, extra: Optional[dict] = None):
    payload = {
        "format_version": "E3_sparse_cis_v1",
        "artifact_id": dataset.metadata["artifact_id"],
        "gene_names": list(dataset.genes),
        "model_config": dict(model.model_config),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_e3_checkpoint(checkpoint: dict, dataset: SparseGPUDataset, path_or_dict=True) -> FastSparseCisA2R:
    assert checkpoint["format_version"] == "E3_sparse_cis_v1"
    assert checkpoint["artifact_id"] == dataset.metadata["artifact_id"]
    assert checkpoint["gene_names"] == dataset.genes
    model = FastSparseCisA2R(dataset, **checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(dataset.device).eval()
