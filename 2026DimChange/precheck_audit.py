"""第 2 节实验前置检查（无需训练）：数据/划分/泄露审计与训练集 Peak 信息量统计。

核心原则：
1. 绝不 densify 全 ATAC 矩阵，全部基于稀疏 CSR 完成统计；
2. Peak 检出率、非零细胞数、固定分层分组严格仅在 train_idx 上计算，所有后续模型共用；
3. 显式记录数据文件指纹、barcode/基因/峰顺序校验、上游预处理（scVI / PeakVI）传导式边界；
4. 若实际数据规模（N, P, G, E, Dz）与计划六批理论值存在差异，自动更新理论参数表并在报告中提示。
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from dim_config import (
    DEFAULT_ATAC_PATH,
    DEFAULT_BASELINE_DIR,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_RNA_PATH,
    EXPECTED_6BATCH_SPEC,
    PEAK_FREQ_BIN_LABELS,
    build_theoretical_ablation_table,
    collect_code_hashes,
    collect_environment_versions,
    get_git_revision_info,
    sanitize_for_json,
    save_json_safe,
    sha256_file,
)

# 计划第 2.2 节固定检出率分箱阈值：(0, 0.5%], (0.5%, 1%], (1%, 5%], >5%
FREQ_BIN_EDGES: tuple[float, ...] = (0.0, 0.005, 0.01, 0.05)


def assign_peak_freq_bins(
    q_train: np.ndarray,
    *,
    min_bin_peaks: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """按训练集检出率 q_train 分配固定分组：0, (0,0.5%], (0.5%,1%], (1%,5%], >5%。

    若预设 min_bin_peaks > 0 且某非零低频分组样本过小，按实验前固定规则向相邻高频组依次合并并记录。
    默认 min_bin_peaks=0 保留计划原始 5 组。
    """
    q = np.asarray(q_train, dtype=np.float64)
    labels = np.empty(len(q), dtype=object)
    labels[q <= 0.0] = PEAK_FREQ_BIN_LABELS[0]
    labels[(q > 0.0) & (q <= 0.005)] = PEAK_FREQ_BIN_LABELS[1]
    labels[(q > 0.005) & (q <= 0.01)] = PEAK_FREQ_BIN_LABELS[2]
    labels[(q > 0.01) & (q <= 0.05)] = PEAK_FREQ_BIN_LABELS[3]
    labels[q > 0.05] = PEAK_FREQ_BIN_LABELS[4]

    raw_counts = {lbl: int(np.sum(labels == lbl)) for lbl in PEAK_FREQ_BIN_LABELS}
    merge_actions: list[dict[str, Any]] = []
    if min_bin_peaks > 0:
        # 仅合并相邻非零组（保持 0 组独立）
        order = list(PEAK_FREQ_BIN_LABELS[1:])
        for idx in range(len(order) - 1):
            cur = order[idx]
            nxt = order[idx + 1]
            cnt = int(np.sum(labels == cur))
            if 0 < cnt < min_bin_peaks:
                merged_name = f"{cur}+{nxt}"
                mask = (labels == cur) | (labels == nxt)
                labels[mask] = merged_name
                merge_actions.append({
                    "merged_from": [cur, nxt],
                    "merged_to": merged_name,
                    "original_small_count": cnt,
                    "min_bin_peaks": int(min_bin_peaks),
                })
                order[idx + 1] = merged_name

    final_counts = {str(k): int(v) for k, v in pd.Series(labels).value_counts().items()}
    meta = {
        "rule": "fixed_train_detection_rate_bins: 0, (0,0.5%], (0.5%,1%], (1%,5%], >5%",
        "min_bin_peaks": int(min_bin_peaks),
        "raw_counts": raw_counts,
        "merge_actions": merge_actions,
        "final_counts": final_counts,
    }
    return labels, meta


def _quantiles_dict(arr: np.ndarray) -> dict[str, float]:
    vals = np.asarray(arr, dtype=np.float64)
    if vals.size == 0:
        return {}
    qs = [0, 1, 5, 25, 50, 75, 95, 100]
    res = np.percentile(vals, qs)
    names = ["min", "p01", "p05", "p25", "p50", "p75", "p95", "max"]
    out = {k: float(v) for k, v in zip(names, res)}
    out["mean"] = float(np.mean(vals))
    return out


def sample_within_gene_peak_correlations(
    train_csr: sparse.csr_matrix,
    edge_gene_np: np.ndarray,
    edge_peak_np: np.ndarray,
    *,
    n_genes: int,
    max_genes_sample: int = 200,
    high_corr_threshold: float = 0.50,
    seed: int = 0,
) -> dict[str, Any]:
    """按基因稀疏抽样统计候选 Peak 间高相关比例（绝不构造 P x P 稠密矩阵）。"""
    rng = np.random.default_rng(seed)
    n_train = int(train_csr.shape[0])
    if n_train < 2 or n_genes == 0:
        return {
            "sampled_genes": 0,
            "total_pairs_checked": 0,
            "high_corr_threshold": float(high_corr_threshold),
            "high_corr_pairs": 0,
            "high_corr_pair_fraction": None,
            "max_pair_abs_corr": None,
        }

    # 按基因聚集候选峰索引
    order = np.argsort(edge_gene_np, kind="stable")
    g_sorted = edge_gene_np[order]
    p_sorted = edge_peak_np[order]
    counts = np.bincount(g_sorted, minlength=n_genes)
    starts = np.r_[0, np.cumsum(counts)]

    eligible = np.flatnonzero(counts >= 2)
    if len(eligible) == 0:
        return {
            "sampled_genes": 0,
            "total_pairs_checked": 0,
            "high_corr_threshold": float(high_corr_threshold),
            "high_corr_pairs": 0,
            "high_corr_pair_fraction": 0.0,
            "max_pair_abs_corr": 0.0,
        }

    if len(eligible) > max_genes_sample:
        chosen = np.sort(rng.choice(eligible, size=max_genes_sample, replace=False))
    else:
        chosen = eligible

    train_bin_csc = (train_csr > 0).astype(np.float32).tocsc()
    total_pairs = 0
    high_pairs = 0
    genes_with_high = 0
    max_abs = 0.0
    pair_corrs_sample: list[float] = []

    for gi in chosen:
        peaks = np.unique(p_sorted[starts[gi]:starts[gi + 1]])
        if len(peaks) < 2:
            continue
        # 二值子矩阵 (n_train, k_g)，k_g 通常 <= 150，内存极小
        sub = train_bin_csc[:, peaks].toarray().astype(np.float64)
        means = sub.mean(axis=0)
        stds = np.sqrt(np.maximum(means * (1.0 - means), 0.0))
        valid = stds > 1e-12
        k_v = int(valid.sum())
        if k_v < 2:
            continue
        sub_v = sub[:, valid]
        mu_v = means[valid]
        sd_v = stds[valid]
        # 二值矩阵相关性：cov = (X^T X / n) - mu mu^T
        gram = (sub_v.T @ sub_v) / float(n_train)
        cov = gram - np.outer(mu_v, mu_v)
        corr = cov / np.outer(sd_v, sd_v)
        iu = np.triu_indices(k_v, k=1)
        abs_c = np.abs(corr[iu])
        n_p = int(abs_c.size)
        n_h = int(np.sum(abs_c >= high_corr_threshold))
        total_pairs += n_p
        high_pairs += n_h
        if n_h > 0:
            genes_with_high += 1
        cur_max = float(np.max(abs_c)) if n_p > 0 else 0.0
        if cur_max > max_abs:
            max_abs = cur_max
        if len(pair_corrs_sample) < 20000:
            take = min(200, n_p)
            pair_corrs_sample.extend(abs_c[:take].tolist())

    return {
        "sampled_genes": int(len(chosen)),
        "genes_with_high_corr": int(genes_with_high),
        "genes_with_high_corr_fraction": float(genes_with_high / max(1, len(chosen))),
        "high_corr_threshold": float(high_corr_threshold),
        "total_pairs_checked": int(total_pairs),
        "high_corr_pairs": int(high_pairs),
        "high_corr_pair_fraction": float(high_pairs / max(1, total_pairs)) if total_pairs > 0 else 0.0,
        "max_pair_abs_corr": float(max_abs),
        "sampled_pair_abs_corr_p95": float(np.percentile(pair_corrs_sample, 95)) if pair_corrs_sample else None,
    }


def compute_train_peak_statistics(
    train_csr: sparse.csr_matrix,
    local_peak_names: list[str],
    edge_gene_np: np.ndarray,
    edge_peak_np: np.ndarray,
    n_genes: int,
    *,
    peak_dropout: float = 0.70,
    train_batch_labels: Optional[np.ndarray] = None,
    min_bin_peaks: int = 0,
    corr_sample_genes: int = 200,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """纯稀疏计算训练集 Peak 信息量、候选图度数分布、分批次检出率与固定检出率分层。"""
    csr = train_csr.tocsr()
    n_train, n_peaks = int(csr.shape[0]), int(csr.shape[1])
    if n_peaks != len(local_peak_names):
        raise ValueError(f"train_csr 列数 {n_peaks} 与 local_peak_names 长度 {len(local_peak_names)} 不一致")

    # 仅按非零列索引统计每 Peak 非零细胞数（绝不 densify）
    csr_pos = csr.copy()
    csr_pos.data = (csr_pos.data > 0).astype(np.int32)
    csr_pos.eliminate_zeros()
    n_p = np.asarray(csr_pos.sum(axis=0)).ravel().astype(np.int64)
    q_p = n_p.astype(np.float64) / float(max(n_train, 1))
    expected_retained = (1.0 - float(peak_dropout)) * n_p.astype(np.float64)

    # 候选图度数分布
    peak_deg = np.bincount(np.asarray(edge_peak_np, dtype=np.int64), minlength=n_peaks)
    gene_deg = np.bincount(np.asarray(edge_gene_np, dtype=np.int64), minlength=int(n_genes))
    single_edge_peaks = int(np.sum(peak_deg == 1))
    zero_edge_peaks = int(np.sum(peak_deg == 0))
    n_edges = int(len(edge_peak_np))

    # 固定检出率分层
    freq_bins, bin_meta = assign_peak_freq_bins(q_p, min_bin_peaks=min_bin_peaks)

    peak_df = pd.DataFrame({
        "local_peak_index": np.arange(n_peaks, dtype=np.int64),
        "peak": local_peak_names,
        "train_nonzero_cells": n_p,
        "train_detection_rate": q_p,
        "expected_retained_per_epoch": expected_retained,
        "n_connected_genes": peak_deg.astype(np.int64),
        "is_single_gene_peak": (peak_deg == 1),
        "freq_bin": freq_bins,
    })

    # 分批次/样本检出率统计（可选）
    batch_summary: dict[str, Any] = {}
    if train_batch_labels is not None:
        b_arr = np.asarray([str(x) for x in train_batch_labels])
        if len(b_arr) != n_train:
            raise ValueError(f"train_batch_labels 长度 {len(b_arr)} 与 n_train={n_train} 不一致")
        uniq_batches = sorted(set(b_arr.tolist()))
        n_batches = len(uniq_batches)
        batch_nonzero_counts = np.zeros((n_peaks, n_batches), dtype=np.int64)
        batch_rates = np.zeros((n_peaks, n_batches), dtype=np.float64)
        for bi, bname in enumerate(uniq_batches):
            rows = np.flatnonzero(b_arr == bname)
            sub_csr = csr_pos[rows]
            cnt = np.asarray(sub_csr.sum(axis=0)).ravel().astype(np.int64)
            rate = cnt.astype(np.float64) / float(max(len(rows), 1))
            batch_nonzero_counts[:, bi] = cnt
            batch_rates[:, bi] = rate
            peak_df[f"batch_{bname}_n"] = cnt
            peak_df[f"batch_{bname}_q"] = rate
            batch_summary[bname] = {
                "n_train_cells": int(len(rows)),
                "zero_detection_peaks": int(np.sum(cnt == 0)),
                "q_quantiles": _quantiles_dict(rate),
            }
        n_active_batches = np.sum(batch_nonzero_counts > 0, axis=1).astype(np.int64)
        max_batch_share = np.where(
            n_p > 0,
            np.max(batch_nonzero_counts, axis=1) / np.maximum(n_p, 1).astype(np.float64),
            0.0,
        )
        peak_df["n_active_train_batches"] = n_active_batches
        peak_df["max_single_batch_share"] = max_batch_share

        low_freq_mask = (q_p > 0.0) & (q_p <= 0.005)
        batch_concentration = {
            "n_train_batches": int(n_batches),
            "low_freq_peaks_count": int(np.sum(low_freq_mask)),
            "low_freq_single_batch_only_count": int(np.sum(low_freq_mask & (n_active_batches == 1))),
            "low_freq_le_2_batches_count": int(np.sum(low_freq_mask & (n_active_batches <= 2))),
            "low_freq_dominant_batch_gt80pct_count": int(np.sum(low_freq_mask & (max_batch_share >= 0.80))),
        }
    else:
        batch_concentration = None

    # 候选 Peak 间高相关抽样
    corr_stats = sample_within_gene_peak_correlations(
        csr_pos,
        edge_gene_np,
        edge_peak_np,
        n_genes=n_genes,
        max_genes_sample=corr_sample_genes,
        seed=seed,
    )

    summary = {
        "n_train_cells": n_train,
        "n_local_peaks": n_peaks,
        "n_genes": int(n_genes),
        "n_edges": n_edges,
        "mean_genes_per_peak": float(n_edges / max(n_peaks, 1)),
        "mean_peaks_per_gene": float(n_edges / max(n_genes, 1)),
        "zero_detection_peaks": int(np.sum(n_p == 0)),
        "zero_detection_peak_fraction": float(np.mean(n_p == 0)),
        "n_p_quantiles": _quantiles_dict(n_p),
        "q_p_quantiles": _quantiles_dict(q_p),
        "expected_retained_quantiles": _quantiles_dict(expected_retained),
        "peak_dropout": float(peak_dropout),
        "peak_degree_quantiles": _quantiles_dict(peak_deg),
        "gene_degree_quantiles": _quantiles_dict(gene_deg),
        "single_edge_peaks": single_edge_peaks,
        "single_edge_peak_fraction": float(single_edge_peaks / max(n_peaks, 1)),
        "zero_edge_peaks": zero_edge_peaks,
        "theoretical_min_single_edge_peaks_2P_minus_E": int(max(0, 2 * n_peaks - n_edges)),
        "freq_bin_meta": bin_meta,
        "batch_summary": batch_summary,
        "batch_concentration": batch_concentration,
        "within_gene_peak_correlation_sample": corr_stats,
    }
    return peak_df, summary


def plot_precheck_peak_distribution(peak_df: pd.DataFrame, out_png: Path) -> None:
    """绘制训练集 Peak 检出率分层、非零细胞数分布与候选图度数分布图。"""
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=160)

    # Panel A: 固定检出率分层柱状图
    ax = axes[0]
    counts = peak_df["freq_bin"].value_counts()
    bins_present = [b for b in PEAK_FREQ_BIN_LABELS if b in counts.index]
    extra = [b for b in counts.index if b not in bins_present]
    order = bins_present + extra
    vals = [int(counts.get(b, 0)) for b in order]
    ax.bar(np.arange(len(order)), vals, color="#4C78A8", alpha=0.9)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=20, ha="right", fontsize=8.5)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("A. Train Peak Detection Rate Bins", fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of Candidate Peaks")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: log10(n_p + 1) 分布
    ax = axes[1]
    n_p = peak_df["train_nonzero_cells"].to_numpy(dtype=np.float64)
    ax.hist(np.log10(n_p + 1.0), bins=40, color="#F58518", alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.set_title("B. Train Non-Zero Cells per Peak", fontsize=10, fontweight="bold")
    ax.set_xlabel("log10(n_p + 1)")
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: 每 Peak 连接基因度数
    ax = axes[2]
    deg = peak_df["n_connected_genes"].to_numpy(dtype=np.int64)
    deg_clipped = np.minimum(deg, 6)
    deg_labels = ["1", "2", "3", "4", "5", "6+"]
    deg_counts = [int(np.sum(deg_clipped == k)) for k in range(1, 7)]
    ax.bar(np.arange(len(deg_labels)), deg_counts, color="#54A24B", alpha=0.9)
    ax.set_xticks(np.arange(len(deg_labels)))
    ax.set_xticklabels(deg_labels, fontsize=9)
    for i, v in enumerate(deg_counts):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("C. Connected Genes per Peak", fontsize=10, fontweight="bold")
    ax.set_xlabel("Candidate Degree (#Genes)")
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_precheck_markdown(audit_doc: dict[str, Any]) -> str:
    """渲染可读性高的前置检查与 Peak 统计报告 precheck_summary.md。"""
    ds = audit_doc["dataset_spec"]
    ps = audit_doc["peak_statistics"]
    checks = audit_doc["integrity_checks"]
    diff_flags = audit_doc.get("spec_diffs_vs_plan_6batch", {})

    lines = [
        "# A2R-E3c 维度消融实验前置检查与训练集 Peak 统计摘要",
        "",
        f"- **生成时间（UTC）**：`{audit_doc['generated_at_utc']}`",
        f"- **Git Commit**：`{audit_doc['git'].get('commit')}`（branch=`{audit_doc['git'].get('branch')}`，dirty=`{audit_doc['git'].get('is_dirty')}`）",
        f"- **数据目录**：`{audit_doc['paths']['baseline_dir']}`",
        f"- **RNA 文件**：`{audit_doc['paths']['rna_path']}`（source=`{ds['rna_target_source']}`）",
        f"- **ATAC 文件**：`{audit_doc['paths']['atac_path']}`（counts=`{ds['atac_raw_counts_source']}`，embed=`{ds['global_embed_key']}`）",
        "",
        "## 一、数据规模核实与理论参数量更新",
        "",
        "| 项目 | 计划六批登记值 | 实际核实值 | 一致性 |",
        "|---|---:|---:|---|",
    ]
    for key, label in (
        ("n_cells", "总细胞数 N"),
        ("n_local_peaks", "候选 cis Peak 数 P"),
        ("n_genes", "目标 Gene 数 G"),
        ("n_edges", "候选边数 E"),
        ("peakvi_dim", "PeakVI 维度 Dz"),
        ("total_params", "基线(64/256/16)理论参数量"),
    ):
        exp_v = EXPECTED_6BATCH_SPEC[key]
        act_v = ds.get(key)
        flag = "一致" if act_v == exp_v else "**存在差异（已按实测重算）**"
        lines.append(f"| {label} | {exp_v:,} | {act_v:,} | {flag} |")

    if diff_flags:
        lines.extend([
            "",
            "> **警告**：检测到实际数据规模与计划六批登记值存在差异，后续实验表已自动按实际 `(P, G, E, Dz)` 重新量化，不得与另一套数据混用。",
        ])

    lines.extend([
        "",
        "## 二、对齐、划分与防泄露审计",
        "",
        f"- `artifact_id`：`{ds['artifact_id']}`",
        f"- `candidate_csv_sha256`：`{ds['candidate_csv_sha256']}`",
        f"- `split_fingerprint_sha256`：`{ds['split_fingerprint_sha256']}`",
        f"- 细胞切分：train={ds['n_train']:,} / val={ds['n_val']:,} / test={ds['n_test']:,}（互斥且并集覆盖全量=`{checks['split_partition_exact']}`）",
        f"- RNA / ATAC / PeakVI barcode 与顺序完全一致：`{checks['barcode_alignment_exact']}`",
        f"- Gene / Peak 顺序与 metadata 完全一致：`{checks['feature_order_exact']}`",
        f"- **上游预处理传导式/归纳式声明**：{audit_doc['preprocessing_boundary_note']}",
        "",
        "## 三、训练集 Peak 信息量统计（仅 train 划分，纯稀疏计算）",
        "",
        f"- 候选 Peak 总数：`{ps['n_local_peaks']:,}` | 候选边总数：`{ps['n_edges']:,}` | 平均每 Peak 连接 Gene 数：`{ps['mean_genes_per_peak']:.3f}`",
        f"- 单边 Peak（仅连 1 个 Gene）：`{ps['single_edge_peaks']:,}`（**{ps['single_edge_peak_fraction']*100:.2f}%**，理论下界 `2P-E = {ps['theoretical_min_single_edge_peaks_2P_minus_E']:,}`）",
        f"- 训练集零检出 Peak（`n_p = 0`）：`{ps['zero_detection_peaks']:,}`（{ps['zero_detection_peak_fraction']*100:.2f}%）",
        "",
        "### 3.1 分位数分布",
        "",
        "| 统计量 | min | P1 | P5 | P25 | P50 | P75 | P95 | max | mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, qd, is_pct in (
        ("非零细胞数 `n_p`", ps["n_p_quantiles"], False),
        ("检出率 `q_p` (%)", ps["q_p_quantiles"], True),
        (f"Dropout 后每 Epoch 预期保留 `{(1-ps['peak_dropout']):.1f}*n_p`", ps["expected_retained_quantiles"], False),
        ("每 Peak 连接 Gene 数", ps["peak_degree_quantiles"], False),
        ("每 Gene 候选 Peak 数", ps["gene_degree_quantiles"], False),
    ):
        if not qd:
            continue
        mul = 100.0 if is_pct else 1.0
        vals = [f"{qd[k] * mul:.3f}" if is_pct or k == "mean" else f"{qd[k]:.1f}" for k in ("min", "p01", "p05", "p25", "p50", "p75", "p95", "max", "mean")]
        lines.append(f"| {name} | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "### 3.2 训练集固定检出率分层（所有后续模型共用）",
        "",
        "| 检出率分组 | Peak 数 | 占比 |",
        "|---|---:|---:|",
    ])
    total_p = max(1, ps["n_local_peaks"])
    for lbl, cnt in ps["freq_bin_meta"]["final_counts"].items():
        lines.append(f"| `{lbl}` | {cnt:,} | {cnt / total_p * 100:.2f}% |")

    bc = ps.get("batch_concentration")
    if bc:
        lines.extend([
            "",
            "### 3.3 训练集分批次检出集中度（低频峰 `(0, 0.5%]`）",
            "",
            f"- 训练集批次数：`{bc['n_train_batches']}` | 低频峰总数：`{bc['low_freq_peaks_count']:,}`",
            f"- 仅在 1 个批次检出的低频峰：`{bc['low_freq_single_batch_only_count']:,}` | ≤2 个批次检出：`{bc['low_freq_le_2_batches_count']:,}` | 单批次贡献 ≥80%：`{bc['low_freq_dominant_batch_gt80pct_count']:,}`",
        ])

    cs = ps.get("within_gene_peak_correlation_sample") or {}
    if cs:
        lines.extend([
            "",
            "### 3.4 候选 Peak 间高相关抽样（按基因稀疏抽样）",
            "",
            f"- 抽样基因数：`{cs.get('sampled_genes')}` | 检查 Peak 对数：`{cs.get('total_pairs_checked'):,}` | `|r| >= {cs.get('high_corr_threshold')}` 比例：`{(cs.get('high_corr_pair_fraction') or 0.0)*100:.3f}%`（含高相关对的基因占比：`{(cs.get('genes_with_high_corr_fraction') or 0.0)*100:.2f}%`，最大 `|r|={cs.get('max_pair_abs_corr'):.4f}`）",
        ])

    lines.extend([
        "",
        "## 四、理论参数量对照表（按实际数据规模核算）",
        "",
        "| 组别 | ID | d | H | r | N_cis | N_global | N_gate | 总参数量 | 相对基线减少 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in audit_doc["theoretical_ablation_table"]:
        lines.append(
            f"| {row['group']} | `{row['exp_id']}` | {row['d']} | {row['H']} | {row['r']} | "
            f"{row['n_cis']:,} | {row['n_global']:,} | {row['n_gate']:,} | **{row['n_total']:,}** | "
            f"{row['reduction_vs_baseline']*100:.2f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def run_precheck(
    *,
    baseline_dir: Path,
    rna_path: Path,
    atac_path: Path,
    output_dir: Path,
    global_embed_key: str = "X_peakvi",
    rna_source_override: Optional[str] = None,
    peak_dropout: float = 0.70,
    batch_key: Optional[str] = None,
    min_bin_peaks: int = 0,
    seed: int = 0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """执行完整前置审计（无需 GPU / 无需训练），写出 precheck 全部产物。"""
    e3_root = Path(__file__).resolve().parent.parent / "experiments_E3_pure_cis"
    if str(e3_root) not in sys.path:
        sys.path.insert(0, str(e3_root))

    import h5py
    import torch
    import common_e3 as ce3
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem

    ce3.assert_debug_enabled()
    baseline_dir = Path(baseline_dir)
    rna_path = Path(rna_path)
    atac_path = Path(atac_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    ckpt_path = baseline_dir / "model_for_attribution.pt"
    meta_path = baseline_dir / "attribution_metadata.pt"
    cand_path = baseline_dir / "peak_gene_candidates.csv"

    baseline_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    metadata = torch.load(meta_path, map_location="cpu", weights_only=True)
    meta_sha = sha256_file(meta_path)
    cand_sha = sha256_file(cand_path)
    assert meta_sha == baseline_ckpt["metadata_sha256"], "metadata SHA256 与 model_for_attribution.pt 不一致"
    assert cand_sha == metadata["candidate_csv_sha256"], "peak_gene_candidates.csv SHA256 与 metadata 不一致"

    candidates = pd.read_csv(cand_path, dtype={"gene": str, "peak": str, "chrom": str}, keep_default_na=False)
    cells = list(metadata["barcodes"])
    genes = list(metadata["valid_genes"])
    local_peak_names = list(metadata["local_peak_names"])
    train_idx = np.asarray(metadata["train_idx"], dtype=np.int64)
    val_idx = np.asarray(metadata["val_idx"], dtype=np.int64)
    test_idx = np.asarray(metadata["test_idx"], dtype=np.int64)

    # 切分完整性严格断言
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    split_partition_exact = bool(
        len(all_idx) == len(cells)
        and np.array_equal(np.sort(all_idx), np.arange(len(cells), dtype=np.int64))
        and len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0
        and len(set(train_idx.tolist()) & set(test_idx.tolist())) == 0
        and len(set(val_idx.tolist()) & set(test_idx.tolist())) == 0
    )
    assert split_partition_exact, "train/val/test 存在重叠或未覆盖全量细胞"

    split_fp = hashlib.sha256(
        (
            ",".join(map(str, train_idx.tolist()))
            + "|"
            + ",".join(map(str, val_idx.tolist()))
            + "|"
            + ",".join(map(str, test_idx.tolist()))
        ).encode("utf-8")
    ).hexdigest()

    # 构造候选边索引
    edge_gene, edge_peak = [], []
    for gi, g in enumerate(genes):
        idxs = np.asarray(metadata["gene_to_local_idx"][g], dtype=np.int64)
        for pid in idxs:
            edge_gene.append(gi)
            edge_peak.append(int(pid))
    edge_gene_np = np.asarray(edge_gene, dtype=np.int64)
    edge_peak_np = np.asarray(edge_peak, dtype=np.int64)
    assert len(edge_gene_np) == len(candidates), "候选边数量与 peak_gene_candidates.csv 行数不一致"

    rna_source = str(rna_source_override) if rna_source_override else str(metadata["rna_target_source"])
    atac_source = str(metadata["atac_raw_counts_source"])

    stack = ExitStack()
    try:
        atac_raw = ce3.MatrixFile(atac_path, atac_source, stack)
        rna_file = ce3.MatrixFile(rna_path, rna_source, stack)

        # 严格校验 barcode 与特征顺序
        rows = np.asarray(metadata["atac_aligned_rows"], dtype=np.int64)
        cols = np.asarray(metadata["union_peak_original_idx"], dtype=np.int64)
        assert list(atac_raw.var.index) == list(metadata["atac_var_names"]), "ATAC var 顺序与 metadata 不一致"
        assert list(atac_raw.obs.index[rows]) == cells, "ATAC aligned barcodes 与 metadata 不一致"
        assert list(atac_raw.var.index[cols]) == local_peak_names, "ATAC local_peak_names 与 metadata 不一致"
        rna_rows = rna_file.obs.index.get_indexer(cells)
        assert not np.any(rna_rows < 0), "RNA obs 缺少部分基线细胞"
        rna_cols = rna_file.var.index.get_indexer(genes)
        assert not np.any(rna_cols < 0), "RNA var 缺少部分目标基因"

        # 校验 PeakVI 嵌入形状与有限值
        peakvi_all = ce3.load_obsm_aligned(atac_path, global_embed_key, cells)
        peakvi_dim = int(peakvi_all.shape[1])

        # 仅加载 train_idx 对应的稀疏 CSR 用于 Peak 统计（绝不 densify）
        train_atac_rows = rows[train_idx]
        train_csr = ce3.load_selected_csr(atac_raw, train_atac_rows, cols)

        # 尝试自动探测批次列（仅用于统计低频峰批次集中度）
        train_batch_labels = None
        detected_batch_key = batch_key
        with h5py.File(atac_path, "r") as hf:
            atac_obs = read_elem(hf["obs"])
        atac_obs.index = atac_obs.index.astype(str)
        if detected_batch_key is None:
            for cand_col in ("batch", "batch_id", "sample", "sample_id", "donor", "orig.ident"):
                if cand_col in atac_obs.columns:
                    n_uniq = int(atac_obs[cand_col].astype(str).nunique())
                    if 2 <= n_uniq <= 32:
                        detected_batch_key = cand_col
                        break
        if detected_batch_key is not None and detected_batch_key in atac_obs.columns:
            train_cells = [cells[i] for i in train_idx]
            train_batch_labels = atac_obs[detected_batch_key].reindex(train_cells).astype(str).to_numpy()
    finally:
        stack.close()

    peak_df, peak_stats = compute_train_peak_statistics(
        train_csr,
        local_peak_names,
        edge_gene_np,
        edge_peak_np,
        n_genes=len(genes),
        peak_dropout=peak_dropout,
        train_batch_labels=train_batch_labels,
        min_bin_peaks=min_bin_peaks,
        seed=seed,
    )

    ablation_table = build_theoretical_ablation_table(
        n_local_peaks=len(local_peak_names),
        n_genes=len(genes),
        n_edges=len(edge_gene_np),
        peakvi_dim=peakvi_dim,
    )
    base_total = ablation_table[0]["n_total"]

    dataset_spec = {
        "artifact_id": str(metadata["artifact_id"]),
        "n_cells": int(len(cells)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "n_local_peaks": int(len(local_peak_names)),
        "n_genes": int(len(genes)),
        "n_edges": int(len(edge_gene_np)),
        "peakvi_dim": peakvi_dim,
        "total_params": int(base_total),
        "rna_target_source": rna_source,
        "atac_raw_counts_source": atac_source,
        "global_embed_key": global_embed_key,
        "detected_batch_key": detected_batch_key,
        "metadata_sha256": meta_sha,
        "candidate_csv_sha256": cand_sha,
        "split_fingerprint_sha256": split_fp,
        "rna_file_stat": {"size": rna_path.resolve().stat().st_size, "mtime_ns": rna_path.resolve().stat().st_mtime_ns},
        "atac_file_stat": {"size": atac_path.resolve().stat().st_size, "mtime_ns": atac_path.resolve().stat().st_mtime_ns},
    }

    diffs = {}
    for k, exp_v in EXPECTED_6BATCH_SPEC.items():
        if k in dataset_spec and dataset_spec[k] != exp_v:
            diffs[k] = {"expected_6batch": exp_v, "actual": dataset_spec[k]}

    is_scvi_target = "scvi" in rna_source.lower()
    boundary_note = (
        f"当前使用 RNA source=`{rna_source}` 与 ATAC `obsm/{global_embed_key}`。"
        + ("注意：`scvi_normalized` 与预计算 `X_peakvi` 为全量无监督预处理（传导式评估口径），" if is_scvi_target else "注意：当前 RNA 为原始计数层，但 `X_peakvi` 为全量无监督嵌入，")
        + "训练/选模全程禁止任何 val/test RNA 标签或 SnapATAC2 分数参与，且全部模型共享完全一致的数据口径与划分。"
    )

    audit_doc = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": get_git_revision_info(),
        "environment": collect_environment_versions(),
        "code_sha256": collect_code_hashes(),
        "paths": {
            "baseline_dir": str(baseline_dir.resolve()),
            "rna_path": str(rna_path.resolve()),
            "atac_path": str(atac_path.resolve()),
            "output_dir": str(output_dir.resolve()),
        },
        "dataset_spec": dataset_spec,
        "spec_diffs_vs_plan_6batch": diffs,
        "integrity_checks": {
            "metadata_sha256_match": True,
            "candidate_csv_sha256_match": True,
            "split_partition_exact": split_partition_exact,
            "barcode_alignment_exact": True,
            "feature_order_exact": True,
            "zero_val_test_label_leakage_protocol": True,
        },
        "preprocessing_boundary_note": boundary_note,
        "peak_statistics": peak_stats,
        "theoretical_ablation_table": ablation_table,
    }

    peak_df.to_csv(output_dir / "peak_train_statistics.csv", index=False)
    save_json_safe(audit_doc, output_dir / "precheck_audit.json")
    plot_precheck_peak_distribution(peak_df, output_dir / "figures" / "precheck_peak_distribution.png")
    md_text = render_precheck_markdown(audit_doc)
    (output_dir / "precheck_summary.md").write_text(md_text, encoding="utf-8")
    return sanitize_for_json(audit_doc), peak_df


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="执行 A2R-E3c 维度消融前置检查与训练集 Peak 统计（无需训练）。")
    p.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    p.add_argument("--rna", type=Path, default=DEFAULT_RNA_PATH)
    p.add_argument("--atac", type=Path, default=DEFAULT_ATAC_PATH)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--global-embed-key", default="X_peakvi")
    p.add_argument("--rna-source", default=None, help="默认沿用 metadata['rna_target_source']，可覆盖为 counts")
    p.add_argument("--batch-key", default=None, help="可选，显式指定 ATAC obs 中的批次列名")
    p.add_argument("--peak-dropout", type=float, default=0.70)
    p.add_argument("--min-bin-peaks", type=int, default=0, help="非零低频组最小 Peak 数，0 表示保持原始 5 组")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main():
    args = parse_args()
    audit_doc, _ = run_precheck(
        baseline_dir=args.baseline_dir,
        rna_path=args.rna,
        atac_path=args.atac,
        output_dir=args.output_dir,
        global_embed_key=args.global_embed_key,
        rna_source_override=args.rna_source,
        peak_dropout=args.peak_dropout,
        batch_key=args.batch_key,
        min_bin_peaks=args.min_bin_peaks,
        seed=args.seed,
    )
    ds = audit_doc["dataset_spec"]
    print(
        f"[Precheck 完成] N={ds['n_cells']:,}, P={ds['n_local_peaks']:,}, G={ds['n_genes']:,}, "
        f"E={ds['n_edges']:,}, Dz={ds['peakvi_dim']}, 基线理论参数={ds['total_params']:,}\n"
        f"报告: {Path(args.output_dir) / 'precheck_summary.md'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
