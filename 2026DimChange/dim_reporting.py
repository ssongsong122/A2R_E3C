"""计划第 7.1 / 7.2 节汇总表（summary.csv）、论文/汇报图表与综合 Markdown 报告生成器。

严格遵守以下原则：
1. summary.csv 独立分列 val_* 与 test_*，绝不在同一列混用；
2. 未运行的指标严格留空或标记 NA，绝不填入预测或虚构结果；
3. 单 seed 结果不绘制伪造误差条且在图注显式标注 single-seed exploratory，多 seed 使用样本标准差 (ddof=1)；
4. 图表标签使用英文确保无中文字体 Linux 服务器无乱码，综合报告 report.md 使用简体中文。
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dim_config import BASELINE_DIMS, PEAK_FREQ_BIN_LABELS, sanitize_for_json, save_json_safe
from dim_metrics import compute_multiseed_ranking_stability, summarize_multiseed_values


def _fmt_num(val: Optional[float], digits: int = 4, pct: bool = False) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "NA"
    return f"{float(val) * 100:.2f}%" if pct else f"{float(val):.{digits}f}"


def _fmt_mean_sd(stat: dict[str, Any], digits: int = 4, pct: bool = False) -> str:
    if stat.get("n", 0) == 0 or stat.get("mean") is None:
        return "NA"
    m = _fmt_num(stat["mean"], digits=digits, pct=pct)
    if stat.get("std") is None:
        return f"{m} (n=1)"
    s = _fmt_num(stat["std"], digits=digits, pct=pct)
    return f"{m} ± {s} (n={stat['n']})"


def collect_run_summary_rows(output_root: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """扫描 output_root/runs/*/ 生成标准 summary.csv（严格区分 val 与 test 列）。"""
    output_root = Path(output_root)
    runs_dir = output_root / "runs"
    rows: list[dict[str, Any]] = []
    full_records: list[dict[str, Any]] = []

    if not runs_dir.is_dir():
        return pd.DataFrame(), []

    for rdir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        res_p = rdir / "resource_metrics.json"
        cfg_p = rdir / "config_snapshot.json"
        val_p = rdir / "val_metrics.json"
        test_p = rdir / "test_metrics.json"
        if not res_p.is_file():
            continue

        res = json.loads(res_p.read_text(encoding="utf-8"))
        cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
        val_m = json.loads(val_p.read_text(encoding="utf-8")) if val_p.is_file() else {}
        test_m = json.loads(test_p.read_text(encoding="utf-8")) if test_p.is_file() else {}

        val_r2 = val_m.get("rna_reconstruction_stage2_y_hat") or {}
        val_r1 = val_m.get("rna_reconstruction_stage1_y_cis") or {}
        val_pg = val_m.get("peak_gene_methods") or {}
        val_del = val_pg.get("exact_local_deletion") or {}
        val_gpc = val_pg.get("gpu_pred_cor") or {}
        val_nat = val_pg.get("native_cis") or {}
        val_gate = val_m.get("gate_diagnostics") or {}

        test_r2 = test_m.get("rna_reconstruction_stage2_y_hat") or {}
        test_pg = test_m.get("peak_gene_methods") or {}
        test_del = test_pg.get("exact_local_deletion") or {}
        test_gpc = test_pg.get("gpu_pred_cor") or {}
        test_nat = test_pg.get("native_cis") or {}

        row = {
            "run_id": res.get("run_id", rdir.name),
            "exp_id": res.get("exp_id", rdir.name),
            "round_tag": res.get("round_tag"),
            "seed": res.get("seed"),
            "d": res.get("d_model"),
            "H": res.get("global_hidden"),
            "r": res.get("d_gate"),
            "dataset_id": res.get("dataset_id"),
            "split_id": res.get("split_id"),
            "checkpoint_id": res.get("checkpoint_id"),
            "stage": "stage2_reused_s1" if res.get("stage1_reused") else "stage1+stage2",
            "stage1_reused": res.get("stage1_reused"),
            "params_total": res.get("params_total"),
            "params_trainable": res.get("params_trainable_stage2"),
            "params_trainable_stage1": res.get("params_trainable_stage1"),
            "params_cis": res.get("params_cis"),
            "params_global": res.get("params_global"),
            "params_gate": res.get("params_gate"),
            "buffer_elements": res.get("buffer_elements"),
            "best_epoch": res.get("best_s2_epoch"),
            "best_s1_epoch": res.get("best_s1_epoch"),
            # 验证集指标（严格独立列）
            "val_primary_method": val_m.get("primary_top30_method"),
            "val_top30": val_m.get("primary_top30"),
            "val_del_top10": val_del.get("top10_macro_precision"),
            "val_del_top20": val_del.get("top20_macro_precision"),
            "val_del_top30": val_del.get("top30_macro_precision"),
            "val_del_ref_micro": val_del.get("ref_micro_precision"),
            "val_del_ref_macro": val_del.get("ref_macro_precision"),
            "val_gpc_top30": val_gpc.get("top30_macro_precision"),
            "val_gpc_ref_micro": val_gpc.get("ref_micro_precision"),
            "val_nat_top30": val_nat.get("top30_macro_precision"),
            "val_nat_ref_micro": val_nat.get("ref_micro_precision"),
            "mean_gene_pearson": val_r2.get("mean_gene_pearson"),
            "mean_cell_pearson": val_r2.get("mean_cell_pearson"),
            "val_s1_gene_pearson": val_r1.get("mean_gene_pearson"),
            "val_s1_cell_pearson": val_r1.get("mean_cell_pearson"),
            "val_cis_rank_proxy": val_m.get("best_s1_val_cis_rank_proxy"),
            "recon_metric_name": val_m.get("recon_metric_name"),
            "recon_metric_value": val_m.get("recon_metric_value"),
            "val_mae": val_r2.get("mae"),
            "val_mse": val_r2.get("mse"),
            "val_smooth_l1": val_r2.get("smooth_l1"),
            "val_gate_mean": val_gate.get("mean"),
            "val_gate_std": val_gate.get("std"),
            "val_gate_sat_tanh95": val_gate.get("sat_tanh95_fraction"),
            # 测试集指标（仅冻结测试后才填充，否则留空）
            "test_evaluated": bool(test_p.is_file()),
            "test_top30": test_m.get("primary_top30"),
            "test_del_top30": test_del.get("top30_macro_precision"),
            "test_del_ref_micro": test_del.get("ref_micro_precision"),
            "test_gpc_top30": test_gpc.get("top30_macro_precision"),
            "test_gpc_ref_micro": test_gpc.get("ref_micro_precision"),
            "test_nat_top30": test_nat.get("top30_macro_precision"),
            "test_mean_gene_pearson": test_r2.get("mean_gene_pearson"),
            "test_mean_cell_pearson": test_r2.get("mean_cell_pearson"),
            "test_mae": test_r2.get("mae"),
            "test_mse": test_r2.get("mse"),
            # 资源统计（严格区分真实 Stage 1 耗时与复用来源耗时，绝不把复用记为 0 秒加速）
            "wall_time": res.get("total_run_wall_time_seconds"),
            "stage1_wall_time": (None if res.get("stage1_reused") else res.get("stage1_wall_time_seconds")),
            "stage1_origin_wall_time": res.get("stage1_origin_wall_time_seconds"),
            "stage2_wall_time": res.get("stage2_wall_time_seconds"),
            "epoch_time": res.get("stage2_epoch_time_seconds"),
            "stage1_epoch_time": res.get("stage1_epoch_time_seconds"),
            "peak_gpu_memory": res.get("peak_gpu_memory_mb"),
            "stage1_peak_gpu_memory": res.get("stage1_peak_gpu_memory_mb"),
            "stage2_peak_gpu_memory": res.get("stage2_peak_gpu_memory_mb"),
            "gpu_name": res.get("gpu_name"),
            "status": res.get("status"),
            "failure_reason": res.get("failure_reason"),
        }
        rows.append(row)
        full_records.append({
            "run_dir": rdir,
            "row": row,
            "resource": res,
            "config": cfg,
            "val_metrics": val_m,
            "test_metrics": test_m,
        })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(["d", "H", "r", "seed"], ascending=[False, False, False, True]).reset_index(drop=True)
    return df, full_records


def _plot_curve_panel(ax, sub_df: pd.DataFrame, x_col: str, y_col: str, baseline_x: int, title: str, xlabel: str, ylabel: str):
    if len(sub_df) == 0:
        ax.set_title(f"{title} (No data)", fontsize=9.5)
        ax.axis("off")
        return

    xs = sorted(sub_df[x_col].dropna().unique().tolist())
    means, stds, ns = [], [], []
    for xv in xs:
        vals = pd.to_numeric(sub_df.loc[sub_df[x_col] == xv, y_col], errors="coerce").dropna().tolist()
        st = summarize_multiseed_values(vals)
        means.append(st["mean"] if st["mean"] is not None else np.nan)
        stds.append(st["std"] if st["std"] is not None else np.nan)
        ns.append(st["n"])

    pos = np.arange(len(xs))
    # 先画连接折线，再严格区分多 seed（画误差棒）与单 seed（空心点，绝不画 yerr=0）
    ax.plot(pos, means, linestyle="-", linewidth=1.8, color="#2B6CB0", alpha=0.8)
    multi_idx = [i for i, s in enumerate(stds) if np.isfinite(s)]
    single_idx = [i for i, (m, s) in enumerate(zip(means, stds)) if np.isfinite(m) and not np.isfinite(s)]
    if multi_idx:
        ax.errorbar(
            [pos[i] for i in multi_idx],
            [means[i] for i in multi_idx],
            yerr=[stds[i] for i in multi_idx],
            fmt="o", markersize=6.5, capsize=4, color="#2B6CB0", label="Mean ± SD (n≥2)",
        )
    if single_idx:
        ax.scatter(
            [pos[i] for i in single_idx],
            [means[i] for i in single_idx],
            facecolors="white", edgecolors="#2B6CB0", linewidths=1.8, s=48, zorder=4,
            label="Single-seed (exploratory, no SD)",
        )

    if baseline_x in xs:
        b_idx = xs.index(baseline_x)
        b_val = means[b_idx]
        ax.scatter([b_idx], [b_val], color="#E53E3E", s=75, zorder=5, label=f"Control ({x_col}={baseline_x})")
        if np.isfinite(b_val):
            ax.axhline(b_val, color="#E53E3E", linestyle="--", linewidth=1.0, alpha=0.6)
            ax.axhline(b_val - 0.01, color="#DD6B20", linestyle=":", linewidth=1.0, alpha=0.7, label="-1pp gate")

    for i, (yv, n_cnt) in enumerate(zip(means, ns)):
        if np.isfinite(yv):
            ax.annotate(f"{yv:.4f}\n(n={n_cnt})", (i, yv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5)

    ax.set_xticks(pos)
    ax.set_xticklabels([str(int(v)) for v in xs], fontsize=9)
    ax.set_title(title, fontsize=9.8, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(fontsize=7.5, frameon=False, loc="best")


def generate_figures(
    summary_df: pd.DataFrame,
    full_records: list[dict[str, Any]],
    manifest: dict[str, Any],
    figures_dir: Path,
    stability_results: dict[str, Any],
) -> list[Path]:
    """生成计划第 7.2 节规定的 4 张汇报图表。"""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    ok_df = summary_df.loc[summary_df["status"] == "complete"].copy() if len(summary_df) > 0 else pd.DataFrame()
    if len(ok_df) == 0:
        return written

    d_star = manifest.get("selected_d_star", BASELINE_DIMS[0])
    h_star = manifest.get("selected_h_star", BASELINE_DIMS[1])
    r_star = manifest.get("selected_r_star", BASELINE_DIMS[2])

    # 1. 三张维度敏感性折线图（d / H / r vs Val Top-30）
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=180)
    df_r1 = ok_df.loc[(ok_df["H"] == 256) & (ok_df["r"] == 16)]
    df_r2 = ok_df.loc[(ok_df["d"] == d_star) & (ok_df["r"] == 16)]
    df_r3 = ok_df.loc[(ok_df["d"] == d_star) & (ok_df["H"] == h_star)]

    _plot_curve_panel(axes[0], df_r1, "d", "val_top30", 64, "A. Embedding Dim d (fixed H=256, r=16)", "Embedding dim d", "Val Peak-Gene Top-30")
    _plot_curve_panel(axes[1], df_r2, "H", "val_top30", 256, f"B. Global Hidden H (fixed d={d_star}, r=16)", "Global hidden H", "Val Peak-Gene Top-30")
    _plot_curve_panel(axes[2], df_r3, "r", "val_top30", 16, f"C. Gate Rank r (fixed d={d_star}, H={h_star})", "Context gate rank r", "Val Peak-Gene Top-30")
    fig.tight_layout()
    p1 = figures_dir / "fig1_dim_sensitivity_val_top30.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    written.append(p1)

    # 2. RNA 重构指标对比图（mean_gene_pearson & mean_cell_pearson）
    agg_cfg = (
        ok_df.groupby(["d", "H", "r"], as_index=False)
        .agg(
            params_total=("params_total", "first"),
            val_top30_mean=("val_top30", "mean"),
            gp_mean=("mean_gene_pearson", "mean"),
            cp_mean=("mean_cell_pearson", "mean"),
            s1_time=("stage1_wall_time", "mean"),
            s2_time=("stage2_wall_time", "mean"),
            peak_mem=("peak_gpu_memory", "mean"),
            n_seeds=("seed", "nunique"),
            s1_reused=("stage1_reused", "any"),
        )
        .sort_values("params_total", ascending=False)
        .reset_index(drop=True)
    )
    cfg_labels = [f"d{int(r.d)}_H{int(r.H)}_r{int(r.r)}\n(n={int(r.n_seeds)})" for r in agg_cfg.itertuples()]
    base_mask = (agg_cfg["d"] == BASELINE_DIMS[0]) & (agg_cfg["H"] == BASELINE_DIMS[1]) & (agg_cfg["r"] == BASELINE_DIMS[2])

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=180)
    x = np.arange(len(agg_cfg))
    for ax, col, title, color in (
        (axes[0], "gp_mean", "A. Val Mean Gene Pearson r", "#3182CE"),
        (axes[1], "cp_mean", "B. Val Mean Cell Pearson r", "#38A169"),
    ):
        vals = agg_cfg[col].to_numpy(dtype=np.float64)
        ax.bar(x, vals, color=color, alpha=0.88)
        if base_mask.any():
            b_val = float(agg_cfg.loc[base_mask, col].iloc[0])
            ax.axhline(b_val, color="#E53E3E", linestyle="--", linewidth=1.2, label=f"Baseline={b_val:.4f}")
            ax.axhline(b_val - 0.01, color="#DD6B20", linestyle=":", linewidth=1.2, label="-0.01 gate")
            ax.legend(fontsize=8, frameon=False)
        ax.set_xticks(x)
        ax.set_xticklabels(cfg_labels, rotation=28, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    p2 = figures_dir / "fig2_rna_reconstruction.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    written.append(p2)

    # 3. 参数量、Stage 1/2 耗时与峰值显存对比图
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=180)
    axes[0].bar(x, agg_cfg["params_total"].to_numpy(dtype=np.float64) / 1e6, color="#4C78A8", alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cfg_labels, rotation=28, ha="right", fontsize=7.5)
    axes[0].set_ylabel("Total Parameters (M)")
    axes[0].set_title("A. Total Parameters", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")

    s1_t = agg_cfg["s1_time"].to_numpy(dtype=np.float64)
    s2_t = agg_cfg["s2_time"].fillna(0.0).to_numpy(dtype=np.float64)
    s1_plot = np.where(np.isfinite(s1_t), s1_t, 0.0)
    axes[1].bar(x, s1_plot, label="Stage 1 (full train only)", color="#F58518", alpha=0.9)
    axes[1].bar(x, s2_t, bottom=s1_plot, label="Stage 2", color="#54A24B", alpha=0.9)
    for i, (v1, v2) in enumerate(zip(s1_t, s2_t)):
        if not np.isfinite(v1):
            axes[1].text(i, v2, "S1 reused", ha="center", va="bottom", fontsize=6.5, color="#B7791F")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cfg_labels, rotation=28, ha="right", fontsize=7.5)
    axes[1].set_ylabel("Wall Time (s)")
    axes[1].set_title("B. Stage 1 / Stage 2 Wall Time", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=7.5, frameon=False)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")

    mem_v = agg_cfg["peak_mem"].fillna(0.0).to_numpy(dtype=np.float64)
    axes[2].bar(x, mem_v, color="#B279A2", alpha=0.9)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(cfg_labels, rotation=28, ha="right", fontsize=7.5)
    axes[2].set_ylabel("Peak GPU Memory (MB)")
    axes[2].set_title("C. Peak GPU Memory (0 if CPU)", fontsize=10, fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    p3 = figures_dir / "fig3_resource_tradeoff.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    written.append(p3)

    # 4. 检出率分层结果 + 多 seed 排名稳定性
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)
    # Panel A: 对比基线与最终候选（若存在）在各检出率分组上的全局 Top-30 召回
    target_cfgs = [BASELINE_DIMS]
    cand_tuple = (d_star, h_star, r_star)
    if cand_tuple != BASELINE_DIMS:
        target_cfgs.append(cand_tuple)

    plotted_strat = False
    for ci, dims in enumerate(target_cfgs):
        matched = [
            rec for rec in full_records
            if rec["row"].get("status") == "complete"
            and (rec["row"].get("d"), rec["row"].get("H"), rec["row"].get("r")) == dims
        ]
        if not matched:
            continue
        prim_m = matched[0]["val_metrics"].get("primary_top30_method", "exact_local_deletion")
        # 跨同配置的全部完成种子对分层召回率求均值与标准差，不偏挑单个种子
        bin_vals: dict[str, list[float]] = {}
        bin_edges: dict[str, int] = {}
        b_order: list[str] = []
        for rec in matched:
            s_list = (rec["val_metrics"].get("stratified_by_peak_freq_bin") or {}).get(prim_m) or []
            for s in s_list:
                bn = str(s["freq_bin"])
                if bn not in bin_vals:
                    bin_vals[bn] = []
                    b_order.append(bn)
                bin_edges[bn] = int(s["n_edges"])
                if s.get("global_topk_recall_in_bin") is not None:
                    bin_vals[bn].append(float(s["global_topk_recall_in_bin"]))
        if not b_order:
            continue
        plotted_strat = True
        recalls = [float(np.mean(bin_vals[b])) if bin_vals[b] else 0.0 for b in b_order]
        stds_b = [float(np.std(bin_vals[b], ddof=1)) if len(bin_vals[b]) > 1 else 0.0 for b in b_order]
        has_sd = any(len(bin_vals[b]) > 1 for b in b_order)
        edge_cnts = [bin_edges[b] for b in b_order]
        bx = np.arange(len(b_order))
        w = 0.35
        offset = (ci - (len(target_cfgs) - 1) / 2.0) * w
        lbl = f"d{dims[0]}_H{dims[1]}_r{dims[2]} (n={len(matched)})"
        axes[0].bar(bx + offset, recalls, yerr=(stds_b if has_sd else None), capsize=(3 if has_sd else 0), width=w, label=lbl, alpha=0.88)
        if ci == 0:
            axes[0].set_xticks(bx)
            axes[0].set_xticklabels([f"{b}\n(E={e:,})" for b, e in zip(b_order, edge_cnts)], fontsize=7.5)
    if plotted_strat:
        axes[0].set_ylabel("Global Top-30 Recall in Freq Bin")
        axes[0].set_title("A. Peak Frequency Stratified Performance", fontsize=10, fontweight="bold")
        axes[0].set_ylim(0.0, 1.05)
        axes[0].legend(fontsize=8, frameon=False)
        axes[0].grid(axis="y", alpha=0.25, linestyle="--")
    else:
        axes[0].set_title("A. Stratified Performance (N/A)", fontsize=10)
        axes[0].axis("off")

    # Panel B: 多 seed Top-30 Jaccard 与 Spearman 排序稳定性
    if stability_results:
        st_labels = list(stability_results.keys())
        jac_vals = [stability_results[k].get("top30_jaccard_mean") or 0.0 for k in st_labels]
        sp_vals = [stability_results[k].get("gene_rank_spearman_mean") or 0.0 for k in st_labels]
        sx = np.arange(len(st_labels))
        axes[1].bar(sx - 0.18, jac_vals, width=0.34, label="Top-30 Jaccard", color="#4C78A8")
        axes[1].bar(sx + 0.18, sp_vals, width=0.34, label="Full Rank Spearman", color="#F58518")
        axes[1].set_xticks(sx)
        axes[1].set_xticklabels(st_labels, rotation=15, ha="right", fontsize=8.5)
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_ylabel("Cross-Seed Stability")
        axes[1].set_title("B. Multi-Seed Ranking Stability", fontsize=10, fontweight="bold")
        axes[1].legend(fontsize=8, frameon=False)
        axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    else:
        axes[1].set_title("B. Multi-Seed Stability (Single-Seed Only)", fontsize=10)
        axes[1].axis("off")

    fig.tight_layout()
    p4 = figures_dir / "fig4_stratified_and_stability.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    written.append(p4)
    return written


def compute_all_multiseed_stability(
    output_root: Path,
    summary_df: pd.DataFrame,
    *,
    score_col: str = "exact_local_deletion",
) -> dict[str, Any]:
    """对存在 >=2 个完成种子的每个 (d, H, r) 配置自动计算跨 seed 排序稳定性。"""
    results: dict[str, Any] = {}
    if len(summary_df) == 0:
        return results
    ok_df = summary_df.loc[summary_df["status"] == "complete"]
    for (d, h, r), grp in ok_df.groupby(["d", "H", "r"]):
        if grp["seed"].nunique() < 2:
            continue
        dfs_by_seed: dict[int, pd.DataFrame] = {}
        for row in grp.itertuples():
            rank_p = Path(output_root) / "runs" / str(row.run_id) / "val_peak_gene_ranking.csv"
            if rank_p.is_file():
                dfs_by_seed[int(row.seed)] = pd.read_csv(rank_p)
        if len(dfs_by_seed) >= 2:
            key = f"d{int(d)}_h{int(h)}_r{int(r)}"
            results[key] = compute_multiseed_ranking_stability(dfs_by_seed, score_col=score_col)
    return results


def build_summary_and_report(
    output_root: Path,
    manifest: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """从 output_root 汇总全部结果，写出 summary.csv、stability_summary.json、全部图表与 report.md。"""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        mp = output_root / "plan_or_manifest.json"
        manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}

    summary_df, full_records = collect_run_summary_rows(output_root)
    summary_csv = output_root / "summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    primary_method = "exact_local_deletion"
    if len(summary_df) > 0 and summary_df["val_primary_method"].dropna().size > 0:
        primary_method = str(summary_df["val_primary_method"].dropna().iloc[0])
    score_col_map = {
        "exact_local_deletion": "exact_local_deletion",
        "gpu_pred_cor": "gpu_pred_cor_score",
        "native_cis": "native_cis_score",
    }
    stab_col = score_col_map.get(primary_method, "exact_local_deletion")
    stability_results = compute_all_multiseed_stability(output_root, summary_df, score_col=stab_col)
    save_json_safe(stability_results, output_root / "multiseed_stability.json")

    fig_paths = generate_figures(summary_df, full_records, manifest, output_root / "figures", stability_results)

    # 渲染综合中文汇报 report.md
    ok_df = summary_df.loc[summary_df["status"] == "complete"] if len(summary_df) > 0 else pd.DataFrame()
    failed_df = summary_df.loc[summary_df["status"] != "complete"] if len(summary_df) > 0 else pd.DataFrame()

    d_star = manifest.get("selected_d_star", BASELINE_DIMS[0])
    h_star = manifest.get("selected_h_star", BASELINE_DIMS[1])
    r_star = manifest.get("selected_r_star", BASELINE_DIMS[2])

    lines = [
        "# A2R-E3c 维度消融实验综合报告（2026DimChange）",
        "",
        f"- **报告生成时间（UTC）**：`{datetime.now(timezone.utc).isoformat()}`",
        f"- **已完成运行数**：`{len(ok_df)}` | **失败/未完成运行数**：`{len(failed_df)}`",
        f"- **主 Peak-Gene 评价口径**：`{primary_method}`（Top-30 宏平均，同步记录 Top-10/20/30、Ref Micro/Macro 与 `gpu_pred_cor` / `native_cis`）",
        f"- **当前验证集选出配置**：`d*={d_star}, H*={h_star}, r*={r_star}`（原基线：`d=64, H=256, r=16`）",
        "",
        "## 一、原模型与最终候选模型总表（Mean ± 样本 SD，未运行标记 NA）",
        "",
        "| 配置 (d/H/r) | 参数量 | 相对基线节省 | Val Top-30 | Val Gene r | Val Cell r | Val MAE | Test Top-30 | Test Gene r | Test Cell r | Stage 1 耗时(s) | Stage 2 耗时(s) |",
        "|---|---:|---:|---|---|---|---|---|---|---|---|---|",
    ]

    compare_configs = [BASELINE_DIMS]
    if (d_star, h_star, r_star) != BASELINE_DIMS:
        compare_configs.append((d_star, h_star, r_star))

    base_params = None
    if len(ok_df) > 0:
        bm = ok_df.loc[(ok_df["d"] == BASELINE_DIMS[0]) & (ok_df["H"] == BASELINE_DIMS[1]) & (ok_df["r"] == BASELINE_DIMS[2])]
        if len(bm) > 0:
            base_params = int(bm["params_total"].iloc[0])

    for dims in compare_configs:
        sub = ok_df.loc[(ok_df["d"] == dims[0]) & (ok_df["H"] == dims[1]) & (ok_df["r"] == dims[2])] if len(ok_df) > 0 else pd.DataFrame()
        if len(sub) == 0:
            lines.append(f"| `d{dims[0]}/H{dims[1]}/r{dims[2]}` | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA |")
            continue
        p_tot = int(sub["params_total"].iloc[0])
        save_str = f"{(base_params - p_tot) / base_params * 100:.2f}%" if base_params else "NA"
        v_top = _fmt_mean_sd(summarize_multiseed_values(sub["val_top30"].tolist()), pct=True)
        v_gp = _fmt_mean_sd(summarize_multiseed_values(sub["mean_gene_pearson"].tolist()))
        v_cp = _fmt_mean_sd(summarize_multiseed_values(sub["mean_cell_pearson"].tolist()))
        v_mae = _fmt_mean_sd(summarize_multiseed_values(sub["val_mae"].tolist()))
        t_top = _fmt_mean_sd(summarize_multiseed_values(sub["test_top30"].tolist()), pct=True)
        t_gp = _fmt_mean_sd(summarize_multiseed_values(sub["test_mean_gene_pearson"].tolist()))
        t_cp = _fmt_mean_sd(summarize_multiseed_values(sub["test_mean_cell_pearson"].tolist()))
        s1_t = _fmt_mean_sd(summarize_multiseed_values(sub["stage1_wall_time"].tolist()), digits=1)
        s2_t = _fmt_mean_sd(summarize_multiseed_values(sub["stage2_wall_time"].tolist()), digits=1)
        lines.append(
            f"| `d{dims[0]}/H{dims[1]}/r{dims[2]}` | {p_tot:,} | {save_str} | {v_top} | {v_gp} | {v_cp} | {v_mae} | {t_top} | {t_gp} | {t_cp} | {s1_t} | {s2_t} |"
        )

    lines.extend([
        "",
        "## 二、全部运行明细（严格区分 Val 与 Test）",
        "",
        "| Run ID | Round | d/H/r | Seed | 参数量 | Stage1复用 | Val Top-30 | Val Gene r | Val Cell r | Val MAE | Test Top-30 | 状态 |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ])
    for row in summary_df.itertuples():
        lines.append(
            f"| `{row.run_id}` | {row.round_tag} | `{row.d}/{row.H}/{row.r}` | {row.seed} | "
            f"{int(row.params_total):,} | {row.stage1_reused} | {_fmt_num(row.val_top30, pct=True)} | "
            f"{_fmt_num(row.mean_gene_pearson)} | {_fmt_num(row.mean_cell_pearson)} | {_fmt_num(row.val_mae)} | "
            f"{_fmt_num(row.test_top30, pct=True)} | `{row.status}` |"
        )

    if len(failed_df) > 0:
        lines.extend(["", "### 失败/异常运行如实记录", ""])
        for row in failed_df.itertuples():
            lines.append(f"- `{row.run_id}` (`{row.status}`): `{row.failure_reason}`")

    lines.extend(["", "## 三、多随机种子排名稳定性（Top-K Jaccard 与全候选 Spearman）", ""])
    if stability_results:
        lines.extend([
            "| 配置 | 种子数 | Top-10 Jaccard | Top-20 Jaccard | Top-30 Jaccard | 基因内全排序 Spearman |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for k, st in stability_results.items():
            lines.append(
                f"| `{k}` | {st['n_seeds']} | {_fmt_num(st.get('top10_jaccard_mean'))} | "
                f"{_fmt_num(st.get('top20_jaccard_mean'))} | {_fmt_num(st.get('top30_jaccard_mean'))} | "
                f"{_fmt_num(st.get('gene_rank_spearman_mean'))} |"
            )
    else:
        lines.append("- 当前尚无 >=2 个配对种子的配置完成，单 seed 初筛结果不给出伪造标准差或稳定性结论。")

    lines.extend([
        "",
        "## 四、科学边界、局限与待验证说明",
        "",
        "1. **分阶段条件搜索局限**：本计划采用 `d -> H -> r` 顺序条件搜索，仅定位条件较优配置，不等同于三维联合网格全局最优；各轮次始终以原模型 `(64,256,16)` 为最终守门基线防止容忍度叠加。",
        "2. **复用 Stage 1 计时边界**：Round 2 / Round 3 复用已训好的 Stage 1 checkpoint 仅用于对照节省实验算力，报告已将 `stage1_wall_time` 与 `stage2_wall_time` 分列，不将复用误报为新架构训练加速。",
        "3. **统计参考性质**：Peak-Gene 指标衡量的是与统计相关性参考（如 SnapATAC2）的一致性，不直接等同于生物因果调控真值。",
        "4. **汇报图表产物**：" + (", ".join(f"`figures/{p.name}`" for p in fig_paths) if fig_paths else "暂无"),
        "",
    ])

    report_path = output_root / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return sanitize_for_json({
        "summary_csv": str(summary_csv),
        "report_md": str(report_path),
        "figures": [str(p) for p in fig_paths],
        "n_complete": int(len(ok_df)),
        "n_failed": int(len(failed_df)),
        "stability_configs": list(stability_results.keys()),
    })
