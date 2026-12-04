#!/usr/bin/env python
"""零重训执行 SnapATAC2 有效 peak 过滤（全局 BH-FDR + |ρ| 阈值）与逐基因动态 K_g 评测。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

import export_peak_gene_tables as epg


METHOD_COLS = [
    ("real_rna_ceiling (val->test)", "val_abs_true_cor_score"),
    ("native_cis_score", "native_cis_score"),
    ("exact_local_deletion", "exact_local_deletion"),
    ("gpu_pred_cor_score", "gpu_pred_cor_score"),
]


def compute_spearman_p_and_bh_fdr(cor_scores: np.ndarray, valid_mask: np.ndarray, n_cells: int):
    """对全部有效候选取双侧 t 检验 p 值并计算全局 Benjamini-Hochberg FDR。"""
    if n_cells <= 2:
        raise ValueError(f"n_cells 必须大于 2 才能计算显著性检验，当前为 {n_cells}")
    m_total = len(cor_scores)
    p_vals = np.full(m_total, np.nan, dtype=np.float64)
    q_vals = np.full(m_total, np.nan, dtype=np.float64)

    idx = np.flatnonzero(valid_mask & np.isfinite(cor_scores))
    M = len(idx)
    if M == 0:
        return p_vals, q_vals

    r_abs = np.clip(np.abs(cor_scores[idx].astype(np.float64)), 0.0, 1.0 - 1e-15)
    t_stat = r_abs * np.sqrt((float(n_cells) - 2.0) / np.maximum(1.0 - r_abs * r_abs, 1e-30))
    p_sub = 2.0 * student_t.sf(t_stat, df=int(n_cells) - 2)
    p_sub = np.clip(p_sub, 0.0, 1.0)

    order = np.argsort(p_sub, kind="mergesort")
    ranks = np.arange(1, M + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate((p_sub[order] * float(M) / ranks)[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_sub = np.empty(M, dtype=np.float64)
    q_sub[order] = q_sorted

    p_vals[idx] = p_sub
    q_vals[idx] = q_sub
    return p_vals, q_vals


def _binary_auroc_auprc(scores: np.ndarray, y_true: np.ndarray):
    """纯 NumPy/SciPy 精确计算二分类 AUROC 与 AUPRC（无 sklearn 依赖）。"""
    y = np.asarray(y_true, dtype=bool)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan, np.nan

    raw = np.asarray(scores, dtype=np.float64)
    fin = np.isfinite(raw)
    if not fin.any():
        return np.nan, np.nan
    min_fin = float(np.min(raw[fin]))
    vals = np.where(fin, raw, min_fin - 1.0)

    # AUROC: Mann-Whitney U 统计量（average rank 精确处理 ties）
    r = rankdata(vals, method="average")
    auroc = float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    # AUPRC (Average Precision): 按唯一阈值合并相同得分，确保与行序无关（对齐 sklearn average_precision_score，修复 N03）
    order = np.argsort(-vals, kind="mergesort")
    vals_sorted = vals[order]
    y_sorted = y[order].astype(np.float64)
    distinct_mask = np.r_[np.diff(vals_sorted) != 0.0, True]
    tps = np.cumsum(y_sorted)[distinct_mask]
    ranks_distinct = np.nonzero(distinct_mask)[0].astype(np.float64) + 1.0
    precisions = tps / ranks_distinct
    recalls = tps / float(n_pos)
    recall_deltas = np.diff(np.r_[0.0, recalls])
    auprc = float(np.sum(recall_deltas * precisions))
    return auroc, auprc


def _rng_for(seed: int, *parts):
    joined = "|".join(str(x) for x in parts)
    digest = hashlib.sha256(f"{seed}:{joined}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _format_thr_tag(val: float) -> str:
    return f"{val:.2f}".replace(".", "")


def run_filtered_eval(
    run_dir: Optional[Path] = None,
    rna_path: Optional[Path] = epg.DEFAULT_RNA_PATH,
    fdr_threshold: float = 0.05,
    thresholds: list[float] | None = None,
    max_k: Optional[int] = None,
    n_cells_override: Optional[int] = None,
    out_dir: Optional[Path] = None,
    bootstrap_repeats: int = 1000,
    seed: int = 42,
):
    if thresholds is None:
        thresholds = [0.05, 0.08, 0.10, 0.15, 0.20]
    thresholds = sorted({float(x) for x in thresholds})

    resolved_run = epg.resolve_run_dir(run_dir)
    ranking_path = resolved_run / "peak_gene_ranking_E3_test.csv"
    if not ranking_path.is_file():
        raise FileNotFoundError(f"缺少排序结果文件: {ranking_path}")

    summary_path = resolved_run / "training_summary.json"
    summary_json = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    n_cells = n_cells_override or summary_json.get("test_reconstruction", {}).get("n_cells")
    if n_cells is None:
        raise ValueError("无法从 training_summary.json 读取 n_cells，请通过 --n-cells 显式传入。")
    n_cells = int(n_cells)

    df = pd.read_csv(ranking_path, dtype={"gene": str, "peak": str, "true_cor_status": str}, keep_default_na=False)
    df["true_cor_score"] = pd.to_numeric(df["true_cor_score"], errors="coerce")
    df["abs_true_cor_score"] = np.where(
        df["true_cor_status"].eq("ok") & np.isfinite(df["true_cor_score"]),
        np.abs(df["true_cor_score"].to_numpy(dtype=np.float64)),
        np.nan,
    )
    valid_mask = df["true_cor_status"].eq("ok").to_numpy() & np.isfinite(df["true_cor_score"].to_numpy(dtype=np.float64))
    p_vals, q_vals = compute_spearman_p_and_bh_fdr(df["true_cor_score"].to_numpy(dtype=np.float64), valid_mask, n_cells)
    df["snap_p_value"] = p_vals
    df["snap_bh_fdr"] = q_vals

    genes = list(dict.fromkeys(df["gene"].tolist()))
    symbol_map = epg.load_gene_symbol_map(rna_path, genes)
    df["gene_symbol"] = df["gene"].map(symbol_map)

    available_methods = [(name, col) for name, col in METHOD_COLS if col in df.columns]
    for _, col in available_methods:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    dest = Path(out_dir) if out_dir is not None else (resolved_run / "filtered_dynamic_k")
    dest.mkdir(parents=True, exist_ok=True)

    # 预先按基因切分索引，避免 5 档阈值下重复 pandas groupby 开销
    gene_groups = [(g, symbol_map.get(g, ""), grp) for g, grp in df.groupby("gene", sort=False)]
    primary_tau = 0.10 if any(abs(t - 0.10) < 1e-9 for t in thresholds) else thresholds[len(thresholds) // 2]

    multi_summary_rows = []
    primary_side_df = None
    primary_detail_df = None

    for tau in thresholds:
        tag = _format_thr_tag(tau)
        per_gene_side = []
        gene_level_peak_rows = []
        gene_peak_detail_frames = []
        per_method_records = {m_name: [] for m_name, _ in available_methods}
        per_method_all_genes = {m_name: [] for m_name, _ in available_methods}
        primary_edge_frames = []

        for gene, sym, grp in gene_groups:
            v_mask = grp["true_cor_status"].eq("ok").to_numpy() & np.isfinite(grp["true_cor_score"].to_numpy(dtype=np.float64))
            valid_df = grp.loc[v_mask].copy()
            n_cand = len(grp)
            n_valid = len(valid_df)

            if n_valid > 0:
                eff_mask = (valid_df["snap_bh_fdr"].to_numpy(dtype=np.float64) < fdr_threshold) & (
                    valid_df["abs_true_cor_score"].to_numpy(dtype=np.float64) >= tau - 1e-12
                )
                eff_df = valid_df.loc[eff_mask].sort_values(["abs_true_cor_score", "peak"], ascending=[False, True], kind="stable")
                n_eff_raw = len(eff_df)
                if max_k is not None and n_eff_raw > max_k:
                    eff_df = eff_df.iloc[:max_k]
                k_g = len(eff_df)
            else:
                n_eff_raw = 0
                k_g = 0
                eff_df = valid_df.iloc[:0]

            if k_g == 0:
                for m_name, _ in available_methods:
                    per_method_all_genes[m_name].append(
                        {
                            "gene": gene, "gene_symbol": sym, "n_candidate_peaks": n_cand,
                            "n_valid_cor_scores": n_valid, "k_effective_peaks": 0,
                            "hits": np.nan, "dynamic_k_accuracy": np.nan, "dynamic_k_accuracy_percent": np.nan,
                            "random_expected_percent": np.nan, "fold_enrichment": np.nan,
                            "auroc": np.nan, "auprc": np.nan, "status": "no_effective_peaks",
                        }
                    )
                continue

            ref_peaks = set(eff_df["peak"])
            ref_peaks_ordered = eff_df["peak"].tolist()
            y_bin = valid_df["peak"].isin(ref_peaks).to_numpy()
            rand_exp = k_g / n_valid
            tie_perm = _rng_for(seed, gene, "dyn_tie").permutation(n_valid)

            side_rec = {
                "gene": gene,
                "gene_symbol": sym,
                "n_candidate_peaks": n_cand,
                "n_valid_cor_scores": n_valid,
                "n_filtered_raw": n_eff_raw,
                "k_effective_peaks": k_g,
                "random_expected_percent": rand_exp * 100.0,
            }

            edge_method_hits = {}
            edge_method_ranks = {}
            method_chosen_ordered = {}
            method_chosen_sets = {}
            method_ranks_valid = {}
            method_stats = {}

            for m_name, col in available_methods:
                scores = valid_df[col].to_numpy(dtype=np.float64)
                s_fin = np.isfinite(scores)
                ord_df = pd.DataFrame(
                    {
                        "peak": valid_df["peak"].to_numpy(),
                        "s_fin": s_fin,
                        "s_val": np.where(s_fin, scores, -np.inf),
                        "tie": tie_perm,
                    },
                    index=valid_df.index,
                ).sort_values(["s_fin", "s_val", "tie", "peak"], ascending=[False, False, True, True], kind="stable")

                chosen_ordered = ord_df.loc[ord_df["s_fin"]].head(k_g)["peak"].tolist()
                chosen_peaks = set(chosen_ordered)
                hits = int(len(chosen_peaks & ref_peaks))
                acc = hits / k_g
                fold = acc / rand_exp if rand_exp > 0 else np.nan
                auroc, auprc = _binary_auroc_auprc(scores, y_bin)

                m_key = m_name.split(" ")[0]
                rank_s = pd.Series(np.where(s_fin, scores, np.nan), index=valid_df.index).rank(ascending=False, method="min")
                method_chosen_ordered[m_key] = chosen_ordered
                method_chosen_sets[m_key] = chosen_peaks
                method_ranks_valid[m_key] = rank_s
                method_stats[m_key] = (hits, acc * 100.0)

                side_rec[f"{m_key}_hits"] = hits
                side_rec[f"{m_key}_acc_percent"] = acc * 100.0
                side_rec[f"{m_key}_fold"] = fold
                side_rec[f"{m_key}_auroc"] = auroc
                side_rec[f"{m_key}_auprc"] = auprc

                rec = {
                    "gene": gene, "gene_symbol": sym, "n_candidate_peaks": n_cand,
                    "n_valid_cor_scores": n_valid, "k_effective_peaks": k_g,
                    "hits": hits, "dynamic_k_accuracy": acc, "dynamic_k_accuracy_percent": acc * 100.0,
                    "random_expected_percent": rand_exp * 100.0, "fold_enrichment": fold,
                    "auroc": auroc, "auprc": auprc, "status": "ok",
                }
                per_method_records[m_name].append(rec)
                per_method_all_genes[m_name].append(rec)

                if abs(tau - primary_tau) < 1e-9:
                    edge_method_ranks[m_key] = rank_s.loc[eff_df.index].to_numpy()
                    edge_method_hits[m_key] = eff_df["peak"].isin(chosen_peaks).to_numpy()

            per_gene_side.append(side_rec)

            # 表 A：逐基因汇总（含过滤后的 SnapATAC2 peak 列表、模型选中 peak 列表、重合列表与准确率%）
            nat_hits, nat_acc = method_stats.get("native_cis_score", (np.nan, np.nan))
            gpu_hits, gpu_acc = method_stats.get("gpu_pred_cor_score", (np.nan, np.nan))
            del_hits, del_acc = method_stats.get("exact_local_deletion", (np.nan, np.nan))
            nat_sel = method_chosen_ordered.get("native_cis_score", [])
            gpu_sel = method_chosen_ordered.get("gpu_pred_cor_score", [])
            gene_level_peak_rows.append(
                {
                    "gene": gene,
                    "gene_symbol": sym,
                    "fdr_threshold": float(fdr_threshold),
                    "rho_threshold": float(tau),
                    "n_candidate_peaks": n_cand,
                    "n_valid_cor_scores": n_valid,
                    "k_effective_peaks": k_g,
                    "random_expected_percent": rand_exp * 100.0,
                    "native_cis_hits": nat_hits,
                    "native_cis_accuracy_percent": nat_acc,
                    "gpu_pred_hits": gpu_hits,
                    "gpu_pred_accuracy_percent": gpu_acc,
                    "exact_del_hits": del_hits,
                    "exact_del_accuracy_percent": del_acc,
                    "snapatac2_effective_peaks": ";".join(ref_peaks_ordered),
                    "native_cis_selected_peaks": ";".join(nat_sel),
                    "native_cis_overlap_peaks": ";".join(p for p in ref_peaks_ordered if p in method_chosen_sets.get("native_cis_score", set())),
                    "gpu_pred_selected_peaks": ";".join(gpu_sel),
                    "gpu_pred_overlap_peaks": ";".join(p for p in ref_peaks_ordered if p in method_chosen_sets.get("gpu_pred_cor_score", set())),
                }
            )

            # 表 B：逐 gene-peak 对照详表（保留进入 SnapATAC2 有效集 或 native_cis/gpu_pred 选中集 的并集边）
            nat_set = method_chosen_sets.get("native_cis_score", set())
            gpu_set = method_chosen_sets.get("gpu_pred_cor_score", set())
            del_set = method_chosen_sets.get("exact_local_deletion", set())
            union_mask = valid_df["peak"].isin(ref_peaks | nat_set | gpu_set)
            sub_v = valid_df.loc[union_mask].copy()
            if len(sub_v) > 0:
                snap_rank_v = sub_v["abs_true_cor_score"].loc[sub_v.index].copy()
                snap_rank_full = valid_df["abs_true_cor_score"].rank(ascending=False, method="min")
                is_eff_v = sub_v["peak"].isin(ref_peaks).to_numpy()
                is_nat_v = sub_v["peak"].isin(nat_set).to_numpy()
                is_gpu_v = sub_v["peak"].isin(gpu_set).to_numpy()
                is_del_v = sub_v["peak"].isin(del_set).to_numpy()
                detail_tbl = pd.DataFrame(
                    {
                        "gene": gene,
                        "gene_symbol": sym,
                        "peak": sub_v["peak"].to_numpy(),
                        "distance_to_tss": pd.to_numeric(sub_v["distance_to_tss"], errors="coerce") if "distance_to_tss" in sub_v.columns else np.nan,
                        "snapatac2_cor_score": sub_v["true_cor_score"].to_numpy(),
                        "snapatac2_abs_cor": sub_v["abs_true_cor_score"].to_numpy(),
                        "snap_p_value": sub_v["snap_p_value"].to_numpy(),
                        "snap_bh_fdr": sub_v["snap_bh_fdr"].to_numpy(),
                        "snapatac2_rank": snap_rank_full.loc[sub_v.index].to_numpy(),
                        "is_snapatac2_effective": is_eff_v,
                        "native_cis_score": sub_v["native_cis_score"].to_numpy() if "native_cis_score" in sub_v.columns else np.nan,
                        "native_cis_rank": method_ranks_valid["native_cis_score"].loc[sub_v.index].to_numpy() if "native_cis_score" in method_ranks_valid else np.nan,
                        "is_native_cis_selected_k": is_nat_v,
                        "native_cis_hit": is_eff_v & is_nat_v,
                        "gpu_pred_cor_score": sub_v["gpu_pred_cor_score"].to_numpy() if "gpu_pred_cor_score" in sub_v.columns else np.nan,
                        "gpu_pred_cor_rank": method_ranks_valid["gpu_pred_cor_score"].loc[sub_v.index].to_numpy() if "gpu_pred_cor_score" in method_ranks_valid else np.nan,
                        "is_gpu_pred_selected_k": is_gpu_v,
                        "gpu_pred_hit": is_eff_v & is_gpu_v,
                        "exact_local_deletion": sub_v["exact_local_deletion"].to_numpy() if "exact_local_deletion" in sub_v.columns else np.nan,
                        "exact_del_rank": method_ranks_valid["exact_local_deletion"].loc[sub_v.index].to_numpy() if "exact_local_deletion" in method_ranks_valid else np.nan,
                        "is_exact_del_selected_k": is_del_v,
                        "gene_k_effective_peaks": k_g,
                        "gene_native_cis_hits": nat_hits,
                        "gene_native_cis_accuracy_percent": nat_acc,
                        "gene_gpu_pred_hits": gpu_hits,
                        "gene_gpu_pred_accuracy_percent": gpu_acc,
                        "gene_exact_del_hits": del_hits,
                        "gene_exact_del_accuracy_percent": del_acc,
                    }
                ).sort_values(["snapatac2_abs_cor", "peak"], ascending=[False, True], kind="stable")
                gene_peak_detail_frames.append(detail_tbl)

            if abs(tau - primary_tau) < 1e-9:
                edge_tbl = pd.DataFrame(
                    {
                        "gene": gene,
                        "gene_symbol": sym,
                        "peak": eff_df["peak"].to_numpy(),
                        "distance_to_tss": pd.to_numeric(eff_df["distance_to_tss"], errors="coerce") if "distance_to_tss" in eff_df.columns else np.nan,
                        "snapatac2_cor_score": eff_df["true_cor_score"].to_numpy(),
                        "snapatac2_abs_cor": eff_df["abs_true_cor_score"].to_numpy(),
                        "snap_p_value": eff_df["snap_p_value"].to_numpy(),
                        "snap_bh_fdr": eff_df["snap_bh_fdr"].to_numpy(),
                        "gene_effective_k": k_g,
                    }
                )
                for m_name, _ in available_methods:
                    m_key = m_name.split(" ")[0]
                    edge_tbl[f"{m_key}_rank"] = edge_method_ranks[m_key]
                    edge_tbl[f"{m_key}_hit_k"] = edge_method_hits[m_key]
                primary_edge_frames.append(edge_tbl)

        side_df = pd.DataFrame(per_gene_side)
        side_df.to_csv(dest / f"per_gene_dynamic_k_side_by_side_rho{tag}.csv", index=False)
        pd.DataFrame(gene_level_peak_rows).to_csv(dest / f"gene_level_peaks_and_accuracy_rho{tag}.csv", index=False)
        detail_df_tau = pd.concat(gene_peak_detail_frames, ignore_index=True) if gene_peak_detail_frames else pd.DataFrame()
        detail_df_tau.to_csv(dest / f"gene_peak_filtered_detail_rho{tag}.csv", index=False)

        for m_name in ("native_cis_score", "gpu_pred_cor_score", "exact_local_deletion"):
            if m_name in per_method_all_genes:
                pd.DataFrame(per_method_all_genes[m_name]).to_csv(dest / f"per_gene_dynamic_k_rho{tag}_{m_name}.csv", index=False)

        if abs(tau - primary_tau) < 1e-9:
            primary_side_df = side_df
            primary_detail_df = detail_df_tau
            if primary_edge_frames:
                fdr_tag = f"{fdr_threshold:.2f}".replace(".", "")
                pd.concat(primary_edge_frames, ignore_index=True).to_csv(
                    dest / f"filtered_effective_peaks_fdr{fdr_tag}_rho{tag}.csv", index=False
                )

        # 聚合本阈值下全部方法的统计结果
        for m_name, _ in available_methods:
            mdf = pd.DataFrame(per_method_records[m_name])
            if len(mdf) == 0:
                continue
            hits_arr = mdf["hits"].to_numpy(dtype=np.float64)
            k_arr = mdf["k_effective_peaks"].to_numpy(dtype=np.float64)
            acc_arr = mdf["dynamic_k_accuracy"].to_numpy(dtype=np.float64)
            rand_arr = (mdf["random_expected_percent"].to_numpy(dtype=np.float64) / 100.0)
            micro = float(hits_arr.sum() / k_arr.sum())
            macro = float(acc_arr.mean())
            rand_micro = float((k_arr * rand_arr).sum() / k_arr.sum())
            boot_rng = _rng_for(seed, "boot_filt", tag, m_name)
            b_idx = boot_rng.integers(0, len(mdf), size=(max(2, bootstrap_repeats), len(mdf)))
            b_micro = hits_arr[b_idx].sum(axis=1) / k_arr[b_idx].sum(axis=1)
            multi_summary_rows.append(
                {
                    "fdr_threshold": float(fdr_threshold),
                    "abs_rho_threshold": float(tau),
                    "max_k_cap": int(max_k) if max_k is not None else None,
                    "method": m_name,
                    "n_effective_genes": int(len(mdf)),
                    "total_effective_peaks": int(k_arr.sum()),
                    "mean_k_per_gene": float(k_arr.mean()),
                    "median_k_per_gene": float(np.median(k_arr)),
                    "micro_accuracy": micro,
                    "micro_ci_low": float(np.quantile(b_micro, 0.025)),
                    "micro_ci_high": float(np.quantile(b_micro, 0.975)),
                    "macro_accuracy": macro,
                    "median_gene_accuracy": float(np.median(acc_arr)),
                    "random_expected_micro": rand_micro,
                    "fold_enrichment_micro": float(micro / rand_micro) if rand_micro > 0 else np.nan,
                    "mean_gene_auroc": float(mdf["auroc"].dropna().mean()) if mdf["auroc"].notna().any() else np.nan,
                    "mean_gene_auprc": float(mdf["auprc"].dropna().mean()) if mdf["auprc"].notna().any() else np.nan,
                }
            )

    summary_df = pd.DataFrame(multi_summary_rows)
    summary_df.to_csv(dest / "multi_threshold_summary.csv", index=False)

    # 撰写简体中文汇总报告（不带反斜杠转义告警）
    md_lines = [
        "# SnapATAC2 过滤有效 Peak（BH-FDR + 多档效应量）逐基因动态 K_g 评测报告",
        "",
        f"- 运行目录：`{resolved_run}`",
        f"- 过滤条件：SnapATAC2 有效候选边（`status == 'ok'`），测试细胞数 `N = {n_cells}`，全局 `BH-FDR < {fdr_threshold}` 且 `|ρ| >= 阈值`",
        f"- 动态 K_g 规则：每基因过滤出 K_g 个有效峰后，模型在相同有效候选池内选前 K_g 个计算重合率（无有效峰的基因跳过，不计入分母）",
        "",
        "| |ρ| 阈值 | 有效基因数 | 有效峰总数 | 均值 K_g | 随机基线 Micro | 方法 | 动态 K Micro 准确率 (95% CI) | 动态 K Macro 准确率 | 富集倍数 | 均值 AUROC | 均值 AUPRC |",
        "|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary_df.iterrows():
        ci = f"{r['micro_accuracy']*100:.2f}% ({r['micro_ci_low']*100:.2f}%–{r['micro_ci_high']*100:.2f}%)"
        auroc_s = f"{r['mean_gene_auroc']:.4f}" if pd.notna(r["mean_gene_auroc"]) else "-"
        auprc_s = f"{r['mean_gene_auprc']:.4f}" if pd.notna(r["mean_gene_auprc"]) else "-"
        md_lines.append(
            f"| {r['abs_rho_threshold']:.2f} | {int(r['n_effective_genes'])} | {int(r['total_effective_peaks'])} | "
            f"{r['mean_k_per_gene']:.2f} | {r['random_expected_micro']*100:.2f}% | {r['method']} | "
            f"{ci} | {r['macro_accuracy']*100:.2f}% | {r['fold_enrichment_micro']:.2f}x | {auroc_s} | {auprc_s} |"
        )
    (dest / "multi_threshold_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"[过滤动态 K_g 评测完成] 输出目录: {dest}\n")
    disp_cols = [
        "abs_rho_threshold", "n_effective_genes", "total_effective_peaks", "mean_k_per_gene",
        "method", "micro_accuracy", "macro_accuracy", "random_expected_micro", "fold_enrichment_micro",
        "mean_gene_auroc", "mean_gene_auprc",
    ]
    print("=== 多阈值动态 K_g 汇总对比 ===")
    print(summary_df[disp_cols].to_string(index=False))

    if primary_side_df is not None and len(primary_side_df) > 0:
        rep = primary_side_df.loc[primary_side_df["gene_symbol"].isin(epg.REPRESENTATIVE_SYMBOLS)].copy()
        if len(rep) > 0:
            ord_m = {s: i for i, s in enumerate(epg.REPRESENTATIVE_SYMBOLS)}
            rep["_ord"] = rep["gene_symbol"].map(ord_m)
            rep = rep.sort_values("_ord").drop(columns="_ord")
        else:
            rep = primary_side_df.head(20)
        rep_cols = [
            c for c in [
                "gene", "gene_symbol", "n_valid_cor_scores", "k_effective_peaks", "random_expected_percent",
                "native_cis_score_hits", "native_cis_score_acc_percent",
                "gpu_pred_cor_score_hits", "gpu_pred_cor_score_acc_percent",
                "gpu_pred_cor_score_auroc",
            ] if c in rep.columns
        ]
        print(f"\n=== 主阈值 (BH-FDR < {fdr_threshold}, |ρ| >= {primary_tau:.2f}) 代表基因动态 K_g 对比 ===")
        print(rep[rep_cols].to_string(index=False))

    if primary_detail_df is not None and len(primary_detail_df) > 0:
        ptag = _format_thr_tag(primary_tau)
        pcols = [
            c for c in [
                "gene", "gene_symbol", "peak", "snapatac2_cor_score", "snapatac2_rank", "is_snapatac2_effective",
                "native_cis_rank", "native_cis_hit", "gpu_pred_cor_rank", "gpu_pred_hit",
                "gene_k_effective_peaks", "gene_native_cis_accuracy_percent", "gene_gpu_pred_accuracy_percent",
            ] if c in primary_detail_df.columns
        ]
        print(f"\n=== 主阈值逐 gene-peak 明细预览 (完整表见 gene_peak_filtered_detail_rho{ptag}.csv) ===")
        print(primary_detail_df[pcols].head(15).to_string(index=False))

    return dest, summary_df


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=None, help="指定 E3 运行目录，省略时自动定位 latest E3c/E3b/E3a")
    p.add_argument("--rna", type=Path, default=epg.DEFAULT_RNA_PATH, help="RNA h5ad 路径（仅读取 gene_symbol）")
    p.add_argument("--fdr", type=float, default=0.05, help="全局 BH-FDR 阈值，默认 0.05")
    p.add_argument("--thresholds", default="0.05,0.08,0.10,0.15,0.20", help="逗号分隔的 |ρ| 阈值列表")
    p.add_argument("--max-k", type=int, default=None, help="可选，每基因有效峰最大封顶数")
    p.add_argument("--n-cells", type=int, default=None, help="可选，显式覆盖测试细胞数 N")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--bootstrap-repeats", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main():
    args = parse_args()
    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    run_filtered_eval(
        run_dir=args.run_dir,
        rna_path=args.rna,
        fdr_threshold=args.fdr,
        thresholds=thresholds,
        max_k=args.max_k,
        n_cells_override=args.n_cells,
        out_dir=args.out_dir,
        bootstrap_repeats=args.bootstrap_repeats,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
