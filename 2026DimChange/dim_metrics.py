"""评价指标、检出率分层分析、多随机种子稳定性与验证集验收守门引擎（纯 NumPy/SciPy/Pandas）。

核心保障：
1. Peak-Gene 主指标直接复用 experiments_E3_pure_cis/common_e3.py 的 evaluate_all_metrics，保持 100% 原始口径；
2. 同时报告 Top-10 / Top-20 / Top-30，保留固定分母 min(K, 候选边数)；
3. 训练集检出率分层评价严格保持原全局 Top-K 排序，不将分层后的全局命中与组内重排混为一谈；
4. 跨 seed 稳定性计算配对 seed 同一基因的 Top-K Jaccard 与全候选 Spearman 相关；
5. 单 seed 不伪造 std=0，多 seed 按样本标准差 (ddof=1) 统计；
6. 严格实现计划第 6 节验证集选模与守门逻辑，始终以原始基线 (64,256,16) 守门防止容忍度叠加。
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from dim_config import AcceptanceThresholds, E3_SUITE_ROOT, PEAK_FREQ_BIN_LABELS

if str(E3_SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(E3_SUITE_ROOT))

import common_e3 as ce3


def _safe_pearson_cols(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.sum(ac * ac, axis=0) * np.sum(bc * bc, axis=0))
    out = np.full(a.shape[1], np.nan, dtype=np.float64)
    valid = denom > 1e-12
    out[valid] = np.sum(ac[:, valid] * bc[:, valid], axis=0) / denom[valid]
    return out


def compute_rna_reconstruction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    genes: list[str],
    *,
    compute_spearman: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """计算同尺度 RNA 重构指标（MAE / MSE / SmoothL1 / Gene Pearson & Spearman / Cell Pearson）。"""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true 形状 {yt.shape} 与 y_pred 形状 {yp.shape} 不一致")

    diff = yp - yt
    abs_err = np.abs(diff)
    mae = float(np.mean(abs_err))
    mse = float(np.mean(diff * diff))
    smooth_l1 = float(np.mean(np.where(abs_err < 1.0, 0.5 * diff * diff, abs_err - 0.5)))

    gene_p = _safe_pearson_cols(yt, yp)
    if compute_spearman:
        rank_t = rankdata(yt, axis=0, method="average")
        rank_p = rankdata(yp, axis=0, method="average")
        gene_s = _safe_pearson_cols(rank_t, rank_p)
    else:
        gene_s = np.full(yt.shape[1], np.nan, dtype=np.float64)

    cell_p = _safe_pearson_cols(yt.T, yp.T)
    gene_mae = np.mean(abs_err, axis=0)
    gene_mse = np.mean(diff * diff, axis=0)

    gene_df = pd.DataFrame({
        "gene": list(genes),
        "pearson": gene_p,
        "spearman": gene_s,
        "mae": gene_mae,
        "mse": gene_mse,
    })

    def _nanstat(arr: np.ndarray, fn) -> Optional[float]:
        fin = arr[np.isfinite(arr)]
        return float(fn(fin)) if fin.size > 0 else None

    summary = {
        "n_cells": int(yt.shape[0]),
        "n_genes": int(yt.shape[1]),
        "mae": mae,
        "mse": mse,
        "smooth_l1": smooth_l1,
        "mean_gene_pearson": _nanstat(gene_p, np.mean),
        "median_gene_pearson": _nanstat(gene_p, np.median),
        "mean_gene_spearman": _nanstat(gene_s, np.mean),
        "median_gene_spearman": _nanstat(gene_s, np.median),
        "mean_cell_pearson": _nanstat(cell_p, np.mean),
        "median_cell_pearson": _nanstat(cell_p, np.median),
        "n_defined_gene_pearson": int(np.isfinite(gene_p).sum()),
    }
    return gene_df, summary


def evaluate_peak_gene_multi_k(
    edge_df: pd.DataFrame,
    score_col: str,
    *,
    signed_col: Optional[str] = None,
    ks: tuple[int, ...] = (10, 20, 30),
    abs_rho_threshold: float = 0.10,
    bootstrap_repeats: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """按原项目 common_e3.evaluate_all_metrics 精确口径一次性评估多档 Top-K（默认 10/20/30）。"""
    ks_sorted = tuple(sorted({int(k) for k in ks}))
    primary_k = 30 if 30 in ks_sorted else ks_sorted[-1]

    by_k: dict[int, dict[str, Any]] = {}
    primary_summary: Optional[dict[str, Any]] = None
    for k in ks_sorted:
        # 仅主 K 执行全量 bootstrap 以节省耗时
        b_rep = int(bootstrap_repeats) if k == primary_k else 20
        summ, _, _ = ce3.evaluate_all_metrics(
            edge_df,
            score_col,
            signed_col=signed_col,
            abs_rho_threshold=abs_rho_threshold,
            top_k=k,
            bootstrap_repeats=b_rep,
            seed=seed,
        )
        by_k[k] = summ
        if k == primary_k:
            primary_summary = summ

    assert primary_summary is not None
    out = dict(primary_summary)
    for k in ks_sorted:
        out[f"top{k}_macro_precision"] = by_k[k].get("top_macro_precision")
        out[f"top{k}_micro_precision"] = by_k[k].get("top_micro_precision")
        out[f"ndcg_at_{k}_mean"] = by_k[k].get("ndcg_at_k_mean")
        out[f"frac_genes_candidates_le_top{k}"] = by_k[k].get("frac_genes_candidates_le_topk")
    out["multi_k_details"] = {f"top_{k}": by_k[k] for k in ks_sorted}
    return out


def evaluate_stratified_by_peak_bin(
    edge_df: pd.DataFrame,
    score_col: str,
    peak_bin_map: dict[str, str],
    *,
    top_k: int = 30,
    abs_rho_threshold: float = 0.10,
    true_cor_col: str = "true_cor_score",
    true_status_col: str = "true_cor_status",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """按训练集固定 Peak 检出率分组评估全局 Top-K 命中表现（不重新组内排序）。

    计划第 5.1 节要求：
    - 保持每个基因上的原始全局 Top-K 排序不变；
    - 明确报告每组边数 `n_edges`、有效参考边数 `n_valid_edges`、参考阳性数 `n_ref_pos`（|rho|>=thr）、
      全局预测 Top-K 落入该组的边数 `n_global_pred_topk`、全局真实 Top-K 落入该组的边数 `n_global_gold_topk`、
      两者交集命中数 `n_global_topk_overlap`，以及明确标明分母的召回率与精确率。
    """
    required = {"gene", "peak", score_col, true_cor_col, true_status_col}
    missing = required - set(edge_df.columns)
    if missing:
        raise ValueError(f"分层评价缺少必需列: {sorted(missing)}")

    df = edge_df.copy()
    df["_freq_bin"] = df["peak"].map(lambda p: peak_bin_map.get(str(p), "UNKNOWN"))
    df["_true_ok"] = df[true_status_col].eq("ok") & np.isfinite(pd.to_numeric(df[true_cor_col], errors="coerce"))
    df["_abs_true"] = np.where(df["_true_ok"], np.abs(pd.to_numeric(df[true_cor_col], errors="coerce")), np.nan)
    df["_is_ref_pos"] = df["_true_ok"] & (df["_abs_true"] >= float(abs_rho_threshold))

    pred_topk_mask = np.zeros(len(df), dtype=bool)
    gold_topk_mask = np.zeros(len(df), dtype=bool)
    pred_refk_mask = np.zeros(len(df), dtype=bool)

    # 在每个基因内部严格按原全局规则标记 Top-K 与 Ref-K（与 common_e3.evaluate_all_metrics 一致）
    for gene, grp in df.groupby("gene", sort=False):
        pos_idx = grp.index.to_numpy()
        n_total = len(pos_idx)
        denom = min(int(top_k), n_total)
        valid_mask = grp["_true_ok"].to_numpy(dtype=bool)
        if not np.any(valid_mask):
            continue

        raw_score = pd.to_numeric(grp[score_col], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(raw_score)
        neg_s = np.where(fin, -raw_score, 0.0)
        tie = ce3._rng_for(seed, gene, "top_tie").permutation(n_total)
        pred_ord = np.lexsort((tie, neg_s, ~fin))
        n_fin = int(fin.sum())
        pred_chosen = pred_ord[:min(denom, n_fin)]
        pred_topk_mask[pos_idx[pred_chosen]] = True

        valid_local = np.flatnonzero(valid_mask)
        v_abs = grp["_abs_true"].to_numpy(dtype=np.float64)[valid_local]
        v_peaks = grp["peak"].to_numpy()[valid_local]
        gold_ord = np.lexsort((v_peaks, -v_abs))
        gold_k = min(denom, len(valid_local))
        gold_topk_mask[pos_idx[valid_local[gold_ord[:gold_k]]]] = True

        # 全局 Ref-K 选中标记（用于统计各检出率层的参考阳性召回）
        is_ref_v = grp["_is_ref_pos"].to_numpy(dtype=bool)[valid_local]
        k_ref = int(is_ref_v.sum())
        if k_ref > 0:
            v_fin = fin[valid_local]
            v_neg = neg_s[valid_local]
            ref_tie = ce3._rng_for(seed, gene, "ref_tie").permutation(len(valid_local))
            ref_ord = np.lexsort((ref_tie, v_neg, ~v_fin))
            ref_chosen = ref_ord[:k_ref]
            ref_chosen = ref_chosen[v_fin[ref_chosen]]
            pred_refk_mask[pos_idx[valid_local[ref_chosen]]] = True

    df["_pred_topk"] = pred_topk_mask
    df["_gold_topk"] = gold_topk_mask
    df["_pred_refk"] = pred_refk_mask

    present_bins = list(dict.fromkeys(df["_freq_bin"].tolist()))
    ordered_bins = [b for b in PEAK_FREQ_BIN_LABELS if b in present_bins] + [
        b for b in present_bins if b not in PEAK_FREQ_BIN_LABELS
    ]

    rows: list[dict[str, Any]] = []
    for bname in ordered_bins:
        sub = df.loc[df["_freq_bin"] == bname]
        n_edges = int(len(sub))
        n_valid = int(sub["_true_ok"].sum())
        n_ref_pos = int(sub["_is_ref_pos"].sum())
        n_pred_topk = int(sub["_pred_topk"].sum())
        n_gold_topk = int(sub["_gold_topk"].sum())
        n_overlap = int((sub["_pred_topk"] & sub["_gold_topk"]).sum())
        n_ref_hits = int((sub["_pred_refk"] & sub["_is_ref_pos"]).sum())

        rows.append({
            "freq_bin": str(bname),
            "top_k": int(top_k),
            "n_edges": n_edges,
            "n_valid_edges": n_valid,
            "n_ref_pos": n_ref_pos,
            "n_global_pred_topk": n_pred_topk,
            "n_global_gold_topk": n_gold_topk,
            "n_global_topk_overlap": n_overlap,
            "global_topk_recall_in_bin": (float(n_overlap / n_gold_topk) if n_gold_topk > 0 else None),
            "global_topk_precision_in_bin": (float(n_overlap / n_pred_topk) if n_pred_topk > 0 else None),
            "n_global_refk_hits": n_ref_hits,
            "global_refk_recall_in_bin": (float(n_ref_hits / n_ref_pos) if n_ref_pos > 0 else None),
        })
    return rows


def _extract_gene_topk_sets(
    edge_df: pd.DataFrame,
    score_col: str,
    top_k: int,
) -> dict[str, set[str]]:
    """按固定确定性 tie-break (score 降序, peak 升序) 提取每个基因的 Top-K 峰集合。"""
    out: dict[str, set[str]] = {}
    for gene, grp in edge_df.groupby("gene", sort=False):
        n_total = len(grp)
        denom = min(int(top_k), n_total)
        raw = pd.to_numeric(grp[score_col], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(raw)
        neg = np.where(fin, -raw, 0.0)
        peaks = grp["peak"].to_numpy()
        ord_idx = np.lexsort((peaks, neg, ~fin))
        chosen = ord_idx[:min(denom, int(fin.sum()))]
        out[str(gene)] = set(str(peaks[i]) for i in chosen)
    return out


def compute_multiseed_ranking_stability(
    ranking_dfs_by_seed: dict[int, pd.DataFrame],
    score_col: str,
    *,
    top_ks: tuple[int, ...] = (10, 20, 30),
) -> dict[str, Any]:
    """计算配对随机种子间同一基因的 Top-K Jaccard 与全候选 Spearman 排序相关性。"""
    seeds = sorted(int(s) for s in ranking_dfs_by_seed.keys())
    if len(seeds) < 2:
        return {
            "n_seeds": len(seeds),
            "seeds": seeds,
            "score_col": score_col,
            "pairs": [],
            "note": "单 seed 运行，不计算跨 seed 稳定性或伪造 std=0。",
        }

    # 校验全部 seed 共享完全相同的 (gene, peak) 资格集合
    ref_df = ranking_dfs_by_seed[seeds[0]]
    ref_keys = list(zip(ref_df["gene"].astype(str), ref_df["peak"].astype(str)))
    aligned_scores: dict[int, np.ndarray] = {}
    for s in seeds:
        df_s = ranking_dfs_by_seed[s]
        keys_s = list(zip(df_s["gene"].astype(str), df_s["peak"].astype(str)))
        if keys_s != ref_keys:
            df_s = df_s.set_index(["gene", "peak"]).reindex(ref_keys).reset_index()
        aligned_scores[s] = pd.to_numeric(df_s[score_col], errors="coerce").to_numpy(dtype=np.float64)

    # 预提取各基因起止切片
    gene_arr = ref_df["gene"].astype(str).to_numpy()
    codes, uniques = pd.factorize(gene_arr, sort=False)
    is_grouped = bool(np.all(np.diff(codes) >= 0)) if len(codes) > 1 else True
    if not is_grouped:
        order = np.argsort(codes, kind="stable")
        ref_df = ref_df.iloc[order].reset_index(drop=True)
        for s in seeds:
            aligned_scores[s] = aligned_scores[s][order]
        gene_arr = ref_df["gene"].astype(str).to_numpy()
        codes, uniques = pd.factorize(gene_arr, sort=False)
    counts = np.bincount(codes, minlength=len(uniques))
    starts = np.r_[0, np.cumsum(counts)]

    topk_sets: dict[int, dict[int, dict[str, set[str]]]] = {
        k: {s: _extract_gene_topk_sets(ranking_dfs_by_seed[s], score_col, k) for s in seeds}
        for k in top_ks
    }

    pair_records = []
    for sa, sb in itertools.combinations(seeds, 2):
        rec: dict[str, Any] = {"seed_a": sa, "seed_b": sb}
        for k in top_ks:
            j_vals = []
            for g in uniques.tolist():
                set_a = topk_sets[k][sa].get(g, set())
                set_b = topk_sets[k][sb].get(g, set())
                union = set_a | set_b
                if len(union) > 0:
                    j_vals.append(len(set_a & set_b) / float(len(union)))
            rec[f"top{k}_jaccard_mean"] = float(np.mean(j_vals)) if j_vals else None
            rec[f"top{k}_jaccard_median"] = float(np.median(j_vals)) if j_vals else None

        # 逐基因全候选 Spearman 排序相关性
        sp_vals = []
        arr_a = aligned_scores[sa]
        arr_b = aligned_scores[sb]
        for gi in range(len(uniques)):
            lo, hi = int(starts[gi]), int(starts[gi + 1])
            xa = arr_a[lo:hi]
            xb = arr_b[lo:hi]
            fin = np.isfinite(xa) & np.isfinite(xb)
            if int(fin.sum()) >= 2:
                va, vb = xa[fin], xb[fin]
                if float(va.max()) > float(va.min()) and float(vb.max()) > float(vb.min()):
                    sp_vals.append(ce3._fast_spearman_1d(va, vb))
        rec["gene_rank_spearman_mean"] = float(np.nanmean(sp_vals)) if sp_vals else None
        rec["gene_rank_spearman_median"] = float(np.nanmedian(sp_vals)) if sp_vals else None
        rec["n_genes_evaluated"] = int(len(uniques))
        pair_records.append(rec)

    agg: dict[str, Any] = {
        "n_seeds": len(seeds),
        "seeds": seeds,
        "score_col": score_col,
        "n_pairs": len(pair_records),
        "pairs": pair_records,
    }
    for k in top_ks:
        vals = [p[f"top{k}_jaccard_mean"] for p in pair_records if p[f"top{k}_jaccard_mean"] is not None]
        agg[f"top{k}_jaccard_mean"] = float(np.mean(vals)) if vals else None
        agg[f"top{k}_jaccard_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    sp_all = [p["gene_rank_spearman_mean"] for p in pair_records if p["gene_rank_spearman_mean"] is not None]
    agg["gene_rank_spearman_mean"] = float(np.mean(sp_all)) if sp_all else None
    agg["gene_rank_spearman_std"] = float(np.std(sp_all, ddof=1)) if len(sp_all) > 1 else None
    return agg


def summarize_multiseed_values(values: list[Optional[float]]) -> dict[str, Any]:
    """统计多 seed 均值与样本标准差 (ddof=1)；单 seed 时 std 严格返回 None，绝不填 0。"""
    fin = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(fin)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    if n == 1:
        return {"n": 1, "mean": fin[0], "std": None, "min": fin[0], "max": fin[0]}
    arr = np.asarray(fin, dtype=np.float64)
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def check_acceptance_gate(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    thresholds: Optional[AcceptanceThresholds] = None,
) -> dict[str, Any]:
    """严格按计划第 6 节校验候选模型在验证集上是否通过相对原基线的验收守门。

    输入字典需包含：
      - val_top30 (float)
      - mean_gene_pearson (float)
      - mean_cell_pearson (float)
      - recon_value (float，对应 MAE / smooth_l1 / MSE)
    """
    thr = thresholds or AcceptanceThresholds()
    failed: list[str] = []

    c_top = candidate.get("val_top30")
    b_top = baseline.get("val_top30")
    c_gp = candidate.get("mean_gene_pearson")
    b_gp = baseline.get("mean_gene_pearson")
    c_cp = candidate.get("mean_cell_pearson")
    b_cp = baseline.get("mean_cell_pearson")
    c_rec = candidate.get("recon_value")
    b_rec = baseline.get("recon_value")

    for name, val in (
        ("cand.val_top30", c_top), ("base.val_top30", b_top),
        ("cand.mean_gene_pearson", c_gp), ("base.mean_gene_pearson", b_gp),
        ("cand.mean_cell_pearson", c_cp), ("base.mean_cell_pearson", b_cp),
        ("cand.recon_value", c_rec), ("base.recon_value", b_rec),
    ):
        if val is None or not math.isfinite(float(val)):
            failed.append(f"missing_or_nonfinite:{name}")

    if failed:
        return {"passed": False, "failed_reasons": failed, "deltas": {}, "significant_gain": False}

    delta_top30 = float(c_top) - float(b_top)
    delta_gp = float(c_gp) - float(b_gp)
    delta_cp = float(c_cp) - float(b_cp)
    delta_rec_abs = float(c_rec) - float(b_rec)

    if abs(float(b_rec)) < thr.recon_near_zero_eps:
        recon_mode = "absolute_fallback_near_zero"
        delta_rec_rel = None
        recon_ok = delta_rec_abs <= thr.max_recon_abs_increase + 1e-12
        if not recon_ok:
            failed.append(
                f"recon_abs_increase={delta_rec_abs:+.5f} > +{thr.max_recon_abs_increase:.5f}"
            )
    else:
        recon_mode = "relative"
        delta_rec_rel = delta_rec_abs / abs(float(b_rec))
        recon_ok = delta_rec_rel <= thr.max_recon_rel_increase + 1e-12
        if not recon_ok:
            failed.append(
                f"recon_rel_increase={delta_rec_rel*100:+.2f}% > +{thr.max_recon_rel_increase*100:.2f}%"
            )

    if delta_top30 < -thr.max_top30_drop - 1e-12:
        failed.append(f"val_top30_drop={delta_top30:+.4f} < -{thr.max_top30_drop:.4f}")
    if delta_gp < -thr.max_gene_pearson_drop - 1e-12:
        failed.append(f"mean_gene_pearson_drop={delta_gp:+.4f} < -{thr.max_gene_pearson_drop:.4f}")
    if delta_cp < -thr.max_cell_pearson_drop - 1e-12:
        failed.append(f"mean_cell_pearson_drop={delta_cp:+.4f} < -{thr.max_cell_pearson_drop:.4f}")

    passed = len(failed) == 0
    significant_gain = bool(passed and (delta_top30 > thr.significant_top30_gain))
    return {
        "passed": passed,
        "significant_gain": significant_gain,
        "recon_check_mode": recon_mode,
        "failed_reasons": failed,
        "deltas": {
            "delta_val_top30": delta_top30,
            "delta_mean_gene_pearson": delta_gp,
            "delta_mean_cell_pearson": delta_cp,
            "delta_recon_abs": delta_rec_abs,
            "delta_recon_rel": delta_rec_rel,
        },
    }


def select_round_winner(
    candidates: list[dict[str, Any]],
    global_baseline: dict[str, Any],
    *,
    round_control: Optional[dict[str, Any]] = None,
    thresholds: Optional[AcceptanceThresholds] = None,
) -> dict[str, Any]:
    """按计划第 6 节规则在单轮候选中选出优胜配置（始终以原模型固定基线守门）。

    规则：
    1. 将基线/当前轮控制组与全部成功候选一起送审；所有候选均与 `global_baseline` 做守门检查（避免分轮容忍度叠加）；
    2. 同时记录相对 `round_control`（本轮起点）的增量，方便追踪单维度变化；
    3. 在全部通过守门的候选中：
       - 若存在显著性能提升（相对当前最优或基线 Top-30 > +1pp），优先选择该高优提升配置（并列时取参数更小者）；
       - 否则在所有达标且 Top-30 在 1pp 容忍带内的候选中，优先选择总参数量 `params_total` 更小者（并列时取 Top-30 更高者）；
    4. 若无任何压缩配置达标，退回达标的基线/控制组。
    """
    thr = thresholds or AcceptanceThresholds()
    ctrl = round_control if round_control is not None else global_baseline

    evaluated: list[dict[str, Any]] = []
    for rec in candidates:
        status = rec.get("status", "complete")
        if status != "complete":
            evaluated.append({
                **rec,
                "gate_vs_global_baseline": {"passed": False, "failed_reasons": [f"status={status}"], "deltas": {}, "significant_gain": False},
                "delta_vs_round_control_top30": None,
            })
            continue
        gate = check_acceptance_gate(rec, global_baseline, thresholds=thr)
        d_ctrl = (
            float(rec["val_top30"]) - float(ctrl["val_top30"])
            if (rec.get("val_top30") is not None and ctrl.get("val_top30") is not None)
            else None
        )
        evaluated.append({
            **rec,
            "gate_vs_global_baseline": gate,
            "delta_vs_round_control_top30": d_ctrl,
        })

    passed_list = [r for r in evaluated if r["gate_vs_global_baseline"]["passed"]]
    if not passed_list:
        return {
            "winner": global_baseline,
            "selection_reason": "no_candidate_passed_global_baseline_gate_fallback_to_baseline",
            "evaluated": evaluated,
        }

    # 检查是否存在相对基线明显性能提升 (> +1pp) 的候选
    sig_gain_list = [r for r in passed_list if r["gate_vs_global_baseline"]["significant_gain"]]
    if sig_gain_list:
        winner = sorted(
            sig_gain_list,
            key=lambda r: (-float(r["val_top30"]), int(r["params_total"])),
        )[0]
        reason = "significant_top30_gain_over_baseline_gt_1pp"
    else:
        # 达标候选中优先选总参数量最小者，参数相同则选验证集 Top-30 更高者
        winner = sorted(
            passed_list,
            key=lambda r: (int(r["params_total"]), -float(r["val_top30"])),
        )[0]
        reason = "smallest_params_within_acceptance_thresholds"

    return {
        "winner": winner,
        "selection_reason": reason,
        "evaluated": evaluated,
    }
