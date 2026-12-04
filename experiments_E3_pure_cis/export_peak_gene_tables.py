#!/usr/bin/env python
"""零重训导出 E3 模型逐基因 Top-K 准确率表（与 Avalidate 同格式）及逐 peak-gene 对照明细表。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Optional

try:
    import h5py
except ImportError:
    h5py = None
import numpy as np
import pandas as pd

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

try:
    from anndata.io import read_elem
except ImportError:
    try:
        from anndata.experimental import read_elem
    except ImportError:
        read_elem = None


DEFAULT_RNA_PATH = Path("/cloud/cloud-ssd1/data/rna_scvi_8batch_corrected.h5ad")
REPRESENTATIVE_SYMBOLS = [
    "IGHG1", "IGKC", "KRT14", "KRT10", "IGHV3-73", "KRT5", "KRT6A", "TTN",
    "DSP", "KRT17", "SELE", "AL627171.2", "IGLC2", "CD74", "IGHG4", "KRT1",
    "SFN", "NRXN1", "FP671120.4", "DCD", "KRT16", "CXCL14", "COL3A1",
]
METHOD_SPECS = [
    ("native_cis", "native_cis_score", "native_cis_score_signed", "native_cis_seconds"),
    ("gpu_pred_cor", "gpu_pred_cor_score", "gpu_pred_cor_score_signed", "end_to_end_gpu_pred_cor_seconds"),
    ("exact_local_deletion", "exact_local_deletion", "exact_local_deletion_signed", "exact_local_deletion_seconds"),
]


def normalize_gene_identifier(value: str) -> str:
    value = str(value).strip()
    m = re.fullmatch(r"(ENSG\d+)(?:\.\d+)?", value)
    return m.group(1) if m else value


def resolve_run_dir(run_dir: Optional[Path]) -> Path:
    if run_dir is not None:
        p = Path(run_dir)
        if not p.is_dir():
            raise FileNotFoundError(f"指定的运行目录不存在: {p}")
        return p
    runs_root = SUITE_ROOT / "runs"
    for key in ("E3c", "E3b", "E3a"):
        ptr = runs_root / key / "latest_run.txt"
        if ptr.is_file():
            target = Path(ptr.read_text(encoding="utf-8").strip())
            if target.is_dir():
                return target
    raise FileNotFoundError("未找到可用的 E3 运行目录，请通过 --run-dir 显式指定。")


def load_gene_symbol_map(rna_path: Optional[Path], genes: list[str]) -> dict[str, str]:
    """仅读取 RNA h5ad 的 var['feature_name'] 映射 gene_symbol，不加载表达矩阵。"""
    if rna_path is None or not Path(rna_path).is_file():
        if rna_path is not None:
            print(f"[提示] 未找到 RNA 文件 {rna_path}，gene_symbol 将留空。", flush=True)
        return {g: "" for g in genes}
    if h5py is None or read_elem is None:
        raise RuntimeError("读取 RNA var 基因符号需要安装 h5py 与 anndata。")
    with h5py.File(rna_path, "r") as handle:
        var = read_elem(handle["var"])
    var.index = var.index.astype(str)
    if "feature_name" not in var.columns:
        return {g: "" for g in genes}
    direct = {str(idx): str(val).strip() for idx, val in zip(var.index, var["feature_name"])}
    norm_map = {normalize_gene_identifier(idx): str(val).strip() for idx, val in zip(var.index, var["feature_name"])}
    out = {}
    for g in genes:
        sym = direct.get(g) or norm_map.get(normalize_gene_identifier(g), "")
        out[g] = "" if sym in {"nan", "None"} else sym
    return out


def _score_gene_method(group: pd.DataFrame, score_col: str, top_k: int, abs_rho_threshold: float):
    """按 Avalidate_peak_gene_cor_score.rank_and_compare 同口径计算单基因 Top-K、强边命中与秩。"""
    n_cand = len(group)
    true_ok = group["true_cor_status"].eq("ok") & np.isfinite(group["true_cor_score"])
    abs_true = np.where(true_ok, np.abs(group["true_cor_score"].to_numpy(dtype=np.float64)), np.nan)
    stat_rank = pd.Series(abs_true, index=group.index).rank(ascending=False, method="min")

    valid_idx = group.index[true_ok]
    if len(valid_idx) > 0:
        stat_sorted = (
            pd.DataFrame({"stat_rank": stat_rank.loc[valid_idx], "peak": group.loc[valid_idx, "peak"]})
            .sort_values(["stat_rank", "peak"], kind="stable")
        )
        stat_top = set(stat_sorted.head(top_k)["peak"])
    else:
        stat_top = set()

    raw_score = pd.to_numeric(group[score_col], errors="coerce").to_numpy(dtype=np.float64)
    score_finite = np.isfinite(raw_score)
    model_rank = pd.Series(np.where(score_finite, raw_score, np.nan), index=group.index).rank(ascending=False, method="min")

    order_df = pd.DataFrame(
        {
            "peak": group["peak"].to_numpy(),
            "is_true_ok": true_ok.to_numpy(),
            "score_finite": score_finite,
            "score_val": np.where(score_finite, raw_score, -np.inf),
        },
        index=group.index,
    ).sort_values(["score_finite", "score_val", "peak"], ascending=[False, False, True], kind="stable")

    # 仅允许有限预测进入 Top-K，并以固定候选分母计算准确率（修复 N02，禁止缺值缩小分母）
    finite_order = order_df.loc[order_df["score_finite"]]
    a2r_top = set(finite_order.head(top_k)["peak"])
    denom = min(int(top_k), n_cand)
    overlap = len(a2r_top & stat_top)
    if len(stat_top) == 0:
        accuracy = None
        top_peak_status = "no_valid_statistical_reference"
    elif len(a2r_top) == 0:
        accuracy = 0.0
        top_peak_status = "no_valid_prediction"
    else:
        accuracy = (overlap / denom) if denom > 0 else None
        top_peak_status = "ok" if accuracy is not None else "no_valid_statistical_reference"

    # 强相关参考集 |rho| >= threshold 命中数
    strong_mask = true_ok.to_numpy() & (np.nan_to_num(abs_true, nan=-1.0) >= abs_rho_threshold)
    k_ref = int(strong_mask.sum())
    ref_hits = np.nan
    ref_acc_pct = np.nan
    if k_ref > 0:
        # 严格保持 order_df 的模型分数降序排列，不得用 valid_idx 重排覆盖模型顺序（修复 N01）
        valid_order = order_df.loc[order_df["is_true_ok"] & order_df["score_finite"]]
        chosen_peaks = set(valid_order.head(k_ref)["peak"])
        ref_peaks = set(group.loc[strong_mask, "peak"])
        ref_hits = int(len(chosen_peaks & ref_peaks))
        ref_acc_pct = ref_hits / k_ref * 100.0

    # 与 SnapATAC2 绝对相关性的全候选 Spearman
    sp_val = np.nan
    if len(valid_idx) >= 2 and score_finite[true_ok.to_numpy()].all():
        s1 = pd.Series(raw_score[true_ok.to_numpy()])
        s2 = pd.Series(abs_true[true_ok.to_numpy()])
        if s1.nunique() > 1 and s2.nunique() > 1:
            sp_val = float(s1.corr(s2, method="spearman"))

    return {
        "n_candidate_peaks": n_cand,
        "n_valid_cor_scores": int(true_ok.sum()),
        "n_a2r_top_peaks": len(a2r_top),
        "n_stat_top_peaks": len(stat_top),
        "n_top_peak_overlap": overlap,
        "a2r_top_peak_accuracy": accuracy,
        "a2r_top_peak_accuracy_percent": (accuracy * 100.0) if accuracy is not None else np.nan,
        "top_peak_status": top_peak_status,
        "k_ref_010": k_ref,
        "ref_010_hits": ref_hits,
        "ref_010_accuracy_percent": ref_acc_pct,
        "spearman_with_snapatac2": sp_val,
        "stat_rank": stat_rank,
        "is_stat_top": group["peak"].isin(stat_top),
        "is_stat_strong": pd.Series(strong_mask, index=group.index),
        "model_rank": model_rank,
        "is_model_top": group["peak"].isin(a2r_top),
    }


def export_tables(
    run_dir: Optional[Path] = None,
    rna_path: Optional[Path] = DEFAULT_RNA_PATH,
    top_k: int = 30,
    abs_rho_threshold: float = 0.10,
    out_dir: Optional[Path] = None,
    genes_filter: Optional[list[str]] = None,
):
    resolved_run = resolve_run_dir(run_dir)
    ranking_path = resolved_run / "peak_gene_ranking_E3_test.csv"
    if not ranking_path.is_file():
        raise FileNotFoundError(f"缺少排序结果文件: {ranking_path}")

    summary_path = resolved_run / "training_summary.json"
    timings = {}
    if summary_path.is_file():
        timings = json.loads(summary_path.read_text(encoding="utf-8")).get("timings", {})

    df = pd.read_csv(ranking_path, dtype={"gene": str, "peak": str, "true_cor_status": str}, keep_default_na=False)
    df["true_cor_score"] = pd.to_numeric(df["true_cor_score"], errors="coerce")
    df["abs_true_cor_score"] = pd.to_numeric(df["abs_true_cor_score"], errors="coerce")

    genes = list(dict.fromkeys(df["gene"].tolist()))
    n_genes = len(genes)
    symbol_map = load_gene_symbol_map(rna_path, genes)
    df["gene_symbol"] = df["gene"].map(symbol_map)

    dest = Path(out_dir) if out_dir is not None else (resolved_run / "exported_tables")
    dest.mkdir(parents=True, exist_ok=True)

    # 先按基因预计算各方法指标与每条边的秩/命中标记
    method_gene_rows = {m_key: [] for m_key, *_ in METHOD_SPECS}
    side_rows = []

    stat_rank_col = pd.Series(np.nan, index=df.index, dtype=np.float64)
    is_stat_top_col = pd.Series(False, index=df.index, dtype=bool)
    is_stat_strong_col = pd.Series(False, index=df.index, dtype=bool)
    model_rank_cols = {m_key: pd.Series(np.nan, index=df.index, dtype=np.float64) for m_key, *_ in METHOD_SPECS}
    is_model_top_cols = {m_key: pd.Series(False, index=df.index, dtype=bool) for m_key, *_ in METHOD_SPECS}

    for gene, group in df.groupby("gene", sort=False):
        sym = symbol_map.get(gene, "")
        side_rec = {"gene": gene, "gene_symbol": sym}
        for idx_m, (m_key, score_col, _, timing_key) in enumerate(METHOD_SPECS):
            if score_col not in df.columns:
                raise KeyError(f"{ranking_path} 缺少列: {score_col}")
            res = _score_gene_method(group, score_col, top_k, abs_rho_threshold)
            per_gene_elapsed = (float(timings[timing_key]) / max(n_genes, 1)) if timing_key in timings else np.nan
            method_gene_rows[m_key].append(
                {
                    "gene": gene,
                    "gene_symbol": sym,
                    "top_k": int(top_k),
                    "n_candidate_peaks": res["n_candidate_peaks"],
                    "n_valid_cor_scores": res["n_valid_cor_scores"],
                    "n_a2r_top_peaks": res["n_a2r_top_peaks"],
                    "n_stat_top_peaks": res["n_stat_top_peaks"],
                    "n_top_peak_overlap": res["n_top_peak_overlap"],
                    "a2r_top_peak_accuracy": res["a2r_top_peak_accuracy"],
                    "a2r_top_peak_accuracy_percent": res["a2r_top_peak_accuracy_percent"],
                    "top_peak_status": res["top_peak_status"],
                    "elapsed_seconds": per_gene_elapsed,
                }
            )
            if idx_m == 0:
                stat_rank_col.loc[group.index] = res["stat_rank"]
                is_stat_top_col.loc[group.index] = res["is_stat_top"]
                is_stat_strong_col.loc[group.index] = res["is_stat_strong"]
                side_rec.update(
                    n_candidate_peaks=res["n_candidate_peaks"],
                    n_valid_cor_scores=res["n_valid_cor_scores"],
                    n_strong_ref_peaks_010=res["k_ref_010"],
                )
            model_rank_cols[m_key].loc[group.index] = res["model_rank"]
            is_model_top_cols[m_key].loc[group.index] = res["is_model_top"]
            side_rec[f"{m_key}_top{top_k}_overlap"] = res["n_top_peak_overlap"]
            side_rec[f"{m_key}_top{top_k}_accuracy_percent"] = res["a2r_top_peak_accuracy_percent"]
            side_rec[f"{m_key}_ref_010_hits"] = res["ref_010_hits"]
            side_rec[f"{m_key}_ref_010_accuracy_percent"] = res["ref_010_accuracy_percent"]
            side_rec[f"{m_key}_spearman_with_snap"] = res["spearman_with_snapatac2"]
        side_rows.append(side_rec)

    written = {}
    for m_key, *_ in METHOD_SPECS:
        out_p = dest / f"per_gene_top{top_k}_summary_{m_key}.csv"
        pd.DataFrame(method_gene_rows[m_key]).to_csv(out_p, index=False)
        written[m_key] = out_p

    side_df = pd.DataFrame(side_rows)
    side_path = dest / "per_gene_side_by_side_summary.csv"
    side_df.to_csv(side_path, index=False)
    written["side_by_side"] = side_path

    # 构建逐 peak-gene 对照明细表
    detail = pd.DataFrame(
        {
            "gene": df["gene"],
            "gene_symbol": df["gene_symbol"],
            "peak": df["peak"],
            "chrom": df["chrom"] if "chrom" in df.columns else "",
            "distance_to_tss": pd.to_numeric(df["distance_to_tss"], errors="coerce") if "distance_to_tss" in df.columns else np.nan,
            "promoter_flag": pd.to_numeric(df["promoter_flag"], errors="coerce") if "promoter_flag" in df.columns else np.nan,
            "snapatac2_cor_score": df["true_cor_score"],
            "snapatac2_abs_cor": df["abs_true_cor_score"],
            "snapatac2_status": df["true_cor_status"],
            "snapatac2_rank": stat_rank_col,
            f"is_stat_top{top_k}": is_stat_top_col,
            "is_stat_strong_010": is_stat_strong_col,
            "native_cis_score": pd.to_numeric(df["native_cis_score"], errors="coerce"),
            "native_cis_signed": pd.to_numeric(df["native_cis_score_signed"], errors="coerce"),
            "native_cis_rank": model_rank_cols["native_cis"],
            f"is_native_top{top_k}": is_model_top_cols["native_cis"],
            f"hit_native_top{top_k}": is_model_top_cols["native_cis"] & is_stat_top_col,
            "gpu_pred_cor_score": pd.to_numeric(df["gpu_pred_cor_score"], errors="coerce"),
            "gpu_pred_cor_signed": pd.to_numeric(df["gpu_pred_cor_score_signed"], errors="coerce"),
            "gpu_pred_cor_rank": model_rank_cols["gpu_pred_cor"],
            f"is_gpu_pred_top{top_k}": is_model_top_cols["gpu_pred_cor"],
            f"hit_gpu_pred_top{top_k}": is_model_top_cols["gpu_pred_cor"] & is_stat_top_col,
            "exact_local_deletion": pd.to_numeric(df["exact_local_deletion"], errors="coerce"),
            "exact_del_rank": model_rank_cols["exact_local_deletion"],
            f"is_exact_del_top{top_k}": is_model_top_cols["exact_local_deletion"],
        }
    )
    full_detail_path = dest / "peak_gene_full_comparison.csv"
    detail.to_csv(full_detail_path, index=False)
    written["full_detail"] = full_detail_path

    union_mask = (
        detail[f"is_stat_top{top_k}"]
        | detail["is_stat_strong_010"]
        | detail[f"is_native_top{top_k}"]
        | detail[f"is_gpu_pred_top{top_k}"]
    )
    union_path = dest / f"peak_gene_top{top_k}_union_comparison.csv"
    detail.loc[union_mask].to_csv(union_path, index=False)
    written["union_detail"] = union_path

    # 可选导出指定基因的单独峰级对照明细
    if genes_filter:
        req_set = {g.strip() for g in genes_filter if g.strip()}
        for req in req_set:
            sub = detail.loc[(detail["gene"] == req) | (detail["gene_symbol"] == req)].copy()
            if len(sub) > 0:
                sub = sub.sort_values(["snapatac2_rank", "native_cis_rank", "peak"], kind="stable")
                safe = re.sub(r"[^A-Za-z0-9_.-]", "_", req)
                sub.to_csv(dest / f"gene_detail_{safe}.csv", index=False)

    # 终端展示代表性基因对比与汇总
    print(f"[导出完成] 运行目录: {resolved_run}")
    print(f"[导出目录] {dest}")
    for m_key, *_ in METHOD_SPECS:
        mdf = pd.DataFrame(method_gene_rows[m_key])
        ok = mdf.loc[mdf["top_peak_status"] == "ok"]
        print(
            f"  - {m_key:22s}: mean Top-{top_k} acc = {ok['a2r_top_peak_accuracy_percent'].mean():.2f}% "
            f"(median = {ok['a2r_top_peak_accuracy_percent'].median():.2f}%, n_genes={len(ok)})"
        )

    rep_sub = side_df.loc[side_df["gene_symbol"].isin(REPRESENTATIVE_SYMBOLS)].copy()
    if len(rep_sub) > 0:
        order_map = {s: i for i, s in enumerate(REPRESENTATIVE_SYMBOLS)}
        rep_sub["_ord"] = rep_sub["gene_symbol"].map(order_map)
        rep_sub = rep_sub.sort_values("_ord").drop(columns="_ord")
    else:
        rep_sub = side_df.head(25)

    show_cols = [
        "gene", "gene_symbol", "n_valid_cor_scores",
        f"native_cis_top{top_k}_overlap", f"native_cis_top{top_k}_accuracy_percent",
        f"gpu_pred_cor_top{top_k}_overlap", f"gpu_pred_cor_top{top_k}_accuracy_percent",
        "n_strong_ref_peaks_010", "native_cis_ref_010_accuracy_percent", "gpu_pred_cor_ref_010_accuracy_percent",
    ]
    print("\n=== 代表性基因与 SnapATAC2 同口径逐基因准确率对比 ===")
    print(rep_sub[show_cols].to_string(index=False))
    return dest, written


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=None, help="指定 E3 运行目录，省略时自动定位 latest E3c/E3b/E3a")
    p.add_argument("--rna", type=Path, default=DEFAULT_RNA_PATH, help="RNA h5ad 路径（仅读取 gene_symbol）")
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--abs-rho-threshold", type=float, default=0.10)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--genes", default=None, help="可选，逗号分隔的 gene ID 或 symbol（如 IGHG1,KRT5,DSP）")
    return p.parse_args(argv)


def main():
    args = parse_args()
    genes_filter = [g.strip() for g in args.genes.split(",")] if args.genes else None
    export_tables(
        run_dir=args.run_dir,
        rna_path=args.rna,
        top_k=args.top_k,
        abs_rho_threshold=args.abs_rho_threshold,
        out_dir=args.out_dir,
        genes_filter=genes_filter,
    )


if __name__ == "__main__":
    main()
