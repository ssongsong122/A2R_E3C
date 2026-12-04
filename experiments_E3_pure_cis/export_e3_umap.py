#!/usr/bin/env python
"""零重训导出 A2R-E3c 测试集（及可选全细胞）预测基因表达的 UMAP 流形对照图、投射检验与 AnnData 文件。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import tarfile
import time
from typing import Optional

import anndata as ad
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
import torch

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

import common_e3 as ce3
from e3_model import SparseGPUDataset, load_e3_checkpoint
from e3_trainer import compute_gene_cell_metrics, evaluate_split_e3

try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem

DEFAULT_BASELINE_DIR = Path("/cloud/cloud-ssd1/A2R/A2R_peak_gene/runs/run_003")
DEFAULT_RNA_PATH = Path("/cloud/cloud-ssd1/data/rna_scvi_8batch_corrected.h5ad")
DEFAULT_ATAC_PATH = Path("/cloud/cloud-ssd1/data/atac_peakvi_processed.h5ad")
DEFAULT_MARKERS = ["KRT14", "KRT10", "KRT5", "DSP", "IGHG1", "CD74", "COL3A1", "CXCL14"]
DEFAULT_META_CANDIDATES = ["cell_type", "celltype", "cell_subtype", "subtype", "cluster", "leiden", "batch"]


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


def resolve_input_paths(args, run_dir: Path) -> tuple[Path, Path, Path, Path]:
    ckpt_path = Path(args.ckpt) if args.ckpt else (run_dir / "model_E3_best.pt")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"未找到模型权重文件: {ckpt_path}")

    summary_path = run_dir / "training_summary.json"
    summary_cfg = {}
    if summary_path.is_file():
        try:
            summary_cfg = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary_cfg = {}

    baseline_dir = Path(args.baseline_dir) if args.baseline_dir else Path(summary_cfg.get("baseline_dir", DEFAULT_BASELINE_DIR))
    rna_path = Path(args.rna_path) if args.rna_path else Path(summary_cfg.get("rna_path", DEFAULT_RNA_PATH))
    atac_path = Path(args.atac_path) if args.atac_path else Path(summary_cfg.get("atac_path", DEFAULT_ATAC_PATH))
    return ckpt_path, baseline_dir, rna_path, atac_path


def load_rna_metadata_lightweight(rna_path: Path, target_cells: list[str], genes: list[str]):
    """仅读取 rna_h5ad 的 obs 与 var 注释列，不加载表达矩阵，节省内存。"""
    if not rna_path.is_file():
        raise FileNotFoundError(f"找不到真实 RNA 文件: {rna_path}")
    with h5py.File(rna_path, "r") as handle:
        obs = read_elem(handle["obs"])
        var = read_elem(handle["var"])

    obs.index = obs.index.astype(str)
    var.index = var.index.astype(str)
    obs_aligned = obs.reindex(target_cells)

    id_to_symbol = {g: g for g in genes}
    symbol_to_id = {g.upper(): g for g in genes}
    if "feature_name" in var.columns:
        direct = {str(idx): str(val).strip() for idx, val in zip(var.index, var["feature_name"])}
        norm_map = {normalize_gene_identifier(idx): str(val).strip() for idx, val in zip(var.index, var["feature_name"])}
        for g in genes:
            sym = direct.get(g) or norm_map.get(normalize_gene_identifier(g), "")
            if sym and sym not in {"nan", "None", "NA"}:
                id_to_symbol[g] = sym
                symbol_to_id.setdefault(sym.upper(), g)
    return obs_aligned, id_to_symbol, symbol_to_id


def prepare_h5ad_strings(obj: ad.AnnData) -> None:
    """将新版 pandas 可空字符串列转换为 AnnData 全版本兼容的 object/Categorical 格式。"""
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


def cluster_leiden_or_kmeans(adata_obj: ad.AnnData, key_added: str, resolution: float, seed: int) -> str:
    """优先使用 Scanpy Leiden 聚类；缺失 leidenalg/igraph 时平滑降级为 PCA 空间 KMeans。"""
    try:
        sc.tl.leiden(adata_obj, resolution=resolution, key_added=key_added, random_state=seed)
        return "leiden"
    except Exception:
        try:
            sc.tl.leiden(
                adata_obj, resolution=resolution, key_added=key_added,
                random_state=seed, flavor="igraph", n_iterations=2,
            )
            return "leiden_igraph"
        except Exception as exc:
            print(f"[警告] sc.tl.leiden 不可用 ({type(exc).__name__}: {exc})，降级采用 PCA KMeans。", flush=True)
            pca_mat = adata_obj.obsm["X_pca"]
            n_clusters = max(4, min(18, int(np.sqrt(adata_obj.n_obs / 40.0))))
            km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
            adata_obj.obs[key_added] = pd.Categorical(km.fit_predict(pca_mat).astype(str))
            return "kmeans_fallback"


def make_discrete_palette(categories: list[str]) -> dict[str, tuple[float, float, float, float]]:
    palette = []
    for cmap_name in ("tab20", "tab20b", "tab20c"):
        cmap = plt.get_cmap(cmap_name)
        palette.extend([cmap(i) for i in range(cmap.N)])
    n_cat = len(categories)
    if n_cat > len(palette):
        hsv = plt.get_cmap("hsv")
        palette.extend([hsv(i / max(n_cat, 1)) for i in range(n_cat)])
    return {cat: palette[i] for i, cat in enumerate(categories)}


def plot_categorical_panel(
    ax,
    coords: np.ndarray,
    labels: np.ndarray,
    palette_map: dict[str, tuple[float, float, float, float]],
    title: str,
    *,
    seed: int = 42,
    point_size: float = 4.0,
    alpha: float = 0.72,
    show_legend: bool = True,
    legend_title: str = "Cluster",
):
    coords = np.asarray(coords, dtype=np.float32)
    labels_str = np.asarray(labels).astype(str)
    valid = np.isfinite(coords).all(axis=1)
    coords = coords[valid]
    labels_str = labels_str[valid]

    categories = list(palette_map.keys())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(coords))
    coords_shuf = coords[order]
    labels_shuf = labels_str[order]
    colors_shuf = [palette_map.get(lbl, (0.7, 0.7, 0.7, 0.6)) for lbl in labels_shuf]

    ax.scatter(
        coords_shuf[:, 0], coords_shuf[:, 1],
        c=colors_shuf, s=point_size, alpha=alpha, linewidths=0, rasterized=True,
    )
    for cat in categories:
        mask = labels_shuf == cat
        if np.sum(mask) < 15:
            continue
        mx = float(np.median(coords_shuf[mask, 0]))
        my = float(np.median(coords_shuf[mask, 1]))
        ax.text(
            mx, my, cat,
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#475569", alpha=0.78, linewidth=0.45),
        )

    if show_legend and len(categories) <= 24:
        ncol = 1 if len(categories) <= 12 else 2
        handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor=palette_map[c], markersize=5.2, label=c)
            for c in categories
        ]
        ax.legend(
            handles=handles, title=legend_title, loc="upper left", bbox_to_anchor=(1.01, 1.0),
            frameon=True, facecolor="white", framealpha=0.9, fontsize=7.2, title_fontsize=8.0, ncol=ncol,
        )

    ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
    ax.set_xlabel("UMAP 1", fontsize=9.0)
    ax.set_ylabel("UMAP 2", fontsize=9.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def sort_cluster_categories(labels: np.ndarray) -> list[str]:
    uniq = sorted({str(x) for x in labels}, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    return uniq


def resolve_marker_genes(
    requested_markers: Optional[str],
    genes: list[str],
    id_to_symbol: dict[str, str],
    symbol_to_id: dict[str, str],
    test_gene_df: pd.DataFrame,
    max_markers: int = 6,
) -> list[str]:
    raw_list = (
        [x.strip() for x in requested_markers.split(",") if x.strip()]
        if requested_markers else list(DEFAULT_MARKERS)
    )
    chosen = []
    gene_set = set(genes)
    for item in raw_list:
        gid = None
        if item in gene_set:
            gid = item
        elif item.upper() in symbol_to_id:
            gid = symbol_to_id[item.upper()]
        if gid and gid not in chosen:
            chosen.append(gid)
        if len(chosen) >= max_markers:
            return chosen

    # 若预设 marker 在候选集内不足 max_markers，从高相关性基因补足
    ranked = test_gene_df.sort_values("pearson", ascending=False)["gene"].tolist()
    for gid in ranked:
        if gid not in chosen:
            chosen.append(gid)
        if len(chosen) >= max_markers:
            break
    return chosen


def parse_args():
    parser = argparse.ArgumentParser(description="零重训生成 A2R-E3c 预测基因表达 UMAP 可视化与对照报告。")
    parser.add_argument("--run-dir", type=Path, default=None, help="E3c 运行目录（默认读取 runs/E3c/latest_run.txt）")
    parser.add_argument("--ckpt", type=Path, default=None, help="模型权重路径（默认 <run-dir>/model_E3_best.pt）")
    parser.add_argument("--baseline-dir", type=Path, default=None, help="run_003 基线元数据目录")
    parser.add_argument("--rna-path", type=Path, default=None, help="真实 RNA h5ad 路径")
    parser.add_argument("--atac-path", type=Path, default=None, help="ATAC PeakVI h5ad 路径")
    parser.add_argument("--out-dir", type=Path, default=None, help="输出目录（默认 <run-dir>/umap_visualization）")
    parser.add_argument("--device", type=str, default="auto", help="推理设备: auto / cuda / cpu")
    parser.add_argument("--batch-size", type=int, default=2048, help="前向推理 batch size")
    parser.add_argument("--n-pcs", type=int, default=30, help="PCA 主成分数")
    parser.add_argument("--n-neighbors", type=int, default=20, help="Scanpy 邻接图 K 邻居数")
    parser.add_argument("--k-proj", type=int, default=15, help="参考空间加权投射 K 邻居数")
    parser.add_argument("--resolution", type=float, default=0.5, help="Leiden 聚类分辨率")
    parser.add_argument("--color-by", type=str, default=None, help="逗号分隔的 obs 注释列名（如 cell_type,batch）")
    parser.add_argument("--markers", type=str, default=None, help="逗号分隔的待可视化基因列表（支持 gene symbol 或 Ensembl ID）")
    parser.add_argument("--include-all-cells", action="store_true", help="是否额外导出全量 88,924 细胞的预测 UMAP 与 h5ad")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子")
    return parser.parse_args()


def main():
    t0 = time.perf_counter()
    args = parse_args()
    ce3.assert_debug_enabled()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_dir = resolve_run_dir(args.run_dir)
    ckpt_path, baseline_dir, rna_path, atac_path = resolve_input_paths(args, run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (run_dir / "umap_visualization")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    print(f"[UMAP] run_dir = {run_dir}")
    print(f"[UMAP] ckpt = {ckpt_path} | device = {device}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    data = SparseGPUDataset(
        baseline_dir, rna_path, atac_path,
        device=device, snap_cache_dir=None, var_eps=1e-3,
    )
    try:
        model = load_e3_checkpoint(ckpt, data)
        use_amp = device.type == "cuda"
        t_inf = time.perf_counter()
        _, _, y_pred_test, _, y_true_test = evaluate_split_e3(
            model, data, "test", args.batch_size,
            use_global=model.use_global, use_context_gate=model.use_context_gate, use_amp=use_amp,
        )
        infer_test_sec = time.perf_counter() - t_inf

        y_pred_test = np.clip(np.nan_to_num(y_pred_test, nan=0.0, posinf=20.0, neginf=0.0), 0.0, 20.0).astype(np.float32)
        y_true_test = np.clip(np.nan_to_num(y_true_test, nan=0.0, posinf=20.0, neginf=0.0), 0.0, 20.0).astype(np.float32)
        y_true_train = data.splits["train"].target.detach().cpu().numpy().astype(np.float32)
        y_true_train = np.clip(np.nan_to_num(y_true_train, nan=0.0, posinf=20.0, neginf=0.0), 0.0, 20.0).astype(np.float32)

        test_gene_df, test_recon_sum = compute_gene_cell_metrics(y_true_test, y_pred_test, data.genes)
        test_gene_df.to_csv(out_dir / "test_per_gene_correlation.csv", index=False)
        test_cells = list(data.splits["test"].cells)

        print(f"[UMAP] Test 确定性推理完成 ({infer_test_sec:.2f}s) | Mean Gene r = {test_recon_sum['mean_gene_pearson']:.4f}")
        obs_test, id_to_symbol, symbol_to_id = load_rna_metadata_lightweight(rna_path, test_cells, data.genes)

        # ==================================================================
        # 1. 视角 A：回顾性投射对齐至真实 Test RNA 参考空间
        #    说明：PCA/Scaler 仅在 Train RNA 拟合；但 KNN 投射与聚类标签依托真实 Test RNA 流形建立，
        #    仅作回顾性亚型定位可视化，不等同于脱离目标 RNA 的前瞻新细胞独立部署验证（修复 N05）。
        # ==================================================================
        train_var = y_true_train.var(axis=0)
        ref_gene_mask = train_var > 1e-8
        if int(ref_gene_mask.sum()) < 10:
            ref_gene_mask = np.ones(len(data.genes), dtype=bool)
        n_pcs_ref = min(args.n_pcs, int(ref_gene_mask.sum()) - 1, len(test_cells) - 1, len(y_true_train) - 1)

        scaler_ref = StandardScaler(with_mean=True, with_std=True)
        train_scaled_ref = np.clip(scaler_ref.fit_transform(y_true_train[:, ref_gene_mask]), -10.0, 10.0).astype(np.float32)
        pca_ref = PCA(n_components=n_pcs_ref, random_state=args.seed)
        pca_ref.fit(train_scaled_ref)

        true_test_scaled = np.clip(scaler_ref.transform(y_true_test[:, ref_gene_mask]), -10.0, 10.0).astype(np.float32)
        true_test_pca = pca_ref.transform(true_test_scaled).astype(np.float32)

        pred_test_scaled_ref = np.clip(scaler_ref.transform(y_pred_test[:, ref_gene_mask]), -10.0, 10.0).astype(np.float32)
        pred_test_pca_ref = pca_ref.transform(pred_test_scaled_ref).astype(np.float32)

        adata_true = ad.AnnData(X=y_true_test)
        adata_true.obs_names = pd.Index(test_cells)
        adata_true.var_names = pd.Index(data.genes)
        adata_true.var["gene_symbol"] = [id_to_symbol[g] for g in data.genes]
        adata_true.obsm["X_pca"] = true_test_pca
        for col in obs_test.columns:
            adata_true.obs[col] = obs_test[col].values

        sc.pp.neighbors(adata_true, n_neighbors=args.n_neighbors, use_rep="X_pca", random_state=args.seed)
        sc.tl.umap(adata_true, random_state=args.seed)
        true_cluster_method = cluster_leiden_or_kmeans(adata_true, "true_leiden", args.resolution, args.seed)
        true_umap = adata_true.obsm["X_umap"].astype(np.float32)
        true_labels = adata_true.obs["true_leiden"].astype(str).to_numpy()

        # 距离加权 KNN 投射至真实 RNA UMAP 流形
        k_proj = min(args.k_proj, len(test_cells))
        nn_proj = NearestNeighbors(n_neighbors=k_proj)
        nn_proj.fit(true_test_pca)
        dists, nn_idx = nn_proj.kneighbors(pred_test_pca_ref)
        weights = 1.0 / (dists + 1e-6)
        weights /= weights.sum(axis=1, keepdims=True)
        pred_umap_projected = np.einsum("ij,ijk->ik", weights, true_umap[nn_idx]).astype(np.float32)

        knn_cls = KNeighborsClassifier(n_neighbors=k_proj, weights="distance")
        knn_cls.fit(true_test_pca, true_labels)
        pred_projected_labels = knn_cls.predict(pred_test_pca_ref).astype(str)

        proj_acc = float(np.mean(pred_projected_labels == true_labels))
        proj_ari = float(adjusted_rand_score(true_labels, pred_projected_labels))
        proj_nmi = float(normalized_mutual_info_score(true_labels, pred_projected_labels))
        proj_umap_dist = np.linalg.norm(pred_umap_projected - true_umap, axis=1).astype(np.float32)

        # ==================================================================
        # 2. 视角 B：完全独立的预测 RNA 自建 UMAP（真实检验自身流形几何）
        # ==================================================================
        pred_var = y_pred_test.var(axis=0)
        pred_gene_mask = pred_var > 1e-8
        if int(pred_gene_mask.sum()) < 10:
            pred_gene_mask = np.ones(len(data.genes), dtype=bool)
        n_pcs_self = min(args.n_pcs, int(pred_gene_mask.sum()) - 1, len(test_cells) - 1)

        scaler_self = StandardScaler(with_mean=True, with_std=True)
        pred_self_scaled = np.clip(scaler_self.fit_transform(y_pred_test[:, pred_gene_mask]), -10.0, 10.0).astype(np.float32)
        pca_self = PCA(n_components=n_pcs_self, random_state=args.seed)
        pred_self_pca = pca_self.fit_transform(pred_self_scaled).astype(np.float32)

        adata_pred = ad.AnnData(X=y_pred_test)
        adata_pred.obs_names = pd.Index(test_cells)
        adata_pred.var_names = pd.Index(data.genes)
        adata_pred.var["gene_symbol"] = [id_to_symbol[g] for g in data.genes]
        adata_pred.obsm["X_pca"] = pred_self_pca
        adata_pred.obsm["X_pca_in_true_ref"] = pred_test_pca_ref
        adata_pred.obsm["X_umap_projected"] = pred_umap_projected
        for col in obs_test.columns:
            adata_pred.obs[col] = obs_test[col].values
        adata_pred.obs["true_leiden"] = pd.Categorical(true_labels)
        adata_pred.obs["pred_projected_leiden"] = pd.Categorical(pred_projected_labels)
        adata_pred.obs["umap_projection_distance"] = proj_umap_dist

        sc.pp.neighbors(adata_pred, n_neighbors=args.n_neighbors, use_rep="X_pca", random_state=args.seed)
        sc.tl.umap(adata_pred, random_state=args.seed)
        self_cluster_method = cluster_leiden_or_kmeans(adata_pred, "pred_self_leiden", args.resolution, args.seed)
        pred_self_umap = adata_pred.obsm["X_umap"].astype(np.float32)
        pred_self_labels = adata_pred.obs["pred_self_leiden"].astype(str).to_numpy()
        adata_true.obs["pred_self_leiden"] = pd.Categorical(pred_self_labels)

        self_ari = float(adjusted_rand_score(true_labels, pred_self_labels))
        self_nmi = float(normalized_mutual_info_score(true_labels, pred_self_labels))

        # 导出 h5ad（安全字符串转换）与坐标表
        prepare_h5ad_strings(adata_true)
        prepare_h5ad_strings(adata_pred)
        adata_true.write_h5ad(out_dir / "true_rna_test_umap.h5ad")
        adata_pred.write_h5ad(out_dir / "pred_rna_test_umap.h5ad")

        coord_df = pd.DataFrame({
            "cell_barcode": test_cells,
            "true_umap_1": true_umap[:, 0],
            "true_umap_2": true_umap[:, 1],
            "pred_self_umap_1": pred_self_umap[:, 0],
            "pred_self_umap_2": pred_self_umap[:, 1],
            "pred_proj_umap_1": pred_umap_projected[:, 0],
            "pred_proj_umap_2": pred_umap_projected[:, 1],
            "true_leiden": true_labels,
            "pred_self_leiden": pred_self_labels,
            "pred_projected_leiden": pred_projected_labels,
            "umap_projection_distance": proj_umap_dist,
        })
        coord_df.to_csv(out_dir / "test_umap_coordinates.csv", index=False)

        # ==================================================================
        # 3. 出版级多视角 PNG 出图
        # ==================================================================
        true_cats = sort_cluster_categories(true_labels)
        true_palette = make_discrete_palette(true_cats)
        self_cats = sort_cluster_categories(pred_self_labels)
        self_palette = make_discrete_palette(self_cats)

        generated_pngs = []

        # Fig 1: 2x2 核心对照总览
        fig, axes = plt.subplots(2, 2, figsize=(16.0, 12.6))
        plot_categorical_panel(
            axes[0, 0], true_umap, true_labels, true_palette,
            f"True scRNA-seq UMAP (Test n={len(test_cells):,})\nColored by True {true_cluster_method.upper()}",
            seed=args.seed, show_legend=False, legend_title="True Cluster",
        )
        plot_categorical_panel(
            axes[0, 1], pred_self_umap, true_labels, true_palette,
            "E3c Predicted RNA Independent Self-UMAP\nColored by True RNA Cluster (Structure Preservation)",
            seed=args.seed, show_legend=True, legend_title="True Cluster",
        )
        plot_categorical_panel(
            axes[1, 0], pred_self_umap, pred_self_labels, self_palette,
            f"E3c Predicted RNA Independent Self-UMAP\nColored by Predicted {self_cluster_method.upper()} (ARI={self_ari:.3f}, NMI={self_nmi:.3f})",
            seed=args.seed, show_legend=False, legend_title="Pred Cluster",
        )
        if len(self_cats) <= 24:
            handles_self = [
                Line2D([0], [0], marker="o", color="none", markerfacecolor=self_palette[c], markersize=5.0, label=c)
                for c in self_cats
            ]
            axes[1, 0].legend(
                handles=handles_self, title="Pred Cluster", loc="upper center", bbox_to_anchor=(0.5, -0.11),
                frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2, title_fontsize=8.0,
                ncol=min(8, max(3, len(self_cats))),
            )
        # Panel 4: Overlay projected onto true UMAP background
        ax_ov = axes[1, 1]
        ax_ov.scatter(true_umap[:, 0], true_umap[:, 1], c="#cbd5e1", s=2.2, alpha=0.22, linewidths=0, rasterized=True)
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(test_cells))
        ov_colors = [true_palette[lbl] for lbl in true_labels[perm]]
        ax_ov.scatter(
            pred_umap_projected[perm, 0], pred_umap_projected[perm, 1],
            c=ov_colors, s=3.8, alpha=0.58, linewidths=0, rasterized=True,
        )
        ax_ov.set_title(
            f"E3c Projected to True UMAP Reference\nTransfer Acc={proj_acc*100:.1f}%, ARI={proj_ari:.3f}, Mean Gene r={test_recon_sum['mean_gene_pearson']:.4f}",
            fontsize=11.0, fontweight="bold", pad=8,
        )
        ax_ov.set_xlabel("True Reference UMAP 1", fontsize=9.0)
        ax_ov.set_ylabel("True Reference UMAP 2", fontsize=9.0)
        ax_ov.spines["top"].set_visible(False)
        ax_ov.spines["right"].set_visible(False)

        fig.suptitle("A2R-E3c Predicted vs True Gene Expression UMAP Overview (Test Split)", fontsize=14.5, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0.0, 0.0, 0.96, 0.97])
        fig1_path = out_dir / "Fig1_true_vs_pred_self_umap.png"
        fig.savefig(fig1_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        generated_pngs.append(fig1_path.name)

        # Fig 2: 1x3 投射对齐与逐细胞误差热图
        fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.6))
        plot_categorical_panel(
            axes[0], true_umap, true_labels, true_palette,
            "True RNA Reference UMAP", seed=args.seed, show_legend=False,
        )
        plot_categorical_panel(
            axes[1], pred_umap_projected, true_labels, true_palette,
            f"E3c Projected UMAP (True Labels)\nAcc={proj_acc*100:.1f}% | NMI={proj_nmi:.3f}",
            seed=args.seed, legend_title="True Cluster",
        )
        vmax_err = float(np.percentile(proj_umap_dist, 98))
        sc_err = axes[2].scatter(
            pred_umap_projected[:, 0], pred_umap_projected[:, 1],
            c=proj_umap_dist, cmap="magma_r", s=4.0, alpha=0.78,
            vmin=0.0, vmax=max(vmax_err, 0.1), linewidths=0, rasterized=True,
        )
        cb = fig.colorbar(sc_err, ax=axes[2], fraction=0.046, pad=0.04)
        cb.set_label("L2 UMAP Shift", fontsize=9.0)
        axes[2].set_title(
            f"Per-Cell Projection Error\nMedian={np.median(proj_umap_dist):.2f}, Mean={np.mean(proj_umap_dist):.2f}",
            fontsize=11.0, fontweight="bold", pad=8,
        )
        axes[2].set_xlabel("Reference UMAP 1", fontsize=9.0)
        axes[2].set_ylabel("Reference UMAP 2", fontsize=9.0)
        axes[2].spines["top"].set_visible(False)
        axes[2].spines["right"].set_visible(False)

        fig.suptitle("Reference Manifold Projection Alignment & Per-Cell Error Diagnostics", fontsize=14.0, fontweight="bold", y=1.02)
        fig.tight_layout()
        fig2_path = out_dir / "Fig2_projection_alignment_and_error.png"
        fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        generated_pngs.append(fig2_path.name)

        # Fig 3: 2xN 代表性 Marker 基因表达在 True vs Pred Self-UMAP 的空间保留对比
        marker_ids = resolve_marker_genes(args.markers, data.genes, id_to_symbol, symbol_to_id, test_gene_df, max_markers=6)
        gene_idx_map = {g: idx for idx, g in enumerate(data.genes)}
        gene_r_map = dict(zip(test_gene_df["gene"], test_gene_df["pearson"]))
        n_m = len(marker_ids)
        if n_m > 0:
            fig, axes = plt.subplots(2, n_m, figsize=(3.8 * n_m, 7.6), squeeze=False)
            for ci, gid in enumerate(marker_ids):
                gi = gene_idx_map[gid]
                sym = id_to_symbol.get(gid, gid)
                r_val = float(gene_r_map.get(gid, np.nan))
                t_vals = y_true_test[:, gi]
                p_vals = y_pred_test[:, gi]
                vmax = float(max(np.percentile(t_vals, 99), np.percentile(p_vals, 99), 0.25))

                ord_t = np.argsort(t_vals)
                ord_p = np.argsort(p_vals)
                s0 = axes[0, ci].scatter(
                    true_umap[ord_t, 0], true_umap[ord_t, 1],
                    c=t_vals[ord_t], cmap="viridis", vmin=0.0, vmax=vmax,
                    s=3.2, alpha=0.82, linewidths=0, rasterized=True,
                )
                axes[0, ci].set_title(f"{sym} (True RNA)", fontsize=10.5, fontweight="bold")
                axes[0, ci].set_xticks([])
                axes[0, ci].set_yticks([])
                fig.colorbar(s0, ax=axes[0, ci], fraction=0.046, pad=0.03)

                s1 = axes[1, ci].scatter(
                    pred_self_umap[ord_p, 0], pred_self_umap[ord_p, 1],
                    c=p_vals[ord_p], cmap="viridis", vmin=0.0, vmax=vmax,
                    s=3.2, alpha=0.82, linewidths=0, rasterized=True,
                )
                axes[1, ci].set_title(f"{sym} (E3c Pred, r={r_val:.3f})", fontsize=10.5, fontweight="bold")
                axes[1, ci].set_xticks([])
                axes[1, ci].set_yticks([])
                fig.colorbar(s1, ax=axes[1, ci], fraction=0.046, pad=0.03)

            axes[0, 0].set_ylabel("True RNA UMAP", fontsize=10.5, fontweight="bold")
            axes[1, 0].set_ylabel("E3c Self-UMAP", fontsize=10.5, fontweight="bold")
            fig.suptitle("Marker Gene Spatial Expression: True RNA vs E3c Predicted RNA (Shared Color Scale)", fontsize=13.5, fontweight="bold", y=0.995)
            fig.tight_layout(rect=[0.01, 0.0, 0.99, 0.96])
            fig3_path = out_dir / "Fig3_marker_genes_true_vs_pred_umap.png"
            fig.savefig(fig3_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            generated_pngs.append(fig3_path.name)

        # Fig 4: 若 rna_h5ad.obs 包含有效的生物学注释或批次列，做额外对比图
        requested_cols = (
            [c.strip() for c in args.color_by.split(",") if c.strip()]
            if args.color_by else DEFAULT_META_CANDIDATES
        )
        valid_meta_cols = []
        for col in requested_cols:
            if col not in obs_test.columns:
                continue
            vals = obs_test[col].astype("string").fillna("NA").str.strip()
            n_u = int(vals.nunique())
            if 2 <= n_u <= 45:
                valid_meta_cols.append(col)
            if len(valid_meta_cols) >= 2:
                break

        if valid_meta_cols:
            fig, axes = plt.subplots(len(valid_meta_cols), 2, figsize=(15.0, 5.8 * len(valid_meta_cols)), squeeze=False)
            for ri, col in enumerate(valid_meta_cols):
                m_labels = obs_test[col].astype("string").fillna("NA").str.strip().to_numpy().astype(str)
                m_cats = sort_cluster_categories(m_labels)
                m_pal = make_discrete_palette(m_cats)
                plot_categorical_panel(
                    axes[ri, 0], true_umap, m_labels, m_pal,
                    f"True RNA UMAP ({col})", seed=args.seed, show_legend=False,
                )
                plot_categorical_panel(
                    axes[ri, 1], pred_self_umap, m_labels, m_pal,
                    f"E3c Self-UMAP ({col})", seed=args.seed, show_legend=True, legend_title=col,
                )
            fig.suptitle("Biological Annotation / Batch Preservation Across True and E3c Predicted UMAP", fontsize=13.5, fontweight="bold", y=0.995)
            fig.tight_layout(rect=[0.0, 0.0, 0.95, 0.97])
            fig4_path = out_dir / "Fig4_obs_metadata_umap.png"
            fig.savefig(fig4_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            generated_pngs.append(fig4_path.name)
        else:
            print("[提示] obs 中未检测到合适的分类注释列，跳过 Fig4_obs_metadata_umap.png。", flush=True)

        # 可选 Fig 5: 全量 88,924 细胞推理与 UMAP
        all_cells_summary = None
        if args.include_all_cells:
            print("[UMAP] 开始对全部 train + val + test 细胞执行确定性推理...", flush=True)
            n_all = len(data.cells)
            y_pred_all = np.zeros((n_all, data.n_genes), dtype=np.float32)
            split_tags = np.empty(n_all, dtype=object)
            for sp_name, sp_idx in (("train", data.train_idx), ("val", data.val_idx)):
                _, _, yp, _, _ = evaluate_split_e3(
                    model, data, sp_name, args.batch_size,
                    use_global=model.use_global, use_context_gate=model.use_context_gate, use_amp=use_amp,
                )
                y_pred_all[sp_idx] = np.clip(np.nan_to_num(yp, nan=0.0, posinf=20.0, neginf=0.0), 0.0, 20.0)
                split_tags[sp_idx] = sp_name
            y_pred_all[data.test_idx] = y_pred_test
            split_tags[data.test_idx] = "test"

            scaler_all = StandardScaler(with_mean=True, with_std=True)
            all_scaled = np.clip(scaler_all.fit_transform(y_pred_all[:, pred_gene_mask]), -10.0, 10.0).astype(np.float32)
            pca_all = PCA(n_components=n_pcs_self, random_state=args.seed).fit_transform(all_scaled).astype(np.float32)

            adata_all = ad.AnnData(X=y_pred_all)
            adata_all.obs_names = pd.Index(data.cells)
            adata_all.var_names = pd.Index(data.genes)
            adata_all.obsm["X_pca"] = pca_all
            adata_all.obs["split"] = pd.Categorical(split_tags.astype(str))
            sc.pp.neighbors(adata_all, n_neighbors=min(30, args.n_neighbors + 10), use_rep="X_pca", random_state=args.seed)
            sc.tl.umap(adata_all, random_state=args.seed)
            all_cluster_method = cluster_leiden_or_kmeans(adata_all, "pred_all_leiden", args.resolution, args.seed)
            prepare_h5ad_strings(adata_all)
            adata_all.write_h5ad(out_dir / "pred_rna_all_cells_umap.h5ad")

            all_umap = adata_all.obsm["X_umap"].astype(np.float32)
            all_labels = adata_all.obs["pred_all_leiden"].astype(str).to_numpy()
            fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
            split_pal = {"train": (0.23, 0.51, 0.96, 0.55), "val": (0.96, 0.62, 0.04, 0.70), "test": (0.06, 0.73, 0.51, 0.75)}
            plot_categorical_panel(
                axes[0], all_umap, split_tags.astype(str), split_pal,
                f"All Cells E3c Predicted UMAP (n={n_all:,})\nColored by Split (train/val/test Mixed Well?)",
                seed=args.seed, point_size=1.2, alpha=0.45, show_legend=False, legend_title="Split",
            )
            split_handles = [
                Line2D([0], [0], marker="o", color="none", markerfacecolor=split_pal[k], markersize=5.2, label=k)
                for k in ("train", "val", "test")
            ]
            axes[0].legend(
                handles=split_handles, title="Split", loc="upper center", bbox_to_anchor=(0.5, -0.10),
                ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, title_fontsize=8.5,
            )
            all_cats = sort_cluster_categories(all_labels)
            all_pal = make_discrete_palette(all_cats)
            plot_categorical_panel(
                axes[1], all_umap, all_labels, all_pal,
                f"All Cells E3c Predicted UMAP\nColored by {all_cluster_method.upper()}",
                seed=args.seed, point_size=1.2, alpha=0.45, legend_title="All Cluster",
            )
            fig.tight_layout()
            fig5_path = out_dir / "Fig5_all_cells_pred_self_umap.png"
            fig.savefig(fig5_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            generated_pngs.append(fig5_path.name)
            all_cells_summary = {"n_all_cells": int(n_all), "cluster_method": all_cluster_method, "n_clusters": len(all_cats)}

        # ==================================================================
        # 4. 导出摘要 JSON、中文解读报告与便捷回传压缩包
        # ==================================================================
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_dir": str(run_dir),
            "ckpt_path": str(ckpt_path),
            "n_test_cells": int(len(test_cells)),
            "n_genes": int(data.n_genes),
            "infer_test_seconds": float(infer_test_sec),
            "total_elapsed_seconds": float(time.perf_counter() - t0),
            "test_reconstruction": test_recon_sum,
            "umap_params": {
                "n_pcs_ref": int(n_pcs_ref),
                "n_pcs_self": int(n_pcs_self),
                "n_neighbors": int(args.n_neighbors),
                "k_proj": int(k_proj),
                "resolution": float(args.resolution),
                "true_cluster_method": true_cluster_method,
                "self_cluster_method": self_cluster_method,
            },
            "reference_projection_metrics": {
                "n_true_clusters": len(true_cats),
                "projected_cluster_accuracy": proj_acc,
                "projected_cluster_ari": proj_ari,
                "projected_cluster_nmi": proj_nmi,
                "mean_umap_projection_distance": float(np.mean(proj_umap_dist)),
                "median_umap_projection_distance": float(np.median(proj_umap_dist)),
            },
            "independent_self_umap_metrics": {
                "n_pred_self_clusters": len(self_cats),
                "self_cluster_ari": self_ari,
                "self_cluster_nmi": self_nmi,
            },
            "visualized_markers": [f"{id_to_symbol[g]} ({g})" for g in marker_ids],
            "obs_metadata_columns_plotted": valid_meta_cols,
            "generated_pngs": generated_pngs,
            "all_cells_umap": all_cells_summary,
        }
        ce3.save_json(summary, out_dir / "E3c_umap_summary.json")

        md_lines = [
            "# A2R-E3c 预测基因表达 UMAP 可视化与聚类一致性报告",
            "",
            f"- 模型目录：`{run_dir}`",
            f"- 测试集样本：`{len(test_cells):,}` 个细胞 × `{data.n_genes}` 个基因（确定性推理耗时 `{infer_test_sec:.2f} s`）",
            f"- 表达重构指标：Mean Gene Pearson **`{test_recon_sum['mean_gene_pearson']:.4f}`**（中位数 `{test_recon_sum['median_gene_pearson']:.4f}`） | Mean Gene Spearman **`{test_recon_sum['mean_gene_spearman']:.4f}`** | Mean Cell Pearson **`{test_recon_sum['mean_cell_pearson']:.4f}`**",
            "",
            "## 双视角 UMAP 定量评估",
            "",
            "| 评估视角 | 核心含义 | 核心指标 |",
            "|---|---|---|",
            f"| 视角 A：回顾性投射至真实 Test RNA 参考流形（PCA 仅 Train 拟合；KNN 依托真实 Test 参考） | 给定真实 Test RNA 参考空间下的回顾性邻域对齐情况（标签为无监督聚类簇，非人工细胞类型注释；非前瞻独立部署指标） | 标签迁移准确率 = **`{proj_acc*100:.2f}%`**, ARI = **`{proj_ari:.4f}`**, NMI = **`{proj_nmi:.4f}`**, 中位空间偏移 = `{np.median(proj_umap_dist):.3f}` |",
            f"| 视角 B：预测 RNA 完全独立自建 UMAP | 不依赖真实 Test 坐标，独立检验预测表达自身流形结构与无监督聚类一致性 | 独立聚类 vs 真实聚类 ARI = **`{self_ari:.4f}`**, NMI = **`{self_nmi:.4f}`**（独立发现 `{len(self_cats)}` 群 vs 真实 `{len(true_cats)}` 群） |",
            "",
            "## 输出图表说明",
            "",
        ]
        for p_name in generated_pngs:
            md_lines.append(f"- `{p_name}`")
        md_lines.extend([
            "",
            "## 轻量回传压缩包",
            "- 全部 PNG 图表、UMAP 坐标表（`test_umap_coordinates.csv`）、汇总 JSON 与本报告已自动打包为 `E3c_umap_results.tar.gz`，可直接下载到本地查看。",
        ])
        report_path = out_dir / "E3c_umap_report.md"
        report_path.write_text("\n".join(md_lines), encoding="utf-8")

        tar_path = out_dir / "E3c_umap_results.tar.gz"
        pack_files = [
            *(out_dir / name for name in generated_pngs),
            out_dir / "E3c_umap_summary.json",
            out_dir / "E3c_umap_report.md",
            out_dir / "test_umap_coordinates.csv",
            out_dir / "test_per_gene_correlation.csv",
        ]
        with tarfile.open(tar_path, "w:gz") as tar:
            for fp in pack_files:
                if fp.is_file():
                    tar.add(fp, arcname=fp.name)

        print(f"\n[UMAP 导出完成] 共生成 {len(generated_pngs)} 张图，输出目录: {out_dir}")
        print(f"[轻量化回传包] {tar_path} ({tar_path.stat().st_size / 1024**2:.2f} MB)")
    finally:
        data.close()


if __name__ == "__main__":
    main()
