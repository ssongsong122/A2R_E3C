"""A2R-E3c 维度消融实验计划（2026DimChange）基础配置、理论参数核算与实验矩阵定义。

严格遵循《A2R-E3c_维度消融实验计划.md》：
- 仅研究 Gene/Peak Embedding 维度 d、Global Encoder 隐藏维度 H、Context Gate 低秩维度 r；
- 保持 FastSparseCisA2R 默认结构与全部原始超参数（d=64, H=256, r=16）100% 一致；
- 不修改原 experiments_E3_pure_cis/ 中的任何冻结代码。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Optional

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
E3_SUITE_ROOT = REPO_ROOT / "experiments_E3_pure_cis"

# 六批共识峰数据集默认服务器路径（与 experiments_E3_pure_cis/README.md 保持一致）
DEFAULT_BASELINE_DIR = Path("/cloud/cloud-ssd1/A2R/A2R_peak_gene/baseline_consensus")
DEFAULT_RNA_PATH = Path("/cloud/cloud-ssd1/data/rna_scvi_8batch_corrected.h5ad")
DEFAULT_ATAC_PATH = Path("/cloud/cloud-ssd1/data/atac_consensus_peakvi.h5ad")
DEFAULT_SNAP_CACHE_DIR = Path("/cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_snap_cache_consensus_v2")
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "dimension_ablation"

# 计划第 1 节登记的六批共识峰理论配置（用于前置核验对比）
EXPECTED_6BATCH_SPEC: dict[str, int] = {
    "n_cells": 70_093,
    "n_local_peaks": 123_207,
    "n_genes": 1_877,
    "n_edges": 173_148,
    "peakvi_dim": 20,
    "d_model": 64,
    "global_hidden": 256,
    "d_gate": 16,
    "total_params": 10_718_323,
}

# 默认基线维度
BASELINE_DIMS: tuple[int, int, int] = (64, 256, 16)

# 计划第 3 节各轮次维度搜索顺序
# Round 1 建议顺序：E64 -> E16 -> E32 -> E08 -> E04
ROUND1_D_ORDER: tuple[tuple[str, int], ...] = (
    ("E64", 64),
    ("E16", 16),
    ("E32", 32),
    ("E08", 8),
    ("E04", 4),
)
ROUND2_H_ORDER: tuple[tuple[str, int], ...] = (
    ("H256", 256),
    ("H128", 128),
    ("H64", 64),
    ("H32", 32),
)
ROUND3_R_ORDER: tuple[tuple[str, int], ...] = (
    ("R16", 16),
    ("R08", 8),
    ("R04", 4),
    ("R32", 32),
)

# 计划第 2.2 节固定的训练集 Peak 检出率分层
PEAK_FREQ_BIN_LABELS: tuple[str, ...] = (
    "0",
    "(0,0.5%]",
    "(0.5%,1%]",
    "(1%,5%]",
    ">5%",
)


@dataclass
class AcceptanceThresholds:
    """计划第 6 节验证集选模验收守门容忍度（实验前冻结，不得事后按测试集修改）。"""

    primary_top30_method: str = "exact_local_deletion"
    max_top30_drop: float = 0.01            # Top-30 绝对下降 <= 1pp (0.01)
    significant_top30_gain: float = 0.01    # 明显性能提升阈值 (> +1pp 优先验证)
    max_gene_pearson_drop: float = 0.01     # mean_gene_pearson 绝对下降 <= 0.01
    max_cell_pearson_drop: float = 0.01     # mean_cell_pearson 绝对下降 <= 0.01
    recon_metric_name: str = "mae"          # 同尺度重构误差（默认 MAE，亦支持 smooth_l1 / mse）
    max_recon_rel_increase: float = 0.02    # 重构误差相对增加 <= 2%
    recon_near_zero_eps: float = 1e-4       # 若基线重构误差接近 0 则启用绝对阈值
    max_recon_abs_increase: float = 0.005   # 基线重构误差接近 0 时的替代绝对阈值


@dataclass
class DimAblationConfig:
    """维度消融实验统一配置（训练超参数严格锁死与原 E3c 基线一致）。"""

    # 数据与输出路径
    baseline_dir: Path = DEFAULT_BASELINE_DIR
    rna_path: Path = DEFAULT_RNA_PATH
    atac_path: Path = DEFAULT_ATAC_PATH
    snap_cache_dir: Path = DEFAULT_SNAP_CACHE_DIR
    output_root: Path = DEFAULT_OUTPUT_ROOT
    global_embed_key: str = "X_peakvi"
    rna_source_override: Optional[str] = None  # None 沿用 metadata['rna_target_source']，或指定 'counts'
    rna_target_mode: str = "auto"
    rna_target_scale: float = 1e4
    rna_target_clip_max: float = 10.0

    # 设备与随机种子
    device: str = "auto"
    use_amp_bf16: bool = True
    screen_seed: int = 0
    confirm_seeds: tuple[int, ...] = (0, 1, 2)

    # 原始 E3c 训练超参数（严格冻结，与 experiments_E3_pure_cis/run_E3_suite.py 逐项对齐）
    batch_size: int = 1024
    eval_batch_size: int = 2048
    var_eps: float = 1e-3
    global_dropout: float = 0.25
    context_gate_scale: float = 0.5
    init_dist_scale: float = 0.05
    init_promoter_scale: float = 0.05

    # Stage 1（Pure-Cis + Peak Dropout + 基因秩对齐）
    stage1_epochs: int = 30
    stage1_lr: float = 4e-3
    stage1_sel_start: int = 10
    peak_dropout: float = 0.70
    cis_edge_l1: float = 2e-4
    cis_edge_l2: float = 2e-2
    stage1_gene_corr_w: float = 0.5
    stage1_cell_corr_w: float = 0.1
    stage1_rank_mse_w: float = 0.6
    stage1_rank_corr_w: float = 1.0

    # Stage 2（严格冻结 Cis + Global 残差 + Context Gate）
    stage2_epochs: int = 30
    stage2_lr: float = 2e-3
    stage2_wd: float = 1e-4
    stage2_gene_corr_w: float = 0.3
    stage2_cell_corr_w: float = 0.2
    stage2_var_w: float = 0.05
    use_context_gate: bool = True
    gate_l2: float = 1e-2

    # 验证与评测口径
    val_every: int = 2
    top_k: int = 30
    eval_top_ks: tuple[int, ...] = (10, 20, 30)
    abs_rho_threshold: float = 0.10
    bootstrap_repeats: int = 1000
    gold_engine: str = "snapatac2"  # "snapatac2" 或 "gpu_spearman"（仅冒烟测试使用 gpu_spearman）

    # 验收门槛
    thresholds: AcceptanceThresholds = field(default_factory=AcceptanceThresholds)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_for_json(asdict(self))


def theoretical_param_counts(
    *,
    n_local_peaks: int,
    n_genes: int,
    n_edges: int,
    peakvi_dim: int,
    d_model: int,
    global_hidden: int,
    d_gate: int,
) -> dict[str, int]:
    """按 FastSparseCisA2R 实际模块定义与计划第 4 节公式核算理论参数量。

    公式：
        N_cis(d)      = 3G + (G + P) * d + d * d + d + E + 3
        N_global(H)   = Dz * H + H * H + 6H + (H + 1) * G
        N_gate(H, r)  = (P + H + 1) * r
        N_total       = N_cis + N_global + N_gate
    """
    P = int(n_local_peaks)
    G = int(n_genes)
    E = int(n_edges)
    Dz = int(peakvi_dim)
    d = int(d_model)
    H = int(global_hidden)
    r = int(d_gate)

    if min(P, G, E, Dz, d, H, r) <= 0:
        raise ValueError(f"所有维度必须为正整数，收到 P={P}, G={G}, E={E}, Dz={Dz}, d={d}, H={H}, r={r}")

    n_cis = 3 * G + (G + P) * d + d * d + d + E + 3
    n_global = Dz * H + H * H + 6 * H + (H + 1) * G
    n_gate = (P + H + 1) * r
    n_total = n_cis + n_global + n_gate
    return {
        "n_cis": n_cis,
        "n_global": n_global,
        "n_gate": n_gate,
        "n_total": n_total,
    }


def build_theoretical_ablation_table(
    *,
    n_local_peaks: int,
    n_genes: int,
    n_edges: int,
    peakvi_dim: int,
) -> list[dict[str, Any]]:
    """根据实际数据规模重新量化第一/二/三轮（及候选 d=16/H=128/r=16）理论参数表。"""
    base = theoretical_param_counts(
        n_local_peaks=n_local_peaks,
        n_genes=n_genes,
        n_edges=n_edges,
        peakvi_dim=peakvi_dim,
        d_model=BASELINE_DIMS[0],
        global_hidden=BASELINE_DIMS[1],
        d_gate=BASELINE_DIMS[2],
    )
    base_total = base["n_total"]
    specs = [
        ("R1", label, d, 256, 16) for label, d in ROUND1_D_ORDER
    ] + [
        ("R2_ref_d16", label, 16, h, 16) for label, h in ROUND2_H_ORDER
    ] + [
        ("R3_ref_d16_h128", label, 16, 128, r) for label, r in ROUND3_R_ORDER
    ]
    rows = []
    for group_name, exp_id, d, h, r in specs:
        cnt = theoretical_param_counts(
            n_local_peaks=n_local_peaks,
            n_genes=n_genes,
            n_edges=n_edges,
            peakvi_dim=peakvi_dim,
            d_model=d,
            global_hidden=h,
            d_gate=r,
        )
        rows.append({
            "group": group_name,
            "exp_id": exp_id,
            "d": d,
            "H": h,
            "r": r,
            **cnt,
            "reduction_vs_baseline": (base_total - cnt["n_total"]) / float(base_total),
        })
    return rows


def make_run_id(d_model: int, global_hidden: int, d_gate: int, seed: int) -> str:
    """生成规范化的实验目录 ID，例如 d64_h256_r16_seed0。"""
    return f"d{int(d_model)}_h{int(global_hidden)}_r{int(d_gate)}_seed{int(seed)}"


def parse_dim_triple(text: str) -> tuple[int, int, int]:
    """解析形如 '16,128,16' 或 'd16_h128_r16' 的维度三元组。"""
    raw = str(text).strip()
    if "," in raw:
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 3:
            raise ValueError(f"维度三元组应为 3 个整数，收到: {text!r}")
        d, h, r = (int(p) for p in parts)
        return d, h, r
    cleaned = raw.lower().replace("d", "").replace("h", "").replace("r", "")
    parts = [p for p in cleaned.split("_") if p]
    if len(parts) != 3:
        raise ValueError(f"无法解析维度三元组: {text!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def sha256_file(path: Path) -> str:
    """分块计算文件 SHA-256。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_for_json(obj: Any) -> Any:
    """递归将 Path、numpy 标量、NaN/Inf 转为严格合法的 JSON 兼容对象。"""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(x) for x in obj]
    return obj


def save_json_safe(value: Any, path: Path) -> None:
    """写出严格规范化 JSON（不允许 NaN/Inf）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = sanitize_for_json(value)
    path.write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def get_git_revision_info(repo_dir: Path = REPO_ROOT) -> dict[str, Any]:
    """读取当前 Git 仓库 commit、分支与工作区是否干净（非 Git 环境安全降级）。"""
    info: dict[str, Any] = {"commit": None, "branch": None, "is_dirty": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), stderr=subprocess.DEVNULL, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_dir), stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_dir), stderr=subprocess.DEVNULL, text=True
        ).strip()
        info.update(commit=commit, branch=branch, is_dirty=bool(status))
    except Exception:
        pass
    return info


def collect_code_hashes() -> dict[str, str]:
    """收集 2026DimChange 与原 experiments_E3_pure_cis 核心源码 SHA-256 指纹。"""
    hashes: dict[str, str] = {}
    for root, prefix in ((PACKAGE_ROOT, "2026DimChange"), (E3_SUITE_ROOT, "experiments_E3_pure_cis")):
        if not root.is_dir():
            continue
        for fp in sorted(root.glob("*.py")):
            hashes[f"{prefix}/{fp.name}"] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return hashes


def collect_environment_versions() -> dict[str, Any]:
    """记录关键 Python/PyTorch/SciPy/NumPy 版本信息。"""
    import platform
    import sys

    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in ("numpy", "pandas", "scipy", "torch", "h5py", "anndata", "snapatac2", "matplotlib"):
        try:
            mod = __import__(pkg)
            env[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            env[pkg] = None
    try:
        import torch
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["cuda_version"] = getattr(torch.version, "cuda", None)
        env["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        env["cuda_available"] = False
        env["cuda_version"] = None
        env["gpu_name"] = None
    return env
