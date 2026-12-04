#!/usr/bin/env python
"""A2R-E3c 留一批次跨样本（Leave-One-Batch-Out, LOBO）严格防泄露验证套件。

特性：
1. 不修改既有的 common_e3.py / e3_model.py / e3_trainer.py / run_E3_suite.py，完全外部封装复用。
2. 支持 --inspect-batches 仅读取 h5ad obs 探测离散批次列，不加载全量矩阵。
3. 每折严格仅在 fold_train_idx 上重算 q_train、inv_std、edge_norm_factor、peakvi_mean/std、
   train_gene_mean/std 与 train_rank_z，杜绝跨折统计量泄露。
4. 同折输出 Stage 1 (Pure-Cis, 零 PeakVI)、Stage 2 (E3c)、Global-Only (PeakVI 消融)、
   跨批次真实 RNA 上限 (train_batches_real_rna -> test_batch) 与纯距离基线，并按距离区间拆分评测。
5. 支持 --folds 指定折、--resume-dir 断点续跑、--background POSIX 后台守护与轻量化结果打包。
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import tarfile
import time
from typing import Any, Callable, Optional
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

# 延迟/容错导入重量级后端依赖，保证纯逻辑函数可在无 GPU/PyTorch 环境下被单元测试直接导入验证
_MISSING_RUNTIME_DEPS: list[str] = []
try:
    import h5py
except ImportError:
    h5py = None
    _MISSING_RUNTIME_DEPS.append("h5py")

try:
    import torch
    from torch.nn import functional as F
except ImportError:
    torch = None
    F = None
    _MISSING_RUNTIME_DEPS.append("torch")

try:
    from anndata.io import read_elem
except ImportError:
    try:
        from anndata.experimental import read_elem
    except ImportError:
        read_elem = None
        _MISSING_RUNTIME_DEPS.append("anndata")

try:
    import common_e3 as ce3
    from e3_model import FastSparseCisA2R, GPUSparseSplit, load_e3_checkpoint, save_e3_checkpoint
    from e3_trainer import (
        build_edge_ranking_df,
        compute_gene_cell_metrics,
        evaluate_split_e3,
        gold_matrix_to_edge_vec,
        pearson_loss,
    )
    from run_E3_suite import make_variant_config
except ImportError:
    ce3 = None
    FastSparseCisA2R = None
    GPUSparseSplit = None
    load_e3_checkpoint = None
    save_e3_checkpoint = None
    build_edge_ranking_df = None
    compute_gene_cell_metrics = None
    evaluate_split_e3 = None
    gold_matrix_to_edge_vec = None
    pearson_loss = None
    make_variant_config = None


DEFAULT_BASELINE_DIR = Path("/cloud/cloud-ssd1/A2R/A2R_peak_gene/runs/run_003")
DEFAULT_RNA_PATH = Path("/cloud/cloud-ssd1/data/rna_scvi_8batch_corrected.h5ad")
DEFAULT_ATAC_PATH = Path("/cloud/cloud-ssd1/data/atac_peakvi_processed.h5ad")
DEFAULT_SNAP_CACHE_DIR = Path("/cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_snap_cache")
LOBO_QUEUE_ROOT = SUITE_ROOT / "lobo_background_runs"

BATCH_KEY_PRIORITY = (
    "batch",
    "batch_id",
    "sample",
    "sample_id",
    "donor",
    "donor_id",
    "orig.ident",
    "library",
    "library_id",
    "patient",
)

DISTANCE_BINS: tuple[tuple[str, float, float], ...] = (
    ("0_2kb", 0.0, 2000.0),
    ("2_20kb", 2000.0, 20000.0),
    ("20_250kb", 20000.0, float("inf")),
)


def require_runtime_dependencies() -> None:
    """在执行真实 h5ad 读取或模型训练前校验重量级依赖是否完备。"""
    if _MISSING_RUNTIME_DEPS or ce3 is None:
        missing = ", ".join(_MISSING_RUNTIME_DEPS) if _MISSING_RUNTIME_DEPS else "common_e3/e3_model"
        raise RuntimeError(
            f"当前 Python 环境缺少运行 LOBO 训练/读取所需的依赖 ({missing})，请在 GPU 服务器环境中运行。"
        )
    ce3.assert_debug_enabled()


def sanitize_for_json(obj: Any) -> Any:
    """递归将所有非有限浮点数（NaN / Inf / -Inf）及 numpy 标量转换为 JSON 兼容类型。"""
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
    """经过 NaN/Inf 清洗后写出严格合法 JSON。"""
    cleaned = sanitize_for_json(value)
    Path(path).write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _slugify_label(label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(label).strip())
    return slug.strip("_") or "batch"


def _normalize_obs_series(series: pd.Series, cells: list[str]) -> list[Optional[str]]:
    """按 cells 严格重排 obs 列，将空值/NaN/None 统一规范为 None。"""
    aligned = series.reindex(cells)
    out: list[Optional[str]] = []
    for v in aligned.tolist():
        if pd.isna(v):
            out.append(None)
            continue
        s = str(v).strip()
        if s == "" or s.lower() in {"nan", "none", "na", "null"}:
            out.append(None)
        else:
            out.append(s)
    return out


def _collect_discrete_candidates(obs_df: Optional[pd.DataFrame], cells: list[str], prefix: str) -> list[dict]:
    """收集唯一值数量在 2..32 之间的离散候选列，用于提示与自动识别。"""
    if obs_df is None:
        return []
    candidates = []
    for col in obs_df.columns:
        vals = _normalize_obs_series(obs_df[col], cells)
        non_null = [v for v in vals if v is not None]
        uniq = sorted(set(non_null))
        if 2 <= len(uniq) <= 32:
            counts = pd.Series(non_null).value_counts().to_dict()
            candidates.append({
                "source": prefix,
                "column": str(col),
                "n_unique": len(uniq),
                "n_missing": len(vals) - len(non_null),
                "counts": {str(k): int(v) for k, v in sorted(counts.items())},
            })
    return candidates


def inspect_h5ad_obs_batches(rna_path: Path, atac_path: Path, baseline_dir: Optional[Path] = None) -> dict:
    """仅读取 rna/atac 的 obs，返回所有离散批次候选列及分布。"""
    if h5py is None or read_elem is None:
        raise RuntimeError("inspect_h5ad_obs_batches 需要 h5py 与 anndata。")
    cells = None
    if baseline_dir is not None and (Path(baseline_dir) / "attribution_metadata.pt").is_file() and torch is not None:
        meta = torch.load(Path(baseline_dir) / "attribution_metadata.pt", map_location="cpu", weights_only=True)
        cells = list(meta["barcodes"])

    with h5py.File(rna_path, "r") as hf:
        rna_obs = read_elem(hf["obs"])
    rna_obs.index = rna_obs.index.astype(str)
    with h5py.File(atac_path, "r") as hf:
        atac_obs = read_elem(hf["obs"])
    atac_obs.index = atac_obs.index.astype(str)

    if cells is None:
        atac_set = set(atac_obs.index)
        cells = [c for c in rna_obs.index if c in atac_set]

    rna_cands = _collect_discrete_candidates(rna_obs, cells, "rna")
    atac_cands = _collect_discrete_candidates(atac_obs, cells, "atac")
    return {
        "n_cells": len(cells),
        "rna_obs_columns": [str(c) for c in rna_obs.columns],
        "atac_obs_columns": [str(c) for c in atac_obs.columns],
        "rna_discrete_candidates": rna_cands,
        "atac_discrete_candidates": atac_cands,
    }


def _hash_code_files(code_root: Path) -> dict[str, str]:
    """计算核心源码 SHA256，用于断点续跑防混跑校验（F11）。"""
    out: dict[str, str] = {}
    for fname in ("common_e3.py", "e3_model.py", "e3_trainer.py", "run_E3_suite.py", "run_lobo_validation.py"):
        fp = Path(code_root) / fname
        if fp.is_file():
            out[fname] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return out


def build_resume_fingerprint(
    *,
    batch_key: str,
    batches: list[str],
    n_cells: int,
    cand_sha256: str,
    val_mode: str,
    val_frac: float,
    gold_engine: str,
    skip_global_only: bool,
    seed: int,
    stage1_epochs: int,
    stage2_epochs: int,
    batch_size: int,
    rna_target_source: str,
    split_scheme: str = "lobo",
    split_seed: Optional[int] = None,
    rna_target_mode: str = "auto",
    shuffle_train_pairing: str = "none",
    code_root: Path = SUITE_ROOT,
) -> dict[str, Any]:
    """构建完整的实验身份指纹，防止 --resume-dir 静默混用不同数据/配置/代码的结果（修复 F11）。"""
    eff_split_seed = int(seed if split_seed is None else split_seed)
    return {
        "schema_version": 3,
        "batch_key": str(batch_key),
        "batches": [str(b) for b in batches],
        "n_cells": int(n_cells),
        "cand_sha256": str(cand_sha256),
        "split_scheme": str(split_scheme),
        "split_seed": eff_split_seed,
        "val_mode": str(val_mode),
        "val_frac": float(val_frac),
        "gold_engine": str(gold_engine),
        "skip_global_only": bool(skip_global_only),
        "seed": int(seed),
        "stage1_epochs": int(stage1_epochs),
        "stage2_epochs": int(stage2_epochs),
        "batch_size": int(batch_size),
        "rna_target_source": str(rna_target_source),
        "rna_target_mode": str(rna_target_mode),
        "shuffle_train_pairing": str(shuffle_train_pairing),
        "code_sha256": _hash_code_files(code_root),
    }


def validate_resume_fingerprint(prev_manifest: dict[str, Any], current_fp: dict[str, Any]) -> None:
    """校验断点续跑前后的完整实验指纹是否一致；任意核心字段冲突或缺少指纹均报错。"""
    prev_fp = prev_manifest.get("experiment_fingerprint")
    if not isinstance(prev_fp, dict):
        raise ValueError("旧 lobo_manifest.json 缺少完整 experiment_fingerprint，拒绝 --resume-dir 静默续跑。")
    diffs = []
    for k, cur_val in current_fp.items():
        if prev_fp.get(k) != cur_val:
            diffs.append(f"{k}: prev={prev_fp.get(k)!r} vs curr={cur_val!r}")
    if diffs:
        raise ValueError(f"断点续跑指纹不一致（拒绝混合不同配置/数据/代码的结果）: {'; '.join(diffs)}")


def resolve_batch_labels(
    rna_obs: Optional[pd.DataFrame],
    atac_obs: Optional[pd.DataFrame],
    cells: list[str],
    batch_key: Optional[str] = None,
    batch_source: str = "auto",
) -> dict[str, Any]:
    """安全解析并跨模态一致性校验细胞批次标签。

    返回 {"batch_key": str, "source_used": str, "labels": np.ndarray[str], "batches": list[str], "counts": dict[str, int]}
    """
    if batch_source not in {"auto", "rna", "atac"}:
        raise ValueError(f"不支持的 batch_source: {batch_source!r}")
    if len(cells) == 0:
        raise ValueError("cells 不能为空")

    def _prepare_df(df: Optional[pd.DataFrame], name: str) -> Optional[pd.DataFrame]:
        if df is None:
            return None
        out = df.copy()
        out.index = out.index.astype(str)
        if not out.index.is_unique:
            raise ValueError(f"{name}.obs.index 存在重复 barcode")
        missing = [c for c in cells if c not in out.index]
        if missing:
            raise ValueError(f"{name}.obs 缺少 {len(missing)} 个基线细胞，例如: {missing[:5]}")
        return out

    rna_df = _prepare_df(rna_obs, "rna") if batch_source in {"auto", "rna"} else None
    atac_df = _prepare_df(atac_obs, "atac") if batch_source in {"auto", "atac"} else None

    def _extract_and_validate(key: str) -> dict[str, Any]:
        in_rna = rna_df is not None and key in rna_df.columns
        in_atac = atac_df is not None and key in atac_df.columns
        if batch_source == "rna" and not in_rna:
            raise KeyError(f"RNA.obs 中不存在批次列 {key!r}")
        if batch_source == "atac" and not in_atac:
            raise KeyError(f"ATAC.obs 中不存在批次列 {key!r}")
        if not in_rna and not in_atac:
            raise KeyError(f"RNA.obs 与 ATAC.obs 中均不存在批次列 {key!r}")

        rna_vals = _normalize_obs_series(rna_df[key], cells) if in_rna else None
        atac_vals = _normalize_obs_series(atac_df[key], cells) if in_atac else None

        for mod_name, vals in (("RNA", rna_vals), ("ATAC", atac_vals)):
            if vals is not None:
                n_null = sum(v is None for v in vals)
                if n_null > 0:
                    raise ValueError(f"{mod_name}.obs[{key!r}] 存在 {n_null} 个缺失/空批次值")

        if rna_vals is not None and atac_vals is not None:
            mismatch_idx = [i for i, (a, b) in enumerate(zip(rna_vals, atac_vals)) if a != b]
            if mismatch_idx:
                sample_msg = ", ".join(
                    f"{cells[i]}(RNA={rna_vals[i]} vs ATAC={atac_vals[i]})" for i in mismatch_idx[:5]
                )
                raise ValueError(
                    f"双模态批次列 {key!r} 不一致，共 {len(mismatch_idx)} 个细胞冲突: {sample_msg}"
                )
            chosen_vals = rna_vals
            source_used = "rna+atac(verified)"
        elif rna_vals is not None:
            chosen_vals = rna_vals
            source_used = "rna"
        else:
            chosen_vals = atac_vals
            source_used = "atac"

        arr = np.asarray(chosen_vals, dtype=object)
        batches = sorted(set(chosen_vals))
        if len(batches) < 2:
            raise ValueError(f"批次列 {key!r} 唯一批次数为 {len(batches)}，至少需要 2 个批次才能执行 LOBO")
        counts = {b: int(np.sum(arr == b)) for b in batches}
        return {
            "batch_key": key,
            "source_used": source_used,
            "labels": arr,
            "batches": batches,
            "counts": counts,
        }

    if batch_key is not None:
        return _extract_and_validate(batch_key)

    # 自动搜索优先级列名
    priority_hits = []
    for cand_key in BATCH_KEY_PRIORITY:
        in_r = rna_df is not None and cand_key in rna_df.columns
        in_a = atac_df is not None and cand_key in atac_df.columns
        if not (in_r or in_a):
            continue
        try:
            res = _extract_and_validate(cand_key)
        except ValueError:
            # 若存在双模态冲突或缺失值，直接上抛不静默吞掉
            raise
        n_uniq = len(res["batches"])
        if 2 <= n_uniq <= 32:
            priority_hits.append((cand_key, res))

    if len(priority_hits) == 1:
        return priority_hits[0][1]

    if len(priority_hits) > 1:
        eight_hits = [(k, r) for k, r in priority_hits if len(r["batches"]) == 8]
        if len(eight_hits) == 1:
            return eight_hits[0][1]

    all_cands = _collect_discrete_candidates(rna_df, cells, "rna") + _collect_discrete_candidates(atac_df, cells, "atac")
    cand_desc = "; ".join(f"{c['source']}.{c['column']}(n={c['n_unique']})" for c in all_cands) or "无"
    hit_desc = ", ".join(f"{k}(n={len(r['batches'])})" for k, r in priority_hits) or "无"
    raise ValueError(
        f"无法无歧义地自动确定唯一批次列。优先级匹配: [{hit_desc}]；所有离散候选列: [{cand_desc}]。"
        " 请先运行 --inspect-batches 查看后显式传入 --batch-key。"
    )


def build_lobo_splits(
    batch_labels: np.ndarray,
    val_mode: str = "stratified_cell",
    val_frac: float = 0.10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """构造严格无交集且全覆盖的 LOBO 每折 train / val / test 索引。"""
    if val_mode not in {"stratified_cell", "leave_one_val_batch"}:
        raise ValueError(f"不支持的 val_mode: {val_mode!r}")
    if not (0.0 < val_frac < 0.5):
        raise ValueError(f"val_frac 必须在 (0, 0.5) 内，收到: {val_frac}")

    batch_arr = np.asarray(batch_labels, dtype=object)
    n_cells = len(batch_arr)
    batches = sorted(set(batch_arr.tolist()))
    if len(batches) < 2:
        raise ValueError("至少需要 2 个批次")
    if val_mode == "leave_one_val_batch" and len(batches) < 3:
        raise ValueError("leave_one_val_batch 模式至少需要 3 个批次")

    splits = []
    for fold_idx, test_batch in enumerate(batches):
        test_idx = np.flatnonzero(batch_arr == test_batch).astype(np.int64)
        remain_batches = [b for b in batches if b != test_batch]
        val_batch_name: Optional[str] = None

        if val_mode == "stratified_cell":
            rng = np.random.default_rng(int(seed) + fold_idx)
            train_parts, val_parts = [], []
            for rb in remain_batches:
                rb_idx = np.flatnonzero(batch_arr == rb).astype(np.int64)
                perm = rng.permutation(rb_idx)
                n_val = max(1, int(round(len(perm) * val_frac)))
                if len(perm) >= 2 and n_val >= len(perm):
                    n_val = len(perm) - 1
                val_parts.append(perm[:n_val])
                train_parts.append(perm[n_val:])
            val_idx = np.sort(np.concatenate(val_parts)).astype(np.int64)
            train_idx = np.sort(np.concatenate(train_parts)).astype(np.int64)
        else:
            val_batch_name = remain_batches[fold_idx % len(remain_batches)]
            val_idx = np.flatnonzero(batch_arr == val_batch_name).astype(np.int64)
            train_idx = np.flatnonzero((batch_arr != test_batch) & (batch_arr != val_batch_name)).astype(np.int64)

        assert len(train_idx) > 0 and len(val_idx) > 0 and len(test_idx) > 0, "切分出现空集"
        assert len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0
        assert len(set(train_idx.tolist()) & set(test_idx.tolist())) == 0
        assert len(set(val_idx.tolist()) & set(test_idx.tolist())) == 0
        assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx, test_idx])), np.arange(n_cells))
        assert set(batch_arr[test_idx].tolist()) == {test_batch}

        splits.append({
            "fold_index": fold_idx,
            "test_batch": str(test_batch),
            "val_batch": str(val_batch_name) if val_batch_name is not None else None,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
        })
    return splits


def build_within_batch_split(
    batch_labels: np.ndarray,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """在同一队列各批次内部分层抽取 val/test，构造同批次留出新细胞（C03/C04）划分。"""
    if not (0.0 < val_frac < 0.5) or not (0.0 < test_frac < 0.5) or (val_frac + test_frac >= 0.9):
        raise ValueError(f"val_frac={val_frac}, test_frac={test_frac} 不合法")
    batch_arr = np.asarray(batch_labels, dtype=object)
    n_cells = len(batch_arr)
    batches = sorted(set(batch_arr.tolist()))
    if len(batches) == 0 or n_cells == 0:
        raise ValueError("batch_labels 不能为空")

    rng = np.random.default_rng(int(seed))
    train_parts, val_parts, test_parts = [], [], []
    for b in batches:
        b_idx = np.flatnonzero(batch_arr == b).astype(np.int64)
        perm = rng.permutation(b_idx)
        n_b = len(perm)
        if n_b < 3:
            raise ValueError(f"批次 {b!r} 细胞数={n_b} < 3，无法划分 train/val/test")
        n_te = max(1, int(round(n_b * test_frac)))
        n_va = max(1, int(round(n_b * val_frac)))
        while n_te + n_va >= n_b:
            if n_te >= n_va and n_te > 1:
                n_te -= 1
            elif n_va > 1:
                n_va -= 1
            else:
                break
        test_parts.append(perm[:n_te])
        val_parts.append(perm[n_te:n_te + n_va])
        train_parts.append(perm[n_te + n_va:])

    train_idx = np.sort(np.concatenate(train_parts)).astype(np.int64)
    val_idx = np.sort(np.concatenate(val_parts)).astype(np.int64)
    test_idx = np.sort(np.concatenate(test_parts)).astype(np.int64)
    assert len(train_idx) > 0 and len(val_idx) > 0 and len(test_idx) > 0
    assert len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0
    assert len(set(train_idx.tolist()) & set(test_idx.tolist())) == 0
    assert len(set(val_idx.tolist()) & set(test_idx.tolist())) == 0
    assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx, test_idx])), np.arange(n_cells))

    return [{
        "fold_index": 0,
        "test_batch": "within_batch_stratified_test",
        "val_batch": None,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }]


def select_stratified_train_eval_indices(
    train_idx: np.ndarray,
    batch_labels: np.ndarray,
    max_cells: int = 4096,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """仅从 train_idx 中按批次比例确定性抽样固定训练评估子集，返回 (local_pos, global_idx)。"""
    tr = np.asarray(train_idx, dtype=np.int64)
    n_tr = len(tr)
    if max_cells <= 0 or n_tr <= int(max_cells):
        local = np.arange(n_tr, dtype=np.int64)
        return local, tr.copy()

    batch_arr = np.asarray(batch_labels, dtype=object)
    tr_batches = batch_arr[tr]
    uniq = sorted(set(tr_batches.tolist()))
    pos_by_b = {b: np.flatnonzero(tr_batches == b).astype(np.int64) for b in uniq}

    # 最大余额法按比例分配各批次抽样数量，总计严格等于 max_cells
    target = int(max_cells)
    exact = {b: (len(pos_by_b[b]) * target) / float(n_tr) for b in uniq}
    counts = {b: min(len(pos_by_b[b]), int(math.floor(exact[b]))) for b in uniq}
    # 尽量保障每个训练批至少 1 个细胞
    for b in uniq:
        if counts[b] == 0 and sum(counts.values()) < target:
            counts[b] = 1
    rem = target - sum(counts.values())
    if rem > 0:
        order = sorted(uniq, key=lambda b: (exact[b] - counts[b], len(pos_by_b[b])), reverse=True)
        for b in order:
            if rem <= 0:
                break
            if counts[b] < len(pos_by_b[b]):
                counts[b] += 1
                rem -= 1

    rng = np.random.default_rng(int(seed))
    picked = []
    for b in uniq:
        k = counts[b]
        if k > 0:
            perm = rng.permutation(pos_by_b[b])
            picked.append(perm[:k])
    local = np.sort(np.concatenate(picked)).astype(np.int64)
    return local, tr[local]


def build_train_shuffle_permutation(
    train_idx: np.ndarray,
    batch_labels: np.ndarray,
    mode: str = "none",
    seed: int = 42,
) -> np.ndarray:
    """生成仅作用于训练集的 ATAC-RNA 配对打乱局部置换（C06 负对照）。"""
    if mode not in {"none", "global", "within_batch"}:
        raise ValueError(f"不支持的 shuffle_train_pairing: {mode!r}")
    tr = np.asarray(train_idx, dtype=np.int64)
    n = len(tr)
    if mode == "none" or n < 2:
        return np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(int(seed) + 99991)
    if mode == "global":
        perm = rng.permutation(n).astype(np.int64)
        if np.array_equal(perm, np.arange(n, dtype=np.int64)):
            perm[0], perm[1] = perm[1], perm[0]
        return perm

    batch_arr = np.asarray(batch_labels, dtype=object)
    tr_batches = batch_arr[tr]
    perm = np.arange(n, dtype=np.int64)
    for b in sorted(set(tr_batches.tolist())):
        pos = np.flatnonzero(tr_batches == b).astype(np.int64)
        if len(pos) >= 2:
            shuf = rng.permutation(pos)
            if np.array_equal(shuf, pos):
                shuf[0], shuf[1] = shuf[1], shuf[0]
            perm[pos] = shuf
    assert np.array_equal(np.sort(perm), np.arange(n, dtype=np.int64))
    return perm


def compute_detailed_gene_split_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    genes: list[str],
    *,
    compute_spearman: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """逐基因与逐细胞计算同口径可比指标（C01/C04）；常数预测的 Pearson/Spearman 严格置 NaN 并标记。"""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n_cells, n_genes = yt.shape
    if yp.shape != yt.shape or n_genes != len(genes):
        raise ValueError(f"形状不匹配: yt={yt.shape}, yp={yp.shape}, len(genes)={len(genes)}")

    true_mean = yt.mean(axis=0)
    pred_mean = yp.mean(axis=0)
    true_c = yt - true_mean[None, :]
    pred_c = yp - pred_mean[None, :]
    true_var = np.mean(true_c * true_c, axis=0)
    pred_var = np.mean(pred_c * pred_c, axis=0)
    detect_rate = np.mean(yt > 0.0, axis=0)
    gene_mse = np.mean((yt - yp) ** 2, axis=0)

    def _safe_pearson_cols(a: np.ndarray, b: np.ndarray):
        ac = a - a.mean(axis=0, keepdims=True)
        bc = b - b.mean(axis=0, keepdims=True)
        sa = np.sqrt(np.mean(ac * ac, axis=0))
        sb = np.sqrt(np.mean(bc * bc, axis=0))
        valid = (sa > 1e-12) & (sb > 1e-12)
        out = np.full(a.shape[1], np.nan, dtype=np.float64)
        if np.any(valid):
            denom = np.sqrt(np.sum(ac[:, valid] * ac[:, valid], axis=0) * np.sum(bc[:, valid] * bc[:, valid], axis=0))
            out[valid] = np.sum(ac[:, valid] * bc[:, valid], axis=0) / np.maximum(denom, 1e-30)
        return out

    gene_pearson = _safe_pearson_cols(yt, yp)
    # 显式强制将方差 <= 1e-12 的常数预测或常数真值相关系数置 NaN
    const_pred = pred_var <= 1e-12
    const_true = true_var <= 1e-12
    invalid_gene = const_pred | const_true
    gene_pearson[invalid_gene] = np.nan

    if compute_spearman:
        rt = rankdata(yt, axis=0, method="average")
        rp = rankdata(yp, axis=0, method="average")
        gene_spearman = _safe_pearson_cols(rt, rp)
        gene_spearman[invalid_gene] = np.nan
    else:
        gene_spearman = np.full(n_genes, np.nan, dtype=np.float64)

    statuses = np.where(const_pred, "constant_prediction", np.where(const_true, "constant_true", "ok"))
    gene_df = pd.DataFrame({
        "gene": genes,
        "n_cells": int(n_cells),
        "true_mean": true_mean,
        "true_var": true_var,
        "pred_mean": pred_mean,
        "pred_var": pred_var,
        "detect_rate": detect_rate,
        "pearson": gene_pearson,
        "spearman": gene_spearman,
        "mse": gene_mse,
        "status": statuses,
    })

    cell_p = _safe_pearson_cols(yt.T, yp.T)
    abs_err = np.abs(yt - yp)
    smooth_l1 = float(np.mean(np.where(abs_err < 1.0, 0.5 * (abs_err ** 2), abs_err - 0.5)))

    def _nanstat(arr: np.ndarray, fn) -> Optional[float]:
        fin = arr[np.isfinite(arr)]
        return float(fn(fin)) if len(fin) > 0 else None

    summary = {
        "n_cells": int(n_cells),
        "n_genes": int(n_genes),
        "n_defined_gene_pearson": int(np.isfinite(gene_pearson).sum()),
        "n_defined_gene_spearman": int(np.isfinite(gene_spearman).sum()),
        "mse": float(np.mean(gene_mse)),
        "smooth_l1": smooth_l1,
        "mean_gene_pearson": _nanstat(gene_pearson, np.mean),
        "median_gene_pearson": _nanstat(gene_pearson, np.median),
        "mean_gene_spearman": _nanstat(gene_spearman, np.mean),
        "median_gene_spearman": _nanstat(gene_spearman, np.median),
        "mean_cell_pearson": _nanstat(cell_p, np.mean),
        "median_cell_pearson": _nanstat(cell_p, np.median),
    }
    return gene_df, summary


def evaluate_distance_bins(
    edge_df: pd.DataFrame,
    method_specs: list[tuple[str, str, Optional[str]]],
    *,
    abs_rho_threshold: float = 0.10,
    top_k: int = 30,
    bootstrap_repeats: int = 1000,
    seed: int = 42,
    eval_fn: Optional[Callable] = None,
) -> pd.DataFrame:
    """按全候选集及三个 TSS 距离区间（0-2kb / 2-20kb / 20-250kb）分别评测所有方法。"""
    if eval_fn is None:
        if ce3 is None:
            raise RuntimeError("evaluate_distance_bins 未传入 eval_fn 且 common_e3 未加载")
        eval_fn = ce3.evaluate_all_metrics

    if "distance_to_tss" not in edge_df.columns:
        raise ValueError("edge_df 缺少 distance_to_tss 列")

    dist_vals = pd.to_numeric(edge_df["distance_to_tss"], errors="coerce").to_numpy(dtype=np.float64)
    scopes: list[tuple[str, pd.DataFrame]] = [("all", edge_df)]
    for bin_name, lo, hi in DISTANCE_BINS:
        # 严格互斥半开/闭区间：[0, 2000], (2000, 20000], (20000, +inf)（修复 F10）
        if math.isinf(hi):
            mask = dist_vals > lo
        elif lo == 0.0:
            mask = (dist_vals >= lo) & (dist_vals <= hi)
        else:
            mask = (dist_vals > lo) & (dist_vals <= hi)
        sub = edge_df.loc[mask]
        scopes.append((bin_name, sub))

    rows = []
    for scope_name, sub_df in scopes:
        if len(sub_df) > 0:
            gene_cand_counts = sub_df.groupby("gene", sort=False).size()
            max_cand_per_gene = int(gene_cand_counts.max())
            frac_le_topk = float((gene_cand_counts <= int(top_k)).mean())
        else:
            max_cand_per_gene = 0
            frac_le_topk = np.nan

        for method_name, score_col, signed_col in method_specs:
            if len(sub_df) == 0:
                rows.append({
                    "distance_bin": scope_name,
                    "method": method_name,
                    "n_edges": 0,
                    "max_candidates_per_gene": 0,
                    "frac_genes_le_topk": np.nan,
                    "ref_n_genes": 0,
                    "ref_total_links": 0,
                    "ref_micro_precision": np.nan,
                    "ref_macro_precision": np.nan,
                    "top_macro_precision": np.nan,
                    "full_spearman_mean": np.nan,
                    "ndcg_at_k_mean": np.nan,
                    "sign_agreement_macro": np.nan,
                })
                continue
            summ, _, _ = eval_fn(
                sub_df,
                score_col,
                signed_col=signed_col,
                abs_rho_threshold=abs_rho_threshold,
                top_k=top_k,
                bootstrap_repeats=bootstrap_repeats,
                seed=seed,
            )
            rows.append({
                "distance_bin": scope_name,
                "method": method_name,
                "n_edges": int(len(sub_df)),
                "max_candidates_per_gene": max_cand_per_gene,
                "frac_genes_le_topk": frac_le_topk,
                "ref_n_genes": summ.get("ref_n_genes"),
                "ref_total_links": summ.get("ref_total_links"),
                "ref_micro_precision": summ.get("ref_micro_precision"),
                "ref_macro_precision": summ.get("ref_macro_precision"),
                "top_macro_precision": summ.get("top_macro_precision"),
                "full_spearman_mean": summ.get("full_spearman_mean"),
                "ndcg_at_k_mean": summ.get("ndcg_at_k_mean"),
                "sign_agreement_macro": summ.get("sign_agreement_macro"),
            })
    return pd.DataFrame(rows)


def aggregate_lobo_results(per_fold_df: pd.DataFrame, dist_bins_df: pd.DataFrame) -> pd.DataFrame:
    """跨折汇总各方法各距离区间的 mean / std / min / max（含表达重构与选峰指标）。"""
    agg_rows = []
    if len(dist_bins_df) > 0:
        metric_cols = [
            "ref_micro_precision",
            "ref_macro_precision",
            "top_macro_precision",
            "full_spearman_mean",
            "ndcg_at_k_mean",
            "sign_agreement_macro",
        ]
        for (bin_name, method_name), grp in dist_bins_df.groupby(["distance_bin", "method"], sort=False):
            row = {
                "category": "peak_gene",
                "distance_bin": bin_name,
                "method": method_name,
                "n_folds": int(grp["fold_index"].nunique()) if "fold_index" in grp.columns else int(len(grp)),
            }
            for col in metric_cols:
                vals = pd.to_numeric(grp[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                if len(vals) > 0:
                    row[f"{col}_mean"] = float(np.mean(vals))
                    row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    row[f"{col}_min"] = float(np.min(vals))
                    row[f"{col}_max"] = float(np.max(vals))
                else:
                    row[f"{col}_mean"] = np.nan
                    row[f"{col}_std"] = np.nan
                    row[f"{col}_min"] = np.nan
                    row[f"{col}_max"] = np.nan
            agg_rows.append(row)

    if len(per_fold_df) > 0:
        recon_cols = [
            "s1_mean_gene_pearson",
            "s1_mean_gene_spearman",
            "s1_mean_cell_pearson",
            "e3c_mean_gene_pearson",
            "e3c_mean_gene_spearman",
            "e3c_mean_cell_pearson",
            "global_only_mean_gene_pearson",
            "global_only_mean_gene_spearman",
            "global_only_mean_cell_pearson",
        ]
        for col in recon_cols:
            if col not in per_fold_df.columns:
                continue
            vals = pd.to_numeric(per_fold_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if len(vals) == 0:
                continue
            agg_rows.append({
                "category": "reconstruction",
                "distance_bin": "all",
                "method": col,
                "n_folds": int(len(vals)),
                "ref_micro_precision_mean": float(np.mean(vals)),
                "ref_micro_precision_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "ref_micro_precision_min": float(np.min(vals)),
                "ref_micro_precision_max": float(np.max(vals)),
            })

    return pd.DataFrame(agg_rows)


def plot_lobo_summary(per_fold_df: pd.DataFrame, dist_bins_df: pd.DataFrame, out_png: Path) -> None:
    """绘制跨批次 LOBO 总结对比图（使用英文标签确保无中文字体 Linux 服务器无乱码）。"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=180)

    # Panel A: Per-fold Blind Test Gene Pearson (Stage 1 Pure-Cis vs Stage 2 E3c vs Global-Only)
    ax = axes[0]
    if len(per_fold_df) > 0:
        x = np.arange(len(per_fold_df))
        labels = [str(b) for b in per_fold_df["test_batch"]]
        width = 0.26
        series = [
            ("Stage 1 Pure-Cis", "s1_mean_gene_pearson", "#4C78A8"),
            ("Stage 2 E3c", "e3c_mean_gene_pearson", "#F58518"),
            ("Global-Only PeakVI", "global_only_mean_gene_pearson", "#54A24B"),
        ]
        plotted_vals = []
        for idx_s, (name, col, color) in enumerate(series):
            if col in per_fold_df.columns:
                vals = pd.to_numeric(per_fold_df[col], errors="coerce").fillna(0.0).to_numpy()
                plotted_vals.append(vals)
                ax.bar(x + (idx_s - 1) * width, vals, width=width, label=name, color=color, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        # 保留负值区间而不强行在 0.0 截断（修复 F15）
        min_v = float(np.min(np.concatenate(plotted_vals))) if plotted_vals else 0.0
        y_lo = max(-1.05, min_v - 0.08) if min_v < 0.0 else 0.0
        if min_v < 0.0:
            ax.axhline(0.0, color="#333333", linewidth=0.8, alpha=0.6)
        ax.set_ylim(y_lo, 1.0)
        ax.legend(fontsize=8, frameon=False)
    ax.set_title("A. Blind-Batch Gene Pearson", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean Gene Pearson r")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Per-fold Peak-Gene Ref Micro P@K (all distances)
    ax = axes[1]
    all_bins = dist_bins_df.loc[dist_bins_df["distance_bin"] == "all"] if len(dist_bins_df) > 0 else pd.DataFrame()
    if len(all_bins) > 0:
        batches = list(dict.fromkeys(per_fold_df["test_batch"].astype(str).tolist()))
        x = np.arange(len(batches))
        methods = [
            ("train_real_rna_ceiling", "Train Real RNA", "#7F7F7F"),
            ("stage1_native_cis", "S1 native_cis", "#4C78A8"),
            ("e3c_gpu_pred_cor", "E3c gpu_pred_cor", "#E45756"),
            ("global_only_gpu_pred_cor", "Global-Only", "#54A24B"),
            ("distance_baseline", "Distance", "#B279A2"),
        ]
        avail = [(m, lbl, c) for m, lbl, c in methods if m in set(all_bins["method"])]
        w = 0.8 / max(1, len(avail))
        for i, (m, lbl, c) in enumerate(avail):
            sub = all_bins.loc[all_bins["method"] == m].set_index("test_batch")
            vals = [float(sub.loc[b, "ref_micro_precision"]) if b in sub.index and pd.notna(sub.loc[b, "ref_micro_precision"]) else 0.0 for b in batches]
            ax.bar(x + (i - (len(avail) - 1) / 2) * w, vals, width=w, label=lbl, color=c, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(batches, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("B. Blind-Batch Peak-Gene Ref Micro P@K", fontsize=10, fontweight="bold")
    ax.set_ylabel("Micro Precision@K")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: Distance-bin comparison across folds (mean +/- std)
    ax = axes[2]
    if len(dist_bins_df) > 0:
        bins_order = ["0_2kb", "2_20kb", "20_250kb"]
        x = np.arange(len(bins_order))
        m_list = [
            ("stage1_native_cis", "S1 native_cis", "#4C78A8"),
            ("e3c_native_cis", "E3c native_cis", "#72B7B2"),
            ("e3c_gpu_pred_cor", "E3c gpu_pred_cor", "#E45756"),
            ("global_only_gpu_pred_cor", "Global-Only", "#54A24B"),
            ("distance_baseline", "Distance", "#B279A2"),
        ]
        avail = [(m, lbl, c) for m, lbl, c in m_list if m in set(dist_bins_df["method"])]
        w = 0.8 / max(1, len(avail))
        for i, (m, lbl, c) in enumerate(avail):
            means, stds = [], []
            for bn in bins_order:
                vals = pd.to_numeric(
                    dist_bins_df.loc[(dist_bins_df["distance_bin"] == bn) & (dist_bins_df["method"] == m), "ref_micro_precision"],
                    errors="coerce",
                ).dropna().to_numpy(dtype=np.float64)
                means.append(float(np.mean(vals)) if len(vals) else 0.0)
                stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            ax.bar(x + (i - (len(avail) - 1) / 2) * w, means, yerr=stds, width=w, label=lbl, color=c, capsize=2, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(["0-2 kb", "2-20 kb", "20-250 kb"], fontsize=8.5)
        ax.set_ylim(0.0, 1.05)
        ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("C. Distance-Stratified Micro P@K (Mean +/- SD)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Micro Precision@K")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_lobo_report(
    run_meta: dict,
    per_fold_df: pd.DataFrame,
    dist_bins_df: pd.DataFrame,
    agg_df: pd.DataFrame,
) -> str:
    """生成可读性高的中文 LOBO 跨批次验证报告（含严谨科学边界说明）。"""
    def _fmt(v, pct=False):
        if v is None or pd.isna(v):
            return "-"
        return f"{float(v) * 100:.2f}%" if pct else f"{float(v):.4f}"

    lines = [
        "# A2R-E3c 留一批次跨样本（LOBO）验证报告",
        "",
        f"- **批次字段**：`{run_meta.get('batch_key')}`（来源：`{run_meta.get('batch_source_used')}`，共 {run_meta.get('n_batches')} 个批次）",
        f"- **验证划分模式**：`{run_meta.get('val_mode')}` | **盲测金标准引擎**：`{run_meta.get('gold_engine')}`",
        f"- **已完成折数**：{len(per_fold_df)} 折 | **随机种子**：`{run_meta.get('seed')}`",
        "",
        "> **科学边界声明（严禁混淆）**：",
        "> 1. **Stage 1（Pure-Cis）**：完全不使用 `obsm['X_peakvi']`，所有均值/方差/基因平均表达/秩目标均严格仅在当前折 `fold_train_idx` 上计算，代表**100% 无预计算嵌合泄露**的纯顺式跨批次泛化底线；",
        "> 2. **Stage 2（E3c）与 Global-Only**：均使用了预先在全量样本上拟合好的 `obsm['X_peakvi']`（仅均值/标准差按折内 `fold_train_idx` 重算），用于评估在给定跨批次联合 ATAC 潜空间下顺式分支与全局支路的各自贡献。",
        "",
        "## 一、跨折总览（Mean ± SD）",
        "",
        "| 类别 / 距离区间 | 方法 | Ref Micro P@K | Ref Macro P@K | Top-30 Macro | 全排序 Spearman | 方向一致率 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    if len(agg_df) > 0:
        pk = agg_df.loc[agg_df["category"] == "peak_gene"]
        for _, r in pk.iterrows():
            rm = f"{_fmt(r['ref_micro_precision_mean'], True)} ± {_fmt(r['ref_micro_precision_std'], True)}"
            rM = f"{_fmt(r['ref_macro_precision_mean'], True)} ± {_fmt(r['ref_macro_precision_std'], True)}"
            tM = f"{_fmt(r['top_macro_precision_mean'], True)} ± {_fmt(r['top_macro_precision_std'], True)}"
            sp = f"{_fmt(r['full_spearman_mean_mean'])} ± {_fmt(r['full_spearman_mean_std'])}"
            sg = f"{_fmt(r['sign_agreement_macro_mean'], True)}"
            lines.append(f"| `{r['distance_bin']}` | `{r['method']}` | {rm} | {rM} | {tM} | {sp} | {sg} |")

    lines.extend([
        "",
        "## 二、逐折盲测表达重构（Test Batch）",
        "",
        "| Fold | Test Batch | Train / Val / Test Cells | S1 Pure-Cis Gene r | E3c Gene r | Global-Only Gene r | E3c Cell r |",
        "|---:|---|---|---:|---:|---:|---:|",
    ])
    for _, r in per_fold_df.iterrows():
        cells_str = f"{int(r['n_train_cells'])} / {int(r['n_val_cells'])} / {int(r['n_test_cells'])}"
        lines.append(
            f"| {int(r['fold_index'])} | `{r['test_batch']}` | {cells_str} | "
            f"{_fmt(r.get('s1_mean_gene_pearson'))} | {_fmt(r.get('e3c_mean_gene_pearson'))} | "
            f"{_fmt(r.get('global_only_mean_gene_pearson'))} | {_fmt(r.get('e3c_mean_cell_pearson'))} |"
        )

    lines.extend([
        "",
        "## 三、口径边界与防误读说明（F04 / F07 / F08 / F09）",
        "1. **禁止混淆历史对照（F04）**：本报告不硬编码任何来自旧随机细胞切分的常数；若需与历史实验对照，须单独注明数据版本、细胞数与切分方式差异。",
        "2. **小候选距离分组 Top-30 退化提醒（F07）**：`0_2kb`（最多约 5 个候选/基因）与 `2_20kb`（最多约 18 个候选/基因）的每基因候选峰数均小于 `top_k=30`，此时 `Top-30` 会选中全部有效候选，因此这两个分组的 `Top-30` 接近 100% 不构成排序区分度证据，应看 `20_250kb` 与全候选动态 `K` 指标。",
        "3. **重复评分与动态 `K` 口径（F08 / F09）**：`stage1_native_cis` 与 `e3c_native_cis` 对应同一套冻结基础顺式参数，非两个独立模型；`Ref Micro / Macro P@K` 基于测试侧 `|ρ| >= 0.10` 的动态 `K` 且排除 `K=0` 基因。",
        "4. **局部 vs 全局贡献**：需结合 `Stage 1 (零 PeakVI)`、`E3c`、`Global-Only` 与简单表达基线/置乱对照共同判读，不能把联合无监督表征的关联匹配直接等同于因果调控发现。",
        "",
    ])
    return "\n".join(lines)


def package_lightweight_results(run_dir: Path, out_tar_gz: Optional[Path] = None) -> Path:
    """将轻量化结果文件（CSV/JSON/MD/PNG，不含大 .pt 权重）打包为 tar.gz 方便回传。"""
    run_dir = Path(run_dir)
    tar_path = Path(out_tar_gz) if out_tar_gz is not None else (run_dir / "lobo_results_lightweight.tar.gz")
    allowed_suffixes = {".csv", ".json", ".md", ".png", ".txt"}
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(run_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.resolve() == tar_path.resolve():
                continue
            if p.suffix.lower() in allowed_suffixes:
                tf.add(p, arcname=str(p.relative_to(run_dir)))
    return tar_path


def build_host_cache_key(
    *,
    artifact_id: str,
    cand_sha256: str,
    atac_size: int,
    atac_mtime_ns: int,
    atac_raw_counts_source: str,
    global_embed_key: str,
    rna_size: int,
    rna_mtime_ns: int,
    rna_source_used: str,
    effective_rna_mode: str,
    rna_target_scale: float,
    rna_target_clip_max: float,
    batch_key: Optional[str],
    batch_source: str,
    n_cells: int,
    n_genes: int,
    n_local_peaks: int,
) -> tuple[str, dict[str, Any]]:
    """生成用于校验宿主预处理缓存（host_cache）兼容性的确定性哈希与元信息字典。"""
    payload = {
        "format_version": "lobo_host_cache_v1",
        "artifact_id": str(artifact_id),
        "cand_sha256": str(cand_sha256),
        "atac_size": int(atac_size),
        "atac_mtime_ns": int(atac_mtime_ns),
        "atac_raw_counts_source": str(atac_raw_counts_source),
        "global_embed_key": str(global_embed_key),
        "rna_size": int(rna_size),
        "rna_mtime_ns": int(rna_mtime_ns),
        "rna_source_used": str(rna_source_used),
        "effective_rna_mode": str(effective_rna_mode),
        "rna_target_scale": float(rna_target_scale),
        "rna_target_clip_max": float(rna_target_clip_max),
        "batch_key": None if batch_key is None else str(batch_key),
        "batch_source": str(batch_source),
        "n_cells": int(n_cells),
        "n_genes": int(n_genes),
        "n_local_peaks": int(n_local_peaks),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return digest, payload


def save_host_cache(
    cache_dir: Path,
    cache_hash: str,
    key_payload: dict[str, Any],
    *,
    raw_csr: sparse.csr_matrix,
    peakvi_all: np.ndarray,
    target_all: np.ndarray,
    raw_rna_genes_all: Optional[np.ndarray],
    target_audit: dict[str, Any],
    batch_info: dict[str, Any],
    rna_target_mode_used: str,
    has_raw_counts_layer: bool,
) -> Path:
    """将预处理好的宿主矩阵（未压缩 npz + json 元数据）原子写入缓存目录。"""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"host_{cache_hash[:24]}"
    npz_path = cache_dir / f"{stem}.npz"
    meta_path = cache_dir / f"{stem}.json"

    csr = raw_csr.tocsr()
    # 注意：临时文件名必须以 .npz 结尾，否则 np.savez 会自动附加 .npz 后缀导致 replace 找不到文件
    tmp_npz = cache_dir / f".tmp_{stem}_{uuid.uuid4().hex}.npz"
    arrays: dict[str, Any] = {
        "csr_data": np.asarray(csr.data, dtype=np.float32),
        "csr_indices": np.asarray(csr.indices, dtype=np.int32),
        "csr_indptr": np.asarray(csr.indptr, dtype=np.int64),
        "csr_shape": np.asarray(csr.shape, dtype=np.int64),
        "peakvi_all": np.asarray(peakvi_all, dtype=np.float32),
        "target_all": np.asarray(target_all, dtype=np.float32),
        "batch_labels": np.asarray([str(x) for x in batch_info["labels"]], dtype=str),
        "has_raw_rna_genes": np.asarray([raw_rna_genes_all is not None], dtype=bool),
    }
    if raw_rna_genes_all is not None:
        arrays["raw_rna_genes_all"] = np.asarray(raw_rna_genes_all, dtype=np.float32)

    try:
        np.savez(tmp_npz, **arrays)
        tmp_npz.replace(npz_path)
        meta_doc = {
            "cache_key_hash": cache_hash,
            "key_payload": sanitize_for_json(key_payload),
            "target_audit": sanitize_for_json(target_audit),
            "rna_target_mode_used": str(rna_target_mode_used),
            "has_raw_counts_layer": bool(has_raw_counts_layer),
            "batch_meta": {
                "batch_key": batch_info["batch_key"],
                "source_used": batch_info["source_used"],
                "batches": list(batch_info["batches"]),
                "counts": dict(batch_info["counts"]),
            },
        }
        save_json_safe(meta_doc, meta_path)
    finally:
        if tmp_npz.exists():
            tmp_npz.unlink(missing_ok=True)
    return npz_path


def load_host_cache(
    cache_dir: Path,
    cache_hash: str,
    *,
    expected_n_cells: int,
    expected_n_genes: int,
    expected_n_local_peaks: int,
) -> Optional[dict[str, Any]]:
    """读取并严格校验宿主缓存；若缺失、损坏或不匹配则返回 None。"""
    cache_dir = Path(cache_dir)
    stem = f"host_{cache_hash[:24]}"
    npz_path = cache_dir / f"{stem}.npz"
    meta_path = cache_dir / f"{stem}.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_doc.get("cache_key_hash") != cache_hash:
            return None
        with np.load(npz_path, allow_pickle=False) as zf:
            shape = tuple(int(x) for x in zf["csr_shape"])
            if shape != (int(expected_n_cells), int(expected_n_local_peaks)):
                return None
            raw_csr = sparse.csr_matrix(
                (zf["csr_data"], zf["csr_indices"], zf["csr_indptr"]),
                shape=shape,
                dtype=np.float32,
            )
            peakvi_all = np.ascontiguousarray(zf["peakvi_all"], dtype=np.float32)
            target_all = np.ascontiguousarray(zf["target_all"], dtype=np.float32)
            if peakvi_all.shape[0] != expected_n_cells or target_all.shape != (expected_n_cells, expected_n_genes):
                return None
            has_raw_genes = bool(zf["has_raw_rna_genes"][0]) if "has_raw_rna_genes" in zf else False
            raw_rna_genes_all = (
                np.ascontiguousarray(zf["raw_rna_genes_all"], dtype=np.float32)
                if (has_raw_genes and "raw_rna_genes_all" in zf)
                else None
            )
            if raw_rna_genes_all is not None and raw_rna_genes_all.shape != (expected_n_cells, expected_n_genes):
                return None
            labels = np.asarray(zf["batch_labels"], dtype=object)
            if len(labels) != expected_n_cells:
                return None
        bmeta = meta_doc["batch_meta"]
        batch_info = {
            "batch_key": bmeta["batch_key"],
            "source_used": bmeta["source_used"],
            "batches": list(bmeta["batches"]),
            "counts": dict(bmeta["counts"]),
            "labels": labels,
        }
        return {
            "raw_csr": raw_csr,
            "peakvi_all": peakvi_all,
            "target_all": target_all,
            "raw_rna_genes_all": raw_rna_genes_all,
            "target_audit": meta_doc["target_audit"],
            "rna_target_mode_used": meta_doc["rna_target_mode_used"],
            "has_raw_counts_layer": bool(meta_doc["has_raw_counts_layer"]),
            "batch_info": batch_info,
        }
    except Exception:
        return None


def _snapshot_state_dict_cpu(model) -> dict[str, Any]:
    """将模型参数复制到 CPU 内存（避免选模期间每轮写 77MB 临时 .pt 磁盘）。"""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _restore_state_dict(model, state_cpu: dict[str, Any], device) -> None:
    """将 CPU 内存中的最佳参数字典恢复到模型并切换为 eval 模式。"""
    model.load_state_dict({k: v.to(device) for k, v in state_cpu.items()}, strict=True)
    model.eval()


class LoboSharedHostData:
    """一次性加载全量稀疏 ATAC / PeakVI / 干净 RNA target 到 CPU 内存，并复用静态拓扑缓冲。"""

    def __init__(
        self,
        baseline_dir: Path,
        rna_path: Path,
        atac_path: Path,
        *,
        device,
        batch_key: Optional[str] = None,
        batch_source: str = "auto",
        global_embed_key: str = "X_peakvi",
        rna_source_override: Optional[str] = None,
        rna_target_mode: str = "auto",
        rna_target_scale: float = 1e4,
        rna_target_clip_max: float = 10.0,
        probe_raw_counts_layer: bool = False,
        host_cache_dir: Optional[Path] = None,
    ):
        require_runtime_dependencies()
        self.baseline_dir = Path(baseline_dir)
        self.rna_path = Path(rna_path)
        self.atac_path = Path(atac_path)
        self.device = torch.device(device)
        self.rna_target_scale = float(rna_target_scale)
        self.rna_target_clip_max = float(rna_target_clip_max)
        self.host_cache_dir = Path(host_cache_dir) if host_cache_dir is not None else None
        self.raw_rna_genes_all: Optional[np.ndarray] = None

        t0 = time.perf_counter()
        ckpt_path = self.baseline_dir / "model_for_attribution.pt"
        meta_path = self.baseline_dir / "attribution_metadata.pt"
        cand_path = self.baseline_dir / "peak_gene_candidates.csv"
        baseline_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.metadata = torch.load(meta_path, map_location="cpu", weights_only=True)
        assert ce3.sha256_file(meta_path) == baseline_ckpt["metadata_sha256"], "基线 metadata 与 checkpoint 哈希不一致"
        self.candidates = pd.read_csv(cand_path, dtype={"gene": str, "peak": str, "chrom": str}, keep_default_na=False)
        assert ce3.sha256_file(cand_path) == self.metadata["candidate_csv_sha256"], "候选集 CSV 哈希不一致"
        self.cand_sha256 = self.metadata["candidate_csv_sha256"]

        self.rna_source_used = str(rna_source_override).strip() if rna_source_override else str(self.metadata["rna_target_source"])
        if self.rna_source_used == "counts" and str(rna_target_mode).lower() == "auto":
            effective_rna_mode = "scale_log1p"
        else:
            effective_rna_mode = str(rna_target_mode)
        self.rna_target_mode_requested = str(rna_target_mode)

        self.cells = list(self.metadata["barcodes"])
        self.genes = list(self.metadata["valid_genes"])
        self.local_peak_names = list(self.metadata["local_peak_names"])
        self.n_genes = len(self.genes)
        self.n_local_peaks = len(self.local_peak_names)

        self.offsets = np.r_[0, np.cumsum([len(self.metadata["gene_to_local_idx"][g]) for g in self.genes])]
        self.peak_lists = [self.candidates.iloc[self.offsets[i]:self.offsets[i + 1]]["peak"].tolist() for i in range(self.n_genes)]

        edge_gene, edge_peak, edge_dist, edge_prom = [], [], [], []
        for gi, g in enumerate(self.genes):
            idxs = np.asarray(self.metadata["gene_to_local_idx"][g], dtype=np.int64)
            db = np.asarray(self.metadata["gene_to_dist_bias"][g], dtype=np.float32)
            pr = np.asarray(self.metadata["gene_to_promoter"][g], dtype=np.float32)
            assert len(idxs) == len(db) == len(pr)
            for pid, d_val, p_val in zip(idxs, db, pr):
                edge_gene.append(gi)
                edge_peak.append(int(pid))
                edge_dist.append(float(d_val))
                edge_prom.append(float(p_val))

        self.n_edges = len(edge_gene)
        self.edge_gene_np = np.asarray(edge_gene, dtype=np.int64)
        self.edge_peak_np = np.asarray(edge_peak, dtype=np.int64)
        self.edge_dist_np = np.asarray(edge_dist, dtype=np.float32)
        self.edge_prom_np = np.asarray(edge_prom, dtype=np.float32)

        order = np.argsort(self.edge_peak_np, kind="stable")
        p_counts = np.bincount(self.edge_peak_np[order], minlength=self.n_local_peaks)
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
            self.rna_file = ce3.MatrixFile(self.rna_path, self.rna_source_used, self.stack)
            assert list(self.atac_raw.var.index) == self.metadata["atac_var_names"]
            rows = np.asarray(self.metadata["atac_aligned_rows"], dtype=np.int64)
            assert list(self.atac_raw.obs.index[rows]) == self.cells
            cols = np.asarray(self.metadata["union_peak_original_idx"], dtype=np.int64)
            assert list(self.atac_raw.var.index[cols]) == self.local_peak_names

            if self.rna_source_used == "counts":
                detected_raw_counts = True
            else:
                with h5py.File(self.rna_path, "r") as hf:
                    detected_raw_counts = bool("layers" in hf and "counts" in hf["layers"])

            cache_hash = None
            cache_payload = None
            cached = None
            if self.host_cache_dir is not None:
                atac_stat = self.atac_path.resolve().stat()
                rna_stat = self.rna_path.resolve().stat()
                cache_hash, cache_payload = build_host_cache_key(
                    artifact_id=str(self.metadata["artifact_id"]),
                    cand_sha256=str(self.cand_sha256),
                    atac_size=atac_stat.st_size,
                    atac_mtime_ns=atac_stat.st_mtime_ns,
                    atac_raw_counts_source=str(self.metadata["atac_raw_counts_source"]),
                    global_embed_key=str(global_embed_key),
                    rna_size=rna_stat.st_size,
                    rna_mtime_ns=rna_stat.st_mtime_ns,
                    rna_source_used=self.rna_source_used,
                    effective_rna_mode=effective_rna_mode,
                    rna_target_scale=self.rna_target_scale,
                    rna_target_clip_max=self.rna_target_clip_max,
                    batch_key=batch_key,
                    batch_source=batch_source,
                    n_cells=len(self.cells),
                    n_genes=self.n_genes,
                    n_local_peaks=self.n_local_peaks,
                )
                cached = load_host_cache(
                    self.host_cache_dir,
                    cache_hash,
                    expected_n_cells=len(self.cells),
                    expected_n_genes=self.n_genes,
                    expected_n_local_peaks=self.n_local_peaks,
                )

            if cached is not None:
                self.batch_info = cached["batch_info"]
                self.raw_csr = cached["raw_csr"]
                self.peakvi_all = cached["peakvi_all"]
                self.target_all = cached["target_all"]
                self.raw_rna_genes_all = cached["raw_rna_genes_all"]
                self.target_audit = cached["target_audit"]
                self.rna_target_mode_used = cached["rna_target_mode_used"]
                self.has_raw_counts_layer = bool(cached["has_raw_counts_layer"]) if (self.rna_source_used == "counts" or probe_raw_counts_layer) else False
                print(
                    f"[LOBO Host] 命中宿主缓存 host_{cache_hash[:12]} ({time.perf_counter() - t0:.1f}s) | "
                    f"批次列={self.batch_info['batch_key']!r} | RNA来源={self.rna_source_used!r} | "
                    f"rna_target_mode={self.rna_target_mode_used} | has_raw_counts={self.has_raw_counts_layer}",
                    flush=True,
                )
            else:
                self.batch_info = resolve_batch_labels(
                    self.rna_file.obs, self.atac_raw.obs, self.cells,
                    batch_key=batch_key, batch_source=batch_source,
                )
                print(
                    f"[LOBO Host] 批次列={self.batch_info['batch_key']!r} ({self.batch_info['source_used']}), "
                    f"RNA来源={self.rna_source_used!r}, 共 {len(self.batch_info['batches'])} 批: {self.batch_info['counts']}",
                    flush=True,
                )

                self.raw_csr = ce3.load_selected_csr(self.atac_raw, rows, cols)
                self.peakvi_all = ce3.load_obsm_aligned(self.atac_path, global_embed_key, self.cells)

                # prepare_clean_rna_target 的每个细胞缩放/log1p/clip 均严格逐细胞独立完成；
                # 此处仅提取 target_all（非 counts 模式同时保留原始基因块以供各折切片复用），
                # mean/std 会在每折 FoldDatasetView 中严格按 fold_train_idx 重算。
                need_raw_genes = self.rna_source_used != "counts"
                if need_raw_genes:
                    self.target_all, _, _, self.target_audit, self.raw_rna_genes_all = ce3.prepare_clean_rna_target(
                        self.rna_file,
                        self.cells,
                        self.genes,
                        np.arange(len(self.cells), dtype=np.int64),
                        mode=effective_rna_mode,
                        scale=self.rna_target_scale,
                        clip_max=self.rna_target_clip_max,
                        return_raw_genes=True,
                    )
                else:
                    self.target_all, _, _, self.target_audit = ce3.prepare_clean_rna_target(
                        self.rna_file,
                        self.cells,
                        self.genes,
                        np.arange(len(self.cells), dtype=np.int64),
                        mode=effective_rna_mode,
                        scale=self.rna_target_scale,
                        clip_max=self.rna_target_clip_max,
                        return_raw_genes=False,
                    )
                    self.raw_rna_genes_all = None

                self.rna_target_mode_used = str(self.target_audit.get("selected_mode", effective_rna_mode))
                self.has_raw_counts_layer = bool(detected_raw_counts) if (self.rna_source_used == "counts" or probe_raw_counts_layer) else False
                if self.host_cache_dir is not None and cache_hash is not None and cache_payload is not None:
                    saved_npz = save_host_cache(
                        self.host_cache_dir,
                        cache_hash,
                        cache_payload,
                        raw_csr=self.raw_csr,
                        peakvi_all=self.peakvi_all,
                        target_all=self.target_all,
                        raw_rna_genes_all=self.raw_rna_genes_all,
                        target_audit=self.target_audit,
                        batch_info=self.batch_info,
                        rna_target_mode_used=self.rna_target_mode_used,
                        has_raw_counts_layer=detected_raw_counts,
                    )
                    print(f"[LOBO Host] 已写入宿主缓存: {saved_npz}", flush=True)
                print(
                    f"[LOBO Host] 共享宿主数据加载完成 ({time.perf_counter() - t0:.1f}s) | "
                    f"rna_target_mode={self.rna_target_mode_used} | has_raw_counts={self.has_raw_counts_layer}",
                    flush=True,
                )
        except Exception:
            self.close()
            raise

    def compute_raw_counts_cp10k_log1p(self, cells_sub: list[str]) -> Optional[np.ndarray]:
        """独立读取 layers/counts 并按逐细胞 CP10K + log1p + clip 归一化（不覆盖原 scVI 目标）。"""
        if not self.has_raw_counts_layer:
            return None
        with ExitStack() as st:
            raw_f = ce3.MatrixFile(self.rna_path, "counts", st)
            mat, _, _, _ = ce3.prepare_clean_rna_target(
                raw_f,
                list(cells_sub),
                self.genes,
                np.arange(len(cells_sub), dtype=np.int64),
                mode="scale_log1p",
                scale=self.rna_target_scale,
                clip_max=self.rna_target_clip_max,
            )
        return mat

    def close(self):
        self.stack.close()


class FoldDatasetView:
    """与 SparseGPUDataset 接口完全兼容的单折视图；所有归一化与统计量均严格仅在 fold_train_idx 重算。"""

    def __init__(
        self,
        host: LoboSharedHostData,
        split_spec: dict[str, Any],
        var_eps: float = 1e-3,
        *,
        shuffle_train_pairing: str = "none",
        shuffle_seed: int = 42,
        train_eval_max_cells: int = 4096,
    ):
        self.host = host
        self.device = host.device
        self.metadata = host.metadata
        self.candidates = host.candidates
        self.cand_sha256 = host.cand_sha256
        self.cells = host.cells
        self.genes = host.genes
        self.local_peak_names = host.local_peak_names
        self.n_genes = host.n_genes
        self.n_local_peaks = host.n_local_peaks
        self.n_edges = host.n_edges
        self.offsets = host.offsets
        self.peak_lists = host.peak_lists
        self.edge_gene_np = host.edge_gene_np
        self.edge_peak_np = host.edge_peak_np
        self.edge_gene_t = host.edge_gene_t
        self.edge_peak_t = host.edge_peak_t
        self.edge_dist_t = host.edge_dist_t
        self.edge_prom_t = host.edge_prom_t
        self.p2e_ptr_t = host.p2e_ptr_t
        self.p2e_edges_t = host.p2e_edges_t
        self.peakvi_all = host.peakvi_all

        self.train_idx = split_spec["train_idx"]
        self.val_idx = split_spec["val_idx"]
        self.test_idx = split_spec["test_idx"]
        self.shuffle_train_pairing = str(shuffle_train_pairing)
        self.train_shuffle_perm = build_train_shuffle_permutation(
            self.train_idx, host.batch_info["labels"], mode=self.shuffle_train_pairing, seed=int(shuffle_seed),
        )
        self.train_eval_local_idx, self.train_eval_global_idx = select_stratified_train_eval_indices(
            self.train_idx, host.batch_info["labels"], max_cells=int(train_eval_max_cells), seed=int(shuffle_seed),
        )

        # 严格仅在当前折 train_idx 上重算所有统计量
        pv_train = host.peakvi_all[self.train_idx].astype(np.float64)
        self.peakvi_mean = pv_train.mean(axis=0).astype(np.float32)
        self.peakvi_std = np.maximum(pv_train.std(axis=0), 1e-6).astype(np.float32)

        train_bin = (host.raw_csr[self.train_idx] > 0).astype(np.float64)
        self.q_train = np.clip(np.asarray(train_bin.mean(axis=0)).ravel(), 0.0, 1.0).astype(np.float32)
        self.inv_std_np = (1.0 / np.sqrt(self.q_train * (1.0 - self.q_train) + float(var_eps))).astype(np.float32)
        self.edge_env_np = np.sqrt(
            np.maximum(self.q_train[self.edge_peak_np] * (1.0 - self.q_train[self.edge_peak_np]), 0.0)
        ).astype(np.float32)
        self.edge_norm_factor_np = (self.edge_env_np * self.inv_std_np[self.edge_peak_np]).astype(np.float32)
        self.inv_std_t = torch.from_numpy(self.inv_std_np).to(self.device)
        self.edge_norm_factor_t = torch.from_numpy(self.edge_norm_factor_np).to(self.device)

        train_target_mat = host.target_all[self.train_idx][self.train_shuffle_perm]
        train_block = train_target_mat.astype(np.float64)
        self.train_gene_mean = train_block.mean(axis=0).astype(np.float32)
        self.train_gene_std = np.sqrt(
            np.maximum(np.mean(np.square(train_block), axis=0) - np.square(self.train_gene_mean.astype(np.float64)), 0.0)
        ).astype(np.float32)

        train_rank_z = ce3.compute_rank_zscore_matrix(train_target_mat)
        self.val_target_spearman = ce3.compute_rank_zscore_matrix(host.target_all[self.val_idx])
        self.val_target_rank_t = torch.from_numpy(self.val_target_spearman).to(self.device)

        self.splits = {
            "train": GPUSparseSplit(
                "train",
                host.raw_csr[self.train_idx],
                host.peakvi_all[self.train_idx],
                train_target_mat,
                train_rank_z,
                [host.cells[i] for i in self.train_idx],
                self.train_idx,
                self.device,
            ),
            "val": GPUSparseSplit(
                "val",
                host.raw_csr[self.val_idx],
                host.peakvi_all[self.val_idx],
                host.target_all[self.val_idx],
                None,
                [host.cells[i] for i in self.val_idx],
                self.val_idx,
                self.device,
            ),
            "test": GPUSparseSplit(
                "test",
                host.raw_csr[self.test_idx],
                host.peakvi_all[self.test_idx],
                host.target_all[self.test_idx],
                None,
                [host.cells[i] for i in self.test_idx],
                self.test_idx,
                self.device,
            ),
        }


def _eval_model_on_subset(
    model: FastSparseCisA2R,
    sp: GPUSparseSplit,
    local_indices: Optional[np.ndarray],
    batch_size: int,
    *,
    compute_cis: bool = True,
    use_global: bool = True,
    use_context_gate: bool = True,
    use_amp: bool = False,
) -> tuple[float, np.ndarray, np.ndarray]:
    """在 model.eval() + peak_dropout=0.0 下对给定 split（或子集）执行同口径确定性评估。"""
    model.eval()
    device = sp.target.device
    if local_indices is None:
        idx_all = torch.arange(sp.n_cells, device=device, dtype=torch.long)
    else:
        idx_all = torch.as_tensor(np.asarray(local_indices, dtype=np.int64), device=device, dtype=torch.long)
    n_eval = int(idx_all.numel())
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

    preds, trues = [], []
    loss_sum = 0.0
    with torch.no_grad():
        for s0 in range(0, n_eval, batch_size):
            s1 = min(s0 + batch_size, n_eval)
            b_idx = idx_all[s0:s1]
            with amp_ctx:
                out = model.forward_sparse_batch(
                    sp,
                    b_idx,
                    peak_dropout=0.0,
                    compute_cis=compute_cis,
                    use_global=use_global,
                    use_context_gate=use_context_gate,
                )
            y_pred_b = out["y_pred_log"] if (use_global or not compute_cis) else out["local_pred_log"]
            y_b = sp.target[b_idx]
            loss_sum += float(F.smooth_l1_loss(y_pred_b.float(), y_b)) * (s1 - s0)
            preds.append(y_pred_b.float().cpu().numpy())
            trues.append(y_b.float().cpu().numpy())
    y_pred = np.concatenate(preds, axis=0) if preds else np.empty((0, sp.target.shape[1]), dtype=np.float32)
    y_true = np.concatenate(trues, axis=0) if trues else np.empty((0, sp.target.shape[1]), dtype=np.float32)
    return loss_sum / max(n_eval, 1), y_pred, y_true


def _train_global_only_baseline(
    fold_data: FoldDatasetView,
    cfg,
    fold_dir: Path,
    use_amp: bool,
    *,
    export_audit_artifacts: bool = False,
):
    """训练同折 Global-Only (仅 PeakVI + gene_bias, compute_cis=False) 消融基线。"""
    device = fold_data.device
    g_model = FastSparseCisA2R(
        fold_data,
        d_model=cfg.D_MODEL,
        global_hidden=cfg.GLOBAL_HIDDEN,
        d_gate=cfg.D_GATE,
        global_dropout=cfg.GLOBAL_DROPOUT,
        use_global=True,
        use_context_gate=False,
        context_gate_scale=cfg.CONTEXT_GATE_SCALE,
        init_dist_scale=cfg.INIT_DIST_SCALE,
        init_promoter_scale=cfg.INIT_PROMOTER_SCALE,
    ).to(device)
    g_model.freeze_cis_parameters()
    g_model.gene_bias.requires_grad_(True)
    g_params = list(g_model.global_encoder.parameters()) + list(g_model.global_out.parameters()) + [g_model.gene_bias]

    epochs = max(1, int(cfg.STAGE2_EPOCHS))
    opt = torch.optim.AdamW(g_params, lr=cfg.STAGE2_LR, weight_decay=cfg.STAGE2_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg.STAGE2_LR * 0.05)

    train_sp = fold_data.splits["train"]
    val_sp = fold_data.splits["val"]
    n_train = train_sp.n_cells
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)
    shuffler = torch.Generator(device=device)
    shuffler.manual_seed(int(cfg.SEED) + 1000)

    records = []
    history_rows = []
    best_key = None
    best_g = None
    best_state_cpu = None
    for ep in range(1, epochs + 1):
        g_model.train()
        perm = torch.randperm(n_train, generator=shuffler, device=device)
        loss_acc, seen = 0.0, 0
        for start in range(0, n_train, cfg.BATCH_SIZE):
            stop = min(start + cfg.BATCH_SIZE, n_train)
            b_idx = perm[start:stop]
            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                out = g_model.forward_sparse_batch(
                    train_sp, b_idx, peak_dropout=0.0,
                    compute_cis=False, use_global=True, use_context_gate=False,
                )
                y = train_sp.target[b_idx]
                recon_l = F.smooth_l1_loss(out["y_pred_log"].float(), y)
                gene_c_l = pearson_loss(out["y_pred_log"], y, dim=0)
                cell_c_l = pearson_loss(out["y_pred_log"], y, dim=1)
                var_l = F.smooth_l1_loss(out["y_pred_log"].float().std(dim=0, unbiased=False), y.std(dim=0, unbiased=False))
                loss = recon_l + cfg.STAGE2_GENE_CORR_W * gene_c_l + cfg.STAGE2_CELL_CORR_W * cell_c_l + cfg.STAGE2_VAR_W * var_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(g_params, 5.0)
            opt.step()
            bs = stop - start
            loss_acc += float(loss.detach()) * bs
            seen += bs
        cur_lr = float(opt.param_groups[0]["lr"])
        sched.step()

        if ep % cfg.VAL_EVERY == 0 or ep == epochs:
            val_recon, v_pred, v_true = _eval_model_on_subset(
                g_model, val_sp, None, cfg.EVAL_BATCH_SIZE,
                compute_cis=False, use_global=True, use_context_gate=False, use_amp=use_amp,
            )
            _, v_sum = compute_detailed_gene_split_metrics(v_true, v_pred, fold_data.genes, compute_spearman=False)
            rec = {
                "epoch": ep,
                "val_full_gene_pearson": v_sum["mean_gene_pearson"],
                "val_recon": val_recon,
            }
            records.append(rec)
            cand_key = (rec["val_full_gene_pearson"], -rec["val_recon"], -rec["epoch"])
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_g = rec
                best_state_cpu = _snapshot_state_dict_cpu(g_model)
            if export_audit_artifacts:
                tr_eval_recon, tr_pred, tr_true = _eval_model_on_subset(
                    g_model, train_sp, fold_data.train_eval_local_idx, cfg.EVAL_BATCH_SIZE,
                    compute_cis=False, use_global=True, use_context_gate=False, use_amp=use_amp,
                )
                _, tr_sum = compute_detailed_gene_split_metrics(tr_true, tr_pred, fold_data.genes, compute_spearman=False)
                history_rows.append({
                    "stage": "global_only",
                    "epoch": int(ep),
                    "lr": cur_lr,
                    "train_batch_loss": loss_acc / max(seen, 1),
                    "train_eval_recon": tr_eval_recon,
                    "train_eval_gene_pearson": tr_sum["mean_gene_pearson"],
                    "train_eval_cell_pearson": tr_sum["mean_cell_pearson"],
                    "val_recon": val_recon,
                    "val_cis_rank_proxy": None,
                    "val_gene_pearson": v_sum["mean_gene_pearson"],
                    "val_cell_pearson": v_sum["mean_cell_pearson"],
                    "is_selected": False,
                })

    extra_weights: dict[str, str] = {}
    if export_audit_artifacts:
        go_final_p = fold_dir / "model_global_only_final.pt"
        save_e3_checkpoint(g_model, fold_data, go_final_p, extra={"mode": "global_only", "epoch": epochs})
        extra_weights["global_only_final"] = str(go_final_p)

    for hr in history_rows:
        if hr["epoch"] == int(best_g["epoch"]):
            hr["is_selected"] = True
    _restore_state_dict(g_model, best_state_cpu, device)
    best_state_cpu = None
    if export_audit_artifacts:
        go_best_p = fold_dir / "model_global_only_best.pt"
        save_e3_checkpoint(g_model, fold_data, go_best_p, extra={"mode": "global_only", "epoch": int(best_g["epoch"])})
        extra_weights["global_only_best"] = str(go_best_p)

    # 在盲测集 test 推理
    sp_test = fold_data.splits["test"]
    _, test_pred, test_true = _eval_model_on_subset(
        g_model, sp_test, None, cfg.EVAL_BATCH_SIZE,
        compute_cis=False, use_global=True, use_context_gate=False, use_amp=use_amp,
    )
    _, recon_sum = compute_gene_cell_metrics(test_true, test_pred, fold_data.genes)
    return g_model, test_pred, recon_sum, best_g["epoch"], history_rows, extra_weights


def run_single_fold(
    host: LoboSharedHostData,
    split_spec: dict[str, Any],
    base_cfg,
    fold_dir: Path,
    *,
    gold_engine: str = "snapatac2",
    run_global_only: bool = True,
    save_fold_weights: bool = False,
    export_audit_artifacts: bool = False,
    shuffle_train_pairing: str = "none",
    train_eval_max_cells: int = 4096,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """执行单个 LOBO 折的完整训练、零泄露选模、盲测评估与可选审计导出。"""
    t_fold = time.perf_counter()
    fold_idx = int(split_spec["fold_index"])
    test_batch = str(split_spec["test_batch"])
    fold_dir.mkdir(parents=True, exist_ok=True)

    device = host.device
    use_amp = device.type == "cuda" and bool(getattr(base_cfg, "USE_AMP_BF16", True))
    fold_seed = int(base_cfg.SEED) + fold_idx
    random.seed(fold_seed)
    np.random.seed(fold_seed)
    torch.manual_seed(fold_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(fold_seed)

    fold_data = FoldDatasetView(
        host,
        split_spec,
        var_eps=base_cfg.VAR_EPS,
        shuffle_train_pairing=shuffle_train_pairing,
        shuffle_seed=fold_seed,
        train_eval_max_cells=train_eval_max_cells,
    )
    model = None
    g_model = None
    try:
        model = FastSparseCisA2R(
            fold_data,
            d_model=base_cfg.D_MODEL,
            global_hidden=base_cfg.GLOBAL_HIDDEN,
            d_gate=base_cfg.D_GATE,
            global_dropout=base_cfg.GLOBAL_DROPOUT,
            use_global=base_cfg.STAGE2_EPOCHS > 0,
            use_context_gate=base_cfg.USE_CONTEXT_GATE,
            context_gate_scale=base_cfg.CONTEXT_GATE_SCALE,
            init_dist_scale=base_cfg.INIT_DIST_SCALE,
            init_promoter_scale=base_cfg.INIT_PROMOTER_SCALE,
        ).to(device)

        train_sp = fold_data.splits["train"]
        val_sp = fold_data.splits["val"]
        test_sp = fold_data.splits["test"]
        n_train = train_sp.n_cells
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)
        shuffler = torch.Generator(device=device)
        shuffler.manual_seed(fold_seed)

        audit_history_rows: list[dict[str, Any]] = []
        saved_weights: dict[str, str] = {}

        # ---- Stage 1: Pure-Cis（零 PeakVI，零 Snap 标签） ----
        s1_epochs = max(1, int(base_cfg.STAGE1_EPOCHS))
        s1_sel_start = min(int(base_cfg.STAGE1_SEL_START), s1_epochs)
        opt1 = torch.optim.AdamW(model.cis_parameters(), lr=base_cfg.STAGE1_LR, weight_decay=0.0)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=s1_epochs, eta_min=base_cfg.STAGE1_LR * 0.05)
        stage1_records = []
        best_s1_key = None
        best_s1 = None
        best_s1_state_cpu = None

        for epoch in range(1, s1_epochs + 1):
            model.train()
            perm = torch.randperm(n_train, generator=shuffler, device=device)
            loss_acc, seen = 0.0, 0
            for start in range(0, n_train, base_cfg.BATCH_SIZE):
                stop = min(start + base_cfg.BATCH_SIZE, n_train)
                b_idx = perm[start:stop]
                opt1.zero_grad(set_to_none=True)
                with amp_ctx:
                    out = model.forward_sparse_batch(
                        train_sp, b_idx,
                        peak_dropout=base_cfg.PEAK_DROPOUT,
                        use_global=False, use_context_gate=False,
                    )
                    y = train_sp.target[b_idx]
                    rz = train_sp.rank_z[b_idx]
                    recon_l = F.smooth_l1_loss(out["local_pred_log"].float(), y)
                    gene_c_l = pearson_loss(out["local_pred_log"], y, dim=0)
                    cell_c_l = pearson_loss(out["local_pred_log"], y, dim=1)
                    rank_mse = F.mse_loss(out["rank_pred"].float(), rz)
                    rank_corr = pearson_loss(out["rank_pred"], rz, dim=0)
                    w_all = model.all_cis_edge_weights()
                    reg_l = base_cfg.CIS_EDGE_L2 * w_all.square().mean() + base_cfg.CIS_EDGE_L1 * w_all.abs().mean()
                    loss = (
                        recon_l
                        + base_cfg.STAGE1_GENE_CORR_W * gene_c_l
                        + base_cfg.STAGE1_CELL_CORR_W * cell_c_l
                        + base_cfg.STAGE1_RANK_MSE_W * rank_mse
                        + base_cfg.STAGE1_RANK_CORR_W * rank_corr
                        + reg_l
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.cis_parameters(), 5.0)
                opt1.step()
                bs = stop - start
                loss_acc += float(loss.detach()) * bs
                seen += bs
            cur_lr = float(opt1.param_groups[0]["lr"])
            sched1.step()

            if epoch % base_cfg.VAL_EVERY == 0 or epoch == s1_epochs:
                val_recon, val_cis_proxy, val_pred_s1, _, val_true_s1 = evaluate_split_e3(
                    model, fold_data, "val", base_cfg.EVAL_BATCH_SIZE,
                    use_global=False, use_context_gate=False, use_amp=use_amp,
                )
                if export_audit_artifacts:
                    tr_eval_recon, tr_pred_s1, tr_true_s1 = _eval_model_on_subset(
                        model, train_sp, fold_data.train_eval_local_idx, base_cfg.EVAL_BATCH_SIZE,
                        compute_cis=True, use_global=False, use_context_gate=False, use_amp=use_amp,
                    )
                    _, tr_sum_s1 = compute_detailed_gene_split_metrics(tr_true_s1, tr_pred_s1, fold_data.genes, compute_spearman=False)
                    _, va_sum_s1 = compute_detailed_gene_split_metrics(val_true_s1, val_pred_s1, fold_data.genes, compute_spearman=False)
                    audit_history_rows.append({
                        "stage": "stage1",
                        "epoch": int(epoch),
                        "lr": cur_lr,
                        "train_batch_loss": loss_acc / max(seen, 1),
                        "train_eval_recon": tr_eval_recon,
                        "train_eval_gene_pearson": tr_sum_s1["mean_gene_pearson"],
                        "train_eval_cell_pearson": tr_sum_s1["mean_cell_pearson"],
                        "val_recon": val_recon,
                        "val_cis_rank_proxy": val_cis_proxy,
                        "val_gene_pearson": va_sum_s1["mean_gene_pearson"],
                        "val_cell_pearson": va_sum_s1["mean_cell_pearson"],
                        "is_selected": False,
                    })
                    print(
                        f"  [Fold {fold_idx} S1 ep={epoch:02d}] tr_eval_r={tr_sum_s1['mean_gene_pearson']:.4f} "
                        f"val_r={va_sum_s1['mean_gene_pearson']:.4f} val_proxy={val_cis_proxy:.4f}",
                        flush=True,
                    )
                if epoch >= s1_sel_start or epoch == s1_epochs:
                    rec_s1 = {
                        "epoch": epoch,
                        "val_cis_rank_proxy": val_cis_proxy,
                        "val_recon": val_recon,
                    }
                    stage1_records.append(rec_s1)
                    cand_key = (rec_s1["val_cis_rank_proxy"], -rec_s1["val_recon"], -rec_s1["epoch"])
                    if best_s1_key is None or cand_key > best_s1_key:
                        best_s1_key = cand_key
                        best_s1 = rec_s1
                        best_s1_state_cpu = _snapshot_state_dict_cpu(model)

        if export_audit_artifacts:
            s1_final_p = fold_dir / "model_stage1_final.pt"
            save_e3_checkpoint(model, fold_data, s1_final_p, extra={"stage": 1, "epoch": s1_epochs})
            saved_weights["stage1_final"] = str(s1_final_p)

        for hr in audit_history_rows:
            if hr["stage"] == "stage1" and hr["epoch"] == int(best_s1["epoch"]):
                hr["is_selected"] = True
        _restore_state_dict(model, best_s1_state_cpu, device)
        best_s1_state_cpu = None
        if export_audit_artifacts:
            s1_best_p = fold_dir / "model_stage1_best.pt"
            save_e3_checkpoint(model, fold_data, s1_best_p, extra={"stage": 1, "epoch": int(best_s1["epoch"])})
            saved_weights["stage1_best"] = str(s1_best_p)

        # Stage 1 盲测评估（完全不使用 PeakVI）
        s1_test_recon, _, s1_test_pred, _, s1_test_true = evaluate_split_e3(
            model, fold_data, "test", base_cfg.EVAL_BATCH_SIZE,
            use_global=False, use_context_gate=False, use_amp=use_amp,
        )
        _, s1_recon_sum = compute_gene_cell_metrics(s1_test_true, s1_test_pred, fold_data.genes)
        s1_nat_abs, s1_nat_sig = model.native_cis_scores()
        s1_gpu_mat, _, _ = ce3.gpu_fast_spearman_scores(
            host.raw_csr, test_sp.raw_row_indices, host.local_peak_names,
            host.genes, host.peak_lists, s1_test_pred, device=device, batch_genes=128,
        )
        s1_gpu_sig, _ = gold_matrix_to_edge_vec(fold_data, s1_gpu_mat, np.full_like(s1_gpu_mat, "ok", dtype=object))

        s1_train_eval_pred = s1_val_pred = None
        if export_audit_artifacts:
            _, s1_train_eval_pred, _ = _eval_model_on_subset(
                model, train_sp, fold_data.train_eval_local_idx, base_cfg.EVAL_BATCH_SIZE,
                compute_cis=True, use_global=False, use_context_gate=False, use_amp=use_amp,
            )
            _, s1_val_pred, _ = _eval_model_on_subset(
                model, val_sp, None, base_cfg.EVAL_BATCH_SIZE,
                compute_cis=True, use_global=False, use_context_gate=False, use_amp=use_amp,
            )

        # ---- Stage 2: E3c（冻结基础顺式 + PeakVI 全局残差 + 上下文门控） ----
        selected_s2_epoch = None
        if base_cfg.STAGE2_EPOCHS > 0:
            model.freeze_cis_parameters()
            opt2 = torch.optim.AdamW(model.global_and_gate_parameters(), lr=base_cfg.STAGE2_LR, weight_decay=base_cfg.STAGE2_WD)
            sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt2, T_max=max(1, int(base_cfg.STAGE2_EPOCHS)), eta_min=base_cfg.STAGE2_LR * 0.05
            )
            stage2_records = []
            best_s2_key = None
            best_s2 = None
            best_s2_state_cpu = None
            for ep2 in range(1, int(base_cfg.STAGE2_EPOCHS) + 1):
                global_ep = s1_epochs + ep2
                model.train()
                perm = torch.randperm(n_train, generator=shuffler, device=device)
                loss_acc, seen = 0.0, 0
                for start in range(0, n_train, base_cfg.BATCH_SIZE):
                    stop = min(start + base_cfg.BATCH_SIZE, n_train)
                    b_idx = perm[start:stop]
                    opt2.zero_grad(set_to_none=True)
                    with amp_ctx:
                        out = model.forward_sparse_batch(
                            train_sp, b_idx, peak_dropout=0.0,
                            compute_cis=True, use_global=True, use_context_gate=base_cfg.USE_CONTEXT_GATE,
                        )
                        y = train_sp.target[b_idx]
                        recon_l = F.smooth_l1_loss(out["y_pred_log"].float(), y)
                        gene_c_l = pearson_loss(out["y_pred_log"], y, dim=0)
                        cell_c_l = pearson_loss(out["y_pred_log"], y, dim=1)
                        var_l = F.smooth_l1_loss(
                            out["y_pred_log"].float().std(dim=0, unbiased=False),
                            y.std(dim=0, unbiased=False),
                        )
                        gate_reg = base_cfg.GATE_L2 * model.peak_gate_u.square().mean() if base_cfg.USE_CONTEXT_GATE else 0.0
                        loss = (
                            recon_l
                            + base_cfg.STAGE2_GENE_CORR_W * gene_c_l
                            + base_cfg.STAGE2_CELL_CORR_W * cell_c_l
                            + base_cfg.STAGE2_VAR_W * var_l
                            + gate_reg
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.global_and_gate_parameters(), 5.0)
                    opt2.step()
                    bs = stop - start
                    loss_acc += float(loss.detach()) * bs
                    seen += bs
                cur_lr = float(opt2.param_groups[0]["lr"])
                sched2.step()

                if ep2 % base_cfg.VAL_EVERY == 0 or ep2 == int(base_cfg.STAGE2_EPOCHS):
                    val_recon, _, val_pred, _, val_true = evaluate_split_e3(
                        model, fold_data, "val", base_cfg.EVAL_BATCH_SIZE,
                        use_global=True, use_context_gate=base_cfg.USE_CONTEXT_GATE, use_amp=use_amp,
                    )
                    _, r_sum = compute_detailed_gene_split_metrics(val_true, val_pred, fold_data.genes, compute_spearman=False)
                    rec_s2 = {
                        "epoch": global_ep,
                        "val_full_gene_pearson": r_sum["mean_gene_pearson"],
                        "val_recon": val_recon,
                    }
                    stage2_records.append(rec_s2)
                    cand_key = (rec_s2["val_full_gene_pearson"], -rec_s2["val_recon"], -rec_s2["epoch"])
                    if best_s2_key is None or cand_key > best_s2_key:
                        best_s2_key = cand_key
                        best_s2 = rec_s2
                        best_s2_state_cpu = _snapshot_state_dict_cpu(model)
                    if export_audit_artifacts:
                        tr_eval_recon, tr_pred_s2, tr_true_s2 = _eval_model_on_subset(
                            model, train_sp, fold_data.train_eval_local_idx, base_cfg.EVAL_BATCH_SIZE,
                            compute_cis=True, use_global=True, use_context_gate=base_cfg.USE_CONTEXT_GATE, use_amp=use_amp,
                        )
                        _, tr_sum_s2 = compute_detailed_gene_split_metrics(tr_true_s2, tr_pred_s2, fold_data.genes, compute_spearman=False)
                        audit_history_rows.append({
                            "stage": "stage2_e3c",
                            "epoch": int(global_ep),
                            "lr": cur_lr,
                            "train_batch_loss": loss_acc / max(seen, 1),
                            "train_eval_recon": tr_eval_recon,
                            "train_eval_gene_pearson": tr_sum_s2["mean_gene_pearson"],
                            "train_eval_cell_pearson": tr_sum_s2["mean_cell_pearson"],
                            "val_recon": val_recon,
                            "val_cis_rank_proxy": None,
                            "val_gene_pearson": r_sum["mean_gene_pearson"],
                            "val_cell_pearson": r_sum["mean_cell_pearson"],
                            "is_selected": False,
                        })
                        print(
                            f"  [Fold {fold_idx} S2 ep={global_ep:02d}] tr_eval_r={tr_sum_s2['mean_gene_pearson']:.4f} "
                            f"val_r={r_sum['mean_gene_pearson']:.4f} val_recon={val_recon:.5f}",
                            flush=True,
                        )

            if export_audit_artifacts:
                e3c_final_p = fold_dir / "model_E3c_fold_final.pt"
                save_e3_checkpoint(
                    model, fold_data, e3c_final_p,
                    extra={"fold_index": fold_idx, "test_batch": test_batch, "s1_epoch": best_s1["epoch"], "s2_epoch": s1_epochs + int(base_cfg.STAGE2_EPOCHS)},
                )
                saved_weights["e3c_final"] = str(e3c_final_p)

            for hr in audit_history_rows:
                if hr["stage"] == "stage2_e3c" and hr["epoch"] == int(best_s2["epoch"]):
                    hr["is_selected"] = True
            _restore_state_dict(model, best_s2_state_cpu, device)
            best_s2_state_cpu = None
            selected_s2_epoch = best_s2["epoch"]

        if save_fold_weights or export_audit_artifacts:
            e3c_best_p = fold_dir / "model_E3c_fold_best.pt"
            save_e3_checkpoint(
                model, fold_data, e3c_best_p,
                extra={"fold_index": fold_idx, "test_batch": test_batch, "s1_epoch": best_s1["epoch"], "s2_epoch": selected_s2_epoch},
            )
            saved_weights["e3c_best"] = str(e3c_best_p)

        use_g = base_cfg.STAGE2_EPOCHS > 0
        use_cg = use_g and base_cfg.USE_CONTEXT_GATE
        e3c_test_recon, _, e3c_test_pred, _, e3c_test_true = evaluate_split_e3(
            model, fold_data, "test", base_cfg.EVAL_BATCH_SIZE,
            use_global=use_g, use_context_gate=use_cg, use_amp=use_amp,
        )
        e3c_gene_df, e3c_recon_sum = compute_gene_cell_metrics(e3c_test_true, e3c_test_pred, fold_data.genes)
        e3c_gene_df.to_csv(fold_dir / "fold_gene_metrics.csv", index=False)

        e3c_train_eval_pred = e3c_val_pred = None
        if export_audit_artifacts:
            _, e3c_train_eval_pred, e3c_train_eval_true = _eval_model_on_subset(
                model, train_sp, fold_data.train_eval_local_idx, base_cfg.EVAL_BATCH_SIZE,
                compute_cis=True, use_global=use_g, use_context_gate=use_cg, use_amp=use_amp,
            )
            _, e3c_val_pred, e3c_val_true = _eval_model_on_subset(
                model, val_sp, None, base_cfg.EVAL_BATCH_SIZE,
                compute_cis=True, use_global=use_g, use_context_gate=use_cg, use_amp=use_amp,
            )

        e3c_nat_abs, e3c_nat_sig = model.native_cis_scores()
        e3c_del_abs, e3c_del_sig, _ = model.compute_exact_local_deletion_sparse(
            test_sp, batch_size=base_cfg.EVAL_BATCH_SIZE, use_global=use_g, use_context_gate=use_cg,
        )
        e3c_gpu_mat, _, _ = ce3.gpu_fast_spearman_scores(
            host.raw_csr, test_sp.raw_row_indices, host.local_peak_names,
            host.genes, host.peak_lists, e3c_test_pred, device=device, batch_genes=128,
        )
        e3c_gpu_sig, _ = gold_matrix_to_edge_vec(fold_data, e3c_gpu_mat, np.full_like(e3c_gpu_mat, "ok", dtype=object))

        # ---- Global-Only 消融对照 ----
        g_recon_sum = {}
        g_gpu_sig = None
        g_epoch = None
        g_test_pred = g_val_pred = g_train_eval_pred = None
        if run_global_only:
            g_cfg = make_variant_config(
                "E3c", baseline_dir=base_cfg.BASELINE_DIR, rna_path=base_cfg.RNA_PATH,
                atac_path=base_cfg.ATAC_PATH, output_root=fold_dir,
                snap_cache_dir=base_cfg.SNAP_CACHE_DIR, device=str(device),
            )
            g_cfg.STAGE2_EPOCHS = base_cfg.STAGE2_EPOCHS
            g_cfg.VAL_EVERY = base_cfg.VAL_EVERY
            g_cfg.BATCH_SIZE = base_cfg.BATCH_SIZE
            g_cfg.EVAL_BATCH_SIZE = base_cfg.EVAL_BATCH_SIZE
            g_cfg.SEED = fold_seed
            g_model, g_test_pred, g_recon_sum, g_epoch, go_hist, go_weights = _train_global_only_baseline(
                fold_data, g_cfg, fold_dir, use_amp, export_audit_artifacts=export_audit_artifacts,
            )
            audit_history_rows.extend(go_hist)
            saved_weights.update(go_weights)
            if export_audit_artifacts:
                _, g_train_eval_pred, _ = _eval_model_on_subset(
                    g_model, train_sp, fold_data.train_eval_local_idx, base_cfg.EVAL_BATCH_SIZE,
                    compute_cis=False, use_global=True, use_context_gate=False, use_amp=use_amp,
                )
                _, g_val_pred, _ = _eval_model_on_subset(
                    g_model, val_sp, None, base_cfg.EVAL_BATCH_SIZE,
                    compute_cis=False, use_global=True, use_context_gate=False, use_amp=use_amp,
                )
            g_gpu_mat, _, _ = ce3.gpu_fast_spearman_scores(
                host.raw_csr, test_sp.raw_row_indices, host.local_peak_names,
                host.genes, host.peak_lists, g_test_pred, device=device, batch_genes=128,
            )
            g_gpu_sig, _ = gold_matrix_to_edge_vec(fold_data, g_gpu_mat, np.full_like(g_gpu_mat, "ok", dtype=object))

        # ---- 盲测批次真实金标准 & 训练侧跨批次真实 RNA 上限 ----
        if host.rna_source_used == "counts":
            y_test_real = host.target_all[test_sp.raw_row_indices]
            gold_rna_repr = f"counts->{host.rna_target_mode_used}"
        elif host.raw_rna_genes_all is not None:
            y_test_real = host.raw_rna_genes_all[test_sp.raw_row_indices]
            gold_rna_repr = f"raw_layer:{host.rna_source_used}"
        else:
            y_test_real = host.rna_file.read(test_sp.cells, host.genes)
            gold_rna_repr = f"raw_layer:{host.rna_source_used}"

        if gold_engine == "snapatac2":
            rna_stat = host.rna_path.resolve().stat()
            batch_hash = hashlib.sha256(
                f"lobo:{split_spec.get('split_scheme', 'lobo')}:{test_batch}:{len(test_sp.cells)}:{rna_stat.st_size}:{rna_stat.st_mtime_ns}:{gold_rna_repr}".encode()
            ).hexdigest()
            test_gold_mat, test_gold_st_mat, _ = ce3.compute_batched_snap_scores(
                host.atac_raw, test_sp.cells, host.genes, host.peak_lists, y_test_real,
                split_name=f"lobo_test_{_slugify_label(test_batch)}_{_slugify_label(host.rna_source_used)}",
                label="true_rna",
                candidates_sha256=host.cand_sha256, cache_dir=base_cfg.SNAP_CACHE_DIR,
                expr_identity_sha256=batch_hash, rna_source_tag=gold_rna_repr,
                gene_batch_size=32, read_budget_mb=256,
                atac_csr=host.raw_csr, row_indices=test_sp.raw_row_indices, atac_peak_names=host.local_peak_names,
            )
        elif gold_engine == "gpu_exact":
            test_gold_mat, test_gold_st_mat, _ = ce3.gpu_fast_spearman_scores(
                host.raw_csr, test_sp.raw_row_indices, host.local_peak_names,
                host.genes, host.peak_lists, y_test_real, device=device, batch_genes=128,
            )
        else:
            raise ValueError(f"不支持的 gold_engine: {gold_engine!r}")
        test_gold_vec, test_gold_st = gold_matrix_to_edge_vec(fold_data, test_gold_mat, test_gold_st_mat)

        # 训练侧其余批次真实 RNA 跨批次上限 (train_batches_real_rna -> test_batch)
        remain_idx = np.sort(np.concatenate([fold_data.train_idx, fold_data.val_idx]))
        if host.rna_source_used == "counts":
            y_remain_real = host.target_all[remain_idx]
        elif host.raw_rna_genes_all is not None:
            y_remain_real = host.raw_rna_genes_all[remain_idx]
        else:
            remain_cells = [host.cells[i] for i in remain_idx]
            y_remain_real = host.rna_file.read(remain_cells, host.genes)
        ceil_mat, ceil_st_mat, _ = ce3.gpu_fast_spearman_scores(
            host.raw_csr, remain_idx, host.local_peak_names,
            host.genes, host.peak_lists, y_remain_real, device=device, batch_genes=128,
        )
        ceil_sig, ceil_st = gold_matrix_to_edge_vec(fold_data, ceil_mat, ceil_st_mat)
        ceil_abs = np.where((ceil_st == "ok") & np.isfinite(ceil_sig), np.abs(ceil_sig), np.nan)

        dist_score = -pd.to_numeric(host.candidates["distance_to_tss"], errors="coerce").to_numpy(dtype=np.float64)

        score_cols = {
            "stage1_native_cis": s1_nat_abs,
            "stage1_native_cis_signed": s1_nat_sig,
            "stage1_gpu_pred_cor": np.where(np.isfinite(s1_gpu_sig), np.abs(s1_gpu_sig), np.nan),
            "stage1_gpu_pred_cor_signed": s1_gpu_sig,
            "e3c_native_cis": e3c_nat_abs,
            "e3c_native_cis_signed": e3c_nat_sig,
            "e3c_exact_local_deletion": e3c_del_abs,
            "e3c_exact_local_deletion_signed": e3c_del_sig,
            "e3c_gpu_pred_cor": np.where(np.isfinite(e3c_gpu_sig), np.abs(e3c_gpu_sig), np.nan),
            "e3c_gpu_pred_cor_signed": e3c_gpu_sig,
            "train_real_rna_ceiling": ceil_abs,
            "train_real_rna_ceiling_signed": np.where(ceil_st == "ok", ceil_sig, np.nan),
            "distance_baseline": dist_score,
        }
        method_specs = [
            ("train_real_rna_ceiling", "train_real_rna_ceiling", "train_real_rna_ceiling_signed"),
            ("stage1_native_cis", "stage1_native_cis", "stage1_native_cis_signed"),
            ("stage1_gpu_pred_cor", "stage1_gpu_pred_cor", "stage1_gpu_pred_cor_signed"),
            ("e3c_native_cis", "e3c_native_cis", "e3c_native_cis_signed"),
            ("e3c_exact_local_deletion", "e3c_exact_local_deletion", "e3c_exact_local_deletion_signed"),
            ("e3c_gpu_pred_cor", "e3c_gpu_pred_cor", "e3c_gpu_pred_cor_signed"),
            ("distance_baseline", "distance_baseline", None),
        ]
        if g_gpu_sig is not None:
            score_cols["global_only_gpu_pred_cor"] = np.where(np.isfinite(g_gpu_sig), np.abs(g_gpu_sig), np.nan)
            score_cols["global_only_gpu_pred_cor_signed"] = g_gpu_sig
            method_specs.insert(-1, ("global_only_gpu_pred_cor", "global_only_gpu_pred_cor", "global_only_gpu_pred_cor_signed"))

        edge_df = build_edge_ranking_df(fold_data, test_gold_vec, test_gold_st, score_cols)
        dist_df = evaluate_distance_bins(
            edge_df, method_specs,
            abs_rho_threshold=base_cfg.ABS_RHO_THRESHOLD,
            top_k=base_cfg.TOP_K,
            bootstrap_repeats=base_cfg.BOOTSTRAP_REPEATS,
            seed=fold_seed,
            eval_fn=ce3.evaluate_all_metrics,
        )
        dist_df.insert(0, "test_batch", test_batch)
        dist_df.insert(0, "fold_index", fold_idx)
        dist_df.to_csv(fold_dir / "fold_distance_bins.csv", index=False)
        dist_df.loc[dist_df["distance_bin"] == "all"].to_csv(fold_dir / "fold_method_comparison.csv", index=False)

        # ---- 完整审计产物导出（C01/C02/C03/C04/C06/B03/B04） ----
        audit_artifact_hashes: dict[str, str] = {}
        if export_audit_artifacts:
            # 1) 逐轮同口径 eval 学习曲线
            hist_path = fold_dir / "fold_training_history.csv"
            pd.DataFrame(audit_history_rows).to_csv(hist_path, index=False)

            # 2) train_eval 子集细胞记录与打乱映射
            sub_df = pd.DataFrame({
                "local_train_pos": fold_data.train_eval_local_idx,
                "global_cell_pos": fold_data.train_eval_global_idx,
                "cell_id": [host.cells[i] for i in fold_data.train_eval_global_idx],
                "batch": [str(host.batch_info["labels"][i]) for i in fold_data.train_eval_global_idx],
            })
            sub_df.to_csv(fold_dir / "fold_train_eval_subset_cells.csv", index=False)

            if fold_data.shuffle_train_pairing != "none":
                shuf_df = pd.DataFrame({
                    "atac_global_pos": fold_data.train_idx,
                    "atac_cell_id": [host.cells[i] for i in fold_data.train_idx],
                    "atac_batch": [str(host.batch_info["labels"][i]) for i in fold_data.train_idx],
                    "rna_paired_global_pos": fold_data.train_idx[fold_data.train_shuffle_perm],
                    "rna_paired_cell_id": [host.cells[i] for i in fold_data.train_idx[fold_data.train_shuffle_perm]],
                    "rna_paired_batch": [str(host.batch_info["labels"][i]) for i in fold_data.train_idx[fold_data.train_shuffle_perm]],
                })
                shuf_df.to_csv(
                    fold_dir / "fold_train_shuffle_map.csv.gz",
                    index=False,
                    compression={"method": "gzip", "compresslevel": 1},
                )

            # 3) 全模型 × 全切分同口径对比与训练集基因均值基线
            split_targets = {
                "train_eval": e3c_train_eval_true,
                "val": e3c_val_true,
                "test": e3c_test_true,
            }
            split_preds: dict[str, dict[str, Optional[np.ndarray]]] = {
                "stage1": {"train_eval": s1_train_eval_pred, "val": s1_val_pred, "test": s1_test_pred},
                "e3c": {"train_eval": e3c_train_eval_pred, "val": e3c_val_pred, "test": e3c_test_pred},
                "global_only": {"train_eval": g_train_eval_pred, "val": g_val_pred, "test": g_test_pred},
                "train_gene_mean_baseline": {
                    sp_n: np.broadcast_to(fold_data.train_gene_mean[None, :], tgt_arr.shape).astype(np.float32)
                    for sp_n, tgt_arr in split_targets.items()
                },
            }
            comp_rows = []
            per_gene_frames = []
            for m_name, sp_map in split_preds.items():
                for sp_name, pred_arr in sp_map.items():
                    if pred_arr is None:
                        continue
                    gdf, ssum = compute_detailed_gene_split_metrics(split_targets[sp_name], pred_arr, fold_data.genes)
                    gdf.insert(0, "split", sp_name)
                    gdf.insert(0, "model", m_name)
                    per_gene_frames.append(gdf)
                    comp_rows.append({"fold_index": fold_idx, "test_batch": test_batch, "model": m_name, "split": sp_name, **ssum})
            pd.DataFrame(comp_rows).to_csv(fold_dir / "fold_split_comparison_summary.csv", index=False)
            pd.concat(per_gene_frames, ignore_index=True).to_csv(
                fold_dir / "fold_per_gene_split_metrics.csv.gz",
                index=False,
                compression={"method": "gzip", "compresslevel": 1},
            )

            # 4) 压缩导出预测与双口径目标矩阵 + 完整元信息
            npz_payload: dict[str, Any] = {
                "genes": np.asarray(fold_data.genes),
                "test_cells": np.asarray(test_sp.cells),
                "val_cells": np.asarray(val_sp.cells),
                "train_eval_cells": np.asarray([host.cells[i] for i in fold_data.train_eval_global_idx]),
                "test_true": e3c_test_true.astype(np.float32),
                "test_pred_stage1": s1_test_pred.astype(np.float32),
                "test_pred_e3c": e3c_test_pred.astype(np.float32),
                "val_true": e3c_val_true.astype(np.float32),
                "val_pred_stage1": s1_val_pred.astype(np.float32),
                "val_pred_e3c": e3c_val_pred.astype(np.float32),
                "train_eval_true": e3c_train_eval_true.astype(np.float32),
                "train_eval_pred_stage1": s1_train_eval_pred.astype(np.float32),
                "train_eval_pred_e3c": e3c_train_eval_pred.astype(np.float32),
                "train_gene_mean_baseline": fold_data.train_gene_mean.astype(np.float32),
            }
            if g_test_pred is not None:
                npz_payload["test_pred_global_only"] = g_test_pred.astype(np.float32)
                npz_payload["val_pred_global_only"] = g_val_pred.astype(np.float32)
                npz_payload["train_eval_pred_global_only"] = g_train_eval_pred.astype(np.float32)

            has_raw_ref = False
            if host.has_raw_counts_layer and host.rna_source_used != "counts":
                raw_ref_mat = host.compute_raw_counts_cp10k_log1p(test_sp.cells)
                if raw_ref_mat is not None:
                    npz_payload["test_true_raw_counts_cp10k_log1p"] = raw_ref_mat.astype(np.float32)
                    has_raw_ref = True

            npz_path = fold_dir / "fold_predictions_and_targets.npz"
            np.savez_compressed(npz_path, **npz_payload)

            for w_k, w_p in saved_weights.items():
                if Path(w_p).is_file():
                    audit_artifact_hashes[f"weight_{w_k}_sha256"] = ce3.sha256_file(w_p)
            audit_artifact_hashes["predictions_npz_sha256"] = ce3.sha256_file(npz_path)

            edges_path = fold_dir / "fold_all_edges.csv.gz"
            edge_df.to_csv(edges_path, index=False, compression={"method": "gzip", "compresslevel": 1})
            audit_artifact_hashes["all_edges_csv_gz_sha256"] = ce3.sha256_file(edges_path)

            pred_meta = {
                "fold_index": fold_idx,
                "test_batch": test_batch,
                "split_scheme": split_spec.get("split_scheme", "lobo"),
                "rna_source_used": host.rna_source_used,
                "rna_target_mode_used": host.rna_target_mode_used,
                "gold_rna_representation": gold_rna_repr,
                "shuffle_train_pairing": fold_data.shuffle_train_pairing,
                "n_genes": len(fold_data.genes),
                "n_test_cells": len(test_sp.cells),
                "n_val_cells": len(val_sp.cells),
                "n_train_eval_cells": len(fold_data.train_eval_global_idx),
                "has_test_true_raw_counts_cp10k_log1p": has_raw_ref,
                "dtype": "float32",
                "shapes": {k: list(v.shape) for k, v in npz_payload.items()},
                "hashes": audit_artifact_hashes,
            }
            save_json_safe(pred_meta, fold_dir / "fold_predictions_meta.json")

        fold_summary = {
            "status": "complete",
            "fold_index": fold_idx,
            "test_batch": test_batch,
            "val_batch": split_spec.get("val_batch"),
            "split_scheme": split_spec.get("split_scheme", "lobo"),
            "rna_source_used": host.rna_source_used,
            "rna_target_mode_used": host.rna_target_mode_used,
            "gold_rna_representation": gold_rna_repr,
            "shuffle_train_pairing": fold_data.shuffle_train_pairing,
            "n_train_cells": int(len(fold_data.train_idx)),
            "n_val_cells": int(len(fold_data.val_idx)),
            "n_test_cells": int(len(fold_data.test_idx)),
            "selected_s1_epoch": int(best_s1["epoch"]),
            "best_s1_val_cis_rank_proxy": float(best_s1["val_cis_rank_proxy"]),
            "selected_s2_epoch": int(selected_s2_epoch) if selected_s2_epoch is not None else None,
            "selected_global_only_epoch": int(g_epoch) if g_epoch is not None else None,
            "s1_test_recon": float(s1_test_recon),
            "e3c_test_recon": float(e3c_test_recon),
            "s1_mean_gene_pearson": s1_recon_sum["mean_gene_pearson"],
            "s1_mean_gene_spearman": s1_recon_sum["mean_gene_spearman"],
            "s1_mean_cell_pearson": s1_recon_sum["mean_cell_pearson"],
            "e3c_mean_gene_pearson": e3c_recon_sum["mean_gene_pearson"],
            "e3c_mean_gene_spearman": e3c_recon_sum["mean_gene_spearman"],
            "e3c_mean_cell_pearson": e3c_recon_sum["mean_cell_pearson"],
            "global_only_mean_gene_pearson": g_recon_sum.get("mean_gene_pearson"),
            "global_only_mean_gene_spearman": g_recon_sum.get("mean_gene_spearman"),
            "global_only_mean_cell_pearson": g_recon_sum.get("mean_cell_pearson"),
            "elapsed_seconds": time.perf_counter() - t_fold,
            "gold_engine": gold_engine,
            "audit_artifact_hashes": audit_artifact_hashes,
        }
        save_json_safe(fold_summary, fold_dir / "fold_summary.json")
        print(
            f"[LOBO Fold {fold_idx} ({test_batch})] "
            f"S1_r={s1_recon_sum['mean_gene_pearson']:.4f} | "
            f"E3c_r={e3c_recon_sum['mean_gene_pearson']:.4f} | "
            f"Global_r={g_recon_sum.get('mean_gene_pearson', float('nan')):.4f} "
            f"({fold_summary['elapsed_seconds']:.1f}s)",
            flush=True,
        )
        return sanitize_for_json(fold_summary), dist_df
    finally:
        del fold_data, model, g_model
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _parse_fold_selection(folds_arg: str, splits: list[dict]) -> list[int]:
    if folds_arg.strip().lower() == "all":
        return [s["fold_index"] for s in splits]
    by_name = {s["test_batch"]: s["fold_index"] for s in splits}
    selected = []
    for tok in [x.strip() for x in folds_arg.split(",") if x.strip()]:
        if tok in by_name:
            selected.append(by_name[tok])
        else:
            idx = int(tok)
            if idx < 0 or idx >= len(splits):
                raise ValueError(f"折号越界: {idx} (合法范围 0..{len(splits) - 1})")
            selected.append(idx)
    return list(dict.fromkeys(selected))


def run_lobo_foreground(args) -> Path:
    require_runtime_dependencies()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    host = LoboSharedHostData(
        args.baseline_dir, args.rna, args.atac,
        device=device, batch_key=args.batch_key, batch_source=args.batch_source,
        rna_source_override=args.rna_source, rna_target_mode=args.rna_target_mode,
        probe_raw_counts_layer=bool(args.export_audit_artifacts),
        host_cache_dir=args.host_cache_dir,
    )
    try:
        split_seed = int(args.seed if args.split_seed is None else args.split_seed)
        if args.split_scheme == "lobo":
            splits = build_lobo_splits(
                host.batch_info["labels"], val_mode=args.val_mode, val_frac=args.val_frac, seed=split_seed,
            )
        elif args.split_scheme == "within_batch_new_cells":
            splits = build_within_batch_split(
                host.batch_info["labels"], val_frac=args.val_frac, test_frac=args.val_frac, seed=split_seed,
            )
        else:
            raise ValueError(f"不支持的 split_scheme: {args.split_scheme!r}")
        for sp in splits:
            sp["split_scheme"] = args.split_scheme
        target_fold_indices = _parse_fold_selection(args.folds, splits)

        base_cfg = make_variant_config(
            "E3c", baseline_dir=args.baseline_dir, rna_path=args.rna,
            atac_path=args.atac, output_root=args.output_root,
            snap_cache_dir=args.snap_cache_dir, device=str(device),
        )
        base_cfg.SEED = int(args.seed)
        if args.epochs_s1 is not None:
            base_cfg.STAGE1_EPOCHS = int(args.epochs_s1)
        if args.epochs_s2 is not None:
            base_cfg.STAGE2_EPOCHS = int(args.epochs_s2)
        if args.batch_size is not None:
            base_cfg.BATCH_SIZE = int(args.batch_size)
        if args.eval_batch_size is not None:
            base_cfg.EVAL_BATCH_SIZE = int(args.eval_batch_size)
        if args.bootstrap_repeats is not None:
            base_cfg.BOOTSTRAP_REPEATS = int(args.bootstrap_repeats)

        current_fp = build_resume_fingerprint(
            batch_key=host.batch_info["batch_key"],
            batches=host.batch_info["batches"],
            n_cells=len(host.cells),
            cand_sha256=host.cand_sha256,
            val_mode=args.val_mode,
            val_frac=args.val_frac,
            gold_engine=args.gold_engine,
            skip_global_only=bool(args.skip_global_only),
            seed=int(args.seed),
            stage1_epochs=int(base_cfg.STAGE1_EPOCHS),
            stage2_epochs=int(base_cfg.STAGE2_EPOCHS),
            batch_size=int(base_cfg.BATCH_SIZE),
            rna_target_source=str(host.rna_source_used),
            split_scheme=args.split_scheme,
            split_seed=split_seed,
            rna_target_mode=host.rna_target_mode_used,
            shuffle_train_pairing=args.shuffle_train_pairing,
        )

        if args.resume_dir is not None:
            run_dir = Path(args.resume_dir)
            if not run_dir.is_dir():
                raise FileNotFoundError(f"--resume-dir 不存在: {run_dir}")
            manifest_path = run_dir / "lobo_manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"断点续跑目录缺少 lobo_manifest.json: {manifest_path}")
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            validate_resume_fingerprint(prev, current_fp)
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
            run_dir = Path(args.output_root) / f"lobo_{stamp}"
            run_dir.mkdir(parents=True, exist_ok=False)

        base_cfg.OUTPUT_ROOT = run_dir
        run_meta = {
            "status": "running",
            "batch_key": host.batch_info["batch_key"],
            "batch_source_used": host.batch_info["source_used"],
            "batches": host.batch_info["batches"],
            "n_batches": len(host.batch_info["batches"]),
            "batch_counts": host.batch_info["counts"],
            "split_scheme": args.split_scheme,
            "split_seed": split_seed,
            "val_mode": args.val_mode,
            "val_frac": args.val_frac,
            "gold_engine": args.gold_engine,
            "skip_global_only": bool(args.skip_global_only),
            "rna_source_used": host.rna_source_used,
            "rna_target_mode_used": host.rna_target_mode_used,
            "shuffle_train_pairing": args.shuffle_train_pairing,
            "export_audit_artifacts": bool(args.export_audit_artifacts),
            "train_eval_max_cells": int(args.train_eval_max_cells),
            "seed": int(args.seed),
            "epochs_s1": args.epochs_s1,
            "epochs_s2": args.epochs_s2,
            "device": str(device),
            "experiment_fingerprint": current_fp,
        }
        save_json_safe(run_meta, run_dir / "lobo_manifest.json")

        fold_summaries = []
        dist_frames = []
        for sp in splits:
            fi = sp["fold_index"]
            fdir = run_dir / f"fold_{fi:02d}_{_slugify_label(sp['test_batch'])}"
            fsum_path = fdir / "fold_summary.json"
            fdist_path = fdir / "fold_distance_bins.csv"
            if fsum_path.is_file() and fdist_path.is_file():
                existing = json.loads(fsum_path.read_text(encoding="utf-8"))
                if existing.get("status") == "complete":
                    if fi in target_fold_indices:
                        print(f"[LOBO] Fold {fi} ({sp['test_batch']}) 已完成，续跑跳过。", flush=True)
                    fold_summaries.append(existing)
                    dist_frames.append(pd.read_csv(fdist_path))
                    continue
            if fi not in target_fold_indices:
                continue
            fsum, ddf = run_single_fold(
                host, sp, base_cfg, fdir,
                gold_engine=args.gold_engine,
                run_global_only=not args.skip_global_only,
                save_fold_weights=bool(args.save_fold_weights),
                export_audit_artifacts=bool(args.export_audit_artifacts),
                shuffle_train_pairing=args.shuffle_train_pairing,
                train_eval_max_cells=int(args.train_eval_max_cells),
            )
            fold_summaries.append(fsum)
            dist_frames.append(ddf)

        per_fold_df = pd.DataFrame(fold_summaries).sort_values("fold_index").reset_index(drop=True)
        dist_bins_df = pd.concat(dist_frames, ignore_index=True) if dist_frames else pd.DataFrame()
        agg_df = aggregate_lobo_results(per_fold_df, dist_bins_df)

        per_fold_df.to_csv(run_dir / "lobo_per_fold_summary.csv", index=False)
        dist_bins_df.to_csv(run_dir / "lobo_per_fold_distance_bins.csv", index=False)
        agg_df.to_csv(run_dir / "lobo_aggregate_summary.csv", index=False)

        plot_lobo_summary(per_fold_df, dist_bins_df, run_dir / "lobo_summary_plot.png")
        report_md = render_lobo_report(run_meta, per_fold_df, dist_bins_df, agg_df)
        (run_dir / "lobo_report.md").write_text(report_md, encoding="utf-8")

        run_meta.update(
            status="complete",
            completed_folds=int(len(per_fold_df)),
            per_fold_summary=per_fold_df.to_dict(orient="records"),
            aggregate_summary=agg_df.to_dict(orient="records"),
        )
        save_json_safe(run_meta, run_dir / "lobo_summary.json")
        save_json_safe(run_meta, run_dir / "lobo_manifest.json")
        tar_path = package_lightweight_results(run_dir)
        Path(args.output_root).mkdir(parents=True, exist_ok=True)
        (Path(args.output_root) / "latest_lobo_run.txt").write_text(str(run_dir.resolve()), encoding="utf-8")
        print(f"\n[LOBO 完成] 报告: {run_dir / 'lobo_report.md'}\n轻量化结果包: {tar_path}", flush=True)
        return run_dir
    finally:
        host.close()


def show_status():
    ptr = LOBO_QUEUE_ROOT / "latest_queue.txt"
    if not ptr.exists():
        print("尚无 LOBO 后台运行记录。")
        return
    folder = Path(ptr.read_text(encoding="utf-8").strip())
    status_path = folder / "status.json"
    print(f"队列目录: {folder}")
    print(status_path.read_text(encoding="utf-8") if status_path.exists() else "正在初始化...")
    if os.name == "posix":
        import fcntl
        with (LOBO_QUEUE_ROOT / ".lobo.lock").open("a+") as h:
            try:
                fcntl.flock(h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("后台进程仍持有运行锁（正在运行）。")
            else:
                print("当前没有运行中的 LOBO 后台进程。")


def launch_background(args):
    if os.name != "posix":
        raise RuntimeError("--background 后台守护模式仅支持远程 Linux GPU 服务器。")
    import fcntl

    LOBO_QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
    lock_h = (LOBO_QUEUE_ROOT / ".lobo.lock").open("a+")
    try:
        fcntl.flock(lock_h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("已有 LOBO 后台任务正在运行，请先执行 --status 查看。")

    folder = LOBO_QUEUE_ROOT / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    folder.mkdir(parents=True, exist_ok=False)
    (LOBO_QUEUE_ROOT / "latest_queue.txt").write_text(str(folder), encoding="utf-8")
    log_path = folder / "lobo.log"
    status_path = folder / "status.json"
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("MKL_NUM_THREADS", "8")

    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--device", args.device,
        "--baseline-dir", str(args.baseline_dir),
        "--rna", str(args.rna),
        "--atac", str(args.atac),
        "--snap-cache-dir", str(args.snap_cache_dir),
        "--output-root", str(args.output_root),
        "--batch-source", args.batch_source,
        "--split-scheme", args.split_scheme,
        "--val-mode", args.val_mode,
        "--val-frac", str(args.val_frac),
        "--folds", args.folds,
        "--gold-engine", args.gold_engine,
        "--rna-target-mode", args.rna_target_mode,
        "--shuffle-train-pairing", args.shuffle_train_pairing,
        "--train-eval-max-cells", str(args.train_eval_max_cells),
        "--seed", str(args.seed),
        "--worker-status-file", str(status_path),
    ]
    if args.batch_key:
        cmd.extend(["--batch-key", args.batch_key])
    if args.rna_source:
        cmd.extend(["--rna-source", args.rna_source])
    if args.host_cache_dir is not None:
        cmd.extend(["--host-cache-dir", str(args.host_cache_dir)])
    if args.split_seed is not None:
        cmd.extend(["--split-seed", str(args.split_seed)])
    if args.skip_global_only:
        cmd.append("--skip-global-only")
    if args.save_fold_weights:
        cmd.append("--save-fold-weights")
    if args.export_audit_artifacts:
        cmd.append("--export-audit-artifacts")
    if args.resume_dir is not None:
        cmd.extend(["--resume-dir", str(args.resume_dir)])
    if args.epochs_s1 is not None:
        cmd.extend(["--epochs-s1", str(args.epochs_s1)])
    if args.epochs_s2 is not None:
        cmd.extend(["--epochs-s2", str(args.epochs_s2)])
    if args.batch_size is not None:
        cmd.extend(["--batch-size", str(args.batch_size)])
    if args.eval_batch_size is not None:
        cmd.extend(["--eval-batch-size", str(args.eval_batch_size)])
    if args.bootstrap_repeats is not None:
        cmd.extend(["--bootstrap-repeats", str(args.bootstrap_repeats)])

    with log_path.open("ab", buffering=0) as out:
        proc = subprocess.Popen(
            cmd, cwd=SUITE_ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            close_fds=True, pass_fds=(lock_h.fileno(),),
        )
    save_json_safe({"status": "running", "pid": proc.pid, "log": str(log_path), "folds": args.folds}, status_path)
    time.sleep(1.0)
    print(f"已启动 LOBO 后台验证任务 (PID={proc.pid})")
    print(f"实时查看日志: tail -f {log_path}")
    print(f"查看运行状态: python {Path(__file__).name} --status")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inspect-batches", action="store_true", help="仅读取 h5ad obs 探测批次列并退出")
    p.add_argument("--batch-key", type=str, default=None, help="显式指定批次列名；省略时按安全优先级自动检测")
    p.add_argument("--batch-source", choices=["auto", "rna", "atac"], default="auto")
    p.add_argument("--split-scheme", choices=["lobo", "within_batch_new_cells"], default="lobo", help="划分方案：跨批次留一或同批次留出新细胞")
    p.add_argument("--split-seed", type=int, default=None, help="数据划分专用种子（省略时默认等于 --seed，用于固定划分跑多种子 C05）")
    p.add_argument("--val-mode", choices=["stratified_cell", "leave_one_val_batch"], default="stratified_cell")
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--folds", type=str, default="all", help="all 或逗号分隔折号/批次名（如 0,1）")
    p.add_argument("--gold-engine", choices=["snapatac2", "gpu_exact"], default="snapatac2")
    p.add_argument("--rna-source", type=str, default=None, help="覆盖 RNA 目标层（例如 counts 或 scvi_normalized；省略沿用 metadata）")
    p.add_argument("--rna-target-mode", choices=["auto", "scale_log1p", "log1p"], default="auto", help="RNA 目标归一化模式（counts 下 auto 自动映射为 scale_log1p）")
    p.add_argument("--shuffle-train-pairing", choices=["none", "global", "within_batch"], default="none", help="C06 负对照：仅打乱训练集 ATAC-RNA 细胞配对")
    p.add_argument("--skip-global-only", action="store_true", help="跳过同折 Global-Only (PeakVI) 消融训练")
    p.add_argument("--save-fold-weights", action="store_true", help="保存每折最终模型权重 .pt（默认不保存以节省磁盘）")
    p.add_argument("--export-audit-artifacts", action="store_true", help="导出全套可审计产物（逐轮曲线、三模型 best/final 权重、预测 npz、全边表、均值基线等）")
    p.add_argument("--train-eval-max-cells", type=int, default=4096, help="每轮学习曲线评估使用的固定训练集分层抽样上限")
    p.add_argument("--resume-dir", type=Path, default=None, help="已有 LOBO 输出目录，用于断点续跑")
    p.add_argument("--output-root", type=Path, default=SUITE_ROOT / "runs" / "LOBO")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    p.add_argument("--rna", type=Path, default=DEFAULT_RNA_PATH)
    p.add_argument("--atac", type=Path, default=DEFAULT_ATAC_PATH)
    p.add_argument("--snap-cache-dir", type=Path, default=DEFAULT_SNAP_CACHE_DIR)
    p.add_argument("--host-cache-dir", type=Path, default=None, help="可选宿主预处理矩阵缓存目录（未压缩 npz，复用启动时读取结果）")
    p.add_argument("--epochs-s1", type=int, default=None)
    p.add_argument("--epochs-s2", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--bootstrap-repeats", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--background", action="store_true", help="在远程 Linux 服务器上脱离终端后台运行")
    p.add_argument("--status", action="store_true", help="查看后台运行状态")
    p.add_argument("--worker-status-file", type=Path, default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.status:
        show_status()
        return
    if args.inspect_batches:
        info = inspect_h5ad_obs_batches(args.rna, args.atac, args.baseline_dir)
        print(json.dumps(sanitize_for_json(info), ensure_ascii=False, indent=2))
        return
    if args.background:
        launch_background(args)
        return
    if args.worker_status_file is not None and os.name == "posix":
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        run_dir = run_lobo_foreground(args)
        if args.worker_status_file is not None:
            save_json_safe(
                {"status": "completed", "pid": os.getpid(), "run_dir": str(run_dir), "finished_at": datetime.now(timezone.utc).isoformat()},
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
