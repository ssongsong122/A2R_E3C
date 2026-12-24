"""FastSparseCisA2R 模型适配层：参数实测、Stage 1 兼容加载与 Cis 冻结校验、Gate 分布诊断。

严格复用 experiments_E3_pure_cis/e3_model.py 的原模型定义，不改动原始前向/归因/损失数学。
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np

from dim_config import E3_SUITE_ROOT, theoretical_param_counts

if str(E3_SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(E3_SUITE_ROOT))

# Stage 1 Cis 分支精确的 11 个参数名（与 FastSparseCisA2R.cis_parameters() 逐一对应）
CIS_STATE_KEYS: tuple[str, ...] = (
    "gene_bias",
    "cis_rank_scale",
    "cis_rank_bias",
    "gene_embed.weight",
    "peak_embed.weight",
    "key_proj.weight",
    "key_proj.bias",
    "edge_residual",
    "dist_scale",
    "promoter_scale",
    "count_scale_raw",
)

GLOBAL_STATE_PREFIXES: tuple[str, ...] = (
    "global_encoder.",
    "global_out.",
)

GATE_STATE_KEYS: tuple[str, ...] = (
    "cell_gate_proj.weight",
    "cell_gate_proj.bias",
    "peak_gate_u",
)


def _import_e3_runtime():
    import torch
    import common_e3 as ce3
    from e3_model import (
        FastSparseCisA2R,
        GPUSparseSplit,
        SparseGPUDataset,
        load_e3_checkpoint,
        save_e3_checkpoint,
    )
    return torch, ce3, FastSparseCisA2R, GPUSparseSplit, SparseGPUDataset, load_e3_checkpoint, save_e3_checkpoint


def count_model_parameters(model, *, assert_matches_theory: bool = True) -> dict[str, Any]:
    """实测模型总参数、可训练参数、各分支参数及 buffer 元素数，并核对理论公式。"""
    named_params = dict(model.named_parameters())
    total_params = sum(int(p.numel()) for p in named_params.values())
    trainable_params = sum(int(p.numel()) for p in named_params.values() if p.requires_grad)
    frozen_params = total_params - trainable_params
    buffer_elements = sum(int(b.numel()) for b in model.buffers())

    cis_params = sum(int(named_params[k].numel()) for k in CIS_STATE_KEYS if k in named_params)
    global_params = sum(
        int(p.numel()) for k, p in named_params.items()
        if any(k.startswith(pref) for pref in GLOBAL_STATE_PREFIXES)
    )
    gate_params = sum(int(named_params[k].numel()) for k in GATE_STATE_KEYS if k in named_params)

    assert cis_params + global_params + gate_params == total_params, (
        f"参数分组之和 ({cis_params + global_params + gate_params}) 与总参数 ({total_params}) 不一致，"
        f"请检查模型结构是否发生变化。"
    )

    theory = theoretical_param_counts(
        n_local_peaks=model.n_local_peaks,
        n_genes=model.n_genes,
        n_edges=model.n_edges,
        peakvi_dim=model.peakvi_dim,
        d_model=model.d_model,
        global_hidden=model.global_hidden,
        d_gate=model.d_gate,
    )
    matches_theory = (
        cis_params == theory["n_cis"]
        and global_params == theory["n_global"]
        and gate_params == theory["n_gate"]
        and total_params == theory["n_total"]
    )
    if assert_matches_theory and not matches_theory:
        raise AssertionError(
            f"实测参数量与理论公式不符: actual=({cis_params}, {global_params}, {gate_params}, {total_params}) "
            f"vs theory=({theory['n_cis']}, {theory['n_global']}, {theory['n_gate']}, {theory['n_total']})"
        )

    return {
        "params_total": int(total_params),
        "params_trainable": int(trainable_params),
        "params_frozen": int(frozen_params),
        "params_cis": int(cis_params),
        "params_global": int(global_params),
        "params_gate": int(gate_params),
        "buffer_elements": int(buffer_elements),
        "matches_theory": bool(matches_theory),
        "theory": theory,
    }


def snapshot_cis_parameters(model) -> dict[str, Any]:
    """保存 Stage 1 Cis 参数的深拷贝与逐张量 SHA-256 指纹，供 Stage 2 后冻结校验。"""
    sd = model.state_dict()
    tensors = {}
    hashes = {}
    combined = hashlib.sha256()
    for k in CIS_STATE_KEYS:
        if k not in sd:
            raise KeyError(f"模型缺少 Cis 参数键: {k}")
        arr = sd[k].detach().cpu().clone()
        raw = arr.numpy().tobytes()
        h = hashlib.sha256(raw).hexdigest()
        tensors[k] = arr
        hashes[k] = h
        combined.update(k.encode("utf-8"))
        combined.update(raw)
    return {
        "tensors": tensors,
        "hashes": hashes,
        "combined_sha256": combined.hexdigest(),
    }


def verify_cis_frozen(model, cis_snapshot: dict[str, Any]) -> dict[str, Any]:
    """严格断言 Stage 2 训练前后全部 11 个 Cis 参数逐位零变化且 requires_grad=False。"""
    import torch

    named_params = dict(model.named_parameters())
    for k in CIS_STATE_KEYS:
        if named_params[k].requires_grad:
            raise AssertionError(f"Cis 参数 {k} 在 Stage 2 后仍为 requires_grad=True！")

    sd = model.state_dict()
    changed = []
    max_abs_diff = 0.0
    for k in CIS_STATE_KEYS:
        before = cis_snapshot["tensors"][k]
        after = sd[k].detach().cpu()
        if not torch.equal(before, after):
            diff = float((after - before).abs().max().item())
            max_abs_diff = max(max_abs_diff, diff)
            changed.append({"key": k, "max_abs_diff": diff})

    if changed:
        raise AssertionError(f"检测到冻结 Cis 参数在 Stage 2 中发生意外变动: {changed}")

    return {
        "verified": True,
        "checked_keys": list(CIS_STATE_KEYS),
        "combined_sha256": cis_snapshot["combined_sha256"],
        "max_abs_diff": 0.0,
    }


def build_fresh_model(
    dataset,
    *,
    d_model: int,
    global_hidden: int,
    d_gate: int,
    global_dropout: float = 0.25,
    use_global: bool = True,
    use_context_gate: bool = True,
    context_gate_scale: float = 0.5,
    init_dist_scale: float = 0.05,
    init_promoter_scale: float = 0.05,
):
    """按给定 (d, H, r) 构造全新初始化的 FastSparseCisA2R 模型并核对理论参数量。"""
    _, _, FastSparseCisA2R, _, _, _, _ = _import_e3_runtime()
    model = FastSparseCisA2R(
        dataset,
        d_model=int(d_model),
        global_hidden=int(global_hidden),
        d_gate=int(d_gate),
        global_dropout=float(global_dropout),
        use_global=bool(use_global),
        use_context_gate=bool(use_context_gate),
        context_gate_scale=float(context_gate_scale),
        init_dist_scale=float(init_dist_scale),
        init_promoter_scale=float(init_promoter_scale),
    ).to(dataset.device)
    count_model_parameters(model, assert_matches_theory=True)
    return model


def load_stage1_for_stage2_reinit(
    stage1_ckpt_path: Path,
    dataset,
    *,
    d_model: int,
    global_hidden: int,
    d_gate: int,
    global_dropout: float = 0.25,
    use_context_gate: bool = True,
    context_gate_scale: float = 0.5,
    init_dist_scale: float = 0.05,
    init_promoter_scale: float = 0.05,
    expected_seed: Optional[int] = None,
):
    """加载已验证兼容的 Stage 1 checkpoint，严格冻结 Cis，并从头重新初始化 Stage 2 参数。

    安全校验（任一失败立即终止）：
    1. format_version == 'E3_sparse_cis_v1'；
    2. artifact_id / gene_names / candidate_csv_sha256（若存在）与当前 dataset 严格一致；
    3. checkpoint 的 d_model 必须与目标 d_model 完全一致（绝不截断/填充）；
    4. 若传入 expected_seed 且 checkpoint 记录了 seed，二者必须一致；
    5. 仅复制 11 个 Cis 参数张量，Stage 2 Global MLP / global_out / cell_gate_proj / peak_gate_u 全部按原策略重新初始化。
    """
    torch, _, _, _, _, _, _ = _import_e3_runtime()
    ckpt_path = Path(stage1_ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"指定的 Stage 1 checkpoint 不存在: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if ckpt.get("format_version") != "E3_sparse_cis_v1":
        raise ValueError(f"不兼容的 checkpoint format_version: {ckpt.get('format_version')!r}")
    if ckpt.get("artifact_id") != dataset.metadata["artifact_id"]:
        raise ValueError(
            f"Stage 1 checkpoint artifact_id ({ckpt.get('artifact_id')}) "
            f"与当前数据集 ({dataset.metadata['artifact_id']}) 不一致"
        )
    if ckpt.get("gene_names") != dataset.genes:
        raise ValueError("Stage 1 checkpoint gene_names 与当前数据集不一致")

    ckpt_cand_sha = ckpt.get("candidate_csv_sha256")
    if ckpt_cand_sha is not None and ckpt_cand_sha != dataset.cand_sha256:
        raise ValueError(
            f"Stage 1 checkpoint candidate_csv_sha256 ({ckpt_cand_sha}) "
            f"与当前数据集 ({dataset.cand_sha256}) 不一致"
        )

    ckpt_cfg = ckpt.get("model_config") or {}
    ckpt_d = int(ckpt_cfg.get("d_model", -1))
    if ckpt_d != int(d_model):
        raise ValueError(
            f"Stage 1 checkpoint d_model={ckpt_d} 与目标 d_model={int(d_model)} 不匹配，"
            "严禁截取或强制加载不同维度的 Embedding！"
        )

    if expected_seed is not None and ckpt.get("seed") is not None:
        if int(ckpt["seed"]) != int(expected_seed):
            raise ValueError(
                f"Stage 1 checkpoint seed={ckpt['seed']} 与目标 seed={expected_seed} 不一致，拒绝混用！"
            )

    # 先按目标 (d, H, r) 构建全新模型，保证 Stage 2 参数按原始策略从头初始化
    model = build_fresh_model(
        dataset,
        d_model=d_model,
        global_hidden=global_hidden,
        d_gate=d_gate,
        global_dropout=global_dropout,
        use_global=True,
        use_context_gate=use_context_gate,
        context_gate_scale=context_gate_scale,
        init_dist_scale=init_dist_scale,
        init_promoter_scale=init_promoter_scale,
    )

    ckpt_sd = ckpt["model_state_dict"]
    model_sd = model.state_dict()
    with torch.no_grad():
        for k in CIS_STATE_KEYS:
            if k not in ckpt_sd:
                raise KeyError(f"Stage 1 checkpoint 缺少 Cis 参数: {k}")
            src = ckpt_sd[k]
            dst = model_sd[k]
            if tuple(src.shape) != tuple(dst.shape):
                raise ValueError(f"Cis 参数 {k} 形状不匹配: ckpt={tuple(src.shape)} vs model={tuple(dst.shape)}")
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))

    model.freeze_cis_parameters()
    cis_snap = snapshot_cis_parameters(model)

    # 验证 Stage 2 全局输出与门控投影保持零初始化
    assert float(model.global_out.weight.abs().max().item()) == 0.0
    assert float(model.global_out.bias.abs().max().item()) == 0.0
    assert float(model.cell_gate_proj.weight.abs().max().item()) == 0.0
    assert float(model.cell_gate_proj.bias.abs().max().item()) == 0.0

    ckpt_meta = {
        "stage1_ckpt_path": str(ckpt_path.resolve()),
        "ckpt_d_model": ckpt_d,
        "ckpt_stage": ckpt.get("stage"),
        "ckpt_epoch": ckpt.get("epoch", ckpt.get("selected_s1_epoch")),
        "ckpt_seed": ckpt.get("seed"),
        "ckpt_source_run_id": ckpt.get("run_id"),
        "cis_combined_sha256": cis_snap["combined_sha256"],
    }
    return model, cis_snap, ckpt_meta


def collect_gate_diagnostics(
    model,
    split_data,
    *,
    batch_size: int = 2048,
    peak_freq_bins: Optional[np.ndarray] = None,
    max_sample_edges: int = 500_000,
    seed: int = 0,
) -> dict[str, Any]:
    """无梯度统计 Context Gate 在活跃非零边上的分布与边界饱和比例。

    对于 gate = 1 + s * tanh(dot_g / sqrt(r))，理论范围为 (1-s, 1+s)；
    当 s=0.5 时范围为 (0.5, 1.5)。
    """
    import torch

    if not model.use_context_gate:
        return {"enabled": False}

    model.eval()
    scale = float(model.context_gate_scale)
    lo_bound = 1.0 - scale
    hi_bound = 1.0 + scale
    eps_margin = 0.02 * (2.0 * scale)  # 距理论边界 2% 宽度内视为近边界

    n_cells = int(split_data.n_cells)
    device = model.edge_gene.device
    rng = np.random.default_rng(seed)

    total_active_edges = 0
    sum_gate = 0.0
    sum_sq_gate = 0.0
    min_gate = float("inf")
    max_gate = float("-inf")
    sat_tanh95 = 0
    near_lo = 0
    near_hi = 0
    sampled_gates: list[np.ndarray] = []
    sampled_total = 0

    bin_accum: dict[str, dict[str, float]] = {}
    if peak_freq_bins is not None:
        uniq_bins = sorted(set(str(x) for x in peak_freq_bins))
        bin_to_id = {b: i for i, b in enumerate(uniq_bins)}
        peak_bin_ids = torch.tensor(
            [bin_to_id[str(x)] for x in peak_freq_bins], dtype=torch.long, device=device
        )
        for b in uniq_bins:
            bin_accum[b] = {"n": 0.0, "sum": 0.0, "sum_sq": 0.0, "sat_tanh95": 0.0}
    else:
        uniq_bins = []
        peak_bin_ids = None

    with torch.no_grad():
        for start in range(0, n_cells, batch_size):
            stop = min(start + batch_size, n_cells)
            batch_idx = torch.arange(start, stop, device=device, dtype=torch.long)
            pv_norm = (split_data.peakvi[batch_idx] - model.peakvi_mean) / model.peakvi_std
            global_ctx = model.global_encoder(pv_norm)
            cell_gate_h = model.cell_gate_proj(global_ctx)

            cell_ids, p_ids, x_mod = model._gather_nonzero_peaks(split_data, batch_idx, 0.0)
            c_ids, e_ids, _ = model._expand_peaks_to_edges(cell_ids, p_ids, x_mod)
            if len(e_ids) == 0:
                continue

            ep = model.edge_peak[e_ids]
            dot_g = (model.peak_gate_u[ep] * cell_gate_h[c_ids]).sum(dim=-1) / math.sqrt(model.d_gate)
            tanh_g = torch.tanh(dot_g)
            gate = 1.0 + scale * tanh_g

            cnt = int(gate.numel())
            total_active_edges += cnt
            g_f64 = gate.double()
            sum_gate += float(g_f64.sum().item())
            sum_sq_gate += float((g_f64 * g_f64).sum().item())
            min_gate = min(min_gate, float(gate.min().item()))
            max_gate = max(max_gate, float(gate.max().item()))
            sat_tanh95 += int((tanh_g.abs() >= 0.95).sum().item())
            near_lo += int((gate <= (lo_bound + eps_margin)).sum().item())
            near_hi += int((gate >= (hi_bound - eps_margin)).sum().item())

            if sampled_total < max_sample_edges:
                g_np = gate.float().cpu().numpy()
                take = min(len(g_np), max(1, (max_sample_edges - sampled_total)))
                if take < len(g_np):
                    idx_s = rng.choice(len(g_np), size=take, replace=False)
                    sampled_gates.append(g_np[idx_s])
                else:
                    sampled_gates.append(g_np)
                sampled_total += take

            if peak_bin_ids is not None:
                eb = peak_bin_ids[ep]
                for bi, bname in enumerate(uniq_bins):
                    m = eb == bi
                    mc = int(m.sum().item())
                    if mc == 0:
                        continue
                    sub_g = g_f64[m]
                    bin_accum[bname]["n"] += mc
                    bin_accum[bname]["sum"] += float(sub_g.sum().item())
                    bin_accum[bname]["sum_sq"] += float((sub_g * sub_g).sum().item())
                    bin_accum[bname]["sat_tanh95"] += int((tanh_g[m].abs() >= 0.95).sum().item())

    if total_active_edges == 0:
        return {"enabled": True, "total_active_edges": 0}

    mean_g = sum_gate / float(total_active_edges)
    var_g = max(0.0, sum_sq_gate / float(total_active_edges) - mean_g * mean_g)
    sample_arr = np.concatenate(sampled_gates) if sampled_gates else np.empty(0, dtype=np.float32)
    qs = {}
    if sample_arr.size > 0:
        for name, q in (("p01", 1), ("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95), ("p99", 99)):
            qs[name] = float(np.percentile(sample_arr, q))

    by_bin = {}
    for bname, acc in bin_accum.items():
        n_b = int(acc["n"])
        if n_b == 0:
            by_bin[bname] = {"n_active_edges": 0, "mean": None, "std": None, "sat_tanh95_frac": None}
        else:
            mu = acc["sum"] / float(n_b)
            sd = math.sqrt(max(0.0, acc["sum_sq"] / float(n_b) - mu * mu))
            by_bin[bname] = {
                "n_active_edges": n_b,
                "mean": float(mu),
                "std": float(sd),
                "sat_tanh95_frac": float(acc["sat_tanh95"] / float(n_b)),
            }

    return {
        "enabled": True,
        "d_gate": int(model.d_gate),
        "context_gate_scale": scale,
        "theoretical_range": [lo_bound, hi_bound],
        "total_active_edges": int(total_active_edges),
        "mean": float(mean_g),
        "std": float(math.sqrt(var_g)),
        "min": float(min_gate),
        "max": float(max_gate),
        "quantiles_sampled": qs,
        "sampled_edge_count": int(sample_arr.size),
        "sat_tanh95_fraction": float(sat_tanh95 / float(total_active_edges)),
        "near_lower_bound_fraction": float(near_lo / float(total_active_edges)),
        "near_upper_bound_fraction": float(near_hi / float(total_active_edges)),
        "by_peak_freq_bin": by_bin,
    }
