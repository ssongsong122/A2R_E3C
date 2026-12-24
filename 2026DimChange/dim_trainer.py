"""A2R-E3c 维度消融单组控制变量训练器与最终冻结模型 Test 盲评器。

核心纪律：
1. 训练与验证阶段（run_single_dim_experiment）严格零 Test 接触：不读取、不推断、不评测 test split；
2. Stage 1 与 Stage 2 严格沿用原 FastSparseCisA2R 损失、优化器、学习率调度、Dropout 与选模口径；
3. 支持加载既有 Stage 1 checkpoint（校验 d/artifact_id/gene_names/candidates_sha256/seed），
   从头重新初始化 Stage 2 参数，并在 Stage 2 前后断言全部 11 个 Cis 参数逐位零变动；
4. 独立统计 Stage 1 / Stage 2 各自壁钟时间、每 Epoch 时间、峰值 GPU 显存与实测参数量；
5. 遇 NaN/Inf 或 OOM 立即中止并记录 failure_reason，绝不偷偷修改 batch size。
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

from dim_config import (
    DimAblationConfig,
    E3_SUITE_ROOT,
    collect_code_hashes,
    collect_environment_versions,
    get_git_revision_info,
    make_run_id,
    sanitize_for_json,
    save_json_safe,
    sha256_file,
)
from dim_metrics import (
    compute_rna_reconstruction_metrics,
    evaluate_peak_gene_multi_k,
    evaluate_stratified_by_peak_bin,
)
from dim_model import (
    build_fresh_model,
    collect_gate_diagnostics,
    count_model_parameters,
    load_stage1_for_stage2_reinit,
    snapshot_cis_parameters,
    verify_cis_frozen,
)

if str(E3_SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(E3_SUITE_ROOT))


def _import_runtime():
    import torch
    from torch.nn import functional as F
    import common_e3 as ce3
    from e3_model import SparseGPUDataset, load_e3_checkpoint, save_e3_checkpoint
    from e3_trainer import (
        build_edge_ranking_df,
        evaluate_split_e3,
        gold_matrix_to_edge_vec,
        pearson_loss,
    )
    return (
        torch, F, ce3, SparseGPUDataset, load_e3_checkpoint, save_e3_checkpoint,
        build_edge_ranking_df, evaluate_split_e3, gold_matrix_to_edge_vec, pearson_loss,
    )


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(device_str: str):
    import torch

    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def load_ablation_dataset(cfg: DimAblationConfig, device=None):
    """加载全 GPU 常驻稀疏数据集（默认沿用原 SparseGPUDataset，不修改原代码）。"""
    torch, _, ce3, SparseGPUDataset, *_ = _import_runtime()
    ce3.assert_debug_enabled()
    dev = resolve_device(cfg.device) if device is None else device
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    if cfg.rna_source_override is None:
        return SparseGPUDataset(
            cfg.baseline_dir,
            cfg.rna_path,
            cfg.atac_path,
            device=dev,
            snap_cache_dir=cfg.snap_cache_dir,
            global_embed_key=cfg.global_embed_key,
            rna_target_mode=cfg.rna_target_mode,
            rna_target_scale=cfg.rna_target_scale,
            rna_target_clip_max=cfg.rna_target_clip_max,
            var_eps=cfg.var_eps,
        )

    # 若显式指定了 rna_source_override（如 'counts'），使用轻量包装在加载阶段替换 MatrixFile source
    orig_matrix_file = ce3.MatrixFile

    class _OverrideMatrixFile(orig_matrix_file):
        def __init__(self, path, source, stack):
            use_src = cfg.rna_source_override if Path(path).resolve() == Path(cfg.rna_path).resolve() else source
            super().__init__(path, use_src, stack)

    ce3.MatrixFile = _OverrideMatrixFile
    try:
        ds = SparseGPUDataset(
            cfg.baseline_dir,
            cfg.rna_path,
            cfg.atac_path,
            device=dev,
            snap_cache_dir=cfg.snap_cache_dir,
            global_embed_key=cfg.global_embed_key,
            rna_target_mode=cfg.rna_target_mode,
            rna_target_scale=cfg.rna_target_scale,
            rna_target_clip_max=cfg.rna_target_clip_max,
            var_eps=cfg.var_eps,
        )
        ds.metadata = dict(ds.metadata)
        ds.metadata["rna_target_source"] = str(cfg.rna_source_override)
        return ds
    finally:
        ce3.MatrixFile = orig_matrix_file


def get_split_reference_gold(dataset, split_name: str, gold_engine: str = "snapatac2"):
    """按指定引擎独立获取某 split（val 或 test）的真实 RNA 参考统计量。"""
    _, _, ce3, *_ = _import_runtime()
    if gold_engine == "snapatac2":
        return dataset.get_snap_real_gold(split_name)
    if gold_engine == "gpu_spearman":
        cache_key = f"gpu_spearman::{split_name}"
        if cache_key in dataset._snap_cache:
            return dataset._snap_cache[cache_key]
        sp = dataset.splits[split_name]
        y_real = dataset.rna_file.read(sp.cells, dataset.genes)
        scores, statuses, elapsed = ce3.gpu_fast_spearman_scores(
            dataset.raw_csr,
            sp.raw_row_indices,
            dataset.local_peak_names,
            dataset.genes,
            dataset.peak_lists,
            y_real,
            device=dataset.device,
            batch_genes=128,
        )
        prov = {"engine": "gpu_spearman", "split": split_name, "elapsed_seconds": float(elapsed)}
        dataset._snap_cache[cache_key] = (scores, statuses, prov)
        return scores, statuses, prov
    raise ValueError(f"不支持的 gold_engine: {gold_engine!r}")


def _make_split_fingerprint(dataset) -> str:
    return hashlib.sha256(
        (
            ",".join(map(str, dataset.train_idx.tolist()))
            + "|"
            + ",".join(map(str, dataset.val_idx.tolist()))
            + "|"
            + ",".join(map(str, dataset.test_idx.tolist()))
        ).encode("utf-8")
    ).hexdigest()


def _gpu_peak_memory_mb(device) -> Optional[float]:
    import torch

    if device.type != "cuda":
        return None
    torch.cuda.synchronize(device)
    return float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))


def _reset_gpu_peak_memory(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _evaluate_split_full_suite(
    model,
    dataset,
    split_name: str,
    cfg: DimAblationConfig,
    *,
    use_amp: bool,
    peak_bin_map: Optional[dict[str, str]] = None,
    peak_freq_bins_arr: Optional[np.ndarray] = None,
    seed: int = 0,
    run_gate_diag: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """在指定 split（val 或 test）上执行完整评价：RNA 重构（分开报告 y_cis 与 y_hat）+ 多 K Peak-Gene + 检出率分层 + Gate 分布。"""
    _, _, ce3, _, _, _, build_edge_ranking_df, evaluate_split_e3, gold_matrix_to_edge_vec, _ = _import_runtime()
    use_g = cfg.stage2_epochs > 0
    use_cg = use_g and bool(cfg.use_context_gate)

    t_inf = time.perf_counter()
    split_smooth_l1, split_cis_proxy, y_hat, y_cis, y_true = evaluate_split_e3(
        model,
        dataset,
        split_name,
        cfg.eval_batch_size,
        use_global=use_g,
        use_context_gate=use_cg,
        use_amp=use_amp,
    )
    infer_expr_sec = time.perf_counter() - t_inf

    # 计划第 5.2 节：Stage 1 的 y_cis 与 Stage 2 的 y_hat 严格分开报告
    _, recon_cis_sum = compute_rna_reconstruction_metrics(y_true, y_cis, dataset.genes, compute_spearman=True)
    _, recon_full_sum = compute_rna_reconstruction_metrics(y_true, y_hat, dataset.genes, compute_spearman=True)
    recon_full_sum["eval_smooth_l1_loss"] = float(split_smooth_l1)
    recon_cis_sum["cis_rank_proxy"] = float(split_cis_proxy) if (split_cis_proxy is not None and math.isfinite(float(split_cis_proxy))) else None

    # 三种 Peak-Gene 归因评分
    t_nat = time.perf_counter()
    nat_abs, nat_sig = model.native_cis_scores()
    nat_sec = time.perf_counter() - t_nat

    del_abs, del_sig, del_sec = model.compute_exact_local_deletion_sparse(
        dataset.splits[split_name],
        batch_size=cfg.eval_batch_size,
        use_global=use_g,
        use_context_gate=use_cg,
    )

    sp = dataset.splits[split_name]
    gpu_cor_scores, _, gpu_cor_sec = ce3.gpu_fast_spearman_scores(
        dataset.raw_csr,
        sp.raw_row_indices,
        dataset.local_peak_names,
        dataset.genes,
        dataset.peak_lists,
        y_hat,
        device=dataset.device,
        batch_genes=128,
    )
    gpu_cor_vec, _ = gold_matrix_to_edge_vec(dataset, gpu_cor_scores, np.full_like(gpu_cor_scores, "ok", dtype=object))

    # 仅使用当前 split 独立生成的真实 RNA 参考统计量
    gold_mat, gold_st_mat, gold_prov = get_split_reference_gold(dataset, split_name, gold_engine=cfg.gold_engine)
    gold_vec, gold_st = gold_matrix_to_edge_vec(dataset, gold_mat, gold_st_mat)

    edge_df = build_edge_ranking_df(
        dataset,
        gold_vec,
        gold_st,
        {
            "native_cis_score": nat_abs,
            "native_cis_score_signed": nat_sig,
            "exact_local_deletion": del_abs,
            "exact_local_deletion_signed": del_sig,
            "gpu_pred_cor_score": np.where(np.isfinite(gpu_cor_vec), np.abs(gpu_cor_vec), np.nan),
            "gpu_pred_cor_score_signed": gpu_cor_vec,
        },
    )

    peak_gene_metrics: dict[str, Any] = {}
    stratified_metrics: dict[str, Any] = {}
    method_defs = (
        ("native_cis", "native_cis_score", "native_cis_score_signed", nat_sec),
        ("exact_local_deletion", "exact_local_deletion", "exact_local_deletion_signed", del_sec),
        ("gpu_pred_cor", "gpu_pred_cor_score", "gpu_pred_cor_score_signed", infer_expr_sec + gpu_cor_sec),
    )
    for m_name, sc_col, sg_col, infer_s in method_defs:
        m_res = evaluate_peak_gene_multi_k(
            edge_df,
            sc_col,
            signed_col=sg_col,
            ks=cfg.eval_top_ks,
            abs_rho_threshold=cfg.abs_rho_threshold,
            bootstrap_repeats=cfg.bootstrap_repeats,
            seed=seed,
        )
        m_res["infer_seconds"] = float(infer_s)
        peak_gene_metrics[m_name] = m_res
        if peak_bin_map is not None:
            stratified_metrics[m_name] = evaluate_stratified_by_peak_bin(
                edge_df,
                sc_col,
                peak_bin_map,
                top_k=cfg.top_k,
                abs_rho_threshold=cfg.abs_rho_threshold,
                seed=seed,
            )

    gate_diag = (
        collect_gate_diagnostics(
            model,
            sp,
            batch_size=cfg.eval_batch_size,
            peak_freq_bins=peak_freq_bins_arr,
            seed=seed,
        )
        if run_gate_diag
        else {"enabled": False}
    )

    primary_method = cfg.thresholds.primary_top30_method
    if primary_method not in peak_gene_metrics:
        primary_method = "exact_local_deletion"
    primary_top30 = peak_gene_metrics[primary_method].get("top30_macro_precision")
    recon_name = cfg.thresholds.recon_metric_name
    recon_val = recon_full_sum.get(recon_name, recon_full_sum["mae"])

    metrics_payload = {
        "split": split_name,
        "gold_engine": cfg.gold_engine,
        "gold_provenance": gold_prov,
        "primary_top30_method": primary_method,
        "primary_top30": primary_top30,
        "recon_metric_name": recon_name,
        "recon_metric_value": recon_val,
        "rna_reconstruction_stage1_y_cis": recon_cis_sum,
        "rna_reconstruction_stage2_y_hat": recon_full_sum,
        "peak_gene_methods": peak_gene_metrics,
        "stratified_by_peak_freq_bin": stratified_metrics,
        "gate_diagnostics": gate_diag,
        "inference_timings": {
            "expr_forward_seconds": float(infer_expr_sec),
            "native_cis_seconds": float(nat_sec),
            "exact_local_deletion_seconds": float(del_sec),
            "gpu_pred_cor_seconds": float(gpu_cor_sec),
            "end_to_end_gpu_pred_cor_seconds": float(infer_expr_sec + gpu_cor_sec),
        },
    }
    return sanitize_for_json(metrics_payload), edge_df


def run_single_dim_experiment(
    cfg: DimAblationConfig,
    *,
    d_model: int,
    global_hidden: int,
    d_gate: int,
    seed: int,
    round_tag: str = "single",
    exp_id: Optional[str] = None,
    stage1_ckpt_path: Optional[Path] = None,
    stage1_source_run_id: Optional[str] = None,
    shared_data=None,
    peak_bin_map: Optional[dict[str, str]] = None,
    peak_freq_bins_arr: Optional[np.ndarray] = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """执行单组 (d, H, r, seed) 训练与纯验证集评估（严禁触碰 Test 集）。"""
    (
        torch, F, ce3, _, load_e3_checkpoint, save_e3_checkpoint,
        _, evaluate_split_e3, _, pearson_loss,
    ) = _import_runtime()

    ce3.assert_debug_enabled()
    run_id = make_run_id(d_model, global_hidden, d_gate, seed)
    run_dir = Path(cfg.output_root) / "runs" / run_id
    val_metrics_path = run_dir / "val_metrics.json"
    resource_path = run_dir / "resource_metrics.json"
    config_path = run_dir / "config_snapshot.json"

    device = resolve_device(cfg.device) if shared_data is None else shared_data.device
    use_amp = (device.type == "cuda") and bool(cfg.use_amp_bf16)

    owns_data = shared_data is None
    dataset = shared_data if shared_data is not None else load_ablation_dataset(cfg, device=device)

    split_fp = _make_split_fingerprint(dataset)
    dataset_id = f"{dataset.metadata['artifact_id']}:{dataset.cand_sha256[:12]}"

    # 若已完成且非覆盖模式，严格校验维度、种子、数据指纹、RNA 口径与训练超参全部一致后才允许复用
    if not overwrite and val_metrics_path.is_file() and resource_path.is_file() and config_path.is_file():
        prev_res = json.loads(resource_path.read_text(encoding="utf-8"))
        if prev_res.get("status") == "complete":
            prev_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            prev_ab = prev_cfg.get("ablation_config") or {}
            checks = {
                "d_model": (prev_cfg.get("d_model"), int(d_model)),
                "global_hidden": (prev_cfg.get("global_hidden"), int(global_hidden)),
                "d_gate": (prev_cfg.get("d_gate"), int(d_gate)),
                "seed": (prev_cfg.get("seed"), int(seed)),
                "artifact_id": (prev_cfg.get("artifact_id"), str(dataset.metadata["artifact_id"])),
                "candidate_csv_sha256": (prev_cfg.get("candidate_csv_sha256"), str(dataset.cand_sha256)),
                "split_fingerprint_sha256": (prev_cfg.get("split_fingerprint_sha256"), split_fp),
                "rna_target_source": (prev_cfg.get("rna_target_source"), str(dataset.metadata["rna_target_source"])),
                "gold_engine": (prev_ab.get("gold_engine"), str(cfg.gold_engine)),
                "stage1_epochs": (prev_ab.get("stage1_epochs"), int(cfg.stage1_epochs)),
                "stage2_epochs": (prev_ab.get("stage2_epochs"), int(cfg.stage2_epochs)),
                "batch_size": (prev_ab.get("batch_size"), int(cfg.batch_size)),
            }
            mismatches = [f"{k}: prev={a!r} vs curr={b!r}" for k, (a, b) in checks.items() if a != b]
            if mismatches:
                if owns_data:
                    dataset.close()
                raise RuntimeError(
                    f"检测到已有目录 {run_dir} 但数据/口径/配置指纹不一致，拒绝静默混跑（请更换 --output-root 或加 --overwrite）："
                    + "; ".join(mismatches)
                )
            print(f"[DimAblation] {run_id} 已完成且全指纹校验一致，直接复用已有结果。", flush=True)
            if owns_data:
                dataset.close()
            return {
                "run_id": run_id,
                "run_dir": str(run_dir),
                "status": "complete",
                "reused_existing_run": True,
                "val_metrics": json.loads(val_metrics_path.read_text(encoding="utf-8")),
                "resource_metrics": prev_res,
                "config_snapshot": prev_cfg,
            }

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        log_lines.append(line)
        print(line, flush=True)
        (run_dir / "train.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    config_snapshot = {
        "run_id": run_id,
        "exp_id": exp_id or run_id,
        "round_tag": round_tag,
        "d_model": int(d_model),
        "global_hidden": int(global_hidden),
        "d_gate": int(d_gate),
        "seed": int(seed),
        "dataset_id": dataset_id,
        "artifact_id": str(dataset.metadata["artifact_id"]),
        "candidate_csv_sha256": str(dataset.cand_sha256),
        "split_id": split_fp[:16],
        "split_fingerprint_sha256": split_fp,
        "rna_target_source": str(dataset.metadata["rna_target_source"]),
        "stage1_reused_requested": stage1_ckpt_path is not None,
        "stage1_ckpt_path_requested": str(stage1_ckpt_path) if stage1_ckpt_path is not None else None,
        "stage1_source_run_id": stage1_source_run_id,
        "device": str(device),
        "use_amp_bf16": bool(use_amp),
        "git": get_git_revision_info(),
        "environment": collect_environment_versions(),
        "code_sha256": collect_code_hashes(),
        "ablation_config": cfg.to_dict(),
    }
    save_json_safe(config_snapshot, config_path)

    resource_metrics: dict[str, Any] = {
        "run_id": run_id,
        "exp_id": exp_id or run_id,
        "round_tag": round_tag,
        "seed": int(seed),
        "d_model": int(d_model),
        "global_hidden": int(global_hidden),
        "d_gate": int(d_gate),
        "dataset_id": dataset_id,
        "split_id": split_fp[:16],
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "batch_size": int(cfg.batch_size),
        "eval_batch_size": int(cfg.eval_batch_size),
        "status": "running",
        "failure_reason": None,
        "stage1_reused": bool(stage1_ckpt_path is not None),
        "stage1_source_run_id": stage1_source_run_id,
    }
    save_json_safe(resource_metrics, resource_path)

    t_total_start = time.perf_counter()
    history: list[dict[str, Any]] = []

    try:
        _seed_everything(seed)
        train_sp = dataset.splits["train"]
        n_train = train_sp.n_cells
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

        # ======================================================================
        # Stage 1：完整训练 OR 严格校验复用已有最佳 Stage 1 checkpoint
        # ======================================================================
        s1_wall_sec: Optional[float] = None
        s1_epoch_times: list[float] = []
        s1_peak_mem_mb: Optional[float] = None
        s1_best_epoch: Optional[int] = None
        s1_best_proxy: Optional[float] = None
        s1_best_path = run_dir / "stage1_best.pt"
        s1_trainable_params: Optional[int] = None

        if stage1_ckpt_path is None:
            _log(f"[{run_id}] 启动 Stage 1 训练 (d={d_model}, H={global_hidden}, r={d_gate}, seed={seed})")
            model = build_fresh_model(
                dataset,
                d_model=d_model,
                global_hidden=global_hidden,
                d_gate=d_gate,
                global_dropout=cfg.global_dropout,
                use_global=cfg.stage2_epochs > 0,
                use_context_gate=cfg.use_context_gate,
                context_gate_scale=cfg.context_gate_scale,
                init_dist_scale=cfg.init_dist_scale,
                init_promoter_scale=cfg.init_promoter_scale,
            )
            p_info_init = count_model_parameters(model, assert_matches_theory=True)
            s1_trainable_params = int(p_info_init["params_cis"])

            _reset_gpu_peak_memory(device)
            t_s1_start = time.perf_counter()

            opt1 = torch.optim.AdamW(model.cis_parameters(), lr=cfg.stage1_lr, weight_decay=0.0)
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt1, T_max=max(1, cfg.stage1_epochs), eta_min=cfg.stage1_lr * 0.05
            )
            shuffler = torch.Generator(device=device)
            shuffler.manual_seed(int(seed))
            stage1_records: list[dict[str, Any]] = []

            for epoch in range(1, cfg.stage1_epochs + 1):
                model.train()
                t_ep = time.perf_counter()
                perm = torch.randperm(n_train, generator=shuffler, device=device)
                totals = np.zeros(4, dtype=np.float64)
                seen = 0

                for start in range(0, n_train, cfg.batch_size):
                    stop = min(start + cfg.batch_size, n_train)
                    b_idx = perm[start:stop]
                    opt1.zero_grad(set_to_none=True)
                    with amp_ctx:
                        out = model.forward_sparse_batch(
                            train_sp, b_idx,
                            peak_dropout=cfg.peak_dropout,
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
                        reg_l = cfg.cis_edge_l2 * w_all.square().mean() + cfg.cis_edge_l1 * w_all.abs().mean()
                        loss = (
                            recon_l
                            + cfg.stage1_gene_corr_w * gene_c_l
                            + cfg.stage1_cell_corr_w * cell_c_l
                            + cfg.stage1_rank_mse_w * rank_mse
                            + cfg.stage1_rank_corr_w * rank_corr
                            + reg_l
                        )
                    if not bool(torch.isfinite(loss).item()):
                        raise RuntimeError(f"Stage 1 出现非有限 loss (epoch={epoch}, start={start}): {float(loss.detach())}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.cis_parameters(), 5.0)
                    opt1.step()

                    bs = stop - start
                    totals += np.array([
                        float(loss.detach()), float(recon_l.detach()),
                        float(rank_corr.detach()), float(gene_c_l.detach()),
                    ]) * bs
                    seen += bs

                sched1.step()
                ep_sec = time.perf_counter() - t_ep
                s1_epoch_times.append(ep_sec)
                row = {
                    "stage": 1, "epoch": epoch, "epoch_seconds": ep_sec,
                    "train_loss": totals[0] / max(seen, 1),
                    "train_recon": totals[1] / max(seen, 1),
                    "train_rank_corr_loss": totals[2] / max(seen, 1),
                    "train_gene_corr_loss": totals[3] / max(seen, 1),
                    "val_recon": None, "val_cis_rank_proxy": None, "val_full_gene_pearson": None,
                }
                if epoch % cfg.val_every == 0 or epoch == cfg.stage1_epochs:
                    val_recon, val_cis_proxy, val_pred, _, val_true = evaluate_split_e3(
                        model, dataset, "val", cfg.eval_batch_size,
                        use_global=False, use_context_gate=False, use_amp=use_amp,
                    )
                    _, r_sum = compute_rna_reconstruction_metrics(val_true, val_pred, dataset.genes, compute_spearman=False)
                    row.update(
                        val_recon=val_recon,
                        val_cis_rank_proxy=val_cis_proxy,
                        val_full_gene_pearson=r_sum["mean_gene_pearson"],
                    )
                    if val_cis_proxy is None or not math.isfinite(float(val_cis_proxy)):
                        raise RuntimeError(f"Stage 1 验证集 val_cis_rank_proxy 非有限 (epoch={epoch}): {val_cis_proxy!r}")
                    if epoch >= cfg.stage1_sel_start or epoch == cfg.stage1_epochs:
                        ckpt_p = run_dir / "checkpoints" / f"stage1_ep{epoch:03d}.pt"
                        save_e3_checkpoint(
                            model, dataset, ckpt_p,
                            extra={
                                "stage": 1, "epoch": epoch, "seed": int(seed),
                                "run_id": run_id, "candidate_csv_sha256": dataset.cand_sha256,
                            },
                        )
                        stage1_records.append({
                            "epoch": epoch,
                            "val_cis_rank_proxy": float(val_cis_proxy),
                            "val_recon": float(val_recon),
                            "path": str(ckpt_p),
                        })
                history.append(row)
                pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
                _log(
                    f"[{run_id} S1 ep={epoch:02d}/{cfg.stage1_epochs}] loss={row['train_loss']:.4f} "
                    f"val_cis_proxy={row['val_cis_rank_proxy']} val_r={row['val_full_gene_pearson']} [{ep_sec:.2f}s]"
                )

            s1_wall_sec = time.perf_counter() - t_s1_start
            s1_peak_mem_mb = _gpu_peak_memory_mb(device)

            # 严格按纯 RNA 秩代理 val_cis_rank_proxy 选模（零 Snap 参与）
            best_s1 = max(stage1_records, key=lambda r: (r["val_cis_rank_proxy"], -r["val_recon"], -r["epoch"]))
            s1_best_epoch = int(best_s1["epoch"])
            s1_best_proxy = float(best_s1["val_cis_rank_proxy"])
            s1_ckpt_loaded = torch.load(best_s1["path"], map_location="cpu", weights_only=True)
            model = load_e3_checkpoint(s1_ckpt_loaded, dataset)
            save_e3_checkpoint(
                model, dataset, s1_best_path,
                extra={
                    "stage": 1, "epoch": s1_best_epoch, "selected_s1_epoch": s1_best_epoch,
                    "best_s1_val_cis_rank_proxy": s1_best_proxy,
                    "seed": int(seed), "run_id": run_id,
                    "candidate_csv_sha256": dataset.cand_sha256,
                    "stage1_wall_time_seconds": float(s1_wall_sec),
                },
            )
            # 清理中间轮次 checkpoint 节省磁盘，保留最佳 stage1_best.pt
            for rec in stage1_records:
                p_old = Path(rec["path"])
                if p_old.is_file():
                    p_old.unlink(missing_ok=True)

            model.freeze_cis_parameters()
            cis_snap = snapshot_cis_parameters(model)
            s1_ref = {
                "stage1_reused": False,
                "stage1_ckpt_path": str(s1_best_path.resolve()),
                "stage1_ckpt_sha256": sha256_file(s1_best_path),
                "source_run_id": run_id,
                "seed": int(seed),
                "d_model": int(d_model),
                "selected_s1_epoch": s1_best_epoch,
                "best_s1_val_cis_rank_proxy": s1_best_proxy,
                "cis_combined_sha256": cis_snap["combined_sha256"],
                "stage1_origin_wall_time_seconds": float(s1_wall_sec),
            }
        else:
            _log(f"[{run_id}] 复用已有 Stage 1 checkpoint: {stage1_ckpt_path}，重新初始化 Stage 2 (H={global_hidden}, r={d_gate})")
            # 用独立确定性种子重新初始化 Stage 2（保证不同 H/r 共享一致的初始化策略）
            _seed_everything(seed)
            model, cis_snap, ckpt_meta = load_stage1_for_stage2_reinit(
                Path(stage1_ckpt_path),
                dataset,
                d_model=d_model,
                global_hidden=global_hidden,
                d_gate=d_gate,
                global_dropout=cfg.global_dropout,
                use_context_gate=cfg.use_context_gate,
                context_gate_scale=cfg.context_gate_scale,
                init_dist_scale=cfg.init_dist_scale,
                init_promoter_scale=cfg.init_promoter_scale,
                expected_seed=seed,
            )
            raw_ckpt_meta = torch.load(Path(stage1_ckpt_path), map_location="cpu", weights_only=True)
            s1_best_epoch = ckpt_meta.get("ckpt_epoch")
            s1_best_proxy = raw_ckpt_meta.get("best_s1_val_cis_rank_proxy")
            s1_ref = {
                "stage1_reused": True,
                "stage1_ckpt_path": str(Path(stage1_ckpt_path).resolve()),
                "stage1_ckpt_sha256": sha256_file(Path(stage1_ckpt_path)),
                "source_run_id": stage1_source_run_id or ckpt_meta.get("ckpt_source_run_id"),
                "seed": int(seed),
                "d_model": int(d_model),
                "selected_s1_epoch": s1_best_epoch,
                "best_s1_val_cis_rank_proxy": s1_best_proxy,
                "cis_combined_sha256": cis_snap["combined_sha256"],
                "stage1_origin_wall_time_seconds": raw_ckpt_meta.get("stage1_wall_time_seconds"),
            }
            s1_trainable_params = int(count_model_parameters(model, assert_matches_theory=True)["params_cis"])

        # ======================================================================
        # Stage 2：严格冻结 Cis 参数，仅训练 Global MLP + Context Gate
        # ======================================================================
        p_info_s2 = count_model_parameters(model, assert_matches_theory=True)
        assert p_info_s2["params_trainable"] == (p_info_s2["params_global"] + p_info_s2["params_gate"]), (
            "Stage 2 可训练参数量必须严格等于 Global + Gate 参数量"
        )

        s2_wall_sec = 0.0
        s2_epoch_times: list[float] = []
        s2_peak_mem_mb: Optional[float] = None
        s2_best_epoch: Optional[int] = None
        s2_best_path = run_dir / "stage2_best.pt"

        if cfg.stage2_epochs > 0:
            _log(
                f"[{run_id}] 启动 Stage 2 训练 (Cis 冻结={p_info_s2['params_frozen']:,}, "
                f"可训练={p_info_s2['params_trainable']:,}, epochs={cfg.stage2_epochs})"
            )
            _reset_gpu_peak_memory(device)
            t_s2_start = time.perf_counter()

            opt2 = torch.optim.AdamW(model.global_and_gate_parameters(), lr=cfg.stage2_lr, weight_decay=cfg.stage2_wd)
            sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt2, T_max=max(1, cfg.stage2_epochs), eta_min=cfg.stage2_lr * 0.05
            )
            shuffler2 = torch.Generator(device=device)
            shuffler2.manual_seed(int(seed) + 10_000)
            stage2_records: list[dict[str, Any]] = []

            for ep2 in range(1, cfg.stage2_epochs + 1):
                global_ep = cfg.stage1_epochs + ep2
                model.train()
                t_ep = time.perf_counter()
                perm = torch.randperm(n_train, generator=shuffler2, device=device)
                totals = np.zeros(2, dtype=np.float64)
                seen = 0

                for start in range(0, n_train, cfg.batch_size):
                    stop = min(start + cfg.batch_size, n_train)
                    b_idx = perm[start:stop]
                    opt2.zero_grad(set_to_none=True)
                    with amp_ctx:
                        out = model.forward_sparse_batch(
                            train_sp, b_idx, peak_dropout=0.0,
                            compute_cis=True, use_global=True, use_context_gate=cfg.use_context_gate,
                        )
                        y = train_sp.target[b_idx]
                        recon_l = F.smooth_l1_loss(out["y_pred_log"].float(), y)
                        gene_c_l = pearson_loss(out["y_pred_log"], y, dim=0)
                        cell_c_l = pearson_loss(out["y_pred_log"], y, dim=1)
                        var_l = F.smooth_l1_loss(
                            out["y_pred_log"].float().std(dim=0, unbiased=False),
                            y.std(dim=0, unbiased=False),
                        )
                        gate_reg = cfg.gate_l2 * model.peak_gate_u.square().mean() if cfg.use_context_gate else 0.0
                        loss = (
                            recon_l
                            + cfg.stage2_gene_corr_w * gene_c_l
                            + cfg.stage2_cell_corr_w * cell_c_l
                            + cfg.stage2_var_w * var_l
                            + gate_reg
                        )
                    if not bool(torch.isfinite(loss).item()):
                        raise RuntimeError(f"Stage 2 出现非有限 loss (ep2={ep2}, start={start}): {float(loss.detach())}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.global_and_gate_parameters(), 5.0)
                    opt2.step()
                    bs = stop - start
                    totals += np.array([float(loss.detach()), float(recon_l.detach())]) * bs
                    seen += bs

                sched2.step()
                ep_sec = time.perf_counter() - t_ep
                s2_epoch_times.append(ep_sec)
                row = {
                    "stage": 2, "epoch": global_ep, "epoch_seconds": ep_sec,
                    "train_loss": totals[0] / max(seen, 1),
                    "train_recon": totals[1] / max(seen, 1),
                    "train_rank_corr_loss": None, "train_gene_corr_loss": None,
                    "val_recon": None, "val_cis_rank_proxy": None, "val_full_gene_pearson": None,
                }
                if ep2 % cfg.val_every == 0 or ep2 == cfg.stage2_epochs:
                    val_recon, _, val_pred, _, val_true = evaluate_split_e3(
                        model, dataset, "val", cfg.eval_batch_size,
                        use_global=True, use_context_gate=cfg.use_context_gate, use_amp=use_amp,
                    )
                    _, r_sum = compute_rna_reconstruction_metrics(val_true, val_pred, dataset.genes, compute_spearman=False)
                    if r_sum["mean_gene_pearson"] is None or not math.isfinite(float(r_sum["mean_gene_pearson"])):
                        raise RuntimeError(f"Stage 2 验证集 mean_gene_pearson 非有限 (ep2={ep2}): {r_sum['mean_gene_pearson']!r}")
                    row.update(val_recon=val_recon, val_full_gene_pearson=r_sum["mean_gene_pearson"])
                    ckpt_p = run_dir / "checkpoints" / f"stage2_ep{global_ep:03d}.pt"
                    save_e3_checkpoint(
                        model, dataset, ckpt_p,
                        extra={
                            "stage": 2, "epoch": global_ep, "seed": int(seed),
                            "run_id": run_id, "candidate_csv_sha256": dataset.cand_sha256,
                        },
                    )
                    stage2_records.append({
                        "epoch": global_ep,
                        "val_full_gene_pearson": float(r_sum["mean_gene_pearson"]),
                        "val_recon": float(val_recon),
                        "path": str(ckpt_p),
                    })
                history.append(row)
                pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
                _log(
                    f"[{run_id} S2 ep={ep2:02d}/{cfg.stage2_epochs}] loss={row['train_loss']:.4f} "
                    f"val_r={row['val_full_gene_pearson']} [{ep_sec:.2f}s]"
                )

            s2_wall_sec = time.perf_counter() - t_s2_start
            s2_peak_mem_mb = _gpu_peak_memory_mb(device)

            # Stage 2 严格按 val_full_gene_pearson 选模（零 Snap 参与）
            best_s2 = max(stage2_records, key=lambda r: (r["val_full_gene_pearson"], -r["val_recon"], -r["epoch"]))
            s2_best_epoch = int(best_s2["epoch"])
            s2_ckpt_loaded = torch.load(best_s2["path"], map_location="cpu", weights_only=True)
            model = load_e3_checkpoint(s2_ckpt_loaded, dataset)
            model.freeze_cis_parameters()
            # 清理中间轮次 Stage 2 checkpoint
            for rec in stage2_records:
                p_old = Path(rec["path"])
                if p_old.is_file():
                    p_old.unlink(missing_ok=True)

        # 严格校验 Cis 参数训练前后逐位零变化！
        freeze_audit = verify_cis_frozen(model, cis_snap)
        s1_ref["cis_freeze_verification"] = freeze_audit
        save_json_safe(s1_ref, run_dir / "stage1_checkpoint_reference.json")

        save_e3_checkpoint(
            model, dataset, s2_best_path,
            extra={
                "stage": 2 if cfg.stage2_epochs > 0 else 1,
                "selected_s1_epoch": s1_best_epoch,
                "selected_s2_epoch": s2_best_epoch,
                "best_s1_val_cis_rank_proxy": s1_best_proxy,
                "seed": int(seed),
                "run_id": run_id,
                "candidate_csv_sha256": dataset.cand_sha256,
                "cis_combined_sha256": cis_snap["combined_sha256"],
            },
        )

        # ======================================================================
        # 纯验证集全量评测（严禁在此触碰 Test 集！）
        # ======================================================================
        _log(f"[{run_id}] 开始纯验证集全量评价（Test 集锁定不触碰）...")
        val_metrics, val_edge_df = _evaluate_split_full_suite(
            model,
            dataset,
            "val",
            cfg,
            use_amp=use_amp,
            peak_bin_map=peak_bin_map,
            peak_freq_bins_arr=peak_freq_bins_arr,
            seed=seed,
            run_gate_diag=True,
        )
        val_metrics["run_id"] = run_id
        val_metrics["d_model"] = int(d_model)
        val_metrics["global_hidden"] = int(global_hidden)
        val_metrics["d_gate"] = int(d_gate)
        val_metrics["seed"] = int(seed)
        val_metrics["selected_s1_epoch"] = s1_best_epoch
        val_metrics["selected_s2_epoch"] = s2_best_epoch
        val_metrics["best_s1_val_cis_rank_proxy"] = s1_best_proxy
        save_json_safe(val_metrics, val_metrics_path)
        val_edge_df.to_csv(run_dir / "val_peak_gene_ranking.csv", index=False)

        total_wall_sec = time.perf_counter() - t_total_start
        resource_metrics.update({
            "status": "complete",
            "failure_reason": None,
            "checkpoint_id": sha256_file(s2_best_path)[:16],
            "stage1_checkpoint_sha256": s1_ref["stage1_ckpt_sha256"],
            "stage2_checkpoint_sha256": sha256_file(s2_best_path),
            "params_total": int(p_info_s2["params_total"]),
            "params_cis": int(p_info_s2["params_cis"]),
            "params_global": int(p_info_s2["params_global"]),
            "params_gate": int(p_info_s2["params_gate"]),
            "params_trainable_stage1": int(s1_trainable_params),
            "params_trainable_stage2": int(p_info_s2["params_trainable"]),
            "buffer_elements": int(p_info_s2["buffer_elements"]),
            "params_match_theory": bool(p_info_s2["matches_theory"]),
            "best_s1_epoch": s1_best_epoch,
            "best_s2_epoch": s2_best_epoch,
            "stage1_wall_time_seconds": (float(s1_wall_sec) if s1_wall_sec is not None else None),
            "stage1_origin_wall_time_seconds": s1_ref.get("stage1_origin_wall_time_seconds"),
            "stage1_epoch_time_seconds": (float(np.mean(s1_epoch_times)) if s1_epoch_times else None),
            "stage1_peak_gpu_memory_mb": s1_peak_mem_mb,
            "stage2_wall_time_seconds": float(s2_wall_sec),
            "stage2_epoch_time_seconds": (float(np.mean(s2_epoch_times)) if s2_epoch_times else None),
            "stage2_peak_gpu_memory_mb": s2_peak_mem_mb,
            "total_run_wall_time_seconds": float(total_wall_sec),
            "peak_gpu_memory_mb": (
                max(x for x in (s1_peak_mem_mb, s2_peak_mem_mb) if x is not None)
                if any(x is not None for x in (s1_peak_mem_mb, s2_peak_mem_mb))
                else None
            ),
            "cis_freeze_verified": True,
        })
        save_json_safe(resource_metrics, resource_path)

        r2 = val_metrics["rna_reconstruction_stage2_y_hat"]
        s1_t_str = f"{s1_wall_sec:.1f}s" if s1_wall_sec is not None else "reused"
        _log(
            f"[{run_id} 完成] params={resource_metrics['params_total']:,} | "
            f"val_{val_metrics['primary_top30_method']}_top30={val_metrics['primary_top30']:.4f} | "
            f"val_gene_r={r2['mean_gene_pearson']:.4f} val_cell_r={r2['mean_cell_pearson']:.4f} "
            f"val_mae={r2['mae']:.4f} | S1={s1_t_str} S2={s2_wall_sec:.1f}s"
        )
        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "status": "complete",
            "reused_existing_run": False,
            "val_metrics": val_metrics,
            "resource_metrics": resource_metrics,
            "config_snapshot": config_snapshot,
        }
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        resource_metrics.update({
            "status": "failed",
            "failure_reason": reason,
            "total_run_wall_time_seconds": float(time.perf_counter() - t_total_start),
        })
        save_json_safe(resource_metrics, resource_path)
        _log(f"[{run_id} 失败] {reason}")
        raise
    finally:
        if owns_data:
            dataset.close()


def evaluate_frozen_model_on_test(
    run_dir: Path,
    cfg: DimAblationConfig,
    *,
    shared_data=None,
    peak_bin_map: Optional[dict[str, str]] = None,
    peak_freq_bins_arr: Optional[np.ndarray] = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """仅在确认冻结候选与基线后显式调用：加载 stage2_best.pt 并执行唯一一次盲测评价。"""
    torch, _, ce3, _, load_e3_checkpoint, *_ = _import_runtime()
    ce3.assert_debug_enabled()
    run_dir = Path(run_dir)
    test_metrics_path = run_dir / "test_metrics.json"
    if not overwrite and test_metrics_path.is_file():
        print(f"[FreezeTest] {run_dir.name} 已有 test_metrics.json，直接读取。", flush=True)
        return json.loads(test_metrics_path.read_text(encoding="utf-8"))

    ckpt_path = run_dir / "stage2_best.pt"
    cfg_path = run_dir / "config_snapshot.json"
    if not ckpt_path.is_file() or not cfg_path.is_file():
        raise FileNotFoundError(f"冻结测试缺少 stage2_best.pt 或 config_snapshot.json: {run_dir}")

    cfg_snap = json.loads(cfg_path.read_text(encoding="utf-8"))
    device = resolve_device(cfg.device) if shared_data is None else shared_data.device
    use_amp = (device.type == "cuda") and bool(cfg.use_amp_bf16)

    owns_data = shared_data is None
    dataset = shared_data if shared_data is not None else load_ablation_dataset(cfg, device=device)
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert ckpt["artifact_id"] == cfg_snap["artifact_id"], "checkpoint 与 config_snapshot artifact_id 不一致"
        model = load_e3_checkpoint(ckpt, dataset)
        test_metrics, test_edge_df = _evaluate_split_full_suite(
            model,
            dataset,
            "test",
            cfg,
            use_amp=use_amp,
            peak_bin_map=peak_bin_map,
            peak_freq_bins_arr=peak_freq_bins_arr,
            seed=int(cfg_snap["seed"]),
            run_gate_diag=True,
        )
        test_metrics.update({
            "run_id": cfg_snap["run_id"],
            "d_model": int(cfg_snap["d_model"]),
            "global_hidden": int(cfg_snap["global_hidden"]),
            "d_gate": int(cfg_snap["d_gate"]),
            "seed": int(cfg_snap["seed"]),
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "stage2_checkpoint_sha256": sha256_file(ckpt_path),
        })
        save_json_safe(test_metrics, test_metrics_path)
        test_edge_df.to_csv(run_dir / "test_peak_gene_ranking.csv", index=False)
        return test_metrics
    finally:
        if owns_data:
            dataset.close()
