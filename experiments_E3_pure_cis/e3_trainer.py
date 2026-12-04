"""E3 三组纯净零 Snap 标签实验（E3a / E3b / E3c）训练、无泄露选模与完整盲评器。"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

import common_e3 as ce3
from e3_model import FastSparseCisA2R, SparseGPUDataset, load_e3_checkpoint, save_e3_checkpoint


def pearson_loss(pred: torch.Tensor, target: torch.Tensor, dim: int) -> torch.Tensor:
    pred_f = pred.float()
    targ_f = target.float()
    pred_c = pred_f - pred_f.mean(dim=dim, keepdim=True)
    targ_c = targ_f - targ_f.mean(dim=dim, keepdim=True)
    scale = torch.sqrt(pred_c.square().mean(dim=dim) + 1e-8) * torch.sqrt(targ_c.square().mean(dim=dim) + 1e-8)
    corr = ((pred_c * targ_c).mean(dim=dim) / (scale + 1e-8)).clamp(-1.0, 1.0)
    return 1.0 - corr.mean()


def compute_gene_cell_metrics(y_true: np.ndarray, y_pred: np.ndarray, genes: list[str], *, compute_spearman: bool = True):
    """向量化计算每个基因与细胞的 Pearson / Spearman 相关系数。"""
    def _pearson_cols(a, b):
        ac = a - a.mean(axis=0, keepdims=True)
        bc = b - b.mean(axis=0, keepdims=True)
        denom = np.sqrt(np.sum(ac * ac, axis=0) * np.sum(bc * bc, axis=0))
        out = np.full(a.shape[1], np.nan, dtype=np.float64)
        valid = denom > 1e-12
        out[valid] = np.sum(ac[:, valid] * bc[:, valid], axis=0) / denom[valid]
        return out

    gene_p = _pearson_cols(y_true, y_pred)
    if compute_spearman:
        rank_true = rankdata(y_true, axis=0, method="average")
        rank_pred = rankdata(y_pred, axis=0, method="average")
        gene_s = _pearson_cols(rank_true, rank_pred)
        mean_sp = float(np.nanmean(gene_s)) if np.isfinite(gene_s).any() else float("nan")
        med_sp = float(np.nanmedian(gene_s)) if np.isfinite(gene_s).any() else float("nan")
    else:
        gene_s = np.full(len(genes), np.nan, dtype=np.float64)
        mean_sp = float("nan")
        med_sp = float("nan")
    gene_df = pd.DataFrame({"gene": genes, "pearson": gene_p, "spearman": gene_s, "n_finite_cells": len(y_true)})
    cell_p = _pearson_cols(y_true.T, y_pred.T)
    return gene_df, {
        "n_cells": int(len(y_true)),
        "n_genes": int(len(genes)),
        "mean_gene_pearson": float(np.nanmean(gene_p)),
        "median_gene_pearson": float(np.nanmedian(gene_p)),
        "mean_gene_spearman": mean_sp,
        "median_gene_spearman": med_sp,
        "mean_cell_pearson": float(np.nanmean(cell_p)),
        "median_cell_pearson": float(np.nanmedian(cell_p)),
    }


def gold_matrix_to_edge_vec(dataset: SparseGPUDataset, gold_scores: np.ndarray, gold_status: np.ndarray):
    n_edges = dataset.n_edges
    g_vec = np.empty(n_edges, dtype=np.float64)
    g_st = np.empty(n_edges, dtype=object)
    for gi in range(dataset.n_genes):
        lo, hi = int(dataset.offsets[gi]), int(dataset.offsets[gi + 1])
        L = hi - lo
        g_vec[lo:hi] = gold_scores[gi, :L]
        g_st[lo:hi] = gold_status[gi, :L]
    return g_vec, g_st


def build_edge_ranking_df(dataset: SparseGPUDataset, gold_vec: np.ndarray, gold_st: np.ndarray,
                          score_cols: dict[str, np.ndarray]):
    df = dataset.candidates.copy()
    for col_name, arr in score_cols.items():
        df[col_name] = np.asarray(arr, dtype=np.float64)
    df["true_cor_score"] = gold_vec
    df["true_cor_status"] = gold_st
    df["abs_true_cor_score"] = np.where(gold_st == "ok", np.abs(gold_vec), np.nan)
    return df


@torch.no_grad()
def evaluate_split_e3(model: FastSparseCisA2R, dataset: SparseGPUDataset, split_name: str,
                      batch_size: int, use_global: bool, use_context_gate: bool, use_amp: bool):
    model.eval()
    sp = dataset.splits[split_name]
    n_cells = sp.n_cells
    preds = []
    local_preds = []
    rank_preds = []
    loss_sum = 0.0
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)
    for start in range(0, n_cells, batch_size):
        stop = min(start + batch_size, n_cells)
        idx = torch.arange(start, stop, device=dataset.device, dtype=torch.long)
        with amp_ctx:
            out = model.forward_sparse_batch(
                sp, idx, peak_dropout=0.0, use_global=use_global, use_context_gate=use_context_gate
            )
        y = sp.target[idx]
        loss_sum += float(F.smooth_l1_loss(out["y_pred_log"].float(), y)) * (stop - start)
        preds.append(out["y_pred_log"].float().cpu().numpy())
        local_preds.append(out["local_pred_log"].float().cpu().numpy())
        rank_preds.append(out["rank_pred"].float())
    y_pred = np.concatenate(preds, axis=0)
    y_local = np.concatenate(local_preds, axis=0)
    rank_cat = torch.cat(rank_preds, dim=0)
    y_true = sp.target.cpu().numpy()

    # 计算 val 上预测 rank_pred 与真实 RNA 秩目标的 Pearson 代理相关系数（注：预测侧未再取秩，非双侧严格 Spearman；修复 N04 命名）
    val_cis_rank_proxy = np.nan
    if split_name == "val":
        val_cis_rank_proxy = float(1.0 - pearson_loss(rank_cat, dataset.val_target_rank_t, dim=0).item())
    return loss_sum / max(n_cells, 1), val_cis_rank_proxy, y_pred, y_local, y_true


def run_e3_variant(cfg, shared_data: SparseGPUDataset | None = None):
    ce3.assert_debug_enabled()
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.SEED)
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if (cfg.DEVICE == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.DEVICE == "auto" else cfg.DEVICE))
    use_amp = device.type == "cuda" and bool(getattr(cfg, "USE_AMP_BF16", True))

    started = time.perf_counter()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    run_dir = Path(cfg.OUTPUT_ROOT) / f"{cfg.VARIANT}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()

    summary = {
        "status": "running",
        "variant": cfg.VARIANT,
        "device": str(device),
        "zero_snap_training_labels": True,
        "zero_snap_model_selection": True,
    }
    ce3.save_json(summary, run_dir / "training_summary.json")

    owns_data = shared_data is None
    data = shared_data if shared_data is not None else SparseGPUDataset(
        cfg.BASELINE_DIR, cfg.RNA_PATH, cfg.ATAC_PATH,
        device=device, snap_cache_dir=cfg.SNAP_CACHE_DIR,
        var_eps=cfg.VAR_EPS,
    )

    try:
        ce3.save_json(data.target_audit, run_dir / "rna_target_scale_summary.json")
        # 注意：此处获取 val_gold 仅用于训练日志中的事后观测记录，严禁参与选模或损失函数
        val_gold_diag, val_status_diag, _ = data.get_snap_real_gold("val")
        val_gold_vec, val_gold_st = gold_matrix_to_edge_vec(data, val_gold_diag, val_status_diag)

        model = FastSparseCisA2R(
            data,
            d_model=cfg.D_MODEL,
            global_hidden=cfg.GLOBAL_HIDDEN,
            d_gate=cfg.D_GATE,
            global_dropout=cfg.GLOBAL_DROPOUT,
            use_global=cfg.STAGE2_EPOCHS > 0,
            use_context_gate=cfg.USE_CONTEXT_GATE,
            context_gate_scale=cfg.CONTEXT_GATE_SCALE,
            init_dist_scale=cfg.INIT_DIST_SCALE,
            init_promoter_scale=cfg.INIT_PROMOTER_SCALE,
        ).to(device)

        history = []
        train_sp = data.splits["train"]
        n_train = train_sp.n_cells
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

        # ======================================================================
        # Stage 1：Pure-Cis 训练（完全关闭 Global 与 Context Gate，仅由真实 RNA 驱动）
        # ======================================================================
        opt1 = torch.optim.AdamW(model.cis_parameters(), lr=cfg.STAGE1_LR, weight_decay=0.0)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, cfg.STAGE1_EPOCHS), eta_min=cfg.STAGE1_LR * 0.05)
        stage1_records = []
        shuffler = torch.Generator(device=device)
        shuffler.manual_seed(cfg.SEED)

        for epoch in range(1, cfg.STAGE1_EPOCHS + 1):
            model.train()
            t_ep = time.perf_counter()
            perm = torch.randperm(n_train, generator=shuffler, device=device)
            totals = np.zeros(4, dtype=np.float64)
            seen = 0

            for start in range(0, n_train, cfg.BATCH_SIZE):
                stop = min(start + cfg.BATCH_SIZE, n_train)
                b_idx = perm[start:stop]
                opt1.zero_grad(set_to_none=True)
                with amp_ctx:
                    out = model.forward_sparse_batch(
                        train_sp, b_idx,
                        peak_dropout=cfg.PEAK_DROPOUT,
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
                    reg_l = cfg.CIS_EDGE_L2 * w_all.square().mean() + cfg.CIS_EDGE_L1 * w_all.abs().mean()
                    loss = (
                        recon_l
                        + cfg.STAGE1_GENE_CORR_W * gene_c_l
                        + cfg.STAGE1_CELL_CORR_W * cell_c_l
                        + cfg.STAGE1_RANK_MSE_W * rank_mse
                        + cfg.STAGE1_RANK_CORR_W * rank_corr
                        + reg_l
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.cis_parameters(), 5.0)
                opt1.step()

                bs = stop - start
                totals += np.array([float(loss.detach()), float(recon_l.detach()), float(rank_corr.detach()), float(gene_c_l.detach())]) * bs
                seen += bs

            sched1.step()
            ep_sec = time.perf_counter() - t_ep
            row = {
                "stage": 1, "epoch": epoch, "epoch_seconds": ep_sec,
                "train_loss": totals[0] / seen, "train_recon": totals[1] / seen,
                "train_rank_corr_loss": totals[2] / seen, "train_gene_corr_loss": totals[3] / seen,
                "val_recon": None, "val_cis_rank_proxy": None, "val_full_gene_pearson": None,
                "diag_val_native_ref_micro": None, "diag_val_top30_macro": None,
            }
            if epoch % cfg.VAL_EVERY == 0 or epoch == cfg.STAGE1_EPOCHS:
                val_recon, val_cis_proxy, val_pred, _, val_true = evaluate_split_e3(
                    model, data, "val", cfg.EVAL_BATCH_SIZE, use_global=False, use_context_gate=False, use_amp=use_amp
                )
                _, r_sum = compute_gene_cell_metrics(val_true, val_pred, data.genes, compute_spearman=False)
                _, sig_cis = model.native_cis_scores()
                diag_df = build_edge_ranking_df(data, val_gold_vec, val_gold_st, {"native_cis_score": np.abs(sig_cis)})
                diag_m, _, _ = ce3.evaluate_all_metrics(
                    diag_df, "native_cis_score",
                    abs_rho_threshold=cfg.ABS_RHO_THRESHOLD, top_k=cfg.TOP_K, bootstrap_repeats=20, seed=cfg.SEED,
                )
                row.update(
                    val_recon=val_recon,
                    val_cis_rank_proxy=val_cis_proxy,
                    val_full_gene_pearson=r_sum["mean_gene_pearson"],
                    diag_val_native_ref_micro=diag_m["ref_micro_precision"],
                    diag_val_top30_macro=diag_m["top_macro_precision"],
                )
                if epoch >= cfg.STAGE1_SEL_START or epoch == cfg.STAGE1_EPOCHS:
                    ckpt_p = run_dir / "checkpoints" / f"stage1_ep{epoch:03d}.pt"
                    save_e3_checkpoint(model, data, ckpt_p, extra={"stage": 1, "epoch": epoch})
                    stage1_records.append({
                        "epoch": epoch, "val_cis_rank_proxy": val_cis_proxy,
                        "val_recon": val_recon, "path": str(ckpt_p),
                    })
            history.append(row)
            pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
            print(
                f"[{cfg.VARIANT} S1 ep={epoch:02d}] loss={row['train_loss']:.4f} recon={row['train_recon']:.4f} | "
                f"val_cis_proxy={row['val_cis_rank_proxy']} val_r={row['val_full_gene_pearson']} "
                f"(diag_ref_micro={row['diag_val_native_ref_micro']}) [{ep_sec:.2f}s]",
                flush=True,
            )

        # 严格只按纯 RNA 秩代理指标 val_cis_rank_proxy 选阶段 1 最优 Cis 模型（零 Snap 参与）
        best_s1 = max(stage1_records, key=lambda r: (r["val_cis_rank_proxy"], -r["val_recon"], -r["epoch"]))
        s1_ckpt = torch.load(best_s1["path"], map_location="cpu", weights_only=True)
        model = load_e3_checkpoint(s1_ckpt, data)
        selected_info = {
            "stage": 1,
            "selected_s1_epoch": best_s1["epoch"],
            "best_s1_val_cis_rank_proxy": float(best_s1["val_cis_rank_proxy"]),
            "selected_s2_epoch": None,
        }

        # ======================================================================
        # Stage 2（可选）：严格冻结基础顺式参数，仅用 PeakVI 全局残差 + 可选门控拟合表达残差
        # ======================================================================
        if cfg.STAGE2_EPOCHS > 0:
            model.freeze_cis_parameters()
            opt2 = torch.optim.AdamW(model.global_and_gate_parameters(), lr=cfg.STAGE2_LR, weight_decay=cfg.STAGE2_WD)
            sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, cfg.STAGE2_EPOCHS), eta_min=cfg.STAGE2_LR * 0.05)
            stage2_records = []

            for ep2 in range(1, cfg.STAGE2_EPOCHS + 1):
                global_ep = cfg.STAGE1_EPOCHS + ep2
                model.train()
                t_ep = time.perf_counter()
                perm = torch.randperm(n_train, generator=shuffler, device=device)
                totals = np.zeros(2, dtype=np.float64)
                seen = 0

                for start in range(0, n_train, cfg.BATCH_SIZE):
                    stop = min(start + cfg.BATCH_SIZE, n_train)
                    b_idx = perm[start:stop]
                    opt2.zero_grad(set_to_none=True)
                    with amp_ctx:
                        # 基础顺式参数已冻结；若不启用门控则无需重算顺式图，极快；启用门控则仅微调低秩门
                        out = model.forward_sparse_batch(
                            train_sp, b_idx, peak_dropout=0.0,
                            compute_cis=True, use_global=True, use_context_gate=cfg.USE_CONTEXT_GATE,
                        )
                        y = train_sp.target[b_idx]
                        recon_l = F.smooth_l1_loss(out["y_pred_log"].float(), y)
                        gene_c_l = pearson_loss(out["y_pred_log"], y, dim=0)
                        cell_c_l = pearson_loss(out["y_pred_log"], y, dim=1)
                        var_l = F.smooth_l1_loss(out["y_pred_log"].float().std(dim=0, unbiased=False), y.std(dim=0, unbiased=False))
                        gate_reg = cfg.GATE_L2 * model.peak_gate_u.square().mean() if cfg.USE_CONTEXT_GATE else 0.0
                        loss = recon_l + cfg.STAGE2_GENE_CORR_W * gene_c_l + cfg.STAGE2_CELL_CORR_W * cell_c_l + cfg.STAGE2_VAR_W * var_l + gate_reg
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.global_and_gate_parameters(), 5.0)
                    opt2.step()
                    bs = stop - start
                    totals += np.array([float(loss.detach()), float(recon_l.detach())]) * bs
                    seen += bs

                sched2.step()
                ep_sec = time.perf_counter() - t_ep
                row = {
                    "stage": 2, "epoch": global_ep, "epoch_seconds": ep_sec,
                    "train_loss": totals[0] / seen, "train_recon": totals[1] / seen,
                    "train_rank_corr_loss": 0.0, "train_gene_corr_loss": None,
                    "val_recon": None, "val_cis_rank_proxy": None,
                    "val_full_gene_pearson": None, "diag_val_native_ref_micro": None, "diag_val_top30_macro": None,
                }
                if ep2 % cfg.VAL_EVERY == 0 or ep2 == cfg.STAGE2_EPOCHS:
                    val_recon, _, val_pred, _, val_true = evaluate_split_e3(
                        model, data, "val", cfg.EVAL_BATCH_SIZE, use_global=True, use_context_gate=cfg.USE_CONTEXT_GATE, use_amp=use_amp
                    )
                    _, r_sum = compute_gene_cell_metrics(val_true, val_pred, data.genes, compute_spearman=False)
                    row.update(val_recon=val_recon, val_full_gene_pearson=r_sum["mean_gene_pearson"])
                    ckpt_p = run_dir / "checkpoints" / f"stage2_ep{global_ep:03d}.pt"
                    save_e3_checkpoint(model, data, ckpt_p, extra={"stage": 2, "epoch": global_ep})
                    stage2_records.append({
                        "epoch": global_ep, "val_full_gene_pearson": r_sum["mean_gene_pearson"],
                        "val_recon": val_recon, "path": str(ckpt_p),
                    })
                history.append(row)
                pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
                print(
                    f"[{cfg.VARIANT} S2 ep={global_ep:02d}] loss={row['train_loss']:.4f} recon={row['train_recon']:.4f} | "
                    f"val_r={row['val_full_gene_pearson']} [{ep_sec:.2f}s]",
                    flush=True,
                )

            # 阶段 2 严格按纯 RNA 重构精度 val_full_gene_pearson 选模（零 Snap 参与）
            best_s2 = max(stage2_records, key=lambda r: (r["val_full_gene_pearson"], -r["val_recon"], -r["epoch"]))
            s2_ckpt = torch.load(best_s2["path"], map_location="cpu", weights_only=True)
            model = load_e3_checkpoint(s2_ckpt, data)
            selected_info.update(stage=2, selected_s2_epoch=best_s2["epoch"])

        best_path = run_dir / "model_E3_best.pt"
        save_e3_checkpoint(model, data, best_path, extra=selected_info)

        # ======================================================================
        # 完整 Test 集盲评（仅此一次，含纯推理耗秒对比）
        # ======================================================================
        use_g = cfg.STAGE2_EPOCHS > 0
        use_cg = cfg.STAGE2_EPOCHS > 0 and cfg.USE_CONTEXT_GATE
        t_inf = time.perf_counter()
        test_recon, _, test_pred, _, test_true = evaluate_split_e3(
            model, data, "test", cfg.EVAL_BATCH_SIZE, use_global=use_g, use_context_gate=use_cg, use_amp=use_amp
        )
        infer_expr_sec = time.perf_counter() - t_inf

        test_gene_df, test_recon_sum = compute_gene_cell_metrics(test_true, test_pred, data.genes)
        test_gene_df.to_csv(run_dir / "gene_metrics_test_deterministic.csv", index=False)
        test_recon_sum["test_recon"] = test_recon
        ce3.save_json(test_recon_sum, run_dir / "summary_reconstruction_deterministic.json")

        t_nat = time.perf_counter()
        nat_abs, nat_sig = model.native_cis_scores()
        nat_sec = time.perf_counter() - t_nat

        del_abs, del_sig, del_sec = model.compute_exact_local_deletion_sparse(
            data.splits["test"], batch_size=cfg.EVAL_BATCH_SIZE,
            use_global=use_g, use_context_gate=use_cg,
        )

        # GPU 向量化 pred_cor 极速推理（替代耗时 85s 的 SnapATAC2）
        test_sp = data.splits["test"]
        gpu_cor_scores, _, gpu_cor_sec = ce3.gpu_fast_spearman_scores(
            data.raw_csr, test_sp.raw_row_indices, data.local_peak_names,
            data.genes, data.peak_lists, test_pred, device=device, batch_genes=128,
        )
        gpu_cor_vec, _ = gold_matrix_to_edge_vec(data, gpu_cor_scores, np.full_like(gpu_cor_scores, "ok", dtype=object))

        # 读取测试集金标准（仅作最终评测基准）
        test_gold_mat, test_gold_st_mat, test_snap_prov = data.get_snap_real_gold("test")
        test_gold_vec, test_gold_st = gold_matrix_to_edge_vec(data, test_gold_mat, test_gold_st_mat)
        val_gold_abs_vec = np.where(val_gold_st == "ok", np.abs(val_gold_vec), np.nan)

        test_df = build_edge_ranking_df(
            data, test_gold_vec, test_gold_st,
            {
                "native_cis_score": nat_abs,
                "native_cis_score_signed": nat_sig,
                "exact_local_deletion": del_abs,
                "exact_local_deletion_signed": del_sig,
                "gpu_pred_cor_score": np.where(np.isfinite(gpu_cor_vec), np.abs(gpu_cor_vec), np.nan),
                "gpu_pred_cor_score_signed": gpu_cor_vec,
                "val_abs_true_cor_score": val_gold_abs_vec,
            },
        )
        test_df.to_csv(run_dir / "peak_gene_ranking_E3_test.csv", index=False)

        timings = {
            "total_train_and_eval_seconds": time.perf_counter() - started,
            "test_expr_forward_seconds": infer_expr_sec,
            "native_cis_seconds": nat_sec,
            "exact_local_deletion_seconds": del_sec,
            "gpu_pred_cor_seconds": gpu_cor_sec,
            "end_to_end_gpu_pred_cor_seconds": infer_expr_sec + gpu_cor_sec,
            "snapatac2_test_elapsed_seconds": test_snap_prov.get("elapsed_seconds"),
        }

        eval_rows = []
        for m_name, col, s_col, infer_s in (
            ("real_rna_cross_split_ceiling (val->test)", "val_abs_true_cor_score", None, test_snap_prov.get("elapsed_seconds")),
            (f"{cfg.VARIANT}: native_cis_score", "native_cis_score", "native_cis_score_signed", nat_sec),
            (f"{cfg.VARIANT}: exact_local_deletion", "exact_local_deletion", "exact_local_deletion_signed", del_sec),
            (f"{cfg.VARIANT}: gpu_pred_cor_score", "gpu_pred_cor_score", "gpu_pred_cor_score_signed", infer_expr_sec + gpu_cor_sec),
        ):
            s, _, _ = ce3.evaluate_all_metrics(
                test_df, col, signed_col=s_col,
                abs_rho_threshold=cfg.ABS_RHO_THRESHOLD, top_k=cfg.TOP_K,
                bootstrap_repeats=cfg.BOOTSTRAP_REPEATS, seed=cfg.SEED,
            )
            eval_rows.append({"variant": cfg.VARIANT, "method": m_name, "infer_seconds": infer_s, **s})

        eval_df = pd.DataFrame(eval_rows)
        eval_df.to_csv(run_dir / "E3_test_method_comparison.csv", index=False)

        report = [
            f"# {cfg.VARIANT} 严格零 SnapATAC2 标签实验报告",
            "",
            f"- 模型选模：Stage 1 epoch={selected_info['selected_s1_epoch']} (仅按 val_cis_rank_proxy = {selected_info.get('best_s1_val_cis_rank_proxy'):.4f})，Stage 2 epoch={selected_info['selected_s2_epoch']} (仅按 val_full_gene_pearson)",
            f"- 总耗时：{timings['total_train_and_eval_seconds']:.1f}s | GPU 前向预测表达：{infer_expr_sec:.2f}s | exact_local_deletion：{del_sec:.2f}s | GPU pred_cor 端到端：{timings['end_to_end_gpu_pred_cor_seconds']:.2f}s",
            f"- Test 表达重构：mean gene Pearson = **{test_recon_sum['mean_gene_pearson']:.4f}** (med={test_recon_sum['median_gene_pearson']:.4f}) | mean gene Spearman = **{test_recon_sum['mean_gene_spearman']:.4f}** | mean cell Pearson = **{test_recon_sum['mean_cell_pearson']:.4f}**",
            "",
            "| 方法 | 推理耗时(s) | 固定参考 Micro P@K | 固定参考 Macro P@K | 全基因 Top-30 Macro | 全排序 Spearman | NDCG@30 | 方向一致率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in eval_df.iterrows():
            ts = f"{r['infer_seconds']:.2f}" if pd.notna(r.get("infer_seconds")) else "-"
            rm = f"{r['ref_micro_precision']*100:.2f}%" if pd.notna(r.get("ref_micro_precision")) else "-"
            rM = f"{r['ref_macro_precision']*100:.2f}%" if pd.notna(r.get("ref_macro_precision")) else "-"
            tM = f"{r['top_macro_precision']*100:.2f}%" if pd.notna(r.get("top_macro_precision")) else "-"
            sp = f"{r['full_spearman_mean']:.4f}" if pd.notna(r.get("full_spearman_mean")) else "-"
            nd = f"{r['ndcg_at_k_mean']:.4f}" if pd.notna(r.get("ndcg_at_k_mean")) else "-"
            sg = f"{r['sign_agreement_macro']*100:.2f}%" if pd.notna(r.get("sign_agreement_macro")) else "-"
            report.append(f"| {r['method']} | {ts} | {rm} | {rM} | {tM} | {sp} | {nd} | {sg} |")
        (run_dir / "E3_evaluation_report.md").write_text("\n".join(report), encoding="utf-8")

        summary.update(
            status="complete",
            selected=selected_info,
            timings=timings,
            test_reconstruction=test_recon_sum,
            test_evaluation=eval_rows,
        )
        ce3.save_json(summary, run_dir / "training_summary.json")
        (Path(cfg.OUTPUT_ROOT) / "latest_run.txt").write_text(str(run_dir.resolve()), encoding="utf-8")
        print(eval_df[["method", "infer_seconds", "ref_micro_precision", "ref_macro_precision", "top_macro_precision", "ndcg_at_k_mean"]].to_string(index=False))
        return run_dir, summary
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - started)
        ce3.save_json(summary, run_dir / "training_summary.json")
        raise
    finally:
        if owns_data:
            data.close()
