#!/usr/bin/env python
"""A2R-E3c 维度消融实验统一编排入口（2026DimChange）。

严格按照《A2R-E3c_维度消融实验计划.md》执行顺序编排：
  --phase precheck     : 第 2 节前置检查与训练集 Peak 信息量统计（无需训练）
  --phase smoke        : 小规模合成数据端到端冒烟测试（默认 64/256/16 + 最小 4/32/4 + 冻结/复用验证）
  --phase round1       : 第一轮 Embedding 维度敏感性 (E64 -> E16 -> E32 -> E08 -> E04)，按验证集选 d*
  --phase round2       : 第二轮 Global Hidden 敏感性 (H256 复用 / H128 / H64 / H32)，复用 d* 的 Stage 1
  --phase round3       : 第三轮 Context Gate 敏感性 (R16 复用 / R08 / R04 / R32)，复用同一 Stage 1
  --phase round4       : 第四轮三配对种子确认（基线 + 最终候选 + 可选 1 个预备案备选 + 可选交互检查）
  --phase all_val      : 顺序执行 precheck -> round1 -> round2 -> round3 -> round4（停在打开测试集前）
  --phase freeze_test  : 需显式加 --confirm-freeze，对冻结的基线与最终候选统一运行一次 Test 盲评
  --phase single       : 独立运行任意单组 (d, H, r, seed) 与可选 --reuse-stage1-ckpt
  --phase report       : 从已有产物重新生成 summary.csv、图表与 report.md
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

from dim_config import (
    BASELINE_DIMS,
    DEFAULT_ATAC_PATH,
    DEFAULT_BASELINE_DIR,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_RNA_PATH,
    DEFAULT_SNAP_CACHE_DIR,
    DimAblationConfig,
    ROUND1_D_ORDER,
    ROUND2_H_ORDER,
    ROUND3_R_ORDER,
    make_run_id,
    parse_dim_triple,
    save_json_safe,
)
from dim_metrics import check_acceptance_gate, select_round_winner, summarize_multiseed_values
from dim_reporting import build_summary_and_report
from dim_trainer import (
    evaluate_frozen_model_on_test,
    load_ablation_dataset,
    resolve_device,
    run_single_dim_experiment,
)
from precheck_audit import run_precheck

QUEUE_ROOT = SUITE_ROOT / "background_runs"


def _load_manifest(output_root: Path) -> dict[str, Any]:
    mp = Path(output_root) / "plan_or_manifest.json"
    if mp.is_file():
        return json.loads(mp.read_text(encoding="utf-8"))
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_dims": list(BASELINE_DIMS),
        "rounds": {},
        "frozen_for_test": False,
    }


def _save_manifest(manifest: dict[str, Any], output_root: Path) -> None:
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_json_safe(manifest, Path(output_root) / "plan_or_manifest.json")


def _load_peak_bin_mapping(output_root: Path, dataset) -> tuple[Optional[dict[str, str]], Optional[np.ndarray]]:
    """读取前置检查固化的 peak_train_statistics.csv，供所有模型共用同一训练集检出率分层。"""
    csv_p = Path(output_root) / "peak_train_statistics.csv"
    if not csv_p.is_file():
        return None, None
    pdf = pd.read_csv(csv_p)
    if "peak" not in pdf.columns or "freq_bin" not in pdf.columns:
        return None, None
    peak_bin_map = dict(zip(pdf["peak"].astype(str), pdf["freq_bin"].astype(str)))
    arr = np.asarray([peak_bin_map.get(str(p), "UNKNOWN") for p in dataset.local_peak_names], dtype=object)
    return peak_bin_map, arr


def _extract_gate_record(run_result: dict[str, Any]) -> dict[str, Any]:
    val_m = run_result["val_metrics"]
    res_m = run_result["resource_metrics"]
    r2 = val_m["rna_reconstruction_stage2_y_hat"]
    return {
        "run_id": run_result["run_id"],
        "d": int(res_m["d_model"]),
        "H": int(res_m["global_hidden"]),
        "r": int(res_m["d_gate"]),
        "seed": int(res_m["seed"]),
        "params_total": int(res_m["params_total"]),
        "val_top30": val_m.get("primary_top30"),
        "mean_gene_pearson": r2.get("mean_gene_pearson"),
        "mean_cell_pearson": r2.get("mean_cell_pearson"),
        "recon_value": val_m.get("recon_metric_value"),
        "status": res_m.get("status", "complete"),
    }


def _stage1_ckpt_of(output_root: Path, d: int, h: int, r: int, seed: int) -> Path:
    rid = make_run_id(d, h, r, seed)
    p = Path(output_root) / "runs" / rid / "stage1_best.pt"
    if not p.is_file():
        raise FileNotFoundError(f"未找到可复用的 Stage 1 checkpoint: {p}（请先运行对应 d={d}, seed={seed} 的实验）")
    return p


def run_round1(cfg: DimAblationConfig, shared_data=None, overwrite: bool = False) -> dict[str, Any]:
    """第一轮：Embedding 维度敏感性（E64 -> E16 -> E32 -> E08 -> E04，固定 H=256, r=16）。"""
    seed = int(cfg.screen_seed)
    manifest = _load_manifest(cfg.output_root)
    owns = shared_data is None
    dataset = shared_data if shared_data is not None else load_ablation_dataset(cfg)
    try:
        peak_bin_map, peak_bins_arr = _load_peak_bin_mapping(cfg.output_root, dataset)
        records: list[dict[str, Any]] = []
        base_rec: Optional[dict[str, Any]] = None

        for exp_id, d_val in ROUND1_D_ORDER:
            res = run_single_dim_experiment(
                cfg,
                d_model=d_val,
                global_hidden=256,
                d_gate=16,
                seed=seed,
                round_tag="round1_d",
                exp_id=exp_id,
                stage1_ckpt_path=None,
                shared_data=dataset,
                peak_bin_map=peak_bin_map,
                peak_freq_bins_arr=peak_bins_arr,
                overwrite=overwrite,
            )
            g_rec = _extract_gate_record(res)
            records.append(g_rec)
            if d_val == BASELINE_DIMS[0]:
                base_rec = g_rec

        assert base_rec is not None
        decision = select_round_winner(records, base_rec, round_control=base_rec, thresholds=cfg.thresholds)
        d_star = int(decision["winner"]["d"])
        manifest["global_baseline_screen"] = base_rec
        manifest["selected_d_star"] = d_star
        manifest["rounds"]["round1_d"] = {
            "seed": seed,
            "order": [[eid, d] for eid, d in ROUND1_D_ORDER],
            "decision": decision,
            "selected_d_star": d_star,
            "stage1_source_run_id": make_run_id(d_star, 256, 16, seed),
        }
        _save_manifest(manifest, cfg.output_root)
        build_summary_and_report(cfg.output_root, manifest)
        print(f"[Round 1 完成] 选定 d* = {d_star}（理由: {decision['selection_reason']}）", flush=True)
        return manifest
    finally:
        if owns:
            dataset.close()


def run_round2(
    cfg: DimAblationConfig,
    *,
    d_star_override: Optional[int] = None,
    shared_data=None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """第二轮：Global MLP 隐藏维度敏感性（固定 d*, r=16；H256 直接复用第一轮，其余复用同一 Stage 1 checkpoint）。"""
    seed = int(cfg.screen_seed)
    manifest = _load_manifest(cfg.output_root)
    d_star = int(d_star_override if d_star_override is not None else manifest.get("selected_d_star", BASELINE_DIMS[0]))
    base_rec = manifest.get("global_baseline_screen")
    if base_rec is None:
        raise RuntimeError("请先运行 Round 1 建立原模型 (64,256,16) 验证集基线后再运行 Round 2。")

    s1_source_run_id = make_run_id(d_star, 256, 16, seed)
    s1_ckpt_path = _stage1_ckpt_of(cfg.output_root, d_star, 256, 16, seed)

    owns = shared_data is None
    dataset = shared_data if shared_data is not None else load_ablation_dataset(cfg)
    try:
        peak_bin_map, peak_bins_arr = _load_peak_bin_mapping(cfg.output_root, dataset)
        records: list[dict[str, Any]] = []
        round_ctrl: Optional[dict[str, Any]] = None

        for exp_id, h_val in ROUND2_H_ORDER:
            # H=256 对应第一轮同配置结果，直接复用（绝不重复训练）
            reuse_s1 = None if h_val == 256 else s1_ckpt_path
            res = run_single_dim_experiment(
                cfg,
                d_model=d_star,
                global_hidden=h_val,
                d_gate=16,
                seed=seed,
                round_tag="round2_H",
                exp_id=exp_id,
                stage1_ckpt_path=reuse_s1,
                stage1_source_run_id=(s1_source_run_id if reuse_s1 is not None else None),
                shared_data=dataset,
                peak_bin_map=peak_bin_map,
                peak_freq_bins_arr=peak_bins_arr,
                overwrite=(overwrite and h_val != 256),
            )
            g_rec = _extract_gate_record(res)
            records.append(g_rec)
            if h_val == 256:
                round_ctrl = g_rec

        decision = select_round_winner(records, base_rec, round_control=round_ctrl, thresholds=cfg.thresholds)
        h_star = int(decision["winner"]["H"])
        manifest["selected_d_star"] = d_star
        manifest["selected_h_star"] = h_star
        manifest["rounds"]["round2_H"] = {
            "seed": seed,
            "fixed_d": d_star,
            "fixed_r": 16,
            "reused_stage1_ckpt": str(s1_ckpt_path.resolve()),
            "decision": decision,
            "selected_h_star": h_star,
        }
        _save_manifest(manifest, cfg.output_root)
        build_summary_and_report(cfg.output_root, manifest)
        print(f"[Round 2 完成] 固定 d*={d_star}, 选定 H* = {h_star}（理由: {decision['selection_reason']}）", flush=True)
        return manifest
    finally:
        if owns:
            dataset.close()


def run_round3(
    cfg: DimAblationConfig,
    *,
    d_star_override: Optional[int] = None,
    h_star_override: Optional[int] = None,
    shared_data=None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """第三轮：Context Gate 低秩维度敏感性（固定 d*, H*；R16 直接复用第二轮，其余复用同一 Stage 1 checkpoint）。"""
    seed = int(cfg.screen_seed)
    manifest = _load_manifest(cfg.output_root)
    d_star = int(d_star_override if d_star_override is not None else manifest.get("selected_d_star", BASELINE_DIMS[0]))
    h_star = int(h_star_override if h_star_override is not None else manifest.get("selected_h_star", BASELINE_DIMS[1]))
    base_rec = manifest.get("global_baseline_screen")
    if base_rec is None:
        raise RuntimeError("请先运行 Round 1 与 Round 2 后再运行 Round 3。")

    s1_source_run_id = make_run_id(d_star, 256, 16, seed)
    s1_ckpt_path = _stage1_ckpt_of(cfg.output_root, d_star, 256, 16, seed)

    owns = shared_data is None
    dataset = shared_data if shared_data is not None else load_ablation_dataset(cfg)
    try:
        peak_bin_map, peak_bins_arr = _load_peak_bin_mapping(cfg.output_root, dataset)
        records: list[dict[str, Any]] = []
        round_ctrl: Optional[dict[str, Any]] = None

        for exp_id, r_val in ROUND3_R_ORDER:
            # R=16 对应第二轮同配置结果，直接复用
            reuse_s1 = None if (r_val == 16 and h_star == 256) else s1_ckpt_path
            res = run_single_dim_experiment(
                cfg,
                d_model=d_star,
                global_hidden=h_star,
                d_gate=r_val,
                seed=seed,
                round_tag="round3_r",
                exp_id=exp_id,
                stage1_ckpt_path=reuse_s1,
                stage1_source_run_id=(s1_source_run_id if reuse_s1 is not None else None),
                shared_data=dataset,
                peak_bin_map=peak_bin_map,
                peak_freq_bins_arr=peak_bins_arr,
                overwrite=(overwrite and r_val != 16),
            )
            g_rec = _extract_gate_record(res)
            records.append(g_rec)
            if r_val == 16:
                round_ctrl = g_rec

        decision = select_round_winner(records, base_rec, round_control=round_ctrl, thresholds=cfg.thresholds)
        r_star = int(decision["winner"]["r"])
        manifest["selected_d_star"] = d_star
        manifest["selected_h_star"] = h_star
        manifest["selected_r_star"] = r_star
        manifest["rounds"]["round3_r"] = {
            "seed": seed,
            "fixed_d": d_star,
            "fixed_H": h_star,
            "reused_stage1_ckpt": str(s1_ckpt_path.resolve()),
            "decision": decision,
            "selected_r_star": r_star,
        }
        _save_manifest(manifest, cfg.output_root)
        build_summary_and_report(cfg.output_root, manifest)
        print(f"[Round 3 完成] 固定 d*={d_star}, H*={h_star}, 选定 r* = {r_star}（理由: {decision['selection_reason']}）", flush=True)
        return manifest
    finally:
        if owns:
            dataset.close()


def run_round4_confirm(
    cfg: DimAblationConfig,
    *,
    candidate_override: Optional[tuple[int, int, int]] = None,
    backup_candidate: Optional[tuple[int, int, int]] = None,
    run_interaction_check: bool = False,
    shared_data=None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """第四轮：对原基线 (64,256,16) 与最终候选 (d*,H*,r*) 做三配对种子确认（仍仅使用验证集）。"""
    manifest = _load_manifest(cfg.output_root)
    if candidate_override is not None:
        cand = tuple(int(x) for x in candidate_override)
    else:
        cand = (
            int(manifest.get("selected_d_star", BASELINE_DIMS[0])),
            int(manifest.get("selected_h_star", BASELINE_DIMS[1])),
            int(manifest.get("selected_r_star", BASELINE_DIMS[2])),
        )
    seeds = [int(s) for s in cfg.confirm_seeds]
    configs_to_run: list[tuple[str, tuple[int, int, int]]] = [("baseline", BASELINE_DIMS)]
    if cand != BASELINE_DIMS:
        configs_to_run.append(("candidate", cand))
    if backup_candidate is not None and backup_candidate not in {BASELINE_DIMS, cand}:
        configs_to_run.append(("backup", backup_candidate))
    if run_interaction_check and cand[0] != BASELINE_DIMS[0] and (cand[1] != BASELINE_DIMS[1] or cand[2] != BASELINE_DIMS[2]):
        inter = (BASELINE_DIMS[0], cand[1], cand[2])
        if inter not in {x[1] for x in configs_to_run}:
            configs_to_run.append(("interaction_d64_Hstar_rstar", inter))

    owns = shared_data is None
    dataset = shared_data if shared_data is not None else load_ablation_dataset(cfg)
    try:
        peak_bin_map, peak_bins_arr = _load_peak_bin_mapping(cfg.output_root, dataset)
        by_label: dict[str, list[dict[str, Any]]] = {}

        for label, (d, h, r) in configs_to_run:
            recs = []
            for s in seeds:
                # 若同 d、同 seed 已有 stage1_best.pt 且本配置并非新建该 d，可按需复用（如 interaction 复用了 d=64 的 S1）
                reuse_s1 = None
                s1_src = None
                if label == "interaction_d64_Hstar_rstar":
                    p_cand = Path(cfg.output_root) / "runs" / make_run_id(64, 256, 16, s) / "stage1_best.pt"
                    if p_cand.is_file():
                        reuse_s1 = p_cand
                        s1_src = make_run_id(64, 256, 16, s)
                res = run_single_dim_experiment(
                    cfg,
                    d_model=d,
                    global_hidden=h,
                    d_gate=r,
                    seed=s,
                    round_tag=f"round4_{label}",
                    exp_id=f"{label}_d{d}_h{h}_r{r}",
                    stage1_ckpt_path=reuse_s1,
                    stage1_source_run_id=s1_src,
                    shared_data=dataset,
                    peak_bin_map=peak_bin_map,
                    peak_freq_bins_arr=peak_bins_arr,
                    overwrite=overwrite,
                )
                recs.append(_extract_gate_record(res))
            by_label[label] = recs

        # 计算配对多 seed 均值守门检查
        base_recs = by_label["baseline"]
        base_mean_rec = {
            "val_top30": summarize_multiseed_values([r["val_top30"] for r in base_recs])["mean"],
            "mean_gene_pearson": summarize_multiseed_values([r["mean_gene_pearson"] for r in base_recs])["mean"],
            "mean_cell_pearson": summarize_multiseed_values([r["mean_cell_pearson"] for r in base_recs])["mean"],
            "recon_value": summarize_multiseed_values([r["recon_value"] for r in base_recs])["mean"],
        }
        confirm_checks: dict[str, Any] = {}
        for label, recs in by_label.items():
            if label == "baseline":
                continue
            mean_rec = {
                "val_top30": summarize_multiseed_values([r["val_top30"] for r in recs])["mean"],
                "mean_gene_pearson": summarize_multiseed_values([r["mean_gene_pearson"] for r in recs])["mean"],
                "mean_cell_pearson": summarize_multiseed_values([r["mean_cell_pearson"] for r in recs])["mean"],
                "recon_value": summarize_multiseed_values([r["recon_value"] for r in recs])["mean"],
            }
            mean_gate = check_acceptance_gate(mean_rec, base_mean_rec, thresholds=cfg.thresholds)
            paired_seed_gates = {}
            base_by_seed = {r["seed"]: r for r in base_recs}
            for r in recs:
                if r["seed"] in base_by_seed:
                    paired_seed_gates[str(r["seed"])] = check_acceptance_gate(r, base_by_seed[r["seed"]], thresholds=cfg.thresholds)
            confirm_checks[label] = {
                "dims": list((recs[0]["d"], recs[0]["H"], recs[0]["r"])),
                "mean_metrics": mean_rec,
                "mean_gate": mean_gate,
                "paired_seed_gates": paired_seed_gates,
            }

        manifest["rounds"]["round4_confirm"] = {
            "seeds": seeds,
            "baseline_mean_metrics": base_mean_rec,
            "confirm_checks": confirm_checks,
            "frozen_candidates_ready": [
                {"label": lbl, "dims": list(dims), "seeds": seeds}
                for lbl, dims in configs_to_run
            ],
        }
        _save_manifest(manifest, cfg.output_root)
        build_summary_and_report(cfg.output_root, manifest)
        print("[Round 4 多 seed 确认完成] 请核查验证集结果与稳定性后，再决定是否运行 --phase freeze_test --confirm-freeze。", flush=True)
        return manifest
    finally:
        if owns:
            dataset.close()


def run_freeze_test(
    cfg: DimAblationConfig,
    *,
    confirm_freeze: bool,
    shared_data=None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """最终冻结测试阶段（需显式 --confirm-freeze）：仅对基线与最终候选跑唯一一次 Test 盲评。"""
    if not confirm_freeze:
        raise RuntimeError(
            "安全保护：禁止在未显式确认冻结前打开 Test 集！\n"
            "请在审核完验证集多 seed 报告后，使用 `--phase freeze_test --confirm-freeze` 运行最终测试。"
        )
    manifest = _load_manifest(cfg.output_root)
    r4 = (manifest.get("rounds") or {}).get("round4_confirm")
    if not r4 or not r4.get("frozen_candidates_ready"):
        raise RuntimeError("尚未完成 Round 4 多 seed 确认，禁止打开 Test 集。")

    owns = shared_data is None
    dataset = shared_data if shared_data is not None else load_ablation_dataset(cfg)
    try:
        peak_bin_map, peak_bins_arr = _load_peak_bin_mapping(cfg.output_root, dataset)
        tested_runs: list[str] = []
        for item in r4["frozen_candidates_ready"]:
            d, h, r = item["dims"]
            for s in item["seeds"]:
                rid = make_run_id(d, h, r, s)
                rdir = Path(cfg.output_root) / "runs" / rid
                print(f"[FreezeTest] 盲测评估冻结模型: {rid}", flush=True)
                evaluate_frozen_model_on_test(
                    rdir,
                    cfg,
                    shared_data=dataset,
                    peak_bin_map=peak_bin_map,
                    peak_freq_bins_arr=peak_bins_arr,
                    overwrite=overwrite,
                )
                tested_runs.append(rid)

        manifest["frozen_for_test"] = True
        manifest["frozen_test_completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["tested_run_ids"] = tested_runs
        _save_manifest(manifest, cfg.output_root)
        build_summary_and_report(cfg.output_root, manifest)
        print(f"[FreezeTest 全部完成] 共评测 {len(tested_runs)} 个冻结模型，最终报告已更新。", flush=True)
        return manifest
    finally:
        if owns:
            dataset.close()


def run_synthetic_smoke(device_str: str = "auto") -> None:
    """计划第 7 节要求的小规模合成 Batch 前向/loss/反向/冻结/复用冒烟测试（默认 + 最小维度）。"""
    e3_root = SUITE_ROOT.parent / "experiments_E3_pure_cis"
    if str(e3_root) not in sys.path:
        sys.path.insert(0, str(e3_root))
    import test_e3

    test_e3._ensure_snapatac2_or_stub()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bdir, rna_path, atac_path = test_e3._build_synthetic_env(root, n_cells=60, n_genes=10, n_peaks=36)
        out_root = root / "dimension_ablation_smoke"

        print("[Smoke 1/4] 运行前置检查与训练集 Peak 统计...", flush=True)
        run_precheck(baseline_dir=bdir, rna_path=rna_path, atac_path=atac_path, output_dir=out_root, seed=0)

        cfg = DimAblationConfig(
            baseline_dir=bdir,
            rna_path=rna_path,
            atac_path=atac_path,
            snap_cache_dir=root / "snap_cache",
            output_root=out_root,
            device=("cpu" if device_str == "auto" else device_str),
            use_amp_bf16=False,
            screen_seed=0,
            confirm_seeds=(0, 1),
            batch_size=12,
            eval_batch_size=12,
            stage1_epochs=2,
            stage1_sel_start=1,
            stage2_epochs=2,
            val_every=1,
            top_k=3,
            eval_top_ks=(2, 3),
            bootstrap_repeats=10,
            gold_engine="gpu_spearman",
        )
        ds = load_ablation_dataset(cfg)
        try:
            peak_bin_map, peak_bins_arr = _load_peak_bin_mapping(out_root, ds)
            print("[Smoke 2/4] 测试默认维度 (64, 256, 16) 与最小维度 (4, 32, 4) 两阶段训练 + 冻结断言...", flush=True)
            run_single_dim_experiment(
                cfg, d_model=64, global_hidden=256, d_gate=16, seed=0,
                round_tag="smoke", shared_data=ds, peak_bin_map=peak_bin_map, peak_freq_bins_arr=peak_bins_arr,
            )
            run_single_dim_experiment(
                cfg, d_model=4, global_hidden=32, d_gate=4, seed=0,
                round_tag="smoke", shared_data=ds, peak_bin_map=peak_bin_map, peak_freq_bins_arr=peak_bins_arr,
            )
            print("[Smoke 3/4] 测试复用 d=4 Stage 1 checkpoint 重训不同 H=64, r=8 + Cis 零变动校验...", flush=True)
            s1_p = out_root / "runs" / make_run_id(4, 32, 4, 0) / "stage1_best.pt"
            run_single_dim_experiment(
                cfg, d_model=4, global_hidden=64, d_gate=8, seed=0,
                round_tag="smoke_reuse", stage1_ckpt_path=s1_p,
                shared_data=ds, peak_bin_map=peak_bin_map, peak_freq_bins_arr=peak_bins_arr,
            )
            print("[Smoke 4/4] 测试冻结 Test 评估与汇报生成...", flush=True)
            evaluate_frozen_model_on_test(
                out_root / "runs" / make_run_id(64, 256, 16, 0),
                cfg, shared_data=ds, peak_bin_map=peak_bin_map, peak_freq_bins_arr=peak_bins_arr,
            )
            res = build_summary_and_report(out_root)
            print(f"[Smoke 全部通过] 汇总={res['summary_csv']}, 报告={res['report_md']}, 图表数={len(res['figures'])}", flush=True)
        finally:
            ds.close()


def show_status() -> None:
    ptr = QUEUE_ROOT / "latest_queue.txt"
    if not ptr.exists():
        print("尚无后台运行记录。")
        return
    folder = Path(ptr.read_text(encoding="utf-8").strip())
    status_path = folder / "status.json"
    print(f"队列目录: {folder}")
    print(status_path.read_text(encoding="utf-8") if status_path.exists() else "正在初始化...")
    if os.name == "posix":
        import fcntl
        with (QUEUE_ROOT / ".dim_ablation.lock").open("a+") as h:
            try:
                fcntl.flock(h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("后台进程仍持有运行锁（正在运行）。")
            else:
                print("当前没有运行中的后台进程。")


def launch_background(raw_argv: list[str]) -> None:
    if os.name != "posix":
        raise RuntimeError("--background 后台守护模式仅支持远程 Linux GPU 服务器。")
    import fcntl

    QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
    lock_h = (QUEUE_ROOT / ".dim_ablation.lock").open("a+")
    try:
        fcntl.flock(lock_h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("已有维度消融后台任务正在运行，请先执行 --status 查看。")

    folder = QUEUE_ROOT / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    folder.mkdir(parents=True, exist_ok=False)
    (QUEUE_ROOT / "latest_queue.txt").write_text(str(folder), encoding="utf-8")
    log_path = folder / "dim_ablation.log"
    status_path = folder / "status.json"

    filtered = [a for a in raw_argv if a != "--background"]
    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        *filtered,
        "--worker-status-file", str(status_path),
        "--lock-fd", str(lock_h.fileno()),
    ]
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    with log_path.open("ab", buffering=0) as out:
        proc = subprocess.Popen(
            cmd, cwd=SUITE_ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            close_fds=True, pass_fds=(lock_h.fileno(),),
        )
    status_path.write_text(
        json.dumps({"status": "running", "pid": proc.pid, "log": str(log_path), "argv": filtered}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    time.sleep(1.0)
    print(f"已启动后台任务 (PID={proc.pid})")
    print(f"实时查看日志: tail -f {log_path}")
    print(f"查看状态: python {Path(__file__).name} --status")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--phase",
        choices=["precheck", "smoke", "round1", "round2", "round3", "round4", "all_val", "freeze_test", "single", "report"],
        default="precheck",
    )
    p.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    p.add_argument("--rna", type=Path, default=DEFAULT_RNA_PATH)
    p.add_argument("--atac", type=Path, default=DEFAULT_ATAC_PATH)
    p.add_argument("--snap-cache-dir", type=Path, default=DEFAULT_SNAP_CACHE_DIR)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--global-embed-key", default="X_peakvi")
    p.add_argument("--rna-source", default=None, help="默认沿用 metadata['rna_target_source']，可显式覆盖为 counts")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--no-amp", action="store_true", help="关闭 BF16 混合精度")
    p.add_argument("--seed", type=int, default=0, help="初筛种子（计划默认 0）")
    p.add_argument("--confirm-seeds", default="0,1,2", help="第四轮确认配对种子列表，逗号分隔")
    p.add_argument("--gold-engine", choices=["snapatac2", "gpu_spearman"], default="snapatac2")
    p.add_argument("--primary-top30-method", choices=["exact_local_deletion", "gpu_pred_cor", "native_cis"], default="exact_local_deletion")
    p.add_argument("--recon-metric", choices=["mae", "smooth_l1", "mse"], default="mae")
    p.add_argument("--batch-key", default=None, help="前置检查批次列名（可选）")
    p.add_argument("--overwrite", action="store_true", help="强制覆盖已完成运行")

    # 分轮覆盖与单组运行参数
    p.add_argument("--d", type=int, default=None, help="single 模式的 d_model，或 round2/3 覆盖 d*")
    p.add_argument("--H", type=int, default=None, help="single 模式的 global_hidden，或 round3 覆盖 H*")
    p.add_argument("--r", type=int, default=None, help="single 模式的 d_gate")
    p.add_argument("--reuse-stage1-ckpt", type=Path, default=None, help="single 模式复用指定 Stage 1 checkpoint")
    p.add_argument("--candidate", default=None, help="round4 手动覆盖最终候选，如 '16,128,16'")
    p.add_argument("--backup-candidate", default=None, help="round4 预备案的一个备选配置，如 '32,128,16'")
    p.add_argument("--interaction-check", action="store_true", help="round4 追加 d=64 + (H*, r*) 交互检查")
    p.add_argument("--confirm-freeze", action="store_true", help="freeze_test 必需开关：显式确认已冻结配置后再开 Test 集")

    # 后台守护与状态
    p.add_argument("--background", action="store_true", help="脱离终端后台运行（仅 Linux）")
    p.add_argument("--status", action="store_true", help="查看后台运行状态")
    p.add_argument("--worker-status-file", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--lock-fd", type=int, default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _build_config_from_args(args) -> DimAblationConfig:
    cfg = DimAblationConfig(
        baseline_dir=args.baseline_dir,
        rna_path=args.rna,
        atac_path=args.atac,
        snap_cache_dir=args.snap_cache_dir,
        output_root=args.output_root,
        global_embed_key=args.global_embed_key,
        rna_source_override=args.rna_source,
        device=args.device,
        use_amp_bf16=not args.no_amp,
        screen_seed=int(args.seed),
        confirm_seeds=tuple(int(x.strip()) for x in args.confirm_seeds.split(",") if x.strip()),
        gold_engine=args.gold_engine,
    )
    cfg.thresholds.primary_top30_method = args.primary_top30_method
    cfg.thresholds.recon_metric_name = args.recon_metric
    return cfg


def execute_phase(args) -> None:
    if args.phase == "smoke":
        run_synthetic_smoke(device_str=args.device)
        return

    cfg = _build_config_from_args(args)
    if args.phase == "report":
        res = build_summary_and_report(cfg.output_root)
        print(f"[Report 完成] {res}", flush=True)
        return

    if args.phase == "precheck":
        run_precheck(
            baseline_dir=cfg.baseline_dir,
            rna_path=cfg.rna_path,
            atac_path=cfg.atac_path,
            output_dir=cfg.output_root,
            global_embed_key=cfg.global_embed_key,
            rna_source_override=cfg.rna_source_override,
            peak_dropout=cfg.peak_dropout,
            batch_key=args.batch_key,
            seed=cfg.screen_seed,
        )
        return

    if args.phase == "single":
        d_val = 64 if args.d is None else int(args.d)
        h_val = 256 if args.H is None else int(args.H)
        r_val = 16 if args.r is None else int(args.r)
        ds = load_ablation_dataset(cfg)
        try:
            peak_bin_map, peak_bins_arr = _load_peak_bin_mapping(cfg.output_root, ds)
            run_single_dim_experiment(
                cfg,
                d_model=d_val,
                global_hidden=h_val,
                d_gate=r_val,
                seed=cfg.screen_seed,
                round_tag="single",
                stage1_ckpt_path=args.reuse_stage1_ckpt,
                shared_data=ds,
                peak_bin_map=peak_bin_map,
                peak_freq_bins_arr=peak_bins_arr,
                overwrite=args.overwrite,
            )
            build_summary_and_report(cfg.output_root)
        finally:
            ds.close()
        return

    if args.phase == "round1":
        run_round1(cfg, overwrite=args.overwrite)
    elif args.phase == "round2":
        run_round2(cfg, d_star_override=args.d, overwrite=args.overwrite)
    elif args.phase == "round3":
        run_round3(cfg, d_star_override=args.d, h_star_override=args.H, overwrite=args.overwrite)
    elif args.phase == "round4":
        cand = parse_dim_triple(args.candidate) if args.candidate else None
        backup = parse_dim_triple(args.backup_candidate) if args.backup_candidate else None
        run_round4_confirm(
            cfg,
            candidate_override=cand,
            backup_candidate=backup,
            run_interaction_check=args.interaction_check,
            overwrite=args.overwrite,
        )
    elif args.phase == "all_val":
        # 全流程验证筛选（一次加载共享 GPU 显存，不触碰 Test 集）
        run_precheck(
            baseline_dir=cfg.baseline_dir,
            rna_path=cfg.rna_path,
            atac_path=cfg.atac_path,
            output_dir=cfg.output_root,
            global_embed_key=cfg.global_embed_key,
            rna_source_override=cfg.rna_source_override,
            peak_dropout=cfg.peak_dropout,
            batch_key=args.batch_key,
            seed=cfg.screen_seed,
        )
        ds = load_ablation_dataset(cfg)
        try:
            run_round1(cfg, shared_data=ds, overwrite=args.overwrite)
            run_round2(cfg, shared_data=ds, overwrite=args.overwrite)
            run_round3(cfg, shared_data=ds, overwrite=args.overwrite)
            backup = parse_dim_triple(args.backup_candidate) if args.backup_candidate else None
            run_round4_confirm(
                cfg,
                backup_candidate=backup,
                run_interaction_check=args.interaction_check,
                shared_data=ds,
                overwrite=args.overwrite,
            )
        finally:
            ds.close()
    elif args.phase == "freeze_test":
        run_freeze_test(cfg, confirm_freeze=args.confirm_freeze, overwrite=args.overwrite)


def main():
    args = parse_args()
    if args.status:
        show_status()
        return
    if args.background:
        launch_background(sys.argv[1:])
        return
    if args.worker_status_file is not None and os.name == "posix":
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        execute_phase(args)
        if args.worker_status_file is not None:
            args.worker_status_file.write_text(
                json.dumps({"status": "completed", "pid": os.getpid(), "finished_at": datetime.now(timezone.utc).isoformat()},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    except Exception as exc:
        if args.worker_status_file is not None:
            args.worker_status_file.write_text(
                json.dumps({"status": "failed", "pid": os.getpid(), "error": f"{type(exc).__name__}: {exc}"},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        raise


if __name__ == "__main__":
    main()
