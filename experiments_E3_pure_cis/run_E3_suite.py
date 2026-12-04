#!/usr/bin/env python
"""E3 纯顺式 GPU 全常驻稀疏加速套件入口（支持 E3a / E3b / E3c 一键串行共享显存运行与 --background 后台守护）。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import types

import pandas as pd
import torch

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

import common_e3 as ce3
from e3_model import SparseGPUDataset
from e3_trainer import run_e3_variant


DEFAULT_BASELINE_DIR = Path("/cloud/cloud-ssd1/A2R/A2R_peak_gene/runs/run_003")
DEFAULT_RNA_PATH = Path("/cloud/cloud-ssd1/data/rna_scvi_8batch_corrected.h5ad")
DEFAULT_ATAC_PATH = Path("/cloud/cloud-ssd1/data/atac_peakvi_processed.h5ad")
DEFAULT_SNAP_CACHE_DIR = Path("/cloud/cloud-ssd1/A2R/experiments_E_peak_boost/shared_snap_cache")
QUEUE_ROOT = SUITE_ROOT / "background_runs"


def make_variant_config(variant_key: str, *, baseline_dir: Path, rna_path: Path, atac_path: Path,
                        output_root: Path, snap_cache_dir: Path, device: str):
    """构建 E3a / E3b / E3c 配置，三者均 100% 零 SnapATAC2 训练标签与选模。"""
    base = dict(
        BASELINE_DIR=Path(baseline_dir),
        RNA_PATH=Path(rna_path),
        ATAC_PATH=Path(atac_path),
        OUTPUT_ROOT=Path(output_root) / variant_key,
        SNAP_CACHE_DIR=Path(snap_cache_dir),
        DEVICE=device,
        USE_AMP_BF16=True,
        SEED=42,
        # 硬件资源满载参数（利用 24GB 4090 + 64GB RAM）
        BATCH_SIZE=1024,
        EVAL_BATCH_SIZE=2048,
        VAR_EPS=1e-3,
        # 模型架构参数
        D_MODEL=64,
        GLOBAL_HIDDEN=256,
        D_GATE=16,
        GLOBAL_DROPOUT=0.25,
        CONTEXT_GATE_SCALE=0.5,
        INIT_DIST_SCALE=0.05,
        INIT_PROMOTER_SCALE=0.05,
        # Stage 1（Pure-Cis + 高比例 Peak Dropout + 基因秩对齐损失）
        STAGE1_EPOCHS=35,
        STAGE1_LR=4e-3,
        STAGE1_SEL_START=10,
        PEAK_DROPOUT=0.70,
        CIS_EDGE_L1=2e-4,
        CIS_EDGE_L2=2e-2,
        STAGE1_GENE_CORR_W=0.5,
        STAGE1_CELL_CORR_W=0.1,
        STAGE1_RANK_MSE_W=0.6,
        STAGE1_RANK_CORR_W=1.0,
        # Stage 2（冻结基础 Cis + 高速 Global 残差）
        STAGE2_EPOCHS=0,
        STAGE2_LR=2e-3,
        STAGE2_WD=1e-4,
        STAGE2_GENE_CORR_W=0.3,
        STAGE2_CELL_CORR_W=0.2,
        STAGE2_VAR_W=0.05,
        USE_CONTEXT_GATE=False,
        GATE_L2=1e-2,
        # 评测参数
        VAL_EVERY=2,
        TOP_K=30,
        ABS_RHO_THRESHOLD=0.10,
        BOOTSTRAP_REPEATS=1000,
    )
    if variant_key == "E3a":
        base["VARIANT"] = "E3a_pure_cis_dropout"
        base["STAGE1_EPOCHS"] = 35
        base["STAGE2_EPOCHS"] = 0
        base["USE_CONTEXT_GATE"] = False
    elif variant_key == "E3b":
        base["VARIANT"] = "E3b_cis_first_two_stage"
        base["STAGE1_EPOCHS"] = 30
        base["STAGE2_EPOCHS"] = 30
        base["USE_CONTEXT_GATE"] = False
    elif variant_key == "E3c":
        base["VARIANT"] = "E3c_context_gated_cis"
        base["STAGE1_EPOCHS"] = 30
        base["STAGE2_EPOCHS"] = 30
        base["USE_CONTEXT_GATE"] = True
    else:
        raise ValueError(f"未知实验变体: {variant_key}")

    cfg = types.SimpleNamespace(**base)
    cfg.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    return cfg


def write_suite_summary(suite_out: Path, results: list[dict]):
    """汇总 E3a / E3b / E3c 与此前基线的同口径对比总表与推理加速统计。"""
    rows = []
    for res in results:
        for ev in res["summary"]["test_evaluation"]:
            if ev["method"].startswith("real_rna_cross_split"):
                continue
            rows.append({
                "variant": res["key"],
                "method": ev["method"],
                "infer_seconds": ev.get("infer_seconds"),
                "ref_micro_precision": ev.get("ref_micro_precision"),
                "ref_macro_precision": ev.get("ref_macro_precision"),
                "top_macro_precision": ev.get("top_macro_precision"),
                "full_spearman_mean": ev.get("full_spearman_mean"),
                "ndcg_at_k_mean": ev.get("ndcg_at_k_mean"),
                "sign_agreement_macro": ev.get("sign_agreement_macro"),
                "test_gene_pearson": res["summary"]["test_reconstruction"]["mean_gene_pearson"],
                "test_gene_spearman": res["summary"]["test_reconstruction"]["mean_gene_spearman"],
                "total_train_seconds": res["summary"]["timings"]["total_train_and_eval_seconds"],
                "snapatac2_seconds": res["summary"]["timings"].get("snapatac2_test_elapsed_seconds"),
            })
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(suite_out / "E3_suite_comparison.csv", index=False)

    lines = [
        "# E3 纯净零 SnapATAC2 标签加速实验总报告",
        "",
        "> 所有 E3 模型在**训练、损失函数、选模早停阶段均 100% 不使用任何 SnapATAC2 分数**；SnapATAC2 仅作最终 Test 集独立评价基准。",
        "",
        "## 关键历史参考基线（已验证实测，test 集 8,893 cells / 1,878 基因）",
        "- `run_003 (local_effect)`: Ref Micro P@K = **48.65%**, Ref Macro = **40.31%**, Top-30 = **59.25%**",
        "- `E1_additive_pure (exact_local_deletion)`: Ref Micro P@K = **65.89%**, Ref Macro = **60.44%**, Top-30 = **65.85%**, Test Gene Pearson = **0.6997**（单次训练约 3.2 小时）",
        "- `Track 1 (run_003 pred_cor_score)`: Ref Micro P@K = **78.26%**, Ref Macro = **72.20%**, Top-30 = **73.58%**",
        "- `统计天花板 (real_rna val->test)`: Ref Micro P@K = **86.18%**, Ref Macro = **82.66%**, SnapATAC2 单次评测耗时约 85–90s",
        "",
        "## 本轮 E3 实验实测结果（含推理速度与训练耗时）",
        "",
        "| 方法 | 训练总耗时(s) | 推理耗时(s) | Ref Micro P@K | Ref Macro P@K | Top-30 Macro | 全排序 Spearman | NDCG@30 | 方向一致率 | Test Gene r |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comp_df.iterrows():
        tr_s = f"{r['total_train_seconds']:.1f}"
        in_s = f"{r['infer_seconds']:.2f}" if pd.notna(r["infer_seconds"]) else "-"
        rm = f"{r['ref_micro_precision']*100:.2f}%" if pd.notna(r["ref_micro_precision"]) else "-"
        rM = f"{r['ref_macro_precision']*100:.2f}%" if pd.notna(r["ref_macro_precision"]) else "-"
        tM = f"{r['top_macro_precision']*100:.2f}%" if pd.notna(r["top_macro_precision"]) else "-"
        sp = f"{r['full_spearman_mean']:.4f}" if pd.notna(r["full_spearman_mean"]) else "-"
        nd = f"{r['ndcg_at_k_mean']:.4f}" if pd.notna(r["ndcg_at_k_mean"]) else "-"
        sg = f"{r['sign_agreement_macro']*100:.2f}%" if pd.notna(r["sign_agreement_macro"]) else "-"
        gp = f"{r['test_gene_pearson']:.4f}"
        lines.append(f"| {r['method']} | {tr_s} | {in_s} | {rm} | {rM} | {tM} | {sp} | {nd} | {sg} | {gp} |")

    (suite_out / "E3_suite_report.md").write_text("\n".join(lines), encoding="utf-8")
    ce3.save_json({"runs": [{"key": r["key"], "run_dir": str(r["run_dir"]), "timings": r["summary"]["timings"]} for r in results]},
                  suite_out / "E3_suite_summary.json")


def run_suite_foreground(args):
    ce3.assert_debug_enabled()
    keys = ["E3a", "E3b", "E3c"] if args.only == "all" else [x.strip() for x in args.only.split(",") if x.strip()]
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"[E3 Suite] 设备={device}, 执行列表={keys}, GPU常驻稀疏加速=True", flush=True)

    suite_out = SUITE_ROOT / "runs"
    suite_out.mkdir(parents=True, exist_ok=True)

    shared_data = SparseGPUDataset(
        args.baseline_dir, args.rna, args.atac,
        device=device, snap_cache_dir=args.snap_cache_dir, var_eps=1e-3,
    )
    results = []
    try:
        for k in keys:
            cfg = make_variant_config(
                k, baseline_dir=args.baseline_dir, rna_path=args.rna, atac_path=args.atac,
                output_root=suite_out, snap_cache_dir=args.snap_cache_dir, device=str(device),
            )
            print(f"\n========== 开始执行 {cfg.VARIANT} ==========", flush=True)
            run_dir, summary = run_e3_variant(cfg, shared_data=shared_data)
            results.append({"key": k, "run_dir": run_dir, "summary": summary})
        write_suite_summary(suite_out, results)
        print(f"\n[E3 Suite 全部完成] 总对比报告已保存至: {suite_out / 'E3_suite_report.md'}", flush=True)
    finally:
        shared_data.close()


def show_status():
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
        with (QUEUE_ROOT / ".queue.lock").open("a+") as h:
            try:
                fcntl.flock(h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("后台进程仍持有运行锁（正在运行）。")
            else:
                print("当前没有运行中的后台进程。")


def launch_background(args):
    if os.name != "posix":
        raise RuntimeError("--background 后台守护模式仅支持远程 Linux GPU 服务器。")
    import fcntl

    QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
    lock_h = (QUEUE_ROOT / ".queue.lock").open("a+")
    try:
        fcntl.flock(lock_h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("已有 E3 后台任务正在运行，请先执行 --status 查看。")

    folder = QUEUE_ROOT / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    folder.mkdir(parents=True, exist_ok=False)
    (QUEUE_ROOT / "latest_queue.txt").write_text(str(folder), encoding="utf-8")
    log_path = folder / "suite.log"
    status_path = folder / "status.json"
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"

    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--only", args.only,
        "--device", args.device,
        "--baseline-dir", str(args.baseline_dir),
        "--rna", str(args.rna),
        "--atac", str(args.atac),
        "--snap-cache-dir", str(args.snap_cache_dir),
        "--worker-status-file", str(status_path),
        "--lock-fd", str(lock_h.fileno()),
    ]
    with log_path.open("ab", buffering=0) as out:
        proc = subprocess.Popen(
            cmd, cwd=SUITE_ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            close_fds=True, pass_fds=(lock_h.fileno(),),
        )
    status_path.write_text(
        json.dumps({"status": "running", "pid": proc.pid, "log": str(log_path), "only": args.only}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    time.sleep(1.0)
    print(f"已启动 E3 后台全量任务 (PID={proc.pid})")
    print(f"实时查看日志: tail -f {log_path}")
    print(f"查看运行状态: python {Path(__file__).name} --status")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", default="all", help="all 或逗号分隔的 E3a,E3b,E3c")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    p.add_argument("--rna", type=Path, default=DEFAULT_RNA_PATH)
    p.add_argument("--atac", type=Path, default=DEFAULT_ATAC_PATH)
    p.add_argument("--snap-cache-dir", type=Path, default=DEFAULT_SNAP_CACHE_DIR)
    p.add_argument("--background", action="store_true", help="脱离终端后台运行")
    p.add_argument("--status", action="store_true", help="查看后台运行状态")
    p.add_argument("--worker-status-file", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--lock-fd", type=int, default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main():
    args = parse_args()
    if args.status:
        show_status()
        return
    if args.background:
        launch_background(args)
        return
    if args.worker_status_file is not None and os.name == "posix":
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        run_suite_foreground(args)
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
