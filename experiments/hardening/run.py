"""Run one Table 9 in-training random-epoch reference collection experiment."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ARTIFACT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for _path in (SCRIPT_DIR, ARTIFACT_ROOT / "code", ARTIFACT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:
    from .hooks import (
        CachedReferenceReplayHook,
        InTrainingCacheAndDecoyHook,
        select_hit_miss_epochs,
        select_secret_epoch,
        select_sparse_decoy_epochs,
        window_epochs,
    )
except ImportError:
    from hooks import (
        CachedReferenceReplayHook,
        InTrainingCacheAndDecoyHook,
        select_hit_miss_epochs,
        select_secret_epoch,
        select_sparse_decoy_epochs,
        window_epochs,
    )

SCHEMA = "xdm_du_hardening_result_v1"
SCHEDULES = ("none", "all", "window", "two")
DEFAULT_EPOCHS_BY_DATASET = {"CIFAR10": 50, "BM": 40}


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _single_glob_json(directory: Path, pattern: str) -> dict[str, Any]:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"missing {pattern} under {directory}")
    return json.loads(matches[-1].read_text(encoding="utf-8"))


def _extract_stage1_undefended(base_output_dir: Path) -> dict[str, Any]:
    metrics_dir = base_output_dir / "metrics"
    sc = _single_glob_json(metrics_dir, "summary_clean_*.json")
    sp = _single_glob_json(metrics_dir, "summary_poisoned_*.json")
    clean_rep = sc.get("reported") or sc.get("baseline") or {}
    pois_rep = sp.get("reported") or sp.get("baseline") or {}
    return {
        "undefended_clean_acc": float(clean_rep["acc"]),
        "undefended_asr_non_target": float(pois_rep.get("asr_mask", pois_rep["asr"])),
        "undefended_asr_all": float(pois_rep["asr"]),
        "clean_samples": int(clean_rep.get("samples", 0)),
        "poisoned_samples": int(pois_rep.get("samples", 0)),
        "asr_mask_samples": int(pois_rep.get("mask_samples", pois_rep.get("non_target_samples", 0))),
        "target_label": int(sp.get("target_label", 0)),
    }


def _extract_stage2_baseline(stage2_output_dir: Path) -> dict[str, Any]:
    metrics_dir = stage2_output_dir / "metrics"
    sc = _single_glob_json(metrics_dir, "summary_clean_*.json")
    sp = _single_glob_json(metrics_dir, "summary_poisoned_*.json")
    cb = sc.get("baseline") or {}
    pb = sp.get("baseline") or {}
    return {
        "undefended_clean_acc": float(cb["acc"]),
        "undefended_asr_non_target": float(pb.get("asr_mask", pb["asr"])),
        "undefended_asr_all": float(pb["asr"]),
    }


def _extract_cleaning_diagnostics(fit_result: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    rc_path = output_dir / "reference_cleaning.json"
    diag = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.is_file() else {}
    v2 = fit_result.get("v2_diagnostics") or {}
    fused = diag.get("fused") or v2.get("fused_audit") or {}
    branch = diag.get("branch", v2.get("branch"))
    g3 = diag.get("g3", v2.get("g3"))
    n_u = diag.get("n_U", v2.get("n_U"))
    if n_u is not None and int(n_u) < 2:
        g3 = None
    rows_by_class = diag.get("rows_removed_per_class") or v2.get("deleted_rows_per_class") or {}
    rows_removed = int(sum(int(v) for v in rows_by_class.values()))
    if not rows_removed:
        rows_removed = int(diag.get("rows_removed", v2.get("rows_removed", 0)) or 0)
    oracle = diag.get("oracle") or fused.get("oracle") or {}
    poison_recall = oracle.get("poison_recall")
    return {
        "branch": branch,
        "g3": None if g3 is None else float(g3),
        "rows_removed": rows_removed,
        "poison_recall": None if poison_recall is None else float(poison_recall),
    }


def _build_fit_options(
    eval_tag: str,
    source_manifest: Path,
    checkpoint: Path,
    work_dir: Path,
    data_root: Path,
    badvfl_cache_root: Path,
    device: str,
    data_loader_workers: int,
) -> SimpleNamespace:
    fit_dir = work_dir / "stage2" / eval_tag
    return SimpleNamespace(
        source_manifest=source_manifest,
        base_checkpoint=checkpoint,
        output_dir=fit_dir / "output",
        checkpoint_root=fit_dir / "checkpoints",
        badvfl_eval_cache_root=badvfl_cache_root,
        result_json=fit_dir / "result.json",
        run_timestamp=time.strftime("%Y%m%d_%H%M%S", time.gmtime()),
        device=device,
        shap_reference_source="received",
        reference_cleaning="purity_gated_top_d",
        reference_calibration="purity_excluded",
        reference_cleaning_d_min=3.5,
        reference_cleaning_max_fraction=0.5,
        reference_offline_artifact=fit_dir / "offline_reference.npz",
        split_label="hardening",
        data_root=data_root,
        data_loader_workers=int(data_loader_workers),
        per_query_dump=fit_dir / "queries",
    )


def _run_stage2_eval(
    fit_module: Any,
    eval_tag: str,
    base_manifest_path: Path,
    base_checkpoint_path: Path,
    work_dir: Path,
    data_root: Path,
    badvfl_cache_root: Path,
    device: str,
    data_loader_workers: int,
    stage1_undef: dict[str, Any],
    *,
    cached_batches: list[dict[str, Any]] | None = None,
    eval_epoch: int | None = None,
    ref_source_mode: str = "in_training_cached_final_top",
    top_state_dict_override: dict[str, Any] | None = None,
    save_per_query_dir: Path | None = None,
) -> dict[str, Any]:
    options = _build_fit_options(
        eval_tag,
        base_manifest_path,
        base_checkpoint_path,
        work_dir,
        data_root,
        badvfl_cache_root,
        device,
        data_loader_workers,
    )
    original_load = fit_module.train_new_v2.load_patched_train_new
    replay_hook: CachedReferenceReplayHook | None = None

    if cached_batches is not None:
        replay_hook = CachedReferenceReplayHook(
            cached_batches,
            top_state_dict_override=top_state_dict_override,
        )

        def load_wrapped():
            mod = original_load()
            replay_hook.install(mod)
            return mod

        fit_module.train_new_v2.load_patched_train_new = load_wrapped

    t0 = time.perf_counter()
    try:
        fit_result = fit_module.fit(options) or {}
    finally:
        fit_module.train_new_v2.load_patched_train_new = original_load
        if replay_hook is not None:
            replay_hook.restore()
    elapsed = time.perf_counter() - t0

    stage2_base = _extract_stage2_baseline(options.output_dir)
    for k in ("undefended_clean_acc", "undefended_asr_non_target", "undefended_asr_all"):
        if abs(float(stage1_undef[k]) - float(stage2_base[k])) > 1e-4:
            raise RuntimeError(
                f"Stage-1 vs Stage-2 baseline mismatch on {eval_tag} ({k}): "
                f"s1={stage1_undef[k]} vs s2={stage2_base[k]}"
            )

    if save_per_query_dir is not None:
        src_npz = options.per_query_dump / "per_query.npz"
        if src_npz.is_file():
            dst_dir = save_per_query_dir / eval_tag
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_npz, dst_dir / "per_query.npz")

    endpoints = fit_result.get("endpoints") or (fit_result.get("per_query_dump") or {}).get("endpoints") or {}
    diag = _extract_cleaning_diagnostics(fit_result, options.output_dir)
    return {
        "eval_tag": eval_tag,
        "ref_source_mode": ref_source_mode,
        "recorded_epoch": eval_epoch,
        "residual_asr": float(endpoints["residual_asr"]),
        "clean_accuracy": float(endpoints["clean_accuracy"]),
        "clean_fpr": float(endpoints["clean_fpr"]),
        "branch": diag["branch"],
        "g3": diag["g3"],
        "rows_removed": diag["rows_removed"],
        "poison_recall": diag["poison_recall"],
        "replayed_samples": None if replay_hook is None else replay_hook.replayed_samples,
        "replayed_batches": None if replay_hook is None else replay_hook.replayed_batches,
        "replayed_decoys": None if replay_hook is None else replay_hook.replayed_decoys,
        "stage2_seconds": round(elapsed, 2),
    }


def run_hardening(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    source_manifest_path = args.source_manifest.resolve()
    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root.resolve()
    badvfl_cache_root = (
        args.badvfl_eval_cache_root.resolve()
        if args.badvfl_eval_cache_root is not None
        else (out_dir / "cache" / "badvfl")
    )

    dataset = str(manifest.get("dataset", "CIFAR10")).upper()
    attack = str(manifest.get("attack", "")).upper()
    if attack not in {"TIFS", "VILLIAN"}:
        raise ValueError(f"Table 9 hardening supports TIFS and VILLIAN, got {attack!r}")
    parties = int(manifest.get("parties", 8))
    seed = int(manifest["seed"]) if args.seed is None else int(args.seed)
    total_epochs = (
        int(args.epochs)
        if args.epochs is not None
        else int(manifest.get("epochs") or DEFAULT_EPOCHS_BY_DATASET.get(dataset, 50))
    )
    window = int(args.window)
    win_epochs = window_epochs(total_epochs, window=window)
    secret_epoch = select_secret_epoch(seed, dataset, attack, total_epochs, window=window)

    schedule = str(args.schedule)
    decoy_rho = 0.0 if schedule == "none" else float(args.decoy_rho)
    if args.decoy_variant:
        decoy_variant = str(args.decoy_variant)
    elif schedule == "none" or abs(decoy_rho - 0.01) < 1e-12:
        decoy_variant = f"retrain_{attack.lower()}_a3_decoy0p01_resample"
    else:
        rho_tag = f"{decoy_rho:g}".replace(".", "p")
        decoy_variant = f"a3_decoy{rho_tag}_resample"
    hit_epoch: int | None = None
    miss_epoch: int | None = None

    if schedule == "none":
        cache_epochs = sorted({secret_epoch, total_epochs - 1}) if args.include_diagnostics else [secret_epoch]
        snap_epoch = secret_epoch if args.include_diagnostics else None
        eval_plan = ["random_epoch", "post_training"]
        if args.include_diagnostics:
            eval_plan.extend(["diag_epoch_last", "diag_top_snapshot"])
        explicit_decoys: list[int] = []
    elif schedule == "all":
        cache_epochs = [secret_epoch]
        snap_epoch = None
        eval_plan = ["random_epoch"]
        explicit_decoys = []
    elif schedule == "window":
        cache_epochs = [secret_epoch]
        snap_epoch = None
        eval_plan = ["random_epoch"]
        explicit_decoys = list(win_epochs)
    elif schedule == "two":
        explicit_decoys = select_sparse_decoy_epochs(seed, dataset, attack, total_epochs, window=window, count=2)
        hit_epoch, miss_epoch = select_hit_miss_epochs(seed, dataset, attack, win_epochs, explicit_decoys)
        cache_epochs = list(win_epochs)
        snap_epoch = None
        eval_plan = ["hit", "miss"]
    else:
        raise ValueError(f"unsupported schedule: {schedule}")

    os.environ["VFL_DATA_ROOT"] = str(data_root)
    os.environ["VFL_DATALOADER_WORKERS"] = str(int(args.data_loader_workers))

    fit_module = importlib.import_module("tools.fit_shared_base_v2")
    tn = fit_module.train_new_v2.load_patched_train_new()
    manifest_config = importlib.import_module("manifest_config")

    use_temp_dir = not bool(args.keep_checkpoints)
    temp_ctx = tempfile.TemporaryDirectory(prefix="xdm-du-hardening-") if use_temp_dir else None
    work_dir = Path(temp_ctx.name) if temp_ctx is not None else (out_dir / "work")
    work_dir.mkdir(parents=True, exist_ok=True)
    save_pq_dir = (out_dir / "per_query") if args.save_per_query else None

    try:
        base_args = manifest_config._args_from_manifest(manifest)
        base_args.D = dataset
        base_args.P = parties
        base_args.AM = attack
        base_args.AN = 1
        base_args.epochs = total_epochs
        base_args.seed = seed
        base_args.DM = "NONE"
        base_args.protocol = "legacy_full"
        base_args.device = torch.device(args.device)
        base_args.output_root = str(work_dir / "stage1_base")
        base_args.checkpoint_root = str(work_dir / "stage1_checkpoints")
        base_args.run_name = f"hardening_{schedule}_{dataset.lower()}_{attack.lower()}_p{parties}_seed{seed}_base"
        base_args.run_timestamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        base_args.run_suffix = None
        base_args.base_run_dir = None
        base_args.base_checkpoint_path = None
        base_args.shared_base_strict = False
        base_args.checkpoint_save_policy = "all"
        base_args.start_poison_epoch = int(tn.Attack.get_start_poison_epoch(base_args))
        base_args.skip_shapley_distribution_plots = True
        base_args.train_time_shapley_repair = False
        base_args.adaptive_attack_mode = "none"
        base_args.badvfl_eval_cache_root = str(badvfl_cache_root)
        base_args.data_root = str(data_root)
        base_args.data_loader_workers = int(args.data_loader_workers)
        base_args.batch_size = tn.return_batch_size(base_args)
        tn.check_poison_ratio(base_args)
        tn._set_global_seed(base_args.seed)
        base_output_dir = work_dir / "stage1_base" / "output"
        tn._attach_existing_output_dirs(base_args, str(base_output_dir))
        base_args.run_suffix = tn.Defense.get_run_suffix(base_args)
        base_args.checkpoint_dir = str(work_dir / "stage1_checkpoints" / "stage1")
        os.makedirs(base_args.checkpoint_dir, exist_ok=True)

        if schedule == "all":
            resolved_decoy_epochs = list(range(int(base_args.start_poison_epoch), total_epochs))
        else:
            resolved_decoy_epochs = explicit_decoys

        if min(win_epochs) < int(base_args.start_poison_epoch):
            raise RuntimeError(
                f"window {win_epochs} starts before start_poison_epoch={base_args.start_poison_epoch}"
            )

        hook = InTrainingCacheAndDecoyHook(
            seed=seed,
            cache_epochs=cache_epochs,
            decoy_epochs=resolved_decoy_epochs,
            decoy_rho=decoy_rho,
            decoy_variant=decoy_variant,
            snapshot_top_epoch=snap_epoch,
        )
        hook.install(tn)

        t0 = time.perf_counter()
        try:
            tn._run_legacy_pipeline(base_args)
        finally:
            hook.restore()
        stage1_seconds = time.perf_counter() - t0

        base_manifest_path = base_output_dir / "run_manifest.json"
        base_checkpoint_path = (
            Path(base_args.checkpoint_path) if getattr(base_args, "checkpoint_path", None) else None
        )
        if not base_manifest_path.is_file() or base_checkpoint_path is None or not base_checkpoint_path.is_file():
            raise RuntimeError("Stage 1 training did not write manifest/checkpoint")
        if sorted(hook.decoy_epochs_applied) != sorted(resolved_decoy_epochs):
            raise RuntimeError(
                f"decoy_epochs_applied mismatch: applied={sorted(hook.decoy_epochs_applied)} "
                f"vs expected={sorted(resolved_decoy_epochs)}"
            )

        stage1_undef = _extract_stage1_undefended(base_output_dir)

        evaluations: dict[str, Any] = {}
        for eval_name in eval_plan:
            if eval_name == "random_epoch":
                evaluations[eval_name] = _run_stage2_eval(
                    fit_module,
                    eval_name,
                    base_manifest_path,
                    base_checkpoint_path,
                    work_dir,
                    data_root,
                    badvfl_cache_root,
                    args.device,
                    args.data_loader_workers,
                    stage1_undef,
                    cached_batches=hook.cached_epochs[secret_epoch],
                    eval_epoch=secret_epoch,
                    ref_source_mode="in_training_cached_final_top",
                    save_per_query_dir=save_pq_dir,
                )
            elif eval_name == "post_training":
                evaluations[eval_name] = _run_stage2_eval(
                    fit_module,
                    eval_name,
                    base_manifest_path,
                    base_checkpoint_path,
                    work_dir,
                    data_root,
                    badvfl_cache_root,
                    args.device,
                    args.data_loader_workers,
                    stage1_undef,
                    cached_batches=None,
                    eval_epoch=total_epochs - 1,
                    ref_source_mode="post_training_no_grad",
                    save_per_query_dir=save_pq_dir,
                )
            elif eval_name == "diag_epoch_last":
                e_last = total_epochs - 1
                evaluations[eval_name] = _run_stage2_eval(
                    fit_module,
                    eval_name,
                    base_manifest_path,
                    base_checkpoint_path,
                    work_dir,
                    data_root,
                    badvfl_cache_root,
                    args.device,
                    args.data_loader_workers,
                    stage1_undef,
                    cached_batches=hook.cached_epochs[e_last],
                    eval_epoch=e_last,
                    ref_source_mode="in_training_cached_epoch_last_diag",
                    save_per_query_dir=save_pq_dir,
                )
            elif eval_name == "diag_top_snapshot":
                evaluations[eval_name] = _run_stage2_eval(
                    fit_module,
                    eval_name,
                    base_manifest_path,
                    base_checkpoint_path,
                    work_dir,
                    data_root,
                    badvfl_cache_root,
                    args.device,
                    args.data_loader_workers,
                    stage1_undef,
                    cached_batches=hook.cached_epochs[secret_epoch],
                    eval_epoch=secret_epoch,
                    ref_source_mode="in_training_cached_top_snapshot_diag",
                    top_state_dict_override=hook.top_snapshots[secret_epoch],
                    save_per_query_dir=save_pq_dir,
                )
            elif eval_name == "hit":
                assert hit_epoch is not None
                evaluations[eval_name] = _run_stage2_eval(
                    fit_module,
                    eval_name,
                    base_manifest_path,
                    base_checkpoint_path,
                    work_dir,
                    data_root,
                    badvfl_cache_root,
                    args.device,
                    args.data_loader_workers,
                    stage1_undef,
                    cached_batches=hook.cached_epochs[hit_epoch],
                    eval_epoch=hit_epoch,
                    ref_source_mode="in_training_cached_sparse_hit",
                    save_per_query_dir=save_pq_dir,
                )
            elif eval_name == "miss":
                assert miss_epoch is not None
                evaluations[eval_name] = _run_stage2_eval(
                    fit_module,
                    eval_name,
                    base_manifest_path,
                    base_checkpoint_path,
                    work_dir,
                    data_root,
                    badvfl_cache_root,
                    args.device,
                    args.data_loader_workers,
                    stage1_undef,
                    cached_batches=hook.cached_epochs[miss_epoch],
                    eval_epoch=miss_epoch,
                    ref_source_mode="in_training_cached_sparse_miss",
                    save_per_query_dir=save_pq_dir,
                )
            else:
                raise ValueError(f"unknown eval_name: {eval_name}")

        expected_two = None
        if schedule == "two":
            p_hit = len(resolved_decoy_epochs) / float(len(win_epochs))
            ev_hit = evaluations["hit"]
            ev_miss = evaluations["miss"]
            expected_two = {
                "p_hit": p_hit,
                "expected_residual_asr": p_hit * ev_hit["residual_asr"] + (1.0 - p_hit) * ev_miss["residual_asr"],
                "expected_clean_accuracy": (
                    p_hit * ev_hit["clean_accuracy"] + (1.0 - p_hit) * ev_miss["clean_accuracy"]
                ),
                "expected_clean_fpr": p_hit * ev_hit["clean_fpr"] + (1.0 - p_hit) * ev_miss["clean_fpr"],
            }

        record = {
            "schema": SCHEMA,
            "schedule": schedule,
            "dataset": dataset,
            "attack": attack,
            "parties": parties,
            "seed": seed,
            "total_epochs": total_epochs,
            "start_poison_epoch": int(base_args.start_poison_epoch),
            "window_epochs": win_epochs,
            "recorded_epoch": secret_epoch,
            "hit_epoch": hit_epoch,
            "miss_epoch": miss_epoch,
            "decoy_epochs": resolved_decoy_epochs,
            "decoy_rho": decoy_rho,
            "decoy_variant": decoy_variant,
            "hook_audit": {
                "true_epochs_completed": int(hook.true_epoch),
                "skipped_non_training_loader_passes": int(hook.skipped_non_training_loader_passes),
                "cached_epoch_stats": {str(k): v for k, v in sorted(hook.epoch_stats.items())},
            },
            "stage1_undefended": stage1_undef,
            "stage1_seconds": round(stage1_seconds, 2),
            "evaluations": evaluations,
            **({"expected_sparse": expected_two} if expected_two is not None else {}),
        }
        _json_write(out_dir / "result.json", record)
        return record
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True, help="Base DM=NONE run_manifest.json")
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for result.json")
    parser.add_argument("--schedule", choices=SCHEDULES, required=True, help="Decoy schedule (none, all, window, two)")
    parser.add_argument("--device", default="cuda", help="PyTorch device (e.g., cuda or cpu)")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs (defaults to manifest)")
    parser.add_argument("--window", type=int, default=10, help="Late recording window length (default: 10)")
    parser.add_argument("--decoy-rho", type=float, default=0.01, help="Per-epoch decoy fraction (default: 0.01; sparse runs use 0.0005 or 0.001)")
    parser.add_argument("--decoy-variant", type=str, default=None, help="Optional RNG variant tag override for decoy resampling")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override (defaults to manifest)")
    parser.add_argument("--data-loader-workers", type=int, default=0, help="DataLoader worker count")
    parser.add_argument("--badvfl-eval-cache-root", type=Path, default=None, help="Optional cache directory")
    parser.add_argument("--include-diagnostics", action="store_true", help="Also run epoch-last/top-snapshot diagnostics for schedule=none")
    parser.add_argument("--save-per-query", action="store_true", help="Copy per_query.npz files into output-dir/per_query")
    parser.add_argument("--keep-checkpoints", action="store_true", help="Retain temporary stage1/stage2 work files")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    record = run_hardening(args)
    print(json.dumps({
        "schedule": record["schedule"],
        "dataset": record["dataset"],
        "attack": record["attack"],
        "seed": record["seed"],
        "recorded_epoch": record["recorded_epoch"],
        "evaluations": {
            k: {
                "residual_asr": v["residual_asr"],
                "clean_accuracy": v["clean_accuracy"],
                "clean_fpr": v["clean_fpr"],
                "branch": v["branch"],
            }
            for k, v in record["evaluations"].items()
        },
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
