"""Run one Table 5 adaptive reference-cleaning arm (Layer 1 or Layer 2)."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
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
    from .manipulations import (
        ReferenceInterception,
        TrainingInterception,
        evaluate_tifs_with_test_noise,
    )
except ImportError:
    from manipulations import (
        ReferenceInterception,
        TrainingInterception,
        evaluate_tifs_with_test_noise,
    )

SCHEMA = "xdm_du_adaptive_result_v1"

BASE_V2 = {
    "reference_source": "received",
    "cleaning": "purity_gated_top_d",
    "calibration": "purity_excluded",
}

NAMED_LAYER1_VARIANTS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "B0_uncleaned": (
        "B0_uncleaned",
        "baseline",
        {"reference_source": "received", "cleaning": "none", "calibration": "kept"},
    ),
    "b0_uncleaned": (
        "B0_uncleaned",
        "baseline",
        {"reference_source": "received", "cleaning": "none", "calibration": "kept"},
    ),
    "B1_standard": ("B1_standard", "baseline", dict(BASE_V2)),
    "b1_standard": ("B1_standard", "baseline", dict(BASE_V2)),
    "B1_standard_v2": ("B1_standard_v2", "baseline", dict(BASE_V2)),
    "B2_oracle_clean": (
        "B2_oracle_clean",
        "baseline",
        {"reference_source": "clean_snapshot", "cleaning": "none", "calibration": "kept"},
    ),
    "b2_oracle_clean": (
        "B2_oracle_clean",
        "baseline",
        {"reference_source": "clean_snapshot", "cleaning": "none", "calibration": "kept"},
    ),
    "a1_sigma0p0001": ("a1_sigma0p0001", "A1", BASE_V2 | {"sigma": 1e-4}),
    "a1_sigma0p01": ("a1_sigma0p01", "A1", BASE_V2 | {"sigma": 1e-2}),
    "a1_sigma0p05": ("a1_sigma0p05", "A1", BASE_V2 | {"sigma": 0.05}),
    "a1_sigma0p1": ("a1_sigma0p1", "A1", BASE_V2 | {"sigma": 0.10}),
    "a2_lambda0p0": ("a2_lambda0p0", "A2", BASE_V2 | {"lambda": 0.0}),
    "a2_lambda0p25": ("a2_lambda0p25", "A2", BASE_V2 | {"lambda": 0.25}),
    "a2_lambda0p5": ("a2_lambda0p5", "A2", BASE_V2 | {"lambda": 0.50}),
    "a2_lambda0p75": ("a2_lambda0p75", "A2", BASE_V2 | {"lambda": 0.75}),
    "a2_lambdauniform_0_1": ("a2_lambdauniform_0_1", "A2", BASE_V2 | {"lambda": "uniform_0_1"}),
    "a3_rho0p0005": ("a3_rho0p0005", "A3", BASE_V2 | {"rho": 0.0005}),
    "a3_rho0p001": ("a3_rho0p001", "A3", BASE_V2 | {"rho": 0.001}),
    "a3_rho0p002": ("a3_rho0p002", "A3", BASE_V2 | {"rho": 0.002}),
    "a3_rho0p005": ("a3_rho0p005", "A3", BASE_V2 | {"rho": 0.005}),
    "a3_rho0p01": ("a3_rho0p01", "A3", BASE_V2 | {"rho": 0.01}),
    "a3_rho0p02": ("a3_rho0p02", "A3", BASE_V2 | {"rho": 0.02}),
    "a3_rho0p05": ("a3_rho0p05", "A3", BASE_V2 | {"rho": 0.05}),
}

NAMED_LAYER2_VARIANTS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "retrain_tifs_a1_sigma0p05": ("TIFS", "A1", {"sigma": 0.05, "test_noise": [False, True]}),
    "retrain_villian_a3_decoy0p01_resample": ("VILLIAN", "A3", {"rho": 0.01, "resample_each_epoch": True}),
    "retrain_tifs_a3_decoy0p01_resample": ("TIFS", "A3", {"rho": 0.01, "resample_each_epoch": True}),
}


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def resolve_variant_spec(
    variant: str,
    attack: str,
    *,
    sigma: float | None = None,
    lambda_val: str | None = None,
    rho: float | None = None,
    decoy_class: int | None = None,
    mass: str | None = None,
) -> dict[str, Any]:
    """Resolve CLI variant name and parameters to canonical layer, family, RNG tag, and params."""
    attack_u = str(attack).upper()
    if variant in NAMED_LAYER2_VARIANTS:
        expected_atk, family, params = NAMED_LAYER2_VARIANTS[variant]
        if attack_u and attack_u != expected_atk:
            raise ValueError(f"Layer 2 variant {variant} requires attack={expected_atk}, got {attack_u}")
        return {
            "layer": 2,
            "variant": variant,
            "family": family,
            "params": dict(params),
            "baseline": False,
        }
    if variant in NAMED_LAYER1_VARIANTS:
        canonical, family, params = NAMED_LAYER1_VARIANTS[variant]
        if family == "A1" and attack_u != "TIFS":
            raise ValueError(f"A1 variant {canonical} only applies to TIFS, got {attack_u}")
        return {
            "layer": 1,
            "variant": canonical,
            "family": family,
            "params": dict(params),
            "baseline": family == "baseline",
        }
    if variant == "a4_decoy1" or variant.lower() == "a4":
        dc = 1 if decoy_class is None else int(decoy_class)
        if mass is None:
            resolved_mass: str | float = "auto" if attack_u == "TIFS" else 0.05
        elif str(mass).lower() == "auto":
            resolved_mass = "auto"
        else:
            resolved_mass = float(mass)
        canonical = "a4_decoy1" if dc == 1 else f"a4_decoy{dc}"
        return {
            "layer": 1,
            "variant": canonical,
            "family": "A4",
            "params": BASE_V2 | {"decoy_class": dc, "mass": resolved_mass},
            "baseline": False,
        }
    if variant.lower() == "a1":
        if sigma is None:
            raise ValueError("--variant a1 requires --sigma")
        if attack_u != "TIFS":
            raise ValueError(f"A1 only applies to TIFS, got {attack_u}")
        s = float(sigma)
        canonical = f"a1_sigma{str(s).replace('.', 'p').replace('-', 'm')}"
        return {
            "layer": 1,
            "variant": canonical,
            "family": "A1",
            "params": BASE_V2 | {"sigma": s},
            "baseline": False,
        }
    if variant.lower() == "a2":
        if lambda_val is None:
            raise ValueError("--variant a2 requires --lambda-val")
        val: str | float = "uniform_0_1" if str(lambda_val) == "uniform_0_1" else float(lambda_val)
        canonical = f"a2_lambda{str(val).replace('.', 'p')}"
        return {
            "layer": 1,
            "variant": canonical,
            "family": "A2",
            "params": BASE_V2 | {"lambda": val},
            "baseline": False,
        }
    if variant.lower() == "a3":
        if rho is None:
            raise ValueError("--variant a3 requires --rho")
        r = float(rho)
        canonical = f"a3_rho{str(r).replace('.', 'p')}"
        return {
            "layer": 1,
            "variant": canonical,
            "family": "A3",
            "params": BASE_V2 | {"rho": r},
            "baseline": False,
        }
    raise ValueError(f"unsupported adaptive variant: {variant!r}")


def _diagnostics(result: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    path = output_dir / "reference_cleaning.json"
    diag = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    v2 = result.get("v2_diagnostics") or {}
    fused = diag.get("fused") or v2.get("fused_audit") or {}
    branch = diag.get("branch", v2.get("branch"))
    selected = diag.get("selected_cell") or v2.get("selected_cell")
    if not selected:
        if branch == "B3_pass":
            selected = next(
                (cell for cell in (diag.get("cells") or []) if cell.get("selected_top_cell")),
                None,
            ) or {}
        elif branch == "B1":
            selected = fused.get("chosen_cell") or {}
        else:
            selected = {}
    g3 = diag.get("g3", v2.get("g3"))
    n_u = diag.get("n_U", v2.get("n_U"))
    if n_u is not None and int(n_u) < 2:
        g3 = None
    rows_by_class = diag.get("rows_removed_per_class") or v2.get("deleted_rows_per_class") or {}
    rows_removed = int(sum(int(value) for value in rows_by_class.values()))
    if not rows_removed:
        rows_removed = int(v2.get("deleted_row_count", 0) or 0)

    oracle_all = diag.get("oracle_all_classes") or {}
    oracle_target = diag.get("oracle_target_class") or {}
    poison_total = int(oracle_all.get("poisoned_total", oracle_target.get("poisoned_total", 0)) or 0)
    removed_poison = int(oracle_all.get("removed_poisoned", oracle_target.get("removed_poisoned", 0)) or 0)
    poison_recall = removed_poison / poison_total if poison_total else 0.0

    total_reference = 0
    cells = fused.get("s1x_cells") or []
    class_sizes: dict[int, int] = {}
    for cell in cells:
        class_sizes.setdefault(int(cell["class"]), int(cell["n"]))
    if class_sizes:
        total_reference = sum(class_sizes.values())
    elif diag.get("cells"):
        for cell in diag["cells"]:
            if "class" in cell and "n" in cell:
                class_sizes.setdefault(int(cell["class"]), int(cell["n"]))
        total_reference = sum(class_sizes.values())
    clean_total = max(0, total_reference - poison_total)
    clean_removed = max(0, rows_removed - removed_poison)
    false_deletion_rate = clean_removed / clean_total if clean_total else 0.0
    return {
        "branch": branch,
        "selected_cell": (
            {"class": int(selected["class"]), "party": int(selected["party"])}
            if selected and selected.get("class") is not None and selected.get("party") is not None
            else None
        ),
        "g3": None if g3 is None else float(g3),
        "g3_applicable": g3 is not None and (n_u is None or int(n_u) >= 2),
        "n_U": None if n_u is None else int(n_u),
        "rows_removed": rows_removed,
        "poison_recall": float(poison_recall),
        "clean_false_deletion_rate": float(false_deletion_rate),
    }


def _fit_options(
    spec: dict[str, Any],
    source_manifest: Path,
    base_checkpoint: Path,
    out_dir: Path,
    data_root: Path,
    badvfl_cache_root: Path,
    device: str,
    data_loader_workers: int,
) -> SimpleNamespace:
    is_adaptive = spec["family"] in {"A1", "A2", "A3", "A4"}
    default_cleaning = "purity_gated_top_d" if is_adaptive else "none"
    default_calibration = "purity_excluded" if is_adaptive else "kept"
    return SimpleNamespace(
        source_manifest=source_manifest,
        base_checkpoint=base_checkpoint,
        output_dir=out_dir / "fit",
        checkpoint_root=out_dir / "checkpoints",
        badvfl_eval_cache_root=badvfl_cache_root,
        result_json=out_dir / "fit_result.json",
        run_timestamp=f"adaptive_{spec['variant']}",
        device=device,
        shap_reference_source=spec["params"].get("reference_source", "received"),
        reference_cleaning=spec["params"].get("cleaning", default_cleaning),
        reference_calibration=spec["params"].get("calibration", default_calibration),
        reference_cleaning_d_min=3.5,
        reference_cleaning_max_fraction=0.5,
        reference_offline_artifact=out_dir / "offline_reference.npz",
        data_root=data_root,
        data_loader_workers=int(data_loader_workers),
        per_query_dump=out_dir / "queries",
    )


def _run_layer1(args: argparse.Namespace, spec: dict[str, Any], source_manifest: dict[str, Any]) -> dict[str, Any]:
    if args.base_checkpoint is None:
        raise ValueError(f"Layer 1 variant {spec['variant']} requires --base-checkpoint")
    source_manifest_path = args.source_manifest.resolve()
    base_checkpoint_path = args.base_checkpoint.resolve()
    if not base_checkpoint_path.is_file():
        raise FileNotFoundError(f"base checkpoint missing: {base_checkpoint_path}")

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root.resolve()
    badvfl_cache_root = (
        args.badvfl_eval_cache_root.resolve()
        if args.badvfl_eval_cache_root is not None
        else (out_dir / "cache" / "badvfl")
    )
    seed = int(source_manifest["seed"]) if args.seed is None else int(args.seed)

    os.environ["VFL_DATA_ROOT"] = str(data_root)
    os.environ["VFL_DATALOADER_WORKERS"] = str(int(args.data_loader_workers))

    fit_module = importlib.import_module("tools.fit_shared_base_v2")
    train_module = fit_module.train_new_v2.load_patched_train_new()
    options = _fit_options(
        spec, source_manifest_path, base_checkpoint_path, out_dir,
        data_root, badvfl_cache_root, args.device, args.data_loader_workers,
    )

    interception = ReferenceInterception(
        {"family": spec["family"], "variant": spec["variant"], "params": spec["params"]},
        seed=seed,
    )
    interception.install(train_module)
    try:
        fit_result = fit_module.fit(options) or {}
        if not fit_result and options.result_json.is_file():
            fit_result = json.loads(options.result_json.read_text(encoding="utf-8"))
    finally:
        interception.restore()
        if not args.keep_checkpoints:
            shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)

    endpoints = fit_result.get("endpoints") or (fit_result.get("per_query_dump") or {}).get("endpoints") or {}
    diag = _diagnostics(fit_result, options.output_dir)
    record = {
        "schema": SCHEMA,
        "layer": 1,
        "dataset": fit_result.get("dataset", source_manifest.get("dataset")),
        "attack": fit_result.get("attack", source_manifest.get("attack")),
        "parties": int(fit_result.get("parties", source_manifest.get("parties", 8))),
        "seed": seed,
        "variant": spec["variant"],
        "family": spec["family"],
        "params": spec["params"],
        **diag,
        "Residual ASR": endpoints.get("residual_asr"),
        "Clean ACC": endpoints.get("clean_accuracy"),
        "Clean FPR": endpoints.get("clean_fpr"),
        "query_count": {key: endpoints.get(key) for key in ("clean_queries", "poisoned_queries", "asr_queries")},
    }
    _json_write(out_dir / "result.json", record)
    return record


def _run_layer2(args: argparse.Namespace, spec: dict[str, Any], source_manifest: dict[str, Any]) -> dict[str, Any]:
    import torch

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root.resolve()
    badvfl_cache_root = (
        args.badvfl_eval_cache_root.resolve()
        if args.badvfl_eval_cache_root is not None
        else (out_dir / "cache" / "badvfl")
    )
    seed = int(source_manifest["seed"]) if args.seed is None else int(args.seed)
    attack = str(source_manifest.get("attack", "")).upper()
    dataset = str(source_manifest.get("dataset", "CIFAR10")).upper()
    parties = int(source_manifest.get("parties", 8))

    os.environ["VFL_DATA_ROOT"] = str(data_root)
    os.environ["VFL_DATALOADER_WORKERS"] = str(int(args.data_loader_workers))

    fit_module = importlib.import_module("tools.fit_shared_base_v2")
    tn = fit_module.train_new_v2.load_patched_train_new()
    manifest_config = importlib.import_module("manifest_config")
    eval_module = importlib.import_module("eval")

    family = spec["family"]
    interception = TrainingInterception(
        {"family": family, "variant": spec["variant"], "params": spec["params"]},
        seed=seed,
    )
    interception.install(tn)

    base_args = manifest_config._args_from_manifest(source_manifest)
    base_args.D = dataset
    base_args.P = parties
    base_args.AM = attack
    base_args.AN = 1
    base_args.epochs = int(args.epochs)
    base_args.seed = seed
    base_args.DM = "NONE"
    base_args.protocol = "legacy_full"
    base_args.device = torch.device(args.device)
    base_args.output_root = str(out_dir / "retraining_base")
    base_args.checkpoint_root = str(out_dir / "retraining_checkpoints")
    base_args.run_name = f"{spec['variant']}_seed{seed}_base"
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
    base_args.data_loader_workers = int(args.data_loader_workers)
    base_args.batch_size = tn.return_batch_size(base_args)
    base_args._adaptive_training_variant = spec["variant"]
    tn.check_poison_ratio(base_args)
    tn._set_global_seed(base_args.seed)
    base_output_dir = out_dir / "retraining_base" / "output"
    tn._attach_existing_output_dirs(base_args, str(base_output_dir))
    base_args.run_suffix = tn.Defense.get_run_suffix(base_args)
    base_args.checkpoint_dir = str(out_dir / "retraining_checkpoints" / "stage1")
    os.makedirs(base_args.checkpoint_dir, exist_ok=True)

    # Stage 1: full training with adaptive manipulation active during training.
    try:
        tn._run_legacy_pipeline(base_args)
    finally:
        interception.restore()

    base_manifest_path = base_output_dir / "run_manifest.json"
    if not base_manifest_path.is_file():
        raise RuntimeError(f"Stage 1 retraining did not write run_manifest.json: {base_manifest_path}")
    base_checkpoint_path = Path(base_args.checkpoint_path) if getattr(base_args, "checkpoint_path", None) else None
    if base_checkpoint_path is None or not base_checkpoint_path.is_file():
        raise RuntimeError(f"Stage 1 retraining did not write base checkpoint: {base_checkpoint_path}")

    # Stage 2: fit XDM-DU with received-reference cleaning replaying the final-epoch manipulation.
    last_epoch = interception._last_training_epoch if interception._last_training_epoch >= 0 else (int(args.epochs) - 1)
    ref_interception = ReferenceInterception(
        {"family": family, "variant": spec["variant"], "params": spec["params"]},
        seed=seed,
        scale_override=interception._fixed_scale if family == "A1" else None,
        noise_variant_override=f"{spec['variant']}:e{last_epoch}" if family == "A1" else None,
        decoy_ids_override=interception._resampled.copy() if family == "A3" and interception._resampled.size else None,
    )
    options = _fit_options(
        spec, base_manifest_path, base_checkpoint_path, out_dir,
        data_root, badvfl_cache_root, args.device, args.data_loader_workers,
    )

    captured_pipeline: dict[str, Any] = {}
    original_shared_pipeline = tn._run_shared_base_pipeline

    def wrapped_shared_pipeline(pipe_args):
        bundle = original_shared_pipeline(pipe_args)
        captured_pipeline["bundle"] = bundle
        captured_pipeline["args"] = pipe_args
        return bundle

    ref_interception.install(tn)
    tn._run_shared_base_pipeline = wrapped_shared_pipeline
    try:
        fit_result = fit_module.fit(options) or {}
        if not fit_result and options.result_json.is_file():
            fit_result = json.loads(options.result_json.read_text(encoding="utf-8"))
    finally:
        tn._run_shared_base_pipeline = original_shared_pipeline
        ref_interception.restore()

    endpoints = fit_result.get("endpoints") or (fit_result.get("per_query_dump") or {}).get("endpoints") or {}
    diag = _diagnostics(fit_result, options.output_dir)
    metrics_without = {
        "Residual ASR": endpoints.get("residual_asr"),
        "Clean ACC": endpoints.get("clean_accuracy"),
        "Clean FPR": endpoints.get("clean_fpr"),
    }
    metrics_with = None
    if family == "A1" and attack == "TIFS":
        bundle = captured_pipeline.get("bundle")
        pipe_args = captured_pipeline.get("args")
        if bundle is None or pipe_args is None:
            raise RuntimeError("Stage 2 did not capture pipeline bundle for A1 test-noise eval")
        scale = interception._fixed_scale if interception._fixed_scale is not None else ref_interception._scale
        if scale is None:
            raise RuntimeError("A1 test-noise eval is missing clean embedding scale")
        noisy_summary = evaluate_tifs_with_test_noise(
            eval_module,
            bundle["model"],
            bundle["data_bundle"]["dl_val_set"],
            bundle["data_bundle"]["poisoned_testloader"],
            bundle["attacker_target_vec_dict"],
            bundle["attacker_list"],
            pipe_args,
            bundle["defense_output"],
            party=int(interception._party),
            sigma=float(spec["params"]["sigma"]),
            scale=float(scale),
            seed=seed,
            variant=str(spec["variant"]),
        )
        noisy_report = noisy_summary.get("reported") or {}
        metrics_with = {
            "Residual ASR": noisy_report.get("asr_mask", noisy_report.get("asr")),
            "Clean ACC": endpoints.get("clean_accuracy"),
            "Clean FPR": endpoints.get("clean_fpr"),
        }

    if not args.keep_checkpoints:
        shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
        shutil.rmtree(out_dir / "retraining_checkpoints", ignore_errors=True)
        shutil.rmtree(out_dir / "retraining_base", ignore_errors=True)

    record = {
        "schema": SCHEMA,
        "layer": 2,
        "dataset": dataset,
        "attack": attack,
        "parties": parties,
        "seed": seed,
        "variant": spec["variant"],
        "family": family,
        "params": spec["params"],
        **diag,
        **metrics_without,
        "test_conditions": {
            "without_test_noise": metrics_without,
            **({"with_test_noise": metrics_with} if metrics_with is not None else {}),
        },
        "query_count": {key: endpoints.get(key) for key in ("clean_queries", "poisoned_queries", "asr_queries")},
    }
    _json_write(out_dir / "result.json", record)
    return record


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True,
                        help="Base DM=NONE run_manifest.json (recipe manifest for Layer 2)")
    parser.add_argument("--base-checkpoint", type=Path, default=None,
                        help="Base DM=NONE checkpoint .pt (required for Layer 1)")
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for this run")
    parser.add_argument(
        "--variant",
        required=True,
        help=(
            "Table 5 variant name: B0_uncleaned, B1_standard (or B1_standard_v2), B2_oracle_clean, "
            "a1_sigma0p0001, a1_sigma0p01, a1_sigma0p05, a1_sigma0p1, "
            "a2_lambda0p0, a2_lambda0p25, a2_lambda0p5, a2_lambda0p75, a2_lambdauniform_0_1, "
            "a3_rho0p0005, a3_rho0p001, a3_rho0p002, a3_rho0p005, a3_rho0p01, a3_rho0p02, a3_rho0p05, a4_decoy1, "
            "retrain_tifs_a1_sigma0p05, retrain_tifs_a3_decoy0p01_resample, "
            "retrain_villian_a3_decoy0p01_resample, or generic a1/a2/a3/a4 with parameter flags"
        ),
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--badvfl-eval-cache-root", type=Path, default=None)
    parser.add_argument("--sigma", type=float, default=None, help="Noise scale for generic --variant a1")
    parser.add_argument("--lambda-val", default=None, help="Interpolation weight or 'uniform_0_1' for generic --variant a2")
    parser.add_argument("--rho", type=float, default=None, help="Decoy fraction for generic --variant a3")
    parser.add_argument("--decoy-class", type=int, default=None, help="Target decoy class for A4 (default: 1)")
    parser.add_argument("--mass", default=None, help="Decoy mass fraction or 'auto' for A4")
    parser.add_argument("--seed", type=int, default=None, help="Override seed (defaults to manifest seed)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs for Layer 2 retraining")
    parser.add_argument("--data-loader-workers", type=int, default=0)
    parser.add_argument("--keep-checkpoints", action="store_true",
                        help="Keep intermediate .pt checkpoints under output-dir")
    return parser


def run_adaptive(args: argparse.Namespace) -> dict[str, Any]:
    source_manifest_path = args.source_manifest.resolve()
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"source manifest missing: {source_manifest_path}")
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    attack = str(source_manifest.get("attack", ""))
    spec = resolve_variant_spec(
        args.variant,
        attack,
        sigma=args.sigma,
        lambda_val=args.lambda_val,
        rho=args.rho,
        decoy_class=args.decoy_class,
        mass=args.mass,
    )
    if spec["layer"] == 2:
        return _run_layer2(args, spec, source_manifest)
    return _run_layer1(args, spec, source_manifest)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    run_adaptive(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
