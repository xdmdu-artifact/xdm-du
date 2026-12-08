"""Run one Table 4 detector-ablation, LOO, or post-hoc equal-FPR variant."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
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
        ABLATION_PARAMS,
        ABLATION_VARIANTS,
        DualViewEvalRecorder,
        LooAttributionHook,
        RuntimeHooks,
        classify_equal_fpr,
        compare_recorded_to_rerun,
        effective_modes,
        evaluate_view_at_threshold,
        exact_auroc,
        select_posthoc_fpr_thresholds,
    )
except ImportError:
    from hooks import (
        ABLATION_PARAMS,
        ABLATION_VARIANTS,
        DualViewEvalRecorder,
        LooAttributionHook,
        RuntimeHooks,
        classify_equal_fpr,
        compare_recorded_to_rerun,
        effective_modes,
        evaluate_view_at_threshold,
        exact_auroc,
        select_posthoc_fpr_thresholds,
    )

SCHEMA = "xdm_du_ablation_result_v1"
ALL_VARIANTS = ABLATION_VARIANTS + ("loo", "equal_fpr")
EQUAL_FPR_VIEWS = ("full", "margin_only", "probability_only")


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _diagnostics(result: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    path = output_dir / "reference_cleaning.json"
    diag = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    v2 = result.get("v2_diagnostics") or {}
    fused = diag.get("fused") or v2.get("fused_audit") or {}
    branch = diag.get("branch", v2.get("branch"))
    if branch == "B3_pass":
        selected = next(
            (cell for cell in (diag.get("cells") or []) if cell.get("selected_top_cell")),
            None,
        ) or {}
    else:
        selected = diag.get("selected_cell") or v2.get("selected_cell")
        if not selected and branch == "B1":
            selected = fused.get("chosen_cell") or {}
        elif not selected:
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
        "abstained": bool(
            diag.get("abstained", branch in {"B2", "B3_fail", "B3_abstain", "B3_abstained"})
            or diag.get("purity_passed") is False
        ),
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


def _metric_endpoints(result: dict[str, Any]) -> dict[str, Any]:
    endpoints = result.get("endpoints") or (result.get("per_query_dump") or {}).get("endpoints") or {}
    return {
        "Residual ASR": endpoints.get("residual_asr"),
        "Poison Detection Rate": endpoints.get("poison_detection_rate"),
        "Clean FPR": endpoints.get("clean_fpr"),
        "Clean ACC": endpoints.get("clean_accuracy"),
        "query_count": {key: endpoints.get(key) for key in ("clean_queries", "poisoned_queries", "asr_queries")},
    }


def _select_view_risks(recorder: DualViewEvalRecorder, view: str, phase: str) -> list[float]:
    rows = recorder.records[phase]
    if view == "margin_only":
        return [float(row["logit_evidence"]["risk"]) for row in rows]
    if view == "probability_only":
        return [float(row["probability_evidence"]["risk"]) for row in rows]
    return [
        max(float(row["probability_evidence"]["risk"]), float(row["logit_evidence"]["risk"]))
        for row in rows
    ]


def _selected_functions(view: str) -> tuple[str, ...]:
    if view == "margin_only":
        return ("logit_margin",)
    if view == "probability_only":
        return ("predicted_probability",)
    return ("predicted_probability", "logit_margin")


def _strip_rerun_payload(value: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in value.items() if k not in {"risk_by_phase", "per_phase", "_actual"}}


def _resolve_attacker_party(
    fit_result: dict[str, Any], source_manifest: dict[str, Any], override: int | None
) -> int:
    if override is not None:
        return int(override)
    attackers = fit_result.get("attacker_list") or source_manifest.get("attacker_list") or []
    if attackers:
        return int(attackers[0])
    parties = int(fit_result.get("parties") or source_manifest.get("parties") or 8)
    return max(0, parties // 2 - 1)


def _resolve_full_threshold(args: argparse.Namespace) -> float | None:
    if args.fixed_threshold is not None:
        return float(args.fixed_threshold)
    if args.full_result_json is not None:
        payload = json.loads(args.full_result_json.resolve().read_text(encoding="utf-8"))
        thr = payload.get("risk_threshold")
        if thr is None:
            raise ValueError(f"risk_threshold missing in {args.full_result_json}")
        return float(thr)
    return None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True, help="Base DM=NONE run_manifest.json")
    parser.add_argument("--base-checkpoint", type=Path, required=True, help="Base DM=NONE checkpoint .pt")
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for this run")
    parser.add_argument("--variant", choices=ALL_VARIANTS, required=True, help="Table 4 ablation variant")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--badvfl-eval-cache-root", type=Path, default=None)
    parser.add_argument("--fixed-threshold", type=float, default=None,
                        help="Explicit risk threshold for no_multiplicity_full_threshold")
    parser.add_argument("--full-result-json", type=Path, default=None,
                        help="Path to full variant result.json to read risk_threshold")
    parser.add_argument("--target-fprs", type=float, nargs="+", default=[0.03, 0.04, 0.05],
                        help="Target test FPR grid for equal_fpr variant")
    parser.add_argument("--reference-cleaning", choices=("purity_gated_top_d", "none"),
                        default="purity_gated_top_d")
    parser.add_argument("--reference-calibration", choices=("purity_excluded", "kept"),
                        default="purity_excluded")
    parser.add_argument("--attacker-party", type=int, default=None,
                        help="Attacker party index for localization (defaults to manifest attacker_list[0])")
    parser.add_argument("--data-loader-workers", type=int, default=0)
    parser.add_argument("--keep-checkpoints", action="store_true",
                        help="Keep intermediate defense checkpoints under output-dir/checkpoints")
    return parser


def run_ablation(args: argparse.Namespace) -> dict[str, Any]:
    if (args.reference_cleaning == "purity_gated_top_d") != (args.reference_calibration == "purity_excluded"):
        raise ValueError("purity_gated_top_d and purity_excluded must be selected together")

    source_manifest_path = args.source_manifest.resolve()
    base_checkpoint_path = args.base_checkpoint.resolve()
    data_root = args.data_root.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"source manifest missing: {source_manifest_path}")
    if not base_checkpoint_path.is_file():
        raise FileNotFoundError(f"base checkpoint missing: {base_checkpoint_path}")

    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    target_label = int(source_manifest.get("target_label", 0))
    badvfl_cache_root = (
        args.badvfl_eval_cache_root.resolve()
        if args.badvfl_eval_cache_root is not None
        else (out_dir / "cache" / "badvfl")
    )

    os.environ["VFL_DATA_ROOT"] = str(data_root)
    os.environ["VFL_DATALOADER_WORKERS"] = str(int(args.data_loader_workers))

    fit_module = importlib.import_module("tools.fit_shared_base_v2")
    train_module = fit_module.train_new_v2.load_patched_train_new()
    defense_module = importlib.import_module("Defense")
    eval_module = importlib.import_module("eval")

    options = SimpleNamespace(
        source_manifest=source_manifest_path,
        base_checkpoint=base_checkpoint_path,
        output_dir=out_dir / "fit",
        checkpoint_root=out_dir / "checkpoints",
        badvfl_eval_cache_root=badvfl_cache_root,
        result_json=out_dir / "fit_result.json",
        run_timestamp=f"ablation_{args.variant}",
        device=args.device,
        shap_reference_source="received",
        reference_cleaning=args.reference_cleaning,
        reference_calibration=args.reference_calibration,
        reference_cleaning_d_min=3.5,
        reference_cleaning_max_fraction=0.5,
        reference_offline_artifact=out_dir / "offline_reference.npz",
        data_root=data_root,
        data_loader_workers=int(args.data_loader_workers),
        per_query_dump=out_dir / "queries",
    )

    variant = args.variant
    hook_variant = "full" if variant in {"loo", "equal_fpr"} else variant
    fixed_threshold = RuntimeHooks.threshold_for(hook_variant, _resolve_full_threshold(args))
    runtime_hooks = RuntimeHooks(
        hook_variant, train_module, defense_module, eval_module, fixed_threshold=fixed_threshold
    )
    recorder = DualViewEvalRecorder(defense_module, eval_module) if variant in {"loo", "equal_fpr"} else None
    loo_hook = LooAttributionHook(defense_module) if variant == "loo" else None

    try:
        if recorder is not None:
            recorder.install()
        if loo_hook is not None:
            loo_hook.install()
        runtime_hooks.install()
        fit_result = fit_module.fit(options) or {}
        if not fit_result and options.result_json.is_file():
            fit_result = json.loads(options.result_json.read_text(encoding="utf-8"))
    finally:
        runtime_hooks.restore()
        if loo_hook is not None:
            loo_hook.restore()
        if recorder is not None:
            recorder.restore()
        if not args.keep_checkpoints:
            shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)

    risk_threshold = runtime_hooks.risk_threshold()
    if risk_threshold is None:
        raise RuntimeError(f"no risk_threshold observed for variant {variant}")

    attacker_party = _resolve_attacker_party(fit_result, source_manifest, args.attacker_party)
    metrics = _metric_endpoints(fit_result)
    if variant == "active_only":
        metrics["Residual ASR"] = None
        metrics["Clean ACC"] = None
    detector_mode, multiplicity = effective_modes(hook_variant)

    record: dict[str, Any] = {
        "schema": SCHEMA,
        "dataset": fit_result.get("dataset", source_manifest.get("dataset")),
        "attack": fit_result.get("attack", source_manifest.get("attack")),
        "parties": int(fit_result.get("parties", source_manifest.get("parties", 0))),
        "seed": int(fit_result.get("seed", source_manifest.get("seed", 0))),
        "variant": variant,
        "params": dict(ABLATION_PARAMS.get(hook_variant, ABLATION_PARAMS["full"])),
        "reference_cleaning": args.reference_cleaning,
        "reference_calibration": args.reference_calibration,
        "effective_detector_mode": detector_mode,
        "effective_passive_multiplicity": multiplicity,
        "risk_threshold": risk_threshold,
        "non_localizing": variant == "active_only",
        **_diagnostics(fit_result, options.output_dir),
        **metrics,
    }

    if variant == "loo":
        assert recorder is not None
        record["attribution_mode"] = "loo"
        record["localization"] = recorder.localization(
            "poisoned", target_label=target_label, attacker_party=attacker_party
        )
    elif variant == "equal_fpr":
        assert recorder is not None
        rerun_full = evaluate_view_at_threshold(
            recorder,
            threshold=risk_threshold,
            model=recorder.model,
            args=recorder.args,
            defense_output=recorder.defense_output,
            defense_module=defense_module,
            eval_module=eval_module,
            selected_value_functions=("predicted_probability", "logit_margin"),
            target_label=target_label,
            attacker_party=attacker_party,
        )
        bit_exact_check = compare_recorded_to_rerun(recorder, rerun_full)
        auroc_by_view = {
            view: exact_auroc(
                _select_view_risks(recorder, view, "clean"),
                _select_view_risks(recorder, view, "poisoned"),
            )
            for view in EQUAL_FPR_VIEWS
        }
        equal_fpr_by_target: dict[str, Any] = {}
        for target_fpr in args.target_fprs:
            key = f"{float(target_fpr):.2f}"
            per_view: dict[str, Any] = {}
            achieved_le: dict[str, float] = {}
            for view in EQUAL_FPR_VIEWS:
                clean_risks = _select_view_risks(recorder, view, "clean")
                selection = select_posthoc_fpr_thresholds(clean_risks, float(target_fpr), defense_module)
                eval_le = evaluate_view_at_threshold(
                    recorder,
                    threshold=selection["tau_le"],
                    model=recorder.model,
                    args=recorder.args,
                    defense_output=recorder.defense_output,
                    defense_module=defense_module,
                    eval_module=eval_module,
                    selected_value_functions=_selected_functions(view),
                    target_label=target_label,
                    attacker_party=attacker_party,
                )
                eval_ge = evaluate_view_at_threshold(
                    recorder,
                    threshold=selection["tau_ge"],
                    model=recorder.model,
                    args=recorder.args,
                    defense_output=recorder.defense_output,
                    defense_module=defense_module,
                    eval_module=eval_module,
                    selected_value_functions=_selected_functions(view),
                    target_label=target_label,
                    attacker_party=attacker_party,
                )
                per_view[view] = {
                    "thresholds": selection,
                    "tau_le": _strip_rerun_payload(eval_le),
                    "tau_ge": _strip_rerun_payload(eval_ge),
                }
                achieved_le[view] = float(selection["achieved_fpr_le"])
            equal_fpr_by_target[key] = {
                **classify_equal_fpr(achieved_le, float(target_fpr)),
                "views": per_view,
            }
        record["post_hoc_diagnostic"] = True
        record["bit_exact_check"] = bit_exact_check
        record["auroc_by_view"] = auroc_by_view
        record["equal_fpr_by_target"] = equal_fpr_by_target

    _json_write(out_dir / "result.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    run_ablation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
