                                                                       

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))


def fit(options):
    import torch
    from manifest_config import _args_from_manifest
    import train_new as tn

    source_manifest_path = options.source_manifest.resolve()
    source_bundle = options.base_checkpoint.resolve()
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"Source run manifest missing: {source_manifest_path}")
    if not source_bundle.is_file():
        raise FileNotFoundError(f"NONE checkpoint missing: {source_bundle}")

    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("defense") != "NONE":
        raise ValueError(f"Expected a DM=NONE source, got {source_manifest.get('defense')!r}")
    args = _args_from_manifest(source_manifest)
    args.DM = "XDM_DU"
    args.protocol = "shared_base"
    args.base_run_dir = str(source_manifest_path.parent)
    args.base_checkpoint_path = str(source_bundle)
    args.shared_base_strict = True
    args.output_root = str(options.output_dir.parent)
    args.checkpoint_root = str(options.checkpoint_root)
    args.badvfl_eval_cache_root = str(options.badvfl_eval_cache_root)
    args.badvfl_disable_eval_cache = False
    args.device = torch.device(options.device)
    args.data_loader_workers = int(options.data_loader_workers)

                                                                               
                                                                       
    args.threshold_mode = "adaptive_mc_pure"
    args.alpha0 = 0.15
    args.reference_alpha = 2.0
    args.mc_alpha_base = 0.5
    args.mc_max_pairs = 200000
    args.detector_mode = "joint_fisher"
    args.passive_multiplicity = "auto"
    args.alpha_active = 0.05
    args.alpha_family = 0.05
    args.shapley_value_function = "predicted_probability"
    args.dual_value_union = True
    args.dual_value_mode = "union"
    args.active_party_evidence = "enabled"
    args.dual_union_target_fpr = 0.03
    args.dual_union_calibration_folds = 5
    args.dual_union_calibration_max_samples = 0
    args.repair_mode = "selective_mae"
    args.drop_baseline = "zero"
    args.shap_reference_source = options.shap_reference_source
    args.reference_cleaning = options.reference_cleaning
    args.reference_calibration = options.reference_calibration
    args.reference_cleaning_d_min = float(options.reference_cleaning_d_min)
    args.reference_cleaning_max_fraction = float(options.reference_cleaning_max_fraction)
    args.reference_offline_artifact_path = (
        str(options.reference_offline_artifact.resolve())
        if options.reference_offline_artifact is not None else None
    )
    args.train_time_shapley_repair = False
    args.checkpoint_save_policy = "all"
    args.skip_shapley_distribution_plots = True
    if getattr(options, "reference_embeddings_only", False):
        args.reference_embeddings_only = True

    output_dir = options.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    args.run_timestamp = options.run_timestamp
    args.run_name = output_dir.name
    args.run_suffix = tn.Defense.get_run_suffix(args)
    tn._set_global_seed(args.seed)
    args.batch_size = tn.return_batch_size(args)
    args.start_poison_epoch = __import__("Attack").get_start_poison_epoch(args)
    tn.check_poison_ratio(args)
    tn._attach_existing_output_dirs(args, str(output_dir))
    args.base_run_dir = str(source_manifest_path.parent)
    args.base_checkpoint_path = str(source_bundle)
    args.shared_base_strict = True

    print(f"[XDM-DU] source_manifest={source_manifest_path}", flush=True)
    print(f"[XDM-DU] base_checkpoint={source_bundle}", flush=True)
    print(f"[XDM-DU] output_dir={output_dir}", flush=True)
    print(f"[XDM-DU] device={args.device} P={args.P} seed={args.seed}", flush=True)
    if getattr(options, "reference_embeddings_only", False):
        return tn._run_shared_base_pipeline(args)
    tn._run_shared_base_pipeline(args)

    run_manifest = output_dir / "run_manifest.json"
    if not run_manifest.is_file():
        raise RuntimeError(f"Post-hoc fit did not write {run_manifest}")
    fitted = json.loads(run_manifest.read_text(encoding="utf-8"))
    checkpoint = Path(fitted.get("checkpoint_path") or "")
    if not checkpoint.is_file():
        raise RuntimeError(f"Post-hoc XDM_DU checkpoint missing: {checkpoint}")
    if os.path.realpath(fitted.get("base_checkpoint_path", "")) != os.path.realpath(str(source_bundle)):
        raise RuntimeError("Post-hoc run manifest does not point at the requested NONE checkpoint")
    if fitted.get("shap_reference_source", "clean_snapshot") != options.shap_reference_source:
        raise RuntimeError("Post-hoc run manifest does not record the requested Shapley reference source")
    if fitted.get("reference_cleaning", "none") != options.reference_cleaning:
        raise RuntimeError("Post-hoc run manifest does not record the requested reference cleaning mode")
    if fitted.get("reference_calibration", "kept") != options.reference_calibration:
        raise RuntimeError("Post-hoc run manifest does not record the requested reference calibration mode")
    result = {
        "source_manifest": str(source_manifest_path),
        "source_checkpoint": str(source_bundle),
        "run_dir": str(output_dir),
        "run_manifest": str(run_manifest),
        "checkpoint_bundle": str(checkpoint.resolve()),
        "dataset": args.D,
        "parties": int(args.P),
        "attack": args.AM,
        "seed": int(args.seed),
        "attacker_list": [int(p) for p in fitted.get("attacker_list", [])],
        "active_party": fitted.get("active_party"),
        "config": {
            "threshold_mode": "adaptive_mc_pure",
            "detector_mode": "joint_fisher",
            "dual_value_union": True,
            "dual_union_target_fpr": 0.03,
            "dual_union_calibration_folds": 5,
            "alpha_active": 0.05,
            "alpha_family": 0.05,
            "passive_multiplicity": "auto",
            "shap_reference_source": options.shap_reference_source,
            "reference_cleaning": options.reference_cleaning,
            "reference_calibration": options.reference_calibration,
            "reference_cleaning_d_min": float(options.reference_cleaning_d_min),
            "reference_cleaning_max_fraction": float(options.reference_cleaning_max_fraction),
        },
    }
    options.result_json.parent.mkdir(parents=True, exist_ok=True)
    options.result_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[XDM-DU] result={options.result_json}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--badvfl-eval-cache-root", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--run-timestamp", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--shap-reference-source", choices=["clean_snapshot", "clean_input", "received"],
                        default="clean_snapshot")
    parser.add_argument("--reference-cleaning", choices=["none", "purity_gated_top_d"],
                        default="none")
    parser.add_argument("--reference-calibration", choices=["kept", "purity_excluded"], default="kept")
    parser.add_argument("--reference-cleaning-d-min", type=float, default=3.5)
    parser.add_argument("--reference-cleaning-max-fraction", type=float, default=0.5)
    parser.add_argument("--reference-offline-artifact", type=Path, default=None,
                        help="Save received-reference margin rows for offline rule evaluation")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--data-loader-workers", type=int, default=0)
    options = parser.parse_args()
    if options.reference_cleaning != "none" and options.shap_reference_source != "received":
        parser.error("--reference-cleaning requires --shap-reference-source received")
    if options.reference_cleaning_d_min <= 0:
        parser.error("--reference-cleaning-d-min must be positive")
    if not 0.0 < options.reference_cleaning_max_fraction <= 0.5:
        parser.error("--reference-cleaning-max-fraction must be in (0, 0.5]")
    if options.data_root is not None:
        os.environ["VFL_DATA_ROOT"] = str(options.data_root.resolve())
    os.environ["VFL_DATALOADER_WORKERS"] = str(options.data_loader_workers)
    fit(options)


if __name__ == "__main__":
    main()
