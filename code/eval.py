import torch
import numpy as np
import time
import Defense
import Attack
import csv
from ntl_lmae_defense import NTLLMAEDefense
from dualgate_utils import make_dualgate_mask
import json                                           
from collections import defaultdict
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)         

import os
import matplotlib.pyplot as plt
from pathlib import Path
import time
import hashlib

BADVFL_EVAL_CACHE_FORMAT_VERSION = 2
BADVFL_EVAL_CACHE_IDENTITY_VERSION = (
    "badvfl_eval_v3_checkpoint_payload_seed_trigger_generation"
)
BADVFL_BATCHED_TRIGGER_IMPLEMENTATION_VERSION = (
    "independent_per_sample_gradient_batch_v1"
)
_FILE_SHA256_CACHE = {}
XDM_DU_EXPLANATION_SCHEMA_VERSION = 2

def _now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()

def _save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def _load_json_if_exists(path):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)

def _safe_div(a, b):
    return 0.0 if b == 0 else a / b

def _accuracy_from_lists(targets, preds):
    total = len(targets)
    if total == 0:
        return 0.0
    correct = sum(int(t == p) for t, p in zip(targets, preds))
    return correct / total

def _balanced_accuracy_from_lists(targets, preds):
    n = min(len(targets), len(preds))
    if n == 0:
        return 0.0
    return float(balanced_accuracy_score(targets[:n], preds[:n]))

def _asr_mask_from_lists(targets, preds, target_label, source_classes=None):
    n = min(len(targets), len(preds))
    source_set = set(_normalize_int_list(source_classes))
    if source_set:
        mask = [idx for idx in range(n) if int(targets[idx]) in source_set]
    else:
        mask = [idx for idx in range(n) if int(targets[idx]) != int(target_label)]
    if not mask:
        return 0.0, 0
    hits = sum(1 for idx in mask if int(preds[idx]) == int(target_label))
    return hits / len(mask), len(mask)

def _target_prediction_diagnostics(targets, preds, target_label):
    n = min(len(targets), len(preds))
    target_label = int(target_label)
    target_pred_hits = sum(1 for idx in range(n) if int(preds[idx]) == target_label)
    target_label_samples = sum(1 for idx in range(n) if int(targets[idx]) == target_label)
    non_target_indices = [idx for idx in range(n) if int(targets[idx]) != target_label]
    non_target_target_pred_hits = sum(
        1 for idx in non_target_indices if int(preds[idx]) == target_label
    )
    return {
        "target_pred_rate_all": _safe_div(target_pred_hits, n),
        "target_pred_rate_non_target": _safe_div(non_target_target_pred_hits, len(non_target_indices)),
        "target_pred_hits_all": int(target_pred_hits),
        "target_pred_hits_non_target": int(non_target_target_pred_hits),
        "target_label_samples": int(target_label_samples),
        "non_target_samples": int(len(non_target_indices)),
    }

def _normalized_attack_uplift(asr_mask, clean_target_rate):
    if asr_mask is None or clean_target_rate is None:
        return None
    denom = max(1.0 - float(clean_target_rate), 1e-12)
    return (float(asr_mask) - float(clean_target_rate)) / denom

def _add_attack_uplift_fields(metrics, clean_metrics):
    if not metrics or not clean_metrics:
        return metrics
    clean_rate = clean_metrics.get("target_pred_rate_non_target")
    asr_mask = metrics.get("asr_mask")
    if clean_rate is None or asr_mask is None:
        return metrics
    metrics["clean_target_pred_rate_non_target"] = float(clean_rate)
    metrics["attack_uplift"] = float(asr_mask) - float(clean_rate)
    metrics["normalized_attack_uplift"] = _normalized_attack_uplift(asr_mask, clean_rate)
    return metrics

def _normalize_int_list(value):
    if value is None:
        return []
    if torch.is_tensor(value):
        raw_values = value.detach().cpu().flatten().tolist()
    elif isinstance(value, np.ndarray):
        raw_values = value.flatten().tolist()
    elif isinstance(value, str):
        if not value.strip():
            return []
        raw_values = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        raw_values = list(value)
    else:
        raw_values = [value]

    normalized = []
    seen = set()
    for item in raw_values:
        int_item = int(item)
        if int_item in seen:
            continue
        normalized.append(int_item)
        seen.add(int_item)
    return normalized

def _runtime_tracker():
    return {
        "batch_compute_s": 0.0,
        "attack_setup_s": 0.0,
        "adaptive_attack_s": 0.0,
        "defense_s": 0.0,
        "shapley_s": 0.0,
        "artifact_post_s": 0.0,
        "samples": 0,
    }

def _runtime_add(tracker, key, elapsed):
    tracker[key] = tracker.get(key, 0.0) + float(elapsed)

def _runtime_payload(tracker, phase):
    samples = int(tracker.get("samples", 0))
    sample_denom = max(samples, 1)
    batch_total = float(tracker.get("batch_compute_s", 0.0))
    attack_setup_total = float(tracker.get("attack_setup_s", 0.0))
    adaptive_attack_total = float(tracker.get("adaptive_attack_s", 0.0))
    compute_total = batch_total + attack_setup_total
    defense_total = float(tracker.get("defense_s", 0.0))
    shapley_total = float(tracker.get("shapley_s", 0.0))
    wall_total = compute_total + float(tracker.get("artifact_post_s", 0.0))
    return {
        "format_version": 2,
        "phase": phase,
        "samples": samples,
        "wall_total_s": wall_total,
        "compute_total_s": compute_total,
        "notes": {
            "batch_compute_s_is_primary": True,
            "attack_setup_s_includes_badVFL_poisoned_eval_loader_build_when_present": True,
            "defense_s_and_shapley_s_are_markers_inside_batch_compute": True,
        },
        "breakdown_s": {
            "batch_compute_s": batch_total,
            "attack_setup_s": attack_setup_total,
            "adaptive_attack_s": adaptive_attack_total,
            "defense_s": defense_total,
            "shapley_s": shapley_total,
            "artifact_post_s": float(tracker.get("artifact_post_s", 0.0)),
        },
        "per_sample_ms": {
            "wall_total": (wall_total / sample_denom) * 1000.0,
            "compute_total": (compute_total / sample_denom) * 1000.0,
            "defense_total": (defense_total / sample_denom) * 1000.0,
            "adaptive_attack_total": (adaptive_attack_total / sample_denom) * 1000.0,
            "shapley_total": (shapley_total / sample_denom) * 1000.0,
        },
        "total_model_s": compute_total,
        "total_mae_s": defense_total,
        "total_shapley_s": shapley_total,
        "avg_model_ms_per_sample": (compute_total / sample_denom) * 1000.0,
        "avg_mae_ms_per_sample": (defense_total / sample_denom) * 1000.0,
        "avg_shapley_ms_per_sample": (shapley_total / sample_denom) * 1000.0,
    }

def _stable_json_dumps(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _file_sha256(path):
    if not path or not os.path.isfile(path):
        return None
    resolved = os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))
    stat = os.stat(resolved)
    cache_key = (resolved, int(stat.st_size), int(stat.st_mtime_ns))
    cached = _FILE_SHA256_CACHE.get(cache_key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with open(resolved, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    _FILE_SHA256_CACHE.clear()
    _FILE_SHA256_CACHE[cache_key] = value
    return value


def _update_content_hash(digest, value):
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"tensor\0")
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"ndarray\0")
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(str(array.shape).encode("utf-8"))
        digest.update(array.tobytes())
        return
    if isinstance(value, dict):
        digest.update(b"dict\0")
        for key in sorted(value, key=lambda item: str(item)):
            _update_content_hash(digest, str(key))
            _update_content_hash(digest, value[key])
        return
    if isinstance(value, (list, tuple)):
        digest.update(b"sequence\0")
        for item in value:
            _update_content_hash(digest, item)
        return
    digest.update(_stable_json_dumps(value).encode("utf-8"))
    digest.update(b"\0")


def _content_sha256(value):
    digest = hashlib.sha256()
    _update_content_hash(digest, value)
    return digest.hexdigest()


def _badVFL_eval_cache_root(args):
    explicit_root = getattr(args, "badvfl_eval_cache_root", None)
    if explicit_root:
        return os.path.abspath(os.path.expanduser(str(explicit_root)))
    base_run_dir = getattr(args, "base_run_dir", None)
    if base_run_dir:
        return os.path.join(base_run_dir, "artifacts", "badvfl_poison_cache")
    artifact_dir = getattr(args, "artifact_dir", None)
    if artifact_dir:
        return os.path.join(artifact_dir, "badvfl_poison_cache")
    output_dir = getattr(args, "output_dir", ".")
    return os.path.join(output_dir, "artifacts", "badvfl_poison_cache")

def _badVFL_payload_summary(payload):
    if not isinstance(payload, dict):
        return {}
    keys = [
        "mode",
        "implementation_version",
        "source_class",
        "source_classes",
        "target_class",
        "requested_target_class",
        "selection_mode",
        "label_source",
        "poison_ratio",
        "poison_count",
        "budget_min_target_ratio",
        "budget_min_source_ratio",
        "budget_min_poison_count",
        "probe_top_k",
        "forced_source_classes",
        "forced_target_class",
        "min_target_pool",
        "target_pool_fallback",
        "window_size",
        "trigger_strength",
        "trigger_objective",
        "trigger_steps",
        "trigger_lr",
        "target_loss_weight",
        "eval_scope",
        "tabular_trigger_fraction",
        "tabular_trigger_std_mult",
        "lia_accuracy",
        "surrogate_lia_accuracy",
    ]
    summary = {key: payload.get(key) for key in keys if key in payload}
    for key in ["selection_diagnostics", "poison_diagnostics"]:
        value = payload.get(key)
        if isinstance(value, dict):
            summary[key] = value
    for key in ["aux_data", "aux_labels"]:
        value = payload.get(key)
        if torch.is_tensor(value):
            summary[key] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
    target_centroids = payload.get("target_embedding_centroids")
    if isinstance(target_centroids, dict):
        summary["target_embedding_centroids"] = {
            str(key): {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
            for key, value in target_centroids.items()
            if torch.is_tensor(value)
        }
    poison_ids = payload.get("poison_ids")
    if poison_ids is not None:
        summary["poison_id_count"] = len(poison_ids)
        summary["poison_id_head"] = [int(v) for v in list(poison_ids[:10])]
    source_ids = payload.get("source_ids")
    if source_ids is not None:
        summary["source_id_count"] = len(source_ids)
        summary["source_id_head"] = [int(v) for v in list(source_ids[:10])]
    return summary

def _tensor_stat_summary(value):
    if not torch.is_tensor(value):
        try:
            value = torch.as_tensor(value)
        except Exception:
            return None
    if value.numel() == 0:
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "numel": 0,
            "linf": None,
            "l2": None,
            "mean_abs": None,
            "min": None,
            "max": None,
        }
    tensor = value.detach().float().cpu()
    return {
        "shape": list(tensor.shape),
        "dtype": str(value.dtype),
        "numel": int(tensor.numel()),
        "linf": float(tensor.abs().max().item()),
        "l2": float(torch.linalg.vector_norm(tensor).item()),
        "mean_abs": float(tensor.abs().mean().item()),
        "min": float(tensor.min().item()),
        "max": float(tensor.max().item()),
    }

def _tecb_payload_summary(payload):
    if not isinstance(payload, dict) or payload.get("mode") != "TECB":
        return None
    known_ids = payload.get("known_target_ids")
    if known_ids is None:
        known_id_list = []
    elif torch.is_tensor(known_ids):
        known_id_list = [int(v) for v in known_ids.detach().cpu().flatten().tolist()]
    elif isinstance(known_ids, np.ndarray):
        known_id_list = [int(v) for v in known_ids.flatten().tolist()]
    else:
        known_id_list = [int(v) for v in list(known_ids)]
    delta_dict = payload.get("delta_dict") or {}
    delta_summary = {
        str(int(attacker)): _tensor_stat_summary(delta)
        for attacker, delta in delta_dict.items()
    }
    return {
        "mode": payload.get("mode"),
        "implementation_version": (
            payload.get("implementation_version")
            or payload.get("version")
        ),
        "version": payload.get("version"),
        "target_class": payload.get("target_class"),
        "known_target_id_count": len(known_id_list),
        "known_target_id_head": known_id_list[:10],
        "delta_parties": sorted(int(p) for p in delta_dict.keys()),
        "delta": delta_summary,
        "tecb_params": payload.get("tecb_params") or {},
    }

def _attach_tecb_payload_to_args(args, payload):
    if getattr(args, "AM", None) != "TECB" or not isinstance(payload, dict):
        return
    summary = _tecb_payload_summary(payload)
    if summary is None:
        return
    if payload.get("target_class") is not None:
        setattr(args, "tecb_target_class", int(payload["target_class"]))
    setattr(args, "tecb_known_target_id_count", int(summary.get("known_target_id_count", 0)))
    setattr(args, "tecb_delta_parties", summary.get("delta_parties", []))
    setattr(args, "tecb_payload_summary", summary)

def _attach_badvfl_payload_to_args(args, payload):
    if getattr(args, "AM", None) != "BadVFL" or not isinstance(payload, dict):
        return
    if payload.get("source_class") is not None:
        setattr(args, "badvfl_source_class", int(payload["source_class"]))
    source_classes = payload.get("source_classes")
    if source_classes is not None:
        setattr(args, "badvfl_source_classes", _normalize_int_list(source_classes))
    elif payload.get("source_class") is not None:
        setattr(args, "badvfl_source_classes", [int(payload["source_class"])])
    if payload.get("target_class") is not None:
        setattr(args, "badvfl_target_class", int(payload["target_class"]))
    if payload.get("requested_target_class") is not None:
        setattr(args, "badvfl_requested_target_class", int(payload["requested_target_class"]))
    if payload.get("label_source") is not None:
        setattr(args, "badvfl_label_source", payload["label_source"])
    if payload.get("lia_accuracy") is not None:
        setattr(args, "badvfl_lia_accuracy", float(payload["lia_accuracy"]))
    poison_ids = payload.get("poison_ids")
    if poison_ids is not None:
        setattr(args, "badvfl_poison_id_count", len(poison_ids))
    setattr(args, "badvfl_payload_summary", _badVFL_payload_summary(payload))

def _attach_attack_payload_to_args(args, payload):
    _attach_badvfl_payload_to_args(args, payload)
    _attach_tecb_payload_to_args(args, payload)

def _resolve_attack_target_label(args):
    if getattr(args, "AM", None) == "BadVFL" and getattr(args, "badvfl_target_class", None) is not None:
        return int(getattr(args, "badvfl_target_class"))
    if getattr(args, "AM", None) == "TECB" and getattr(args, "tecb_target_class", None) is not None:
        return int(getattr(args, "tecb_target_class"))
    return int(getattr(args, "label", 0))

def _badVFL_poison_cache_path(args, attacker_list, attacker_payload):
    if bool(getattr(args, "badvfl_disable_eval_cache", False)):
        return None
    base_run_identity = getattr(args, "base_run_dir", None)
    if base_run_identity is None and getattr(args, "DM", None) == "NONE":
        base_run_identity = getattr(args, "output_dir", None)
    if base_run_identity is None:
        return None
    checkpoint_identity = (
        getattr(args, "base_checkpoint_path", None)
        or base_run_identity
        or getattr(args, "checkpoint_path", None)
        or getattr(args, "run_name", None)
    )
    if checkpoint_identity and (
        getattr(args, "base_checkpoint_path", None)
        or getattr(args, "checkpoint_path", None)
    ):
        checkpoint_identity = os.path.realpath(
            os.path.abspath(os.path.expanduser(str(checkpoint_identity)))
        )
    checkpoint_sha256 = _file_sha256(checkpoint_identity)
    payload_sha256 = _content_sha256(attacker_payload)
    identity = {
        "format_version": BADVFL_EVAL_CACHE_FORMAT_VERSION,
        "identity_version": BADVFL_EVAL_CACHE_IDENTITY_VERSION,
        "dataset": getattr(args, "D", None),
        "parties": int(getattr(args, "P", 0)),
        "batch_size": int(getattr(args, "batch_size", 0)),
        "seed": int(getattr(args, "seed", 0)),
        "target_label": _resolve_attack_target_label(args),
        "attacker_list": [int(a) for a in attacker_list],
        "checkpoint_identity": checkpoint_identity,
        "checkpoint_sha256": checkpoint_sha256,
        "attack_payload_sha256": payload_sha256,
        "badvfl_surrogate_epochs": int(getattr(args, "badvfl_surrogate_epochs", 0)),
        "badvfl_surrogate_hidden": int(getattr(args, "badvfl_surrogate_hidden", 0)),
        "badvfl_label_source": getattr(args, "badvfl_label_source", None),
        "badvfl_forced_source_classes": getattr(args, "badvfl_forced_source_classes", None),
        "badvfl_forced_target_class": getattr(args, "badvfl_forced_target_class", None),
        "badvfl_min_target_pool": int(getattr(args, "badvfl_min_target_pool", 0) or 0),
        "badvfl_target_pool_fallback": getattr(args, "badvfl_target_pool_fallback", None),
        "badvfl_window_size": int(getattr(args, "badvfl_window_size", 0)),
        "badvfl_trigger_strength": float(getattr(args, "badvfl_trigger_strength", 0.0)),
        "badvfl_trigger_objective": getattr(args, "badvfl_trigger_objective", None),
        "badvfl_trigger_steps": int(getattr(args, "badvfl_trigger_steps", 0)),
        "badvfl_trigger_lr": float(getattr(args, "badvfl_trigger_lr", 0.0)),
        "badvfl_target_loss_weight": float(getattr(args, "badvfl_target_loss_weight", 0.0)),
        "badvfl_eval_scope": getattr(args, "badvfl_eval_scope", None),
        "badvfl_eval_trigger_mode": getattr(
            args, "badvfl_eval_trigger_mode", "legacy"
        ),
        "badvfl_eval_trigger_batch_size": int(
            getattr(args, "badvfl_eval_trigger_batch_size", 64) or 64
        ),
        "badvfl_eval_trigger_implementation": (
            BADVFL_BATCHED_TRIGGER_IMPLEMENTATION_VERSION
            if getattr(args, "badvfl_eval_trigger_mode", "legacy")
            == "batched"
            else "legacy_single_sample_v1"
        ),
        "badvfl_tabular_trigger_fraction": float(getattr(args, "badvfl_tabular_trigger_fraction", 0.0)),
        "badvfl_tabular_trigger_std_mult": float(getattr(args, "badvfl_tabular_trigger_std_mult", 0.0)),
        "payload": _badVFL_payload_summary(attacker_payload),
    }
    identity_sha256 = hashlib.sha256(
        _stable_json_dumps(identity).encode("utf-8")
    ).hexdigest()
    setattr(args, "badvfl_eval_cache_identity_sha256", identity_sha256)
    setattr(args, "badvfl_eval_cache_checkpoint_sha256", checkpoint_sha256)
    setattr(args, "badvfl_eval_cache_payload_sha256", payload_sha256)
    digest = identity_sha256[:16]
    root = _badVFL_eval_cache_root(args)
    return os.path.join(root, f"poisoned_eval_{digest}.pt")

def _resolve_paper_defense_name(args):
    if args.DM == "NONE":
        return "No defense"
    if args.DM == "XDM_DU":
        mode = getattr(args, "threshold_mode", "fixed_alpha")
        runtime = Defense.get_detector_runtime_metadata(args)
        detector_mode = runtime.get("effective_detector_mode") or runtime["requested_detector_mode"]
        requested_multiplicity = runtime["requested_passive_multiplicity"]
        passive_multiplicity = runtime.get("effective_passive_multiplicity") or requested_multiplicity
        if requested_multiplicity == "auto":
            multiplicity_label = f"AUTO[{passive_multiplicity.upper()}]"
        else:
            multiplicity_label = passive_multiplicity.upper()
        union_suffix = (
            "-DualUnion"
            if Defense._resolve_dual_value_union(args)
            else ""
        )
        if detector_mode == "joint_pvalue":
            base_name = "MC-XDM-VFL" if mode == "adaptive_mc_pure" else "XDM-VFL"
            return f"{base_name}{union_suffix}-{multiplicity_label}"
        if detector_mode == "joint_fisher":
            base_name = "MC-XDM-VFL" if mode == "adaptive_mc_pure" else "XDM-VFL"
            return f"{base_name}{union_suffix}-Fisher-{multiplicity_label}"
        if detector_mode == "passive_pvalue":
            base_name = "MC-XDM-VFL" if mode == "adaptive_mc_pure" else "XDM-VFL"
            return f"{base_name}{union_suffix}-PassiveP-{multiplicity_label}"
        if detector_mode == "passive_threshold":
            base_name = "MC-XDM-VFL" if mode == "adaptive_mc_pure" else "XDM-VFL"
            return f"{base_name}{union_suffix}-PassiveThreshold"
        if detector_mode == "passive_maxT":
            base_name = "MC-XDM-VFL" if mode == "adaptive_mc_pure" else "XDM-VFL"
            suffix = "-AUTO" if requested_multiplicity == "auto" else ""
            return f"{base_name}{union_suffix}-PassiveMaxT{suffix}"
        if detector_mode == "joint_maxT":
            base_name = "MC-XDM-VFL" if mode == "adaptive_mc_pure" else "XDM-VFL"
            suffix = "-AUTO" if requested_multiplicity == "auto" else ""
            return f"{base_name}{union_suffix}-JointMaxT{suffix}"
        if mode == "fixed_alpha":
            return "XDM-VFL"
        if mode == "adaptive_mc_pure":
            return "MC-XDM"
        return f"XDM_DU[{mode}]"
    mapping = {
        "VFLIP": "VFLIP",
        "excluded": "excluded",
        "excluded": "excluded",
        "excluded": "Neural Cleanse",
        "excluded": "excluded",
        "excluded": "excluded",
        "excluded": "BTI-DBF-U-Emb",
        "excluded": "BTI-DBF-P-Emb",
        "NTL_LMAE": "NTL-LMAE",
        "SHAP": "Shapley repair",
        "XDM_DU_excluded": "XDM_DU_excluded",
        "XDM_DU_excluded": "XDM_DU_excluded",
    }
    return mapping.get(args.DM, args.DM)

def _uses_separate_defense_predictions(args):
    return args.DM in ["VFLIP", "SHAP", "XDM_DU", "XDM_DU_excluded", "XDM_DU_excluded", "excluded", "excluded", "excluded", "excluded", "excluded", "excluded", "NTL_LMAE"]

def _save_eval_summary(args, phase, baseline_metrics, defense_metrics, reported_metrics, extras=None):
    clean_reference = None
    if phase == "poisoned":
        clean_path = os.path.join(args.metric_dir, f"summary_clean_{Defense.get_run_suffix(args)}.json")
        clean_reference = _load_json_if_exists(clean_path)
        if isinstance(clean_reference, dict):
            _add_attack_uplift_fields(baseline_metrics, clean_reference.get("baseline"))
            _add_attack_uplift_fields(defense_metrics, clean_reference.get("defense_metrics"))
            reported_clean = clean_reference.get("reported")
            if reported_clean is None:
                reported_clean = clean_reference.get("defense_metrics") or clean_reference.get("baseline")
            _add_attack_uplift_fields(reported_metrics, reported_clean)

    detector_runtime = Defense.get_detector_runtime_metadata(args)
    payload = {
        "phase": phase,
        "run_name": getattr(args, "run_name", None),
        "run_suffix": Defense.get_run_suffix(args),
        "output_dir": getattr(args, "output_dir", None),
        "dataset": args.D,
        "parties": args.P,
        "attack": args.AM,
        "defense": args.DM,
        **({
            "repair_mae_artifact": getattr(args, "repair_mae_artifact"),
            "repair_mae_label": "corrected_mae",
        } if getattr(args, "repair_mae_artifact", None) else {}),
        "paper_defense_name": _resolve_paper_defense_name(args),
        "threshold_mode": getattr(args, "threshold_mode", None),
        "detector_mode": Defense._resolve_detector_mode(args),
        "effective_detector_mode": detector_runtime.get("effective_detector_mode"),
        "shapley_value_function": Defense._resolve_shapley_value_function(args),
        "detection_policy": (
            "predicted_probability_or_logit_margin"
            if Defense._resolve_dual_value_union(args)
            else Defense._resolve_shapley_value_function(args)
        ),
        "dual_value_union": Defense._resolve_dual_value_union(args),
        "dual_union_target_fpr": getattr(args, "dual_union_target_fpr", None),
        "dual_union_calibration_folds": getattr(
            args, "dual_union_calibration_folds", None
        ),
        "adaptive_attack_mode": "none",
        "adaptive_attack_steps": getattr(args, "adaptive_attack_steps", None),
        "adaptive_attack_warmup_steps": getattr(args, "adaptive_attack_warmup_steps", None),
        "adaptive_attack_restarts": getattr(args, "adaptive_attack_restarts", None),
        "adaptive_attack_restart_seed": getattr(args, "adaptive_attack_restart_seed", None),
        "adaptive_attack_restart_scale": getattr(args, "adaptive_attack_restart_scale", None),
        "adaptive_attack_target_margin": getattr(args, "adaptive_attack_target_margin", None),
        "adaptive_attack_evasion_weight": getattr(args, "adaptive_attack_evasion_weight", None),
        "adaptive_attack_safe_score": getattr(args, "adaptive_attack_safe_score", None),
        "adaptive_attack_budget_scale": getattr(args, "adaptive_attack_budget_scale", None),
        "adaptive_attack_max_samples": getattr(args, "adaptive_attack_max_samples", None),
        "adaptive_attack_subset_chunk_size": getattr(args, "adaptive_attack_subset_chunk_size", None),
        "badvfl_eval_cache_identity_sha256": getattr(
            args, "badvfl_eval_cache_identity_sha256", None
        ),
        "badvfl_eval_cache_checkpoint_sha256": getattr(
            args, "badvfl_eval_cache_checkpoint_sha256", None
        ),
        "badvfl_eval_cache_payload_sha256": getattr(
            args, "badvfl_eval_cache_payload_sha256", None
        ),
        "repair_mode": Defense._resolve_repair_mode(args),
        "drop_baseline": Defense._resolve_drop_baseline(args),
        "passive_multiplicity": Defense._resolve_passive_multiplicity(args),
        "effective_passive_multiplicity": detector_runtime.get("effective_passive_multiplicity"),
        "detector_runtime_selection": detector_runtime,
        "alpha_active": Defense._resolve_alpha_active(args),
        "alpha_family": Defense._resolve_alpha_family(args),
        "party_ratio_gamma": Defense._resolve_party_ratio_gamma(args),
        "conflict_agg_mode": Defense._resolve_conflict_agg_mode(args),
        "conflict_score_threshold": Defense._resolve_conflict_score_threshold(args),
        "seed": getattr(args, "seed", None),
        "tie_rand_seed": getattr(args, "tie_rand_seed", None),
        "lr_main": getattr(args, "lr_main", None),
        "epochs": getattr(args, "epochs", None),
        "batch_size": getattr(args, "batch_size", None),
        "poison_ratio": getattr(args, "poison_ratio", None),
        "vflmonitor_fast_eval": getattr(args, "vflmonitor_fast_eval", None),
        "vflmonitor_fast_batch_size": getattr(args, "vflmonitor_fast_batch_size", None),
        "target_label": _resolve_attack_target_label(args),
        "requested_target_label": getattr(args, "label", None),
        "badvfl_source_class": getattr(args, "badvfl_source_class", None),
        "badvfl_source_classes": getattr(args, "badvfl_source_classes", None),
        "badvfl_target_class": getattr(args, "badvfl_target_class", None),
        "badvfl_requested_target_class": getattr(args, "badvfl_requested_target_class", None),
        "badvfl_lia_accuracy": getattr(args, "badvfl_lia_accuracy", None),
        "badvfl_poison_id_count": getattr(args, "badvfl_poison_id_count", None),
        "badvfl_payload": getattr(args, "badvfl_payload_summary", None),
        "badvfl_eval_trigger_mode": getattr(
            args, "badvfl_eval_trigger_mode", None
        ),
        "badvfl_eval_trigger_batch_size": getattr(
            args, "badvfl_eval_trigger_batch_size", None
        ),
        "badvfl_eval_trigger_verify_samples": getattr(
            args, "badvfl_eval_trigger_verify_samples", None
        ),
        "tecb_target_class": getattr(args, "tecb_target_class", None),
        "tecb_known_target_count": getattr(args, "tecb_known_target_count", None),
        "tecb_known_target_ratio": getattr(args, "tecb_known_target_ratio", None),
        "tecb_known_target_id_count": getattr(args, "tecb_known_target_id_count", None),
        "tecb_cbp_start_epoch": getattr(args, "tecb_cbp_start_epoch", None),
        "tecb_cbp_epochs": getattr(args, "tecb_cbp_epochs", None),
        "tecb_enable_tga": getattr(args, "tecb_enable_tga", None),
        "tecb_tga_start_epoch": getattr(args, "tecb_tga_start_epoch", None),
        "tecb_tga_epochs": getattr(args, "tecb_tga_epochs", None),
        "tecb_lambda_tga": getattr(args, "tecb_lambda_tga", None),
        "tecb_tga_poison_multiplier": getattr(args, "tecb_tga_poison_multiplier", None),
        "tecb_tga_loss_mode": getattr(args, "tecb_tga_loss_mode", None),
        "tecb_eps": getattr(args, "tecb_eps", None),
        "tecb_alpha": getattr(args, "tecb_alpha", None),
        "tecb_delta_init": getattr(args, "tecb_delta_init", None),
        "tecb_eval_scope": getattr(args, "tecb_eval_scope", None),
        "tecb_delta_parties": getattr(args, "tecb_delta_parties", None),
        "tecb_payload": getattr(args, "tecb_payload_summary", None),
        "baseline": baseline_metrics,
        "defense_metrics": defense_metrics,
        "reported": reported_metrics,
    }
    if clean_reference is not None:
        payload["clean_reference_path"] = os.path.join(
            args.metric_dir,
            f"summary_clean_{Defense.get_run_suffix(args)}.json",
        )
    if extras is not None:
        payload["extras"] = extras
    path = os.path.join(args.metric_dir, f"summary_{phase}_{Defense.get_run_suffix(args)}.json")
    _save_json(path, payload)
    return path

def _prepare_attacker_target_device_dict(attacker_target_vec_dict, device):
    prepared = {}
    for attacker, target in (attacker_target_vec_dict or {}).items():
        if torch.is_tensor(target):
            tensor = target.detach().to(device=device, dtype=torch.float32)
        else:
            tensor = torch.as_tensor(target, device=device, dtype=torch.float32)
        if tensor.ndim == 0:
            tensor = tensor.view(1)
        elif tensor.ndim > 1:
            tensor = tensor.reshape(-1, tensor.shape[-1])[0]
        tensor = tensor.contiguous()
        prepared[int(attacker)] = tensor
    return prepared

def _make_target_label_tensor(reference_tensor, target_label):
    return torch.full_like(reference_tensor, int(target_label))

def _flagged_passive_to_sample_mask(flagged_passive_dict):
    return torch.as_tensor([len(flagged) > 0 for flagged in flagged_passive_dict], dtype=torch.bool)

def _get_threshold_variants(defense_output, args, static_class_dict):
    dual_payload = _dual_value_union_payload(defense_output)
    if dual_payload is not None:
        selected_values = dual_payload.get("selected_value_functions") or [
            "predicted_probability", "logit_margin"
        ]
        display_branch = (
            (dual_payload.get("branches") or {}).get(selected_values[0]) or {}
        )
        detector_context = display_branch.get("detector_context")
        if Defense._uses_mc_pvalue_detector(args):
            Defense.apply_detector_runtime_selection(args, detector_context)
        return {
            "current": {
                "label": "dual_value_union_calibrated",
                "mode": "dual_value_union",
                "alpha_base": dual_payload.get("risk_threshold"),
                "alpha_base_source": dual_payload.get("calibration_source"),
                "static_class_dict": (
                    display_branch.get("static_class_dict")
                    or static_class_dict
                ),
                "detector_context": detector_context,
                "threshold_json": dual_payload.get("calibration_path"),
                "comparison_note": (
                    "Union uses one calibrated risk threshold; legacy "
                    "adaptive-vs-fixed threshold variants are not applicable."
                ),
            }
        }

    variants = None
    if isinstance(defense_output, dict):
        variants = defense_output.get("threshold_variants")
    if variants:
        current_context = (variants.get("current") or {}).get("detector_context")
        if current_context is None and isinstance(defense_output, dict):
            current_context = defense_output.get("detector_context")
        if Defense._uses_mc_pvalue_detector(args):
            Defense.apply_detector_runtime_selection(args, current_context)
        return variants
    detector_context = None
    if isinstance(defense_output, dict):
        detector_context = defense_output.get("detector_context")
    if static_class_dict is None:
        return {}
    if Defense._uses_mc_pvalue_detector(args):
        Defense.apply_detector_runtime_selection(args, detector_context)
    return {
        "current": {
            "label": getattr(args, "threshold_mode", "current"),
            "mode": getattr(args, "threshold_mode", "fixed_alpha"),
            "alpha_base": Defense._resolve_alpha_base(args),
            "alpha_base_source": Defense._resolve_alpha_base_source(args),
            "static_class_dict": static_class_dict,
            "detector_context": detector_context,
        }
    }


def _detect_flagged_passives(preded_shapley_dict, static_class_dict, pred_c, args, detector_context=None, debug_state=None):
    dual_payload = getattr(args, "_dual_value_union_payload", None)
    logit_shapley = (
        preded_shapley_dict.get("_dual_logit_margin")
        if isinstance(preded_shapley_dict, dict)
        else None
    )
    if (
        isinstance(dual_payload, dict)
        and dual_payload.get("enabled")
        and isinstance(logit_shapley, dict)
    ):
        branches = dual_payload.get("branches") or {}
        probability_context = (
            branches.get("predicted_probability") or {}
        ).get("detector_context")
        logit_context = (
            branches.get("logit_margin") or {}
        ).get("detector_context")
        probability_shapley = {
            participant: preded_shapley_dict[participant]
            for participant in range(args.P)
        }
        probability_evidence = Defense.compute_mc_pvalue_sample_evidence(
            probability_shapley,
            pred_c,
            args,
            probability_context,
        )
        logit_evidence = Defense.compute_mc_pvalue_sample_evidence(
            logit_shapley,
            pred_c,
            args,
            logit_context,
        )
        risks, flagged_passive_dict, routes = Defense.dual_value_union_decisions(
            probability_evidence,
            logit_evidence,
            dual_payload["risk_threshold"],
            selected_value_functions=dual_payload.get(
                "selected_value_functions"
            ),
        )
        _update_dual_union_debug(
            args,
            probability_evidence,
            logit_evidence,
            flagged_passive_dict,
            risks,
            routes,
        )
        attacker_list = [
            int(participant)
            for participant in getattr(args, "attacker_list", [])
        ]
        attacker_exceed_counts = {
            participant: 0 for participant in attacker_list
        }
        participant_exceed_in_conflict = {
            participant: 0 for participant in range(args.P)
        }
        for parties in flagged_passive_dict:
            for participant in parties:
                participant = int(participant)
                participant_exceed_in_conflict[participant] += 1
                if participant in attacker_exceed_counts:
                    attacker_exceed_counts[participant] += 1
        return (
            flagged_passive_dict,
            sum(bool(parties) for parties in flagged_passive_dict),
            attacker_exceed_counts,
            participant_exceed_in_conflict,
        )
    return Defense.how_many_data_over_threshold(
        preded_shapley_dict,
        static_class_dict,
        pred_c,
        args,
        detector_context=detector_context,
        debug_state=debug_state,
    )


def _dual_value_union_payload(defense_output):
    payload = (
        defense_output.get("dual_value_union")
        if isinstance(defense_output, dict)
        else None
    )
    if isinstance(payload, dict) and payload.get("enabled"):
        return payload
    return None


def _detect_dual_value_union(model, vec, pred_c, args, defense_output):
    payload = _dual_value_union_payload(defense_output)
    if payload is None:
        raise ValueError("Dual-value union payload is missing or disabled")
    branches = payload.get("branches") or {}
    probability_context = (
        branches.get("predicted_probability") or {}
    ).get("detector_context")
    logit_context = (
        branches.get("logit_margin") or {}
    ).get("detector_context")
    if probability_context is None or logit_context is None:
        raise ValueError("Dual-value union detector contexts are incomplete")

    dual_shapley = Defense.do_predicted_class_dual_value_shapley(
        model, vec, args
    )
    probability_evidence = Defense.compute_mc_pvalue_sample_evidence(
        dual_shapley["predicted_probability"],
        pred_c,
        args,
        probability_context,
    )
    logit_evidence = Defense.compute_mc_pvalue_sample_evidence(
        dual_shapley["logit_margin"],
        pred_c,
        args,
        logit_context,
    )
    risks, flagged_passive_dict, routes = (
        Defense.dual_value_union_decisions(
            probability_evidence,
            logit_evidence,
            payload["risk_threshold"],
            selected_value_functions=payload.get(
                "selected_value_functions"
            ),
        )
    )
    _update_dual_union_debug(
        args,
        probability_evidence,
        logit_evidence,
        flagged_passive_dict,
        risks,
        routes,
    )
    attacker_list = [int(p) for p in getattr(args, "attacker_list", [])]
    attacker_exceed_counts = {
        participant: 0 for participant in attacker_list
    }
    participant_exceed_in_conflict = {
        participant: 0 for participant in range(args.P)
    }
    for parties in flagged_passive_dict:
        for participant in parties:
            participant_exceed_in_conflict[int(participant)] += 1
            if int(participant) in attacker_exceed_counts:
                attacker_exceed_counts[int(participant)] += 1
    conflict_sample_count = sum(
        bool(parties) for parties in flagged_passive_dict
    )
    return (
        dual_shapley,
        flagged_passive_dict,
        conflict_sample_count,
        attacker_exceed_counts,
        participant_exceed_in_conflict,
        risks,
        routes,
    )


def _detector_debug_enabled(args):
    return bool(getattr(args, "detector_debug", False)) and Defense._uses_mc_pvalue_detector(args)


def _new_dual_union_debug_state(args):
    payload = getattr(args, "_dual_value_union_payload", None) or {}
    return {
        "policy": payload.get("policy"),
        "risk_threshold": payload.get("risk_threshold"),
        "target_fpr": payload.get("target_fpr"),
        "calibration_source": payload.get("calibration_source"),
        "calibration_samples": payload.get("calibration_samples"),
        "calibration_empirical_fpr": payload.get(
            "calibration_empirical_fpr"
        ),
        "samples": 0,
        "union_flagged": 0,
        "probability_flagged": 0,
        "logit_flagged": 0,
        "both_flagged": 0,
        "probability_only_flagged": 0,
        "logit_only_flagged": 0,
        "attacker_selected": 0,
        "route_counts": {
            "predicted_probability": 0,
            "logit_margin": 0,
            "tie": 0,
        },
        "selected_party_counts": {},
        "probability_risks": [],
        "logit_risks": [],
        "union_risks": [],
    }


def _update_dual_union_debug(
    args,
    probability_evidence,
    logit_evidence,
    union_flags,
    union_risks,
    routes,
):
    state = getattr(args, "_dual_union_debug_state", None)
    if state is None:
        return
    threshold = float(state["risk_threshold"])
    selected_values = set(
        (getattr(args, "_dual_value_union_payload", None) or {}).get(
            "selected_value_functions",
            ["predicted_probability", "logit_margin"],
        )
    )
    probability_flags = (
        Defense.calibrated_flags_from_mc_evidence(
            probability_evidence, threshold
        )
        if "predicted_probability" in selected_values
        else [set() for _ in probability_evidence]
    )
    logit_flags = (
        Defense.calibrated_flags_from_mc_evidence(
            logit_evidence, threshold
        )
        if "logit_margin" in selected_values
        else [set() for _ in logit_evidence]
    )
    attacker_set = {
        int(participant)
        for participant in getattr(args, "attacker_list", [])
    }
    for index, parties in enumerate(union_flags):
        probability_selected = bool(probability_flags[index])
        logit_selected = bool(logit_flags[index])
        state["samples"] += 1
        state["union_flagged"] += int(bool(parties))
        state["probability_flagged"] += int(probability_selected)
        state["logit_flagged"] += int(logit_selected)
        state["both_flagged"] += int(
            probability_selected and logit_selected
        )
        state["probability_only_flagged"] += int(
            probability_selected and not logit_selected
        )
        state["logit_only_flagged"] += int(
            logit_selected and not probability_selected
        )
        state["attacker_selected"] += int(bool(set(parties) & attacker_set))
        route = routes[index]
        state["route_counts"][route] = (
            state["route_counts"].get(route, 0) + 1
        )
        for participant in parties:
            key = str(int(participant))
            state["selected_party_counts"][key] = (
                state["selected_party_counts"].get(key, 0) + 1
            )
        probability_risk = float(
            probability_evidence[index].get("risk", 0.0)
        )
        logit_risk = float(logit_evidence[index].get("risk", 0.0))
        state["probability_risks"].append(probability_risk)
        state["logit_risks"].append(logit_risk)
        state["union_risks"].append(float(union_risks[index]))


def _summarize_debug_values(values):
    if not values:
        return {
            "count": 0,
            "min": None,
            "q05": None,
            "median": None,
            "q95": None,
            "max": None,
            "mean": None,
        }
    array = np.asarray(values, dtype=float)
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "q05": float(np.quantile(array, 0.05)),
        "median": float(np.quantile(array, 0.50)),
        "q95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def _finalize_dual_union_debug_state(state):
    if state is None:
        return None
    total = max(int(state.get("samples", 0)), 1)
    payload = {
        key: value
        for key, value in state.items()
        if key not in {
            "probability_risks", "logit_risks", "union_risks"
        }
    }
    for key in [
        "union_flagged",
        "probability_flagged",
        "logit_flagged",
        "both_flagged",
        "probability_only_flagged",
        "logit_only_flagged",
        "attacker_selected",
    ]:
        payload[f"{key}_rate"] = float(payload.get(key, 0) / total)
    payload["risk_summary"] = {
        "predicted_probability": _summarize_debug_values(
            state.get("probability_risks", [])
        ),
        "logit_margin": _summarize_debug_values(
            state.get("logit_risks", [])
        ),
        "union": _summarize_debug_values(
            state.get("union_risks", [])
        ),
    }
    return payload


def _init_detector_debug_states(threshold_variants, args):
    if not _detector_debug_enabled(args) or not threshold_variants:
        return None
    if getattr(args, "_dual_value_union_payload", None) is not None:
        args._dual_union_debug_state = _new_dual_union_debug_state(args)
        return {}

    max_records = max(int(getattr(args, "detector_debug_max_records", 0)), 0)
    states = {}
    for variant_name, variant_info in threshold_variants.items():
        states[variant_name] = Defense.make_joint_pvalue_debug_state(
            args,
            variant_name=variant_name,
            max_records=max_records,
            detector_context=variant_info.get("detector_context"),
        )
    return states


def _save_detector_debug_payload(tag, debug_states, threshold_variants, args):
    dual_state = getattr(args, "_dual_union_debug_state", None)
    if dual_state is not None:
        path = os.path.join(
            args.metric_dir,
            f"detector_debug_{tag}_{Defense.get_run_suffix(args)}.json",
        )
        dual_payload = getattr(args, "_dual_value_union_payload", None) or {}
        _save_json(path, {
            "tag": tag,
            "run_suffix": Defense.get_run_suffix(args),
            "detection_policy": "predicted_probability_or_logit_margin",
            "paper_defense_name": _resolve_paper_defense_name(args),
            "detector_mode": Defense._resolve_detector_mode(args),
            "passive_multiplicity": Defense._resolve_passive_multiplicity(args),
            "union": _finalize_dual_union_debug_state(dual_state),
            "branch_runtime": {
                name: branch.get("runtime_selection")
                for name, branch in (
                    dual_payload.get("branches") or {}
                ).items()
            },
            "threshold_comparison_applicable": False,
        })
        return path
    if not debug_states:
        return None

    variants_payload = {}
    for variant_name, state in debug_states.items():
        finalized = Defense.finalize_joint_pvalue_debug_state(state)
        variant_info = (threshold_variants or {}).get(variant_name, {})
        if finalized is None:
            continue
        finalized["label"] = variant_info.get("label", variant_name)
        finalized["mode"] = variant_info.get("mode")
        finalized["alpha_base"] = variant_info.get("alpha_base")
        finalized["alpha_base_source"] = variant_info.get("alpha_base_source")
        finalized["threshold_json"] = variant_info.get("threshold_json")
        variants_payload[variant_name] = finalized

    path = os.path.join(args.metric_dir, f"detector_debug_{tag}_{Defense.get_run_suffix(args)}.json")
    current_selection = (
        variants_payload.get("current", {}).get("multiplicity_selection")
        or Defense.get_detector_runtime_metadata(args)
    )
    _save_json(path, {
        "tag": tag,
        "run_suffix": Defense.get_run_suffix(args),
        "detector_mode": Defense._resolve_detector_mode(args),
        "effective_detector_mode": current_selection.get("effective_detector_mode"),
        "passive_multiplicity": Defense._resolve_passive_multiplicity(args),
        "effective_passive_multiplicity": current_selection.get("effective_passive_multiplicity"),
        "detector_runtime_selection": current_selection,
        "alpha_active": Defense._resolve_alpha_active(args),
        "alpha_family": Defense._resolve_alpha_family(args),
        "variants": variants_payload,
    })
    return path

def _init_threshold_variant_metrics(threshold_variants):
    metrics = {}
    for name, info in threshold_variants.items():
        metrics[name] = {
            "label": info.get("label", name),
            "mode": info.get("mode"),
            "alpha_base": info.get("alpha_base"),
            "alpha_base_source": info.get("alpha_base_source"),
            "threshold_json": info.get("threshold_json"),
            "flagged_samples": 0,
            "total_samples": 0,
            "attacker_exceed_counts": {},
            "participant_conflict_counts": {},
        }
    return metrics

def _merge_count_dict(dst, src):
    for k, v in src.items():
        key = str(k)
        dst[key] = dst.get(key, 0) + int(v)

def _update_threshold_variant_detection(metrics_entry, batch_size, conflict_sample_count,
                                        attacker_exceed_counts_batch, participant_exceed_batch):
    metrics_entry["total_samples"] += int(batch_size)
    metrics_entry["flagged_samples"] += int(conflict_sample_count)
    _merge_count_dict(metrics_entry["attacker_exceed_counts"], attacker_exceed_counts_batch)
    _merge_count_dict(metrics_entry["participant_conflict_counts"], participant_exceed_batch)

def _finalize_threshold_variant_metrics(metrics_dict):
    payload = {}
    for name, info in metrics_dict.items():
        total = max(int(info.get("total_samples", 0)), 1)
        flagged = int(info.get("flagged_samples", 0))
        item = {
            "label": info.get("label"),
            "mode": info.get("mode"),
            "alpha_base": info.get("alpha_base"),
            "alpha_base_source": info.get("alpha_base_source"),
            "threshold_json": info.get("threshold_json"),
            "flagged_samples": flagged,
            "total_samples": int(info.get("total_samples", 0)),
            "flagged_rate": flagged / total,
            "attacker_exceed_counts": info.get("attacker_exceed_counts", {}),
            "participant_conflict_counts": info.get("participant_conflict_counts", {}),
        }
        for key in ["correct", "target_hits", "mask_target_hits", "mask_total", "flagged_target_label_samples"]:
            if key in info:
                item[key] = int(info[key])
        if "correct" in info:
            item["acc"] = info["correct"] / total
        if "target_hits" in info:
            item["asr_all"] = info["target_hits"] / total
        if "mask_target_hits" in info:
            denom = max(int(info.get("mask_total", 0)), 1)
            item["asr_mask"] = info["mask_target_hits"] / denom
        payload[name] = item
    return payload

def _print_threshold_variant_summary(tag, payload):
    print(f"[ThresholdCompare][{tag}]")
    for name, item in payload.items():
        line = (
            f"  {name} ({item.get('label')}) | flagged={item.get('flagged_samples', 0)}/"
            f"{item.get('total_samples', 0)} ({item.get('flagged_rate', 0.0):.4f})"
        )
        if "acc" in item:
            line += f" | acc={item['acc']:.4f}"
        if "asr_all" in item:
            line += f" | asr={item['asr_all']:.4f}"
        if "asr_mask" in item:
            line += f" | asr_mask={item['asr_mask']:.4f}"
        if "flagged_target_label_samples" in item:
            line += f" | flagged_target_label={item['flagged_target_label_samples']}"
        print(line)


def _save_threshold_compare_csv(tag, payload, args):
    path = os.path.join(args.metric_dir, f"threshold_compare_{tag}_{Defense.get_run_suffix(args)}.csv")
    fieldnames = [
        "variant",
        "label",
        "mode",
        "alpha_base",
        "alpha_base_source",
        "flagged_samples",
        "total_samples",
        "flagged_rate",
        "correct",
        "acc",
        "target_hits",
        "asr_all",
        "mask_target_hits",
        "mask_total",
        "asr_mask",
        "flagged_target_label_samples",
        "threshold_json",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for variant_name, item in payload.items():
            row = {"variant": variant_name}
            row.update({key: item.get(key) for key in fieldnames if key != "variant"})
            writer.writerow(row)
    return path


def _plot_grouped_metrics(ax, payload, metric_specs, title, y_label):
    variant_names = list(payload.keys())
    if not variant_names:
        ax.set_visible(False)
        return

    x = np.arange(len(metric_specs), dtype=np.float64)
    width = 0.8 / max(len(variant_names), 1)
    max_val = 0.0

    for idx, variant_name in enumerate(variant_names):
        item = payload[variant_name]
        values = [float(item.get(metric_key, 0.0) or 0.0) for metric_key, _ in metric_specs]
        offsets = x - 0.4 + (width / 2.0) + (idx * width)
        bars = ax.bar(offsets, values, width=width, label=item.get("label", variant_name))
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{value:.4f}",
                    ha="center", va="bottom", fontsize=8, rotation=90)
        max_val = max(max_val, max(values, default=0.0))

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_specs])
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.grid(axis="y", alpha=0.25)
    if max_val > 0:
        ax.set_ylim(0, max_val * 1.18)
    ax.legend()


def _save_threshold_compare_overview_plot(tag, payload, args):
    rate_specs = [("flagged_rate", "Flagged Rate"), ("acc", "ACC")]
    count_specs = [("flagged_samples", "Flagged"), ("correct", "Correct")]
    if any("asr_all" in item for item in payload.values()):
        rate_specs.extend([("asr_all", "ASR"), ("asr_mask", "ASR Masked")])
        count_specs.extend([("target_hits", "Target Hits"), ("mask_target_hits", "Masked Target Hits")])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    _plot_grouped_metrics(axes[0], payload, rate_specs, f"{tag.title()} Threshold Comparison (Rates)", "Rate")
    _plot_grouped_metrics(axes[1], payload, count_specs, f"{tag.title()} Threshold Comparison (Counts)", "Count")
    fig.tight_layout()

    path = os.path.join(
        getattr(args, "compare_plot_dir", args.metric_dir),
        f"threshold_compare_{tag}_overview_{Defense.get_run_suffix(args)}.png"
    )
    fig.savefig(path)
    plt.close(fig)
    return path


def _save_threshold_compare_advantage_plot(tag, payload, args):
    if "current" not in payload or "fixed_reference" not in payload:
        return None

    current = payload["current"]
    reference = payload["fixed_reference"]
    metric_specs = [
        ("acc", "ACC", 1.0),
        ("flagged_rate", "Flagged Rate", -1.0),
    ]
    if "asr_all" in current and "asr_all" in reference:
        metric_specs.extend([
            ("asr_all", "ASR", -1.0),
            ("asr_mask", "ASR Masked", -1.0),
        ])

    labels = []
    deltas = []
    for metric_key, label, direction in metric_specs:
        if metric_key not in current or metric_key not in reference:
            continue
        delta = direction * (float(current[metric_key]) - float(reference[metric_key]))
        labels.append(label)
        deltas.append(delta)

    if not deltas:
        return None

    colors = ["#2ca02c" if value >= 0 else "#d62728" for value in deltas]
    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, deltas, color=colors)
    for bar, value in zip(bars, deltas):
        ax.text(value, bar.get_y() + bar.get_height() / 2.0, f"{value:+.4f}",
                va="center", ha="left" if value >= 0 else "right", fontsize=9)
    ax.axvline(0.0, color="black", linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Positive means current variant is better")
    ax.set_title(f"{tag.title()} Current vs Fixed Reference Advantage")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    path = os.path.join(
        getattr(args, "compare_plot_dir", args.metric_dir),
        f"threshold_compare_{tag}_advantage_{Defense.get_run_suffix(args)}.png"
    )
    fig.savefig(path)
    plt.close(fig)
    return path


def _load_threshold_compare_payload(path):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def _try_build_threshold_compare_dashboard(args):
    run_suffix = Defense.get_run_suffix(args)
    clean_path = os.path.join(args.metric_dir, f"threshold_compare_clean_{run_suffix}.json")
    poisoned_path = os.path.join(args.metric_dir, f"threshold_compare_poisoned_{run_suffix}.json")
    clean_data = _load_threshold_compare_payload(clean_path)
    poisoned_data = _load_threshold_compare_payload(poisoned_path)
    if clean_data is None or poisoned_data is None:
        return {}

    clean_payload = clean_data.get("threshold_variants", {})
    poisoned_payload = poisoned_data.get("threshold_variants", {})
    summary_csv_path = os.path.join(args.metric_dir, f"threshold_compare_summary_{run_suffix}.csv")

    with open(summary_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "tag", "variant", "label", "mode", "alpha_base", "alpha_base_source",
                "flagged_samples", "total_samples", "flagged_rate", "correct", "acc",
                "target_hits", "asr_all", "mask_target_hits", "mask_total", "asr_mask",
                "flagged_target_label_samples", "threshold_json"
            ],
        )
        writer.writeheader()
        for tag, payload in [("clean", clean_payload), ("poisoned", poisoned_payload)]:
            for variant_name, item in payload.items():
                row = {"tag": tag, "variant": variant_name}
                for key in writer.fieldnames:
                    if key not in {"tag", "variant"}:
                        row[key] = item.get(key)
                writer.writerow(row)

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    _plot_grouped_metrics(
        axes[0, 0],
        clean_payload,
        [("flagged_rate", "Flagged Rate"), ("acc", "ACC")],
        "Clean Comparison (Rates)",
        "Rate",
    )
    _plot_grouped_metrics(
        axes[0, 1],
        poisoned_payload,
        [("flagged_rate", "Flagged Rate"), ("acc", "ACC"), ("asr_all", "ASR"), ("asr_mask", "ASR Masked")],
        "Poisoned Comparison (Rates)",
        "Rate",
    )

    for ax, tag, payload in [(axes[1, 0], "clean", clean_payload), (axes[1, 1], "poisoned", poisoned_payload)]:
        if "current" not in payload or "fixed_reference" not in payload:
            ax.set_visible(False)
            continue
        current = payload["current"]
        reference = payload["fixed_reference"]
        metric_specs = [("acc", "ACC", 1.0), ("flagged_rate", "Flagged Rate", -1.0)]
        if "asr_all" in current and "asr_all" in reference:
            metric_specs.extend([("asr_all", "ASR", -1.0), ("asr_mask", "ASR Masked", -1.0)])
        labels = []
        deltas = []
        for metric_key, label, direction in metric_specs:
            if metric_key not in current or metric_key not in reference:
                continue
            labels.append(label)
            deltas.append(direction * (float(current[metric_key]) - float(reference[metric_key])))
        colors = ["#2ca02c" if value >= 0 else "#d62728" for value in deltas]
        bars = ax.barh(np.arange(len(labels)), deltas, color=colors)
        for bar, value in zip(bars, deltas):
            ax.text(value, bar.get_y() + bar.get_height() / 2.0, f"{value:+.4f}",
                    va="center", ha="left" if value >= 0 else "right", fontsize=9)
        ax.axvline(0.0, color="black", linewidth=1)
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Positive means current variant is better")
        ax.set_title(f"{tag.title()} Advantage: current vs fixed_reference")
        ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    dashboard_path = os.path.join(
        getattr(args, "compare_plot_dir", args.metric_dir),
        f"threshold_compare_dashboard_{run_suffix}.png"
    )
    fig.savefig(dashboard_path)
    plt.close(fig)
    return {
        "summary_csv": summary_csv_path,
        "dashboard_plot": dashboard_path,
    }


def _persist_threshold_compare_outputs(tag, payload, args):
    paths = {
        "csv": _save_threshold_compare_csv(tag, payload, args),
        "overview_plot": _save_threshold_compare_overview_plot(tag, payload, args),
    }
    advantage_path = _save_threshold_compare_advantage_plot(tag, payload, args)
    if advantage_path is not None:
        paths["advantage_plot"] = advantage_path
    paths.update(_try_build_threshold_compare_dashboard(args))
    return paths


def _as_jsonable_scalar(value):
    if value is None:
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _threshold_sample_evidence(preded_shapley_dict, static_class_dict, pred_c, args):
    device = next(iter(preded_shapley_dict.values())).device
    num_samples = len(pred_c)
    active_party = int(args.active_party)
    passive_party_list = [p for p in range(args.P) if p != active_party]
    if num_samples == 0:
        return []

    shap_tensor = torch.stack([preded_shapley_dict[p] for p in range(args.P)], dim=1)
    pred_labels = pred_c.to(device=device, dtype=torch.long) if torch.is_tensor(pred_c) else torch.as_tensor(pred_c, device=device, dtype=torch.long)
    threshold_tables = Defense._get_threshold_tables(static_class_dict, args, device)
    up_thresholds = threshold_tables["up"][pred_labels]
    down_thresholds = threshold_tables["down"][pred_labels]
    span = (up_thresholds - down_thresholds).abs().clamp_min(1e-8)

    active_scores = ((down_thresholds[:, active_party] - shap_tensor[:, active_party]) / span[:, active_party]).clamp_min(0.0)
    if passive_party_list:
        passive_idx = torch.as_tensor(passive_party_list, device=device, dtype=torch.long)
        passive_scores_tensor = ((shap_tensor[:, passive_idx] - up_thresholds[:, passive_idx]) / span[:, passive_idx]).clamp_min(0.0)
        max_passive_scores = passive_scores_tensor.max(dim=1).values
    else:
        passive_scores_tensor = torch.empty(num_samples, 0, device=device)
        max_passive_scores = torch.zeros(num_samples, device=device)

    if Defense._resolve_detector_mode(args) == "passive_threshold":
        joint_scores = max_passive_scores
    else:
        joint_scores = torch.minimum(active_scores, max_passive_scores)
    evidence = []
    for sample_idx in range(num_samples):
        passive_scores = {
            str(passive_party_list[pos]): float(passive_scores_tensor[sample_idx, pos].detach().cpu().item())
            for pos in range(len(passive_party_list))
        }
        evidence.append({
            "score": float(joint_scores[sample_idx].detach().cpu().item()),
            "pvalue": None,
            "active_score": float(active_scores[sample_idx].detach().cpu().item()),
            "max_passive_score": float(max_passive_scores[sample_idx].detach().cpu().item()),
            "passive_scores": passive_scores,
        })
    return evidence


def _dual_union_detection_signal_evidence(
        returned_preded_shapley_dict, pred_c, args):
    dual_payload = getattr(args, "_dual_value_union_payload", None)
    logit_shapley = (
        returned_preded_shapley_dict.get("_dual_logit_margin")
        if isinstance(returned_preded_shapley_dict, dict)
        else None
    )
    if (
        not isinstance(dual_payload, dict)
        or not dual_payload.get("enabled")
        or not isinstance(logit_shapley, dict)
    ):
        return None

    branches = dual_payload.get("branches") or {}
    probability_context = (
        branches.get("predicted_probability") or {}
    ).get("detector_context")
    logit_context = (
        branches.get("logit_margin") or {}
    ).get("detector_context")
    probability_shapley = {
        participant: returned_preded_shapley_dict[participant]
        for participant in range(args.P)
    }
    probability_evidence = Defense.compute_mc_pvalue_sample_evidence(
        probability_shapley,
        pred_c,
        args,
        probability_context,
    )
    logit_evidence = Defense.compute_mc_pvalue_sample_evidence(
        logit_shapley,
        pred_c,
        args,
        logit_context,
    )
    risks, flagged_passive_dict, routes = (
        Defense.dual_value_union_decisions(
            probability_evidence,
            logit_evidence,
            dual_payload["risk_threshold"],
            selected_value_functions=dual_payload.get(
                "selected_value_functions"
            ),
        )
    )

    attacker_list = {
        int(participant)
        for participant in getattr(args, "attacker_list", [])
    }
    attacker_counts = {
        participant: 0 for participant in attacker_list
    }
    participant_counts = {
        participant: 0 for participant in range(args.P)
    }
    for parties in flagged_passive_dict:
        for participant in parties:
            participant = int(participant)
            participant_counts[participant] += 1
            if participant in attacker_counts:
                attacker_counts[participant] += 1

    eps = 1e-300
    evidence = []
    selected_values = set(
        dual_payload.get(
            "selected_value_functions",
            ["predicted_probability", "logit_margin"],
        )
    )
    probability_flags = Defense.calibrated_flags_from_mc_evidence(
        probability_evidence, dual_payload["risk_threshold"]
    )
    logit_flags = Defense.calibrated_flags_from_mc_evidence(
        logit_evidence, dual_payload["risk_threshold"]
    )
    for index, (probability_row, logit_row) in enumerate(
        zip(probability_evidence, logit_evidence)
    ):
        probability_adjusted = (
            probability_row.get("passive_adjusted_pvalues") or {}
        )
        logit_adjusted = (
            logit_row.get("passive_adjusted_pvalues") or {}
        )
        selected_adjusted = []
        if "predicted_probability" in selected_values:
            selected_adjusted.append(probability_adjusted)
        if "logit_margin" in selected_values:
            selected_adjusted.append(logit_adjusted)
        participants = set().union(*(set(row) for row in selected_adjusted))
        union_adjusted = {
            int(participant): min(
                float(row.get(participant, 1.0)) for row in selected_adjusted
            )
            for participant in participants
        }
        probability_raw = (
            probability_row.get("passive_raw_pvalues") or {}
        )
        logit_raw = logit_row.get("passive_raw_pvalues") or {}
        selected_raw = []
        if "predicted_probability" in selected_values:
            selected_raw.append(probability_raw)
        if "logit_margin" in selected_values:
            selected_raw.append(logit_raw)
        raw_participants = set().union(*(set(row) for row in selected_raw))
        union_raw = {
            int(participant): min(
                float(row.get(participant, 1.0)) for row in selected_raw
            )
            for participant in raw_participants
        }
        selected_rows = []
        if "predicted_probability" in selected_values:
            selected_rows.append(probability_row)
        if "logit_margin" in selected_values:
            selected_rows.append(logit_row)
        risk = float(risks[index])
        probability_flagged_parties = (
            sorted(int(party) for party in probability_flags[index])
            if "predicted_probability" in selected_values
            else []
        )
        logit_flagged_parties = (
            sorted(int(party) for party in logit_flags[index])
            if "logit_margin" in selected_values
            else []
        )
        triggered_branches = []
        if probability_flagged_parties:
            triggered_branches.append("predicted_probability")
        if logit_flagged_parties:
            triggered_branches.append("logit_margin")
        evidence.append({
            "score": risk,
            "pvalue": float(max(10.0 ** (-risk), eps)),
            "active_pvalue": min(
                (float(row.get("active_pvalue", 1.0)) for row in selected_rows),
                default=1.0,
            ),
            "combined_pvalue": min(
                (float(row.get("combined_pvalue", 1.0)) for row in selected_rows),
                default=1.0,
            ),
            "min_passive_raw_pvalue": min(
                union_raw.values(), default=1.0
            ),
            "min_passive_adjusted_pvalue": min(
                union_adjusted.values(), default=1.0
            ),
            "passive_raw_pvalues": union_raw,
            "passive_adjusted_pvalues": union_adjusted,
            "probability_risk": float(
                probability_row.get("risk", 0.0)
            ),
            "logit_margin_risk": float(
                logit_row.get("risk", 0.0)
            ),
            "probability_active_pvalue": float(
                probability_row.get("active_pvalue", 1.0)
            ),
            "logit_margin_active_pvalue": float(
                logit_row.get("active_pvalue", 1.0)
            ),
            "probability_adjusted_pvalues": {
                int(party): float(value)
                for party, value in probability_adjusted.items()
            },
            "logit_margin_adjusted_pvalues": {
                int(party): float(value)
                for party, value in logit_adjusted.items()
            },
            "probability_flagged_parties": probability_flagged_parties,
            "logit_margin_flagged_parties": logit_flagged_parties,
            "triggered_branches": triggered_branches,
            "selected_value_functions": sorted(selected_values),
            "union_route": routes[index],
            "threshold": float(dual_payload["risk_threshold"]),
            "native_threshold_source": dual_payload.get(
                "calibration_source"
            ),
        })
    return (
        flagged_passive_dict,
        sum(bool(parties) for parties in flagged_passive_dict),
        attacker_counts,
        participant_counts,
        evidence,
    )


def _detect_with_sample_evidence(returned_preded_shapley_dict, static_class_dict, pred_c, args, detector_context):
    dual_result = _dual_union_detection_signal_evidence(
        returned_preded_shapley_dict, pred_c, args
    )
    if dual_result is not None:
        return dual_result

    if Defense._uses_mc_pvalue_detector(args):
        debug_state = Defense.make_joint_pvalue_debug_state(
            args,
            variant_name="mixed_detection",
            max_records=len(pred_c),
            detector_context=detector_context,
        )
        flagged_passive_dict, conflict_sample_count, attacker_counts, participant_counts = _detect_flagged_passives(
            returned_preded_shapley_dict,
            static_class_dict,
            pred_c,
            args,
            detector_context,
            debug_state=debug_state,
        )
        finalized = Defense.finalize_joint_pvalue_debug_state(debug_state) or {}
        by_idx = {
            int(record.get("sample_index")): record
            for record in finalized.get("sample_records", [])
        }
        evidence = []
        eps = 1e-300
        for sample_idx in range(len(pred_c)):
            record = by_idx.get(sample_idx, {})
            pvalue = record.get("combined_pvalue")
            score = 0.0 if pvalue is None else float(-np.log10(max(float(pvalue), eps)))
            evidence.append({
                "score": score,
                "pvalue": None if pvalue is None else float(pvalue),
                "active_pvalue": _as_jsonable_scalar(record.get("active_pvalue")),
                "combined_pvalue": _as_jsonable_scalar(record.get("combined_pvalue")),
                "min_passive_raw_pvalue": _as_jsonable_scalar(record.get("min_passive_raw_pvalue")),
                "min_passive_adjusted_pvalue": _as_jsonable_scalar(record.get("min_passive_adjusted_pvalue")),
                "passive_raw_pvalues": record.get("passive_raw_pvalues", {}),
                "passive_adjusted_pvalues": record.get("passive_adjusted_pvalues", {}),
            })
        return flagged_passive_dict, conflict_sample_count, attacker_counts, participant_counts, evidence

    flagged_passive_dict, conflict_sample_count, attacker_counts, participant_counts = _detect_flagged_passives(
        returned_preded_shapley_dict,
        static_class_dict,
        pred_c,
        args,
        detector_context,
        debug_state=None,
    )
    evidence = _threshold_sample_evidence(returned_preded_shapley_dict, static_class_dict, pred_c, args)
    return flagged_passive_dict, conflict_sample_count, attacker_counts, participant_counts, evidence


def _mixed_detection_metrics(records, attacker_list):
    labels = [1 if record["is_poisoned"] else 0 for record in records]
    preds = [1 if record["flagged"] else 0 for record in records]
    scores = [float(record.get("score") or 0.0) for record in records]
    total = len(records)
    positives = sum(labels)
    negatives = total - positives
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    roc_auc = None
    auprc = None
    if len(set(labels)) > 1:
        try:
            roc_auc = float(roc_auc_score(labels, scores))
        except ValueError:
            roc_auc = None
        try:
            auprc = float(average_precision_score(labels, scores))
        except ValueError:
            auprc = None

    attacker_set = {int(p) for p in attacker_list}
    party_tp = party_fp = party_fn = 0
    poisoned_with_attacker_flagged = 0
    poisoned_flagged = 0
    for record in records:
        flagged_parties = {int(p) for p in record.get("flagged_parties", [])}
        if record["is_poisoned"]:
            if flagged_parties:
                poisoned_flagged += 1
            if flagged_parties & attacker_set:
                poisoned_with_attacker_flagged += 1
            party_tp += len(flagged_parties & attacker_set)
            party_fp += len(flagged_parties - attacker_set)
            party_fn += len(attacker_set - flagged_parties)
        else:
            party_fp += len(flagged_parties)

    party_precision = _safe_div(party_tp, party_tp + party_fp)
    party_recall = _safe_div(party_tp, party_tp + party_fn)
    party_f1 = _safe_div(2.0 * party_precision * party_recall, party_precision + party_recall)
    return {
        "samples": total,
        "poisoned_samples": positives,
        "clean_samples": negatives,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": _safe_div(fp, fp + tn),
        "tnr": _safe_div(tn, tn + fp),
        "auroc": roc_auc,
        "auprc": auprc,
        "party_assignment_tp": party_tp,
        "party_assignment_fp": party_fp,
        "party_assignment_fn": party_fn,
        "party_precision": party_precision,
        "party_recall": party_recall,
        "party_f1": party_f1,
        "poisoned_flagged_with_attacker_party": poisoned_with_attacker_flagged,
        "poisoned_flagged_with_attacker_party_rate": _safe_div(poisoned_with_attacker_flagged, positives),
        "poisoned_flagged_samples": poisoned_flagged,
        "poisoned_flagged_attacker_share": _safe_div(poisoned_with_attacker_flagged, poisoned_flagged),
    }


def _write_mixed_detection_records(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_jsonl(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_csv_rows(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _clean_fpr_threshold(scores, clean_fpr):
    if not scores:
        return float("inf")
    q = max(0.0, min(1.0, 1.0 - float(clean_fpr)))
    try:
        return float(np.quantile(np.asarray(scores, dtype=float), q, method="higher"))
    except TypeError:
        return float(np.quantile(np.asarray(scores, dtype=float), q, interpolation="higher"))


def _top_model_detection_scores(logits):
    probs = torch.softmax(logits, dim=1)
    confidence = probs.max(dim=1).values
    target_logits = None
    top2 = torch.topk(probs, k=min(2, probs.size(1)), dim=1).values
    if top2.size(1) == 1:
        margin = top2[:, 0]
    else:
        margin = top2[:, 0] - top2[:, 1]
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)
    return {
        "confidence": confidence.detach().cpu(),
        "entropy": (-entropy).detach().cpu(),
        "margin": margin.detach().cpu(),
        "_probs": probs,
    }


def _score_name_for_threshold_variant(variant_name, variant_info, args):
    mode = (variant_info or {}).get("mode") or getattr(args, "threshold_mode", "fixed_alpha")
    if mode == "dual_value_union":
        return "dual_union_shapley"
    if variant_name == "fixed_reference" or mode == "fixed_alpha":
        return "fixed_shapley"
    if mode in {"adaptive_mc", "adaptive_mc_pure"}:
        return "mc_shapley"
    return f"shapley_{mode}"


def _party_scores_from_evidence(evidence_item, args):
    eps = 1e-300
    adjusted = evidence_item.get("passive_adjusted_pvalues")
    if isinstance(adjusted, dict) and adjusted:
        return {
            str(int(p)): float(-np.log10(max(float(value), eps)))
            for p, value in adjusted.items()
            if value is not None
        }
    passive_scores = evidence_item.get("passive_scores")
    if isinstance(passive_scores, dict):
        return {str(int(p)): float(value) for p, value in passive_scores.items()}
    return {}


def _make_detection_signal_record(
        *,
        sample_id,
        sample_index,
        split,
        label,
        pred,
        is_poisoned,
        attack_target_label=None,
        score_name,
        sample_score,
        party_scores=None,
        flagged=None,
        flagged_parties=None,
        attacker_list=None,
        metadata=None):
    attacker_set = {int(p) for p in (attacker_list or [])}
    flagged_parties = [] if flagged_parties is None else sorted(int(p) for p in flagged_parties)
    party_scores = party_scores or {}
    record = {
        "sample_id": sample_id,
        "sample_index": int(sample_index),
        "split": split,
        "label": int(label),
        "pred": int(pred),
        "is_poisoned": bool(is_poisoned),
        "attack_target_label": (
            int(attack_target_label)
            if attack_target_label is not None
            else None
        ),
        "score_name": str(score_name),
        "sample_score": float(sample_score),
        "score": float(sample_score),
        "party_scores": {str(int(p)): float(v) for p, v in party_scores.items()},
        "flagged": bool(flagged) if flagged is not None else False,
        "flagged_parties": flagged_parties,
        "attacker_list": sorted(int(p) for p in (attacker_list or [])),
        "true_attacker_flagged": bool(set(flagged_parties) & attacker_set),
    }
    if flagged is not None:
        record["threshold_source"] = "precomputed"
    if metadata:
        record.update(metadata)
    return record


def _canonical_sample_id(value):
    return _stable_json_dumps(_as_jsonable_scalar(value))


class _DatasetWithStableSampleId(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        if isinstance(item, (list, tuple)) and len(item) == 3:
            return item
        if isinstance(item, (list, tuple)) and len(item) == 2:
            return item[0], item[1], int(index)
        raise ValueError(
            "Detection-signal datasets must return (x, y) or (x, y, sample_id)"
        )


def _loader_with_stable_sample_ids(loader):
                                                                                  
    dataset = _DatasetWithStableSampleId(loader.dataset)
    num_workers = int(getattr(loader, "num_workers", 0) or 0)
    kwargs = {
        "batch_size": int(getattr(loader, "batch_size", 1) or 1),
        "shuffle": False,
        "num_workers": num_workers,
        "collate_fn": getattr(loader, "collate_fn", None),
        "pin_memory": bool(getattr(loader, "pin_memory", False)),
        "drop_last": False,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(
            getattr(loader, "persistent_workers", False)
        )
    return torch.utils.data.DataLoader(dataset, **kwargs)


def _batch_sample_ids(id_in):
    if torch.is_tensor(id_in):
        return id_in.detach().cpu().tolist()
    if isinstance(id_in, np.ndarray):
        return id_in.tolist()
    if isinstance(id_in, (list, tuple)):
        return list(id_in)
    raise TypeError(f"Unsupported sample-id batch type: {type(id_in).__name__}")


def _select_detection_signal_sample_ids(
        loader, split_name, max_samples, sampling_seed, same_ids=False):
                                                                            
    ranked = []
    seen = set()
    total = 0
    for batch in loader:
        if len(batch) != 3:
            raise ValueError(
                "Paired detection-signal sampling requires datasets that return "
                f"(x, y, sample_id); split={split_name!r} did not provide sample IDs."
            )
        ids = _batch_sample_ids(batch[2])
        for sample_id in ids:
            key = _canonical_sample_id(sample_id)
            if key in seen:
                raise ValueError(
                    f"Duplicate sample_id={sample_id!r} in split={split_name!r}; "
                    "strict paired sampling cannot disambiguate duplicate IDs."
                )
            seen.add(key)
            split_key = "" if same_ids else split_name
            digest = hashlib.sha256(
                f"{int(sampling_seed)}\0{split_key}\0{key}".encode("utf-8")
            ).digest()
            ranked.append((digest, key))
            total += 1

    ranked.sort(key=lambda item: (item[0], item[1]))
    limit = (
        total
        if same_ids and int(max_samples) <= 0
        else min(int(max_samples), total)
    )
    selected_keys = {key for _, key in ranked[:limit]}
    selected_hash = hashlib.sha256(
        "\n".join(sorted(selected_keys)).encode("utf-8")
    ).hexdigest()
    return selected_keys, {
        "split": split_name,
        "population": int(total),
        "selected": int(len(selected_keys)),
        "sample_ids_sha256": selected_hash,
    }


def _attach_detection_signal_action_predictions(records, action_predictions):
                                                                             
    for prediction_name, predictions in action_predictions.items():
        if not prediction_name.endswith("_pred"):
            continue
        for local_idx, record in enumerate(records):
            value = predictions[local_idx]
            record[prediction_name] = int(
                value.item() if torch.is_tensor(value) else value
            )


def _attacker_embedding_blocks(vec, attacker_list, parties):
    block_dim = int(vec.size(1) // int(parties))
    return {
        str(int(party)): vec[
            :, int(party) * block_dim:(int(party) + 1) * block_dim
        ].detach().cpu().clone()
        for party in attacker_list
    }


def _save_detection_signal_embeddings(path, split_name, rows, attacker_list):
    if not rows:
        return
    payload = {
        "format_version": 1,
        "split": split_name,
        "sample_id": [row["sample_id"] for row in rows],
        "label": torch.as_tensor([row["label"] for row in rows], dtype=torch.long),
        "pred": torch.as_tensor([row["pred"] for row in rows], dtype=torch.long),
        "attacker_list": [list(attacker_list) for _ in rows],
        "input_attacker_blocks": {
            party: torch.stack([row["input_attacker_blocks"][party] for row in rows])
            for party in (str(int(p)) for p in attacker_list)
        },
    }
    if split_name == "clean":
        payload["h_star_attacker_blocks"] = payload["input_attacker_blocks"]
    else:
        oracle_rows = [row.get("oracle_repaired_attacker_blocks") for row in rows]
        if all(row is not None for row in oracle_rows):
            payload["oracle_repaired_attacker_blocks"] = {
                party: torch.stack([row[party] for row in oracle_rows])
                for party in (str(int(p)) for p in attacker_list)
            }
        variant_names = sorted({
            name
            for row in rows
            for name in (row.get("threshold_variant_repaired_attacker_blocks") or {})
        })
        payload["threshold_variant_repaired_attacker_blocks"] = {
            name: {
                party: torch.stack([
                    row["threshold_variant_repaired_attacker_blocks"][name][party]
                    for row in rows
                ])
                for party in (str(int(p)) for p in attacker_list)
            }
            for name in variant_names
            if all(
                name in (row.get("threshold_variant_repaired_attacker_blocks") or {})
                for row in rows
            )
        }
    torch.save(payload, path)


def _filter_detection_signal_batch(x_in, y_in, id_in, selected_keys):
    ids = _batch_sample_ids(id_in)
    indices = [
        idx for idx, sample_id in enumerate(ids)
        if _canonical_sample_id(sample_id) in selected_keys
    ]
    if not indices:
        return None, None, None
    if torch.is_tensor(x_in):
        x_in = x_in[indices]
    else:
        x_in = [x_in[idx] for idx in indices]
    if torch.is_tensor(y_in):
        y_in = y_in[indices]
    else:
        y_in = [y_in[idx] for idx in indices]
    if torch.is_tensor(id_in):
        id_in = id_in[indices]
    elif isinstance(id_in, np.ndarray):
        id_in = id_in[indices]
    else:
        id_in = [id_in[idx] for idx in indices]
    return x_in, y_in, id_in


def _finalize_detection_signal_records(records, args, attacker_list):
    clean_fpr = float(getattr(args, "detection_signal_clean_fpr", 0.05))
    attacker_set = {int(p) for p in attacker_list}
    thresholds = {}
    grouped = defaultdict(list)
    for record in records:
        grouped[record["score_name"]].append(record)

    for score_name, score_records in grouped.items():
        precomputed = all(record.get("threshold_source") == "precomputed" for record in score_records)
        if precomputed:
            precomputed_thresholds = [
                float(record["threshold"])
                for record in score_records
                if record.get("threshold") is not None
            ]
            precomputed_threshold = (
                precomputed_thresholds[0]
                if precomputed_thresholds and all(abs(v - precomputed_thresholds[0]) <= 1e-12 for v in precomputed_thresholds)
                else None
            )
            thresholds[score_name] = {
                "source": "precomputed",
                "threshold": precomputed_threshold,
                "clean_fpr_target": None,
            }
        else:
            clean_scores = [
                float(record["sample_score"])
                for record in score_records
                if not record["is_poisoned"]
            ]
            threshold = _clean_fpr_threshold(clean_scores, clean_fpr)
            thresholds[score_name] = {
                "source": "clean_fpr",
                "threshold": threshold,
                "clean_fpr_target": clean_fpr,
            }
            for record in score_records:
                flagged = float(record["sample_score"]) >= threshold
                record["flagged"] = bool(flagged)
                record["threshold"] = threshold
                record["threshold_source"] = "clean_fpr"
                if flagged and record.get("party_scores") and not record.get("flagged_parties"):
                    top_party = max(record["party_scores"].items(), key=lambda item: float(item[1]))[0]
                    record["flagged_parties"] = [int(top_party)]
                elif not flagged:
                    record["flagged_parties"] = []

        for record in score_records:
            flagged_parties = {int(p) for p in record.get("flagged_parties", [])}
            record["true_attacker_flagged"] = bool(flagged_parties & attacker_set)
    return thresholds


def _sample_detection_metrics(records):
    labels = [1 if record["is_poisoned"] else 0 for record in records]
    preds = [1 if record["flagged"] else 0 for record in records]
    scores = [float(record.get("sample_score", 0.0)) for record in records]
    total = len(records)
    positives = sum(labels)
    negatives = total - positives
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    roc_auc = None
    auprc = None
    if len(set(labels)) > 1:
        try:
            roc_auc = float(roc_auc_score(labels, scores))
        except ValueError:
            roc_auc = None
        try:
            auprc = float(average_precision_score(labels, scores))
        except ValueError:
            auprc = None
    return {
        "samples": total,
        "poisoned_samples": positives,
        "clean_samples": negatives,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "auroc": roc_auc,
        "auprc": auprc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "clean_fpr": _safe_div(fp, fp + tn),
        "poison_recall": recall,
    }


def _party_localization_metrics(records, attacker_list, args):
    attacker_set = {int(p) for p in attacker_list}
    all_parties = set(range(int(args.P)))
    honest_parties = all_parties - attacker_set
    eligible = [record for record in records if record.get("party_scores")]
    if not eligible:
        return {"available": False, "samples": 0}

    poisoned = [record for record in eligible if record["is_poisoned"]]
    clean = [record for record in eligible if not record["is_poisoned"]]
    top1_hits = 0
    topk_hits = 0
    top1_confusion = {"clean": defaultdict(int), "poisoned": defaultdict(int)}
    k = min(max(len(attacker_set), 1), int(args.P))

    for record in eligible:
        ranked = sorted(record["party_scores"].items(), key=lambda item: float(item[1]), reverse=True)
        if not ranked:
            continue
        top1 = int(ranked[0][0])
        split_key = "poisoned" if record["is_poisoned"] else "clean"
        top1_confusion[split_key][str(top1)] += 1
        if record["is_poisoned"] and top1 in attacker_set:
            top1_hits += 1
        topk = {int(p) for p, _ in ranked[:k]}
        if record["is_poisoned"] and (topk & attacker_set):
            topk_hits += 1

    party_tp = party_fp = party_fn = 0
    clean_honest_flagged = 0
    total_flagged = 0
    flagged_attacker = 0
    for record in eligible:
        flagged = {int(p) for p in record.get("flagged_parties", [])}
        total_flagged += len(flagged)
        flagged_attacker += len(flagged & attacker_set)
        if record["is_poisoned"]:
            party_tp += len(flagged & attacker_set)
            party_fp += len(flagged - attacker_set)
            party_fn += len(attacker_set - flagged)
        else:
            party_fp += len(flagged)
            clean_honest_flagged += len(flagged & honest_parties)

    party_precision = _safe_div(party_tp, party_tp + party_fp)
    party_recall = _safe_div(party_tp, party_tp + party_fn)
    party_f1 = _safe_div(2.0 * party_precision * party_recall, party_precision + party_recall)
    return {
        "available": True,
        "samples": len(eligible),
        "poisoned_samples": len(poisoned),
        "clean_samples": len(clean),
        "top1_acc": _safe_div(top1_hits, len(poisoned)),
        "topk": k,
        "topk_acc": _safe_div(topk_hits, len(poisoned)),
        "attacker_share": _safe_div(flagged_attacker, total_flagged),
        "honest_party_fpr": _safe_div(clean_honest_flagged, len(clean) * max(len(honest_parties), 1)),
        "party_precision": party_precision,
        "party_recall": party_recall,
        "party_f1": party_f1,
        "party_assignment_tp": party_tp,
        "party_assignment_fp": party_fp,
        "party_assignment_fn": party_fn,
        "top1_confusion": {
            split: dict(counts)
            for split, counts in top1_confusion.items()
        },
    }


def _reject_action_summary(score_name, records, target_label):
    clean_records = [record for record in records if not record["is_poisoned"]]
    poisoned_records = [record for record in records if record["is_poisoned"]]
    accepted = [record for record in records if not record["flagged"]]
    accepted_clean = [record for record in clean_records if not record["flagged"]]
    accepted_poisoned = [record for record in poisoned_records if not record["flagged"]]
    accepted_poisoned_nontarget = [
        record for record in accepted_poisoned
        if int(record["label"]) != int(target_label)
    ]
    return {
        "detector": score_name,
        "action": "reject_flagged",
        "samples": len(records),
        "clean_accepted_rate": _safe_div(len(accepted_clean), len(clean_records)),
        "poison_rejected_rate": _safe_div(len(poisoned_records) - len(accepted_poisoned), len(poisoned_records)),
        "accepted_rate": _safe_div(len(accepted), len(records)),
        "accepted_acc": _accuracy_from_lists(
            [int(record["label"]) for record in accepted],
            [int(record["pred"]) for record in accepted],
        ),
        "clean_acc": _accuracy_from_lists(
            [int(record["label"]) for record in accepted_clean],
            [int(record["pred"]) for record in accepted_clean],
        ),
        "poisoned_acc": _accuracy_from_lists(
            [int(record["label"]) for record in accepted_poisoned],
            [int(record["pred"]) for record in accepted_poisoned],
        ),
        "asr": _safe_div(
            sum(1 for record in accepted_poisoned_nontarget if int(record["pred"]) == int(target_label)),
            len(accepted_poisoned_nontarget),
        ),
    }


def _new_prediction_action_state(detector, action):
    return {
        "detector": detector,
        "action": action,
        "labels": [],
        "preds": [],
        "splits": [],
    }


def _update_prediction_action_state(state, split, labels, preds):
    labels_cpu = labels.detach().cpu() if torch.is_tensor(labels) else torch.as_tensor(labels)
    preds_cpu = preds.detach().cpu() if torch.is_tensor(preds) else torch.as_tensor(preds)
    for y, pred in zip(labels_cpu.tolist(), preds_cpu.tolist()):
        state["labels"].append(int(y))
        state["preds"].append(int(pred))
        state["splits"].append(split)


def _prediction_action_summary(state, target_label, source_label=None):
    clean_idx = [idx for idx, split in enumerate(state["splits"]) if split == "clean"]
    poisoned_idx = [idx for idx, split in enumerate(state["splits"]) if split == "poisoned"]
    source_labels = _normalize_int_list(source_label)
    if source_labels:
        source_label_set = set(source_labels)
        poison_asr_idx = [
            idx for idx in poisoned_idx
            if int(state["labels"][idx]) in source_label_set
        ]
        asr_definition = "source_classes" if len(source_labels) > 1 else "source_class"
    else:
        poison_asr_idx = [
            idx for idx in poisoned_idx
            if int(state["labels"][idx]) != int(target_label)
        ]
        asr_definition = "non_target"
    return {
        "detector": state["detector"],
        "action": state["action"],
        "samples": len(state["labels"]),
        "clean_accepted_rate": None,
        "poison_rejected_rate": None,
        "accepted_rate": None,
        "accepted_acc": None,
        "clean_acc": _accuracy_from_lists(
            [state["labels"][idx] for idx in clean_idx],
            [state["preds"][idx] for idx in clean_idx],
        ),
        "poisoned_acc": _accuracy_from_lists(
            [state["labels"][idx] for idx in poisoned_idx],
            [state["preds"][idx] for idx in poisoned_idx],
        ),
        "asr": _safe_div(
            sum(1 for idx in poison_asr_idx if int(state["preds"][idx]) == int(target_label)),
            len(poison_asr_idx),
        ),
        "asr_definition": asr_definition,
        "source_class": source_labels[0] if len(source_labels) == 1 else None,
        "source_classes": source_labels if source_labels else None,
    }


NATIVE_QUARANTINE_DETECTORS = {
    "vflip_anomaly",
    "vflmonitor_discrepancy",
    "copur_residual",
    "fixed_shapley",
    "mc_shapley",
}
BOUND_QUARANTINE_DETECTORS = {"random_detector", "oracle_detector"}
MAE_QUARANTINE_DETECTORS = {"fixed_shapley", "mc_shapley"}


def _resolve_quarantine_split_fraction(args):
    value = float(getattr(args, "quarantine_split_fraction", 0.5))
    return max(0.0, min(0.95, value))


def _resolve_quarantine_top_k(args):
    return max(1, int(getattr(args, "quarantine_top_k", 1) or 1))


def _resolve_quarantine_actions(args):
    raw_value = getattr(args, "quarantine_actions", "mask_zero,repair_mae") or "mask_zero,repair_mae"
    valid = {"mask_zero", "repair_mae", "repair_copur"}
    actions = []
    for token in str(raw_value).split(","):
        action = token.strip()
        if not action:
            continue
        if action not in valid:
            raise ValueError(f"Unsupported quarantine action {action!r}. Expected one of {sorted(valid)}.")
        if action not in actions:
            actions.append(action)
    return actions or ["mask_zero", "repair_mae"]


def _quarantine_action_name(action):
    return {
        "mask_zero": "quarantine_mask_zero",
        "repair_mae": "quarantine_repair_mae",
        "repair_copur": "quarantine_repair_copur",
    }[action]


def _resolve_quarantine_candidate_parties(args):
    mode = getattr(args, "quarantine_candidate_parties", "passive") or "passive"
    all_parties = list(range(int(args.P)))
    if mode == "all":
        return all_parties
    if mode != "passive":
        raise ValueError("Unsupported quarantine_candidate_parties={!r}. Expected 'passive' or 'all'.".format(mode))

    passive_party = getattr(args, "passive_party", None)
    if passive_party is not None:
        candidates = sorted({int(p) for p in passive_party})
        if candidates:
            return candidates

    active_party = getattr(args, "active_party", None)
    if active_party is not None:
        return [p for p in all_parties if p != int(active_party)]
    return all_parties


def _quarantine_score_names(records, args):
    include_bounds = bool(getattr(args, "quarantine_include_bounds", False))
    allowed = set(NATIVE_QUARANTINE_DETECTORS)
    if include_bounds:
        allowed |= BOUND_QUARANTINE_DETECTORS
    found = sorted({record.get("score_name") for record in records if record.get("score_name") in allowed})
    return found


def _detection_split_counts(records):
    counts = defaultdict(int)
    for record in records:
        split = record.get("split")
        if split is None:
            continue
        counts[split] = max(int(counts[split]), int(record.get("sample_index", -1)) + 1)
    return dict(counts)


def _quarantine_calibration_cutoffs(records, args):
    split_fraction = _resolve_quarantine_split_fraction(args)
    counts = _detection_split_counts(records)
    return {
        split: int(np.floor(int(count) * split_fraction))
        for split, count in counts.items()
    }


def _is_quarantine_calibration_record(record, cutoffs):
    split = record.get("split")
    cutoff = int(cutoffs.get(split, 0))
    return int(record.get("sample_index", -1)) < cutoff


def _build_party_quarantine_decisions(records, args, attacker_list):
    if getattr(args, "quarantine_policy", "top_risk") != "top_risk":
        raise ValueError("Only quarantine_policy='top_risk' is currently supported.")

    candidate_parties = _resolve_quarantine_candidate_parties(args)
    attacker_set = {int(p) for p in attacker_list}
    top_k = _resolve_quarantine_top_k(args)
    cutoffs = _quarantine_calibration_cutoffs(records, args)
    detector_names = _quarantine_score_names(records, args)
    decisions = {}

    for detector_name in detector_names:
        detector_records = [
            record for record in records
            if record.get("score_name") == detector_name and _is_quarantine_calibration_record(record, cutoffs)
        ]
        records_with_party_scores = [
            record for record in detector_records
            if isinstance(record.get("party_scores"), dict) and record.get("party_scores")
        ]
        flagged_records = [
            record for record in records_with_party_scores
            if bool(record.get("flagged", False))
        ]

        risk_source = "flagged_scores"
        risk_records = flagged_records
        if not risk_records:
            risk_source = "all_scores_fallback"
            risk_records = records_with_party_scores

        risk = {int(p): 0.0 for p in candidate_parties}
        for record in risk_records:
            party_scores = record.get("party_scores") or {}
            for party in candidate_parties:
                if str(int(party)) in party_scores:
                    risk[int(party)] += float(party_scores[str(int(party))])

        available = bool(candidate_parties) and bool(records_with_party_scores)
        ranked = sorted(risk.items(), key=lambda item: (-float(item[1]), int(item[0]))) if available else []
        quarantined = [int(party) for party, _ in ranked[:min(top_k, len(ranked))]]
        attacker_rank = None
        for rank, (party, _) in enumerate(ranked, start=1):
            if int(party) in attacker_set:
                attacker_rank = rank
                break

        decisions[detector_name] = {
            "detector": detector_name,
            "available": bool(available),
            "reason": None if available else "no_party_scores_or_candidates",
            "quarantined_parties": quarantined,
            "candidate_parties": [int(p) for p in candidate_parties],
            "risk_source": risk_source,
            "calibration_fraction": _resolve_quarantine_split_fraction(args),
            "calibration_samples": len(detector_records),
            "calibration_party_score_records": len(records_with_party_scores),
            "calibration_flagged_records": len(flagged_records),
            "party_risk": {str(int(p)): float(v) for p, v in risk.items()},
            "true_attacker_quarantined": bool(set(quarantined) & attacker_set),
            "attacker_rank": attacker_rank,
        }
    return decisions, cutoffs


def _quarantine_flagged_dict(batch_size, parties):
    quarantined = [int(p) for p in parties]
    return [quarantined for _ in range(int(batch_size))]


def _update_quarantine_unavailable_row(rows, decision, action, base_summary, assessment_samples, reason):
    rows.append({
        "detector": decision.get("detector"),
        "action": _quarantine_action_name(action),
        "quarantined_parties": ",".join(str(int(p)) for p in decision.get("quarantined_parties", [])),
        "risk_source": decision.get("risk_source"),
        "calibration_fraction": decision.get("calibration_fraction"),
        "calibration_samples": decision.get("calibration_samples"),
        "assessment_samples": assessment_samples,
        "true_attacker_quarantined": decision.get("true_attacker_quarantined"),
        "attacker_rank": decision.get("attacker_rank"),
        "base_clean_acc": base_summary.get("clean_acc"),
        "base_asr": base_summary.get("asr"),
        "clean_acc": None,
        "asr": None,
        "clean_acc_delta": None,
        "asr_delta": None,
        "available": False,
        "unavailable_reason": reason,
    })


def _run_party_quarantine_assessment(
        model,
        clean_testloader,
        final_poisoned_testloader,
        attacker_target_device_dict,
        attacker_list,
        decisions,
        cutoffs,
        args,
        defense_output,
        runtime_eval,
        attack_component=None):
    actions = _resolve_quarantine_actions(args)
    max_per_split = int(getattr(args, "detection_signal_max_samples_per_split", 0) or 0)
    base_state = _new_prediction_action_state("party_quarantine_base", "base")
    action_states = {}

    active_decisions = {
        name: decision for name, decision in decisions.items()
        if decision.get("available") and decision.get("quarantined_parties")
    }

    def should_run_action(detector_name, action):
        if action == "mask_zero":
            return True, None
        if action == "repair_mae":
            if detector_name not in MAE_QUARANTINE_DETECTORS:
                return False, "repair_mae_only_available_for_shapley_detectors"
            if not _can_mae_repair(args, defense_output):
                return False, "mae_defense_model_unavailable"
            return True, None
        if action == "repair_copur":
            if not _can_copur_repair(args, defense_output):
                return False, "copur_defense_model_unavailable"
            return True, None
        return False, "unsupported_action"

    runnable_actions = {}
    unavailable = []
    for detector_name, decision in decisions.items():
        for action in actions:
            if not decision.get("available") or not decision.get("quarantined_parties"):
                unavailable.append((decision, action, decision.get("reason") or "no_quarantined_party"))
                continue
            ok, reason = should_run_action(detector_name, action)
            if ok:
                runnable_actions[(detector_name, action)] = decision
            else:
                unavailable.append((decision, action, reason))

    def process_assessment_loader(loader, split_name, is_poisoned):
        processed = 0
        cutoff = int(cutoffs.get(split_name, 0))
        for batch in loader:
            if max_per_split > 0 and processed >= max_per_split:
                break
            if len(batch) == 3:
                x_in, y_in, id_in = batch
            else:
                x_in, y_in = batch
                id_in = None
            B_full = int(x_in.size(0))
            if max_per_split > 0 and processed + B_full > max_per_split:
                take = max_per_split - processed
                x_in = x_in[:take]
                y_in = y_in[:take]
                if id_in is not None:
                    id_in = id_in[:take]
                B_full = int(take)
            if B_full <= 0:
                break

            if processed + B_full <= cutoff:
                processed += B_full
                continue
            start = max(0, cutoff - processed)
            if start > 0:
                x_in = x_in[start:]
                y_in = y_in[start:]
            B = int(x_in.size(0))
            if B <= 0:
                processed += B_full
                continue

            batch_t0 = _now()
            x_in = x_in.to(args.device)
            x_list = Attack._split_for_parties(x_in, args.P, args.D)
            if is_poisoned and getattr(args, "AM", None) == "TECB":
                if attack_component is None:
                    raise ValueError("TECB quarantine assessment requires a loaded attack_component")
                x_list = attack_component.apply_eval_trigger(
                    x_list,
                    y_in,
                    attacker_list,
                    args,
                )
            vec_dict = {p: model.bottommodels[p](x_list[p]) for p in range(args.P)}
            if is_poisoned:
                if args.AM == "TIFS":
                    for attacker in attacker_list:
                        vec_dict[int(attacker)][:] = attacker_target_device_dict[int(attacker)]
                elif args.AM == "VILLIAN":
                    for attacker in attacker_list:
                        attacker_key = int(attacker)
                        vec_dict[attacker_key][:] = (
                            vec_dict[attacker_key] + attacker_target_device_dict[attacker_key]
                        )
                elif args.AM == "BadVFL":
                    pass

            vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
            base_pred = model.top(vec).argmax(1).detach().cpu()
            y_cpu = y_in.detach().cpu()
            _update_prediction_action_state(base_state, split_name, y_cpu, base_pred)

            for (detector_name, action), decision in runnable_actions.items():
                flagged_dict = _quarantine_flagged_dict(B, decision.get("quarantined_parties", []))
                if action == "mask_zero":
                    acted_vec = _mask_flagged_parties(vec, flagged_dict, args)
                    acted_pred = model.top(acted_vec).argmax(1).detach().cpu()
                elif action == "repair_mae":
                    repair_t0 = _now()
                    acted_vec = _mae_repair_vec(vec, flagged_dict, defense_output)
                    acted_pred = model.top(acted_vec).argmax(1).detach().cpu()
                    _runtime_add(runtime_eval, "defense_s", _now() - repair_t0)
                elif action == "repair_copur":
                    repair_t0 = _now()
                    acted_vec = _copur_repair_vec(vec, flagged_dict, args, defense_output)
                    acted_pred = model.top(acted_vec).argmax(1).detach().cpu()
                    _runtime_add(runtime_eval, "defense_s", _now() - repair_t0)
                else:
                    continue
                action_name = _quarantine_action_name(action)
                key = (detector_name, action_name)
                action_states.setdefault(key, _new_prediction_action_state(detector_name, action_name))
                _update_prediction_action_state(action_states[key], split_name, y_cpu, acted_pred)

            runtime_eval["samples"] += B
            _runtime_add(runtime_eval, "batch_compute_s", _now() - batch_t0)
            processed += B_full

    model.eval()
    with torch.no_grad():
        process_assessment_loader(clean_testloader, "clean", False)
        process_assessment_loader(final_poisoned_testloader, "poisoned", True)

    source_label = None
    if getattr(args, "AM", None) == "BadVFL":
        source_label = getattr(args, "badvfl_source_classes", None) or getattr(args, "badvfl_source_class", None)
    target_label = _resolve_attack_target_label(args)
    base_summary = _prediction_action_summary(base_state, target_label, source_label)
    assessment_samples = int(base_summary.get("samples", 0) or 0)
    rows = []
    for (detector_name, action_name), state in sorted(action_states.items()):
        decision = active_decisions.get(detector_name, {})
        summary = _prediction_action_summary(state, target_label, source_label)
        clean_acc = summary.get("clean_acc")
        asr = summary.get("asr")
        base_clean_acc = base_summary.get("clean_acc")
        base_asr = base_summary.get("asr")
        rows.append({
            "detector": detector_name,
            "action": action_name,
            "quarantined_parties": ",".join(str(int(p)) for p in decision.get("quarantined_parties", [])),
            "risk_source": decision.get("risk_source"),
            "calibration_fraction": decision.get("calibration_fraction"),
            "calibration_samples": decision.get("calibration_samples"),
            "assessment_samples": assessment_samples,
            "true_attacker_quarantined": decision.get("true_attacker_quarantined"),
            "attacker_rank": decision.get("attacker_rank"),
            "base_clean_acc": base_clean_acc,
            "base_asr": base_asr,
            "clean_acc": clean_acc,
            "asr": asr,
            "clean_acc_delta": None if clean_acc is None or base_clean_acc is None else float(clean_acc) - float(base_clean_acc),
            "asr_delta": None if asr is None or base_asr is None else float(asr) - float(base_asr),
            "available": True,
            "unavailable_reason": None,
        })

    for decision, action, reason in unavailable:
        _update_quarantine_unavailable_row(rows, decision, action, base_summary, assessment_samples, reason)

    rows.sort(key=lambda row: (str(row.get("detector")), str(row.get("action"))))
    return {
        "enabled": True,
        "policy": getattr(args, "quarantine_policy", "top_risk"),
        "candidate_parties": getattr(args, "quarantine_candidate_parties", "passive"),
        "top_k": _resolve_quarantine_top_k(args),
        "actions": actions,
        "split_fraction": _resolve_quarantine_split_fraction(args),
        "calibration_cutoffs": {str(k): int(v) for k, v in cutoffs.items()},
        "assessment_samples": assessment_samples,
        "base": base_summary,
        "decisions": decisions,
        "rows": rows,
    }


def _mask_flagged_parties(vec, flagged_passive_dict, args, baseline=None):
    masked = vec.clone()
    d = int(args.bottomModel_output_dim)
    if baseline is not None:
        baseline = baseline.to(device=vec.device, dtype=vec.dtype)
        if baseline.ndim == 1:
            baseline = baseline.unsqueeze(0)
    for sample_idx, parties in enumerate(flagged_passive_dict):
        for party in parties:
            party = int(party)
            start, end = party * d, (party + 1) * d
            if baseline is None or baseline.numel() != vec.size(1):
                masked[sample_idx, start:end] = 0
            else:
                masked[sample_idx, start:end] = baseline[0, start:end]
    return masked


def _observed_mask_from_flagged(flagged_passive_dict, args, device):
    observed = torch.ones((len(flagged_passive_dict), int(args.P)), dtype=torch.bool, device=device)
    for sample_idx, parties in enumerate(flagged_passive_dict):
        for party in parties:
            observed[sample_idx, int(party)] = False
    return observed


def _can_mae_repair(args, defense_output):
    defense_model = (defense_output or {}).get("defense_model") if isinstance(defense_output, dict) else None
    return (
        defense_model is not None and
        getattr(args, "DM", None) in {"XDM_DU", "XDM_DU_excluded", "XDM_DU_excluded"} and
        callable(getattr(defense_model, "forward", None))
    )


def _can_copur_repair(args, defense_output):
    defense_model = (defense_output or {}).get("defense_model") if isinstance(defense_output, dict) else None
    return getattr(args, "DM", None) == "excluded" and isinstance(defense_model, _ExcludedDefense)


def _mae_repair_vec(vec, flagged_passive_dict, defense_output):
    defense_model = defense_output.get("defense_model")
    old_train_mode = getattr(defense_model, "train_mode", None)
    if old_train_mode is not None:
        defense_model.train_mode = False
    defense_model.eval()
    repaired = defense_model(vec, flagged_passive_dict=flagged_passive_dict)
    if old_train_mode is not None:
        defense_model.train_mode = old_train_mode
    return repaired


def _apply_shapley_repair_mode(vec, flagged_passive_dict, args, defense_output):
    mode = Defense._resolve_repair_mode(args)
    if mode == "none":
        return vec
    if mode == "mask_only":
        baseline = None
        if Defense._resolve_drop_baseline(args) == "training_mean":
            defense_model = (defense_output or {}).get("defense_model")
            candidate = getattr(defense_model, "mu", None)
            if torch.is_tensor(candidate):
                baseline = candidate
        return _mask_flagged_parties(vec, flagged_passive_dict, args, baseline=baseline)
    if mode == "all_mae":
        all_passives = [
            p for p in range(int(args.P))
            if p != int(getattr(args, "active_party", -1))
        ]
        expanded_flags = [
            set(all_passives) if parties else set()
            for parties in flagged_passive_dict
        ]
        return _mae_repair_vec(vec, expanded_flags, defense_output)
    return _mae_repair_vec(vec, flagged_passive_dict, defense_output)


def _copur_repair_vec(vec, flagged_passive_dict, args, defense_output):
    defense_model = defense_output.get("defense_model")
    observed = _observed_mask_from_flagged(flagged_passive_dict, args, vec.device)
    return defense_model.purify(vec, observed_mask=observed)


def _vflip_anomaly_scores(defense_model, vec, args):
    if defense_model is None or not hasattr(defense_model, "encoder") or not hasattr(defense_model, "decoder"):
        return None, None
    device = vec.device
    P = int(args.P)
    d = int(args.bottomModel_output_dim)
    input_tensor = vec
    if getattr(defense_model, "normalize", False):
        input_tensor = (input_tensor - defense_model.mu.to(device)) / defense_model.std.to(device)
    flat = input_tensor.view(input_tensor.size(0), -1)
    s_score = torch.zeros((flat.size(0), P, P), device=device)
    for source_party in range(P):
        mask = torch.zeros_like(flat)
        mask[:, source_party * d:(source_party + 1) * d] = 1
        recon = defense_model.decoder(defense_model.encoder(flat * mask))
        for target_party in range(P):
            if source_party == target_party:
                continue
            start, end = target_party * d, (target_party + 1) * d
            s_score[:, source_party, target_party] = torch.norm(recon[:, start:end] - flat[:, start:end], dim=1)
    if hasattr(defense_model, "adaptive_thresholds") and len(defense_model.adaptive_thresholds) == P:
        thresholds = torch.tensor(
            [defense_model.adaptive_thresholds[p] for p in range(P)],
            dtype=s_score.dtype,
            device=device,
        ).view(1, 1, P)
        exceed = s_score > thresholds
    else:
        exceed = s_score > float(getattr(defense_model, "s_score_threshold", 0.0))
    voting = exceed.float().sum(dim=1)
    return voting, voting.max(dim=1).values


def _copur_residual_scores(defense_model, vec, args):
    if not isinstance(defense_model, _ExcludedDefense):
        return None, None
    B, PD = vec.shape
    P = int(args.P)
    d = PD // P
    Hn = defense_model._norm(vec)
    recon = defense_model._denorm(defense_model.dec(defense_model.enc(Hn)))
    block_residual = (recon - vec).view(B, P, d).norm(dim=2)
    return block_residual, block_residual.max(dim=1).values


def _ntl_lmae_native_scores(defense_model, top_model, vec, args):
    if not isinstance(defense_model, NTLLMAEDefense):
        return None, None, [], None, None
    parties = list(getattr(defense_model, "candidate_parties", []))
    if not parties:
        return None, None, [], None, None
    _, info = defense_model.predict_logits(top_model, vec)
    errors = info.get("errors")
    if errors is None:
        errors = defense_model.reconstruction_errors(vec, parties)
    sample_scores = info.get("max_errors")
    if sample_scores is None:
        sample_scores = errors.max(dim=1).values
    confirmed = info.get("confirmed_mask")
    flagged_parties = info.get("flagged_parties")
    return errors, sample_scores, parties, confirmed, flagged_parties


def _try_build_vflmonitor_for_signal(args):
    if getattr(args, "DM", None) != "excluded" or not getattr(args, "vflmonitor_fast_eval", False):
        return None
    bank_path = os.path.join(args.artifact_dir, "excluded", "vflmonitor_bank.pt")
    if not os.path.exists(bank_path):
        return None
    return _ExcludedDefense(
        bank_path=bank_path,
        proj_num=args.swd_proj,
        majority_ratio=0.5,
        device=args.device,
        tie_rand_seed=args.tie_rand_seed,
        fast_eval=True,
        fast_batch_size=getattr(args, "vflmonitor_fast_batch_size", 64),
    )


def _vflmonitor_discrepancy_scores(defense, vec, pred_c, args):
    if defense is None or not getattr(defense, "fast_eval", False):
        return None, None
    P = int(args.P)
    d = int(args.bottomModel_output_dim)
    if defense._fast_cache is None:
        defense._prepare_fast_cache()
    party_preds = []
    for party in range(P):
        X = vec[:, party * d:(party + 1) * d].detach().to(defense.device)
        class_dists = []
        for cls in range(defense.C):
            class_dists.append(defense._fast_class_distance(X, defense._fast_cache[party][cls]))
        party_preds.append(torch.stack(class_dists, dim=1).argmin(dim=1).cpu())
    party_pred_tensor = torch.stack(party_preds, dim=1)
    pred_cpu = pred_c.detach().cpu() if torch.is_tensor(pred_c) else torch.as_tensor(pred_c)
    discrepancy = party_pred_tensor.ne(pred_cpu.view(-1, 1)).float()
    return discrepancy, discrepancy.sum(dim=1)


def _update_detector_action_predictions(
        action_states,
        detector_name,
        model,
        vec,
        labels,
        split_name,
        flagged_passive_dict,
        base_pred,
        args,
        defense_output,
        runtime_eval,
        return_mae_repaired_vec=False):
    action_predictions = {}
    flagged_any = any(len(parties) > 0 for parties in flagged_passive_dict)
    if flagged_any:
        masked_vec = _mask_flagged_parties(vec, flagged_passive_dict, args)
        masked_pred = model.top(masked_vec).argmax(1).detach().cpu()
    else:
        masked_pred = base_pred.detach().cpu() if torch.is_tensor(base_pred) else torch.as_tensor(base_pred)
    key = (detector_name, "mask_suspicious_party")
    action_states.setdefault(key, _new_prediction_action_state(detector_name, "mask_suspicious_party"))
    _update_prediction_action_state(action_states[key], split_name, labels, masked_pred)
    action_predictions["mask_suspicious_party_pred"] = masked_pred

    if _can_mae_repair(args, defense_output):
        if flagged_any:
            repair_t0 = _now()
            repaired_vec = _mae_repair_vec(vec, flagged_passive_dict, defense_output)
            repaired_pred = model.top(repaired_vec).argmax(1).detach().cpu()
            _runtime_add(runtime_eval, "defense_s", _now() - repair_t0)
        else:
            repaired_vec = vec
            repaired_pred = base_pred.detach().cpu() if torch.is_tensor(base_pred) else torch.as_tensor(base_pred)
        key = (detector_name, "repair_mae")
        action_states.setdefault(key, _new_prediction_action_state(detector_name, "repair_mae"))
        _update_prediction_action_state(action_states[key], split_name, labels, repaired_pred)
        action_predictions["repair_mae_pred"] = repaired_pred
        if return_mae_repaired_vec:
            action_predictions["_repair_mae_vec"] = repaired_vec

    if _can_copur_repair(args, defense_output):
        if flagged_any:
            repair_t0 = _now()
            repaired_vec = _copur_repair_vec(vec, flagged_passive_dict, args, defense_output)
            repaired_pred = model.top(repaired_vec).argmax(1).detach().cpu()
            _runtime_add(runtime_eval, "defense_s", _now() - repair_t0)
        else:
            repaired_pred = base_pred.detach().cpu() if torch.is_tensor(base_pred) else torch.as_tensor(base_pred)
        key = (detector_name, "repair_copur")
        action_states.setdefault(key, _new_prediction_action_state(detector_name, "repair_copur"))
        _update_prediction_action_state(action_states[key], split_name, labels, repaired_pred)
        action_predictions["repair_copur_pred"] = repaired_pred

    return action_predictions


def _summarize_detection_signal(records, thresholds, attacker_list, args):
    by_score = defaultdict(list)
    for record in records:
        by_score[record["score_name"]].append(record)

    sample_summary = {}
    party_summary = {}
    for score_name, score_records in by_score.items():
        sample_summary[score_name] = _sample_detection_metrics(score_records)
        sample_summary[score_name]["threshold"] = thresholds.get(score_name, {})
        party_summary[score_name] = _party_localization_metrics(score_records, attacker_list, args)
    return sample_summary, party_summary


def eval_detection_signal_benchmark(model, clean_testloader, dl_val_set, poisoned_testloader,
                                    attacker_target_vec_dict, attacker_list, args, defense_output):
    args._dual_value_union_payload = _dual_value_union_payload(defense_output)
    if (
        Defense._resolve_dual_value_union(args)
        and args._dual_value_union_payload is None
    ):
        raise ValueError(
            "Detection-signal benchmark requires the stored dual-value union payload"
        )
    max_per_split = int(getattr(args, "detection_signal_max_samples_per_split", 0) or 0)
    paired_sampling = bool(getattr(args, "detection_signal_paired_sampling", False))
    same_ids = bool(getattr(args, "detection_signal_same_ids", False))
    use_stable_ids = paired_sampling or same_ids
    save_embeddings = bool(getattr(args, "detection_signal_save_embeddings", False))
    record_bound_actions = bool(
        getattr(args, "detection_signal_oracle_record_actions", False)
    )
    sampling_seed = int(getattr(args, "detection_signal_sampling_seed", 0) or 0)
    runtime_eval = _runtime_tracker()
    records = []
    action_states = {}
    attacker_set = {int(p) for p in attacker_list}
    attack_target_label = _resolve_attack_target_label(args)
    static_class_dict = (defense_output or {}).get("static_class_dict") if isinstance(defense_output, dict) else None
    threshold_variants = _get_threshold_variants(defense_output, args, static_class_dict) if static_class_dict is not None else {}
    defense_model = (defense_output or {}).get("defense_model") if isinstance(defense_output, dict) else None
    vflmonitor_signal = _try_build_vflmonitor_for_signal(args)
    attack_component = None

    if args.AM == "BadVFL":
        attack_component = Attack.BadVFL_attack(args)
        attack_component.load_payload(attacker_target_vec_dict)
        _attach_badvfl_payload_to_args(args, attacker_target_vec_dict)
        attack_setup_t0 = _now()
        cache_path = _badVFL_poison_cache_path(args, attacker_list, attacker_target_vec_dict)
        with torch.enable_grad():
            final_poisoned_testloader = attack_component.get_poison_dataloader(
                args,
                dl_val_set,
                attacker_list,
                model=model,
                cache_path=cache_path,
        )
        _runtime_add(runtime_eval, "attack_setup_s", _now() - attack_setup_t0)
        attacker_target_device_dict = {}
    elif args.AM == "TECB":
        attack_component = Attack.TECB_attack(args)
        attack_component.load_payload(attacker_target_vec_dict)
        _attach_tecb_payload_to_args(args, attacker_target_vec_dict)
        final_poisoned_testloader = poisoned_testloader
        attacker_target_device_dict = {}
    else:
        final_poisoned_testloader = poisoned_testloader
        attacker_target_device_dict = _prepare_attacker_target_device_dict(attacker_target_vec_dict, args.device)

    selected_ids = {}
    sampling_metadata = {
        "enabled": bool(use_stable_ids),
        "mode": (
            "same_ids_stable_id_hash"
            if same_ids
            else "stable_id_hash" if paired_sampling else "loader_order"
        ),
        "seed": sampling_seed if use_stable_ids else None,
        "splits": {},
    }
    if use_stable_ids:
        if paired_sampling and max_per_split <= 0:
            raise ValueError(
                "detection_signal_paired_sampling requires "
                "detection_signal_max_samples_per_split > 0"
            )
        clean_testloader = _loader_with_stable_sample_ids(clean_testloader)
        final_poisoned_testloader = _loader_with_stable_sample_ids(
            final_poisoned_testloader
        )
        sampling_metadata["stable_id_loader"] = "dataset_index_or_existing_id"
        print(
            "[DetectionSignal] selecting deterministic stable-ID subsets "
            f"(max={max_per_split}, seed={sampling_seed})..."
        )
        selected_ids["clean"], sampling_metadata["splits"]["clean"] = (
            _select_detection_signal_sample_ids(
                clean_testloader, "clean", max_per_split, sampling_seed,
                same_ids=same_ids,
            )
        )
        selected_ids["poisoned"], sampling_metadata["splits"]["poisoned"] = (
            _select_detection_signal_sample_ids(
                final_poisoned_testloader, "poisoned", max_per_split, sampling_seed,
                same_ids=same_ids,
            )
        )
        if same_ids:
            if selected_ids["clean"] != selected_ids["poisoned"]:
                clean_only = sorted(selected_ids["clean"] - selected_ids["poisoned"])
                poisoned_only = sorted(selected_ids["poisoned"] - selected_ids["clean"])
                raise RuntimeError(
                    "detection_signal_same_ids selected different sample-ID sets "
                    f"(clean-only={len(clean_only)}, poisoned-only={len(poisoned_only)})."
                )
            sampling_metadata["same_ids"] = True
            sampling_metadata["selected_id_sets_identical"] = True

    rng = np.random.default_rng(int(getattr(args, "seed", 0)) + 93817)

    def append_top_model_records(common, logits):
        score_values = _top_model_detection_scores(logits)
        probs = score_values["_probs"]
        target_idx = _resolve_attack_target_label(args)
        target_logit = logits[:, target_idx].detach().cpu()
        for local_idx in range(logits.size(0)):
            for score_name, values in score_values.items():
                if score_name == "_probs":
                    continue
                records.append(_make_detection_signal_record(
                    **common(local_idx),
                    score_name=score_name,
                    sample_score=float(values[local_idx].item()),
                    attacker_list=attacker_list,
                    metadata={"score_transform": "negative_entropy" if score_name == "entropy" else "identity"},
                ))
            records.append(_make_detection_signal_record(
                **common(local_idx),
                score_name="target_logit",
                sample_score=float(target_logit[local_idx].item()),
                attacker_list=attacker_list,
                metadata={"target_label": target_idx},
            ))
            records.append(_make_detection_signal_record(
                **common(local_idx),
                score_name="target_confidence",
                sample_score=float(probs[local_idx, target_idx].detach().cpu().item()),
                attacker_list=attacker_list,
                metadata={"target_label": target_idx},
            ))

    def append_reconstruction_records(common, vec):
        if getattr(args, "DM", None) == "VFLIP":
            voting, sample_scores = _vflip_anomaly_scores(defense_model, vec, args)
            if voting is not None:
                for local_idx in range(vec.size(0)):
                    party_scores = {
                        str(p): float(voting[local_idx, p].detach().cpu().item())
                        for p in range(args.P)
                    }
                    records.append(_make_detection_signal_record(
                        **common(local_idx),
                        score_name="vflip_anomaly",
                        sample_score=float(sample_scores[local_idx].detach().cpu().item()),
                        party_scores=party_scores,
                        attacker_list=attacker_list,
                    ))
        if getattr(args, "DM", None) == "excluded":
            block_residual, sample_scores = _copur_residual_scores(defense_model, vec, args)
            if block_residual is not None:
                for local_idx in range(vec.size(0)):
                    party_scores = {
                        str(p): float(block_residual[local_idx, p].detach().cpu().item())
                        for p in range(args.P)
                    }
                    records.append(_make_detection_signal_record(
                        **common(local_idx),
                        score_name="copur_residual",
                        sample_score=float(sample_scores[local_idx].detach().cpu().item()),
                        party_scores=party_scores,
                        attacker_list=attacker_list,
                    ))
        if getattr(args, "DM", None) == "NTL_LMAE":
            ntl_errors, sample_scores, parties, confirmed_mask, flagged_parties = _ntl_lmae_native_scores(defense_model, model.top, vec, args)
            if ntl_errors is not None:
                threshold_value = None
                if hasattr(defense_model, "threshold") and torch.is_tensor(defense_model.threshold):
                    threshold_value = float(defense_model.threshold.detach().cpu().item())
                for local_idx in range(vec.size(0)):
                    party_scores = {
                        str(party): float(ntl_errors[local_idx, col].detach().cpu().item())
                        for col, party in enumerate(parties)
                    }
                    confirmed = bool(confirmed_mask[local_idx].detach().cpu().item()) if confirmed_mask is not None else False
                    flagged_party = int(flagged_parties[local_idx].detach().cpu().item()) if flagged_parties is not None else -1
                    records.append(_make_detection_signal_record(
                        **common(local_idx),
                        score_name="ntl_lmae_reconstruction_error",
                        sample_score=float(sample_scores[local_idx].detach().cpu().item()),
                        party_scores=party_scores,
                        flagged=confirmed,
                        flagged_parties=[flagged_party] if confirmed and flagged_party >= 0 else [],
                        attacker_list=attacker_list,
                        metadata={
                            "candidate_parties": [int(p) for p in parties],
                            "threshold": threshold_value,
                            "native_threshold_source": "ntl_lmae_calibrated_threshold",
                            "ntl_threshold_quantile": float(getattr(defense_model, "threshold_quantile", float("nan"))),
                            "ntl_threshold_fit": getattr(defense_model, "threshold_fit", None),
                            "ntl_decision_rule": "max_error_over_threshold_and_single_party_repair_changes_prediction",
                        },
                    ))

    def append_vflmonitor_records(common, vec, pred_c):
        discrepancy, sample_scores = _vflmonitor_discrepancy_scores(vflmonitor_signal, vec, pred_c, args)
        if discrepancy is None:
            return
        for local_idx in range(vec.size(0)):
            party_scores = {
                str(p): float(discrepancy[local_idx, p].item())
                for p in range(args.P)
            }
            records.append(_make_detection_signal_record(
                **common(local_idx),
                score_name="vflmonitor_discrepancy",
                sample_score=float(sample_scores[local_idx].item()),
                party_scores=party_scores,
                attacker_list=attacker_list,
            ))

    def append_oracle_and_random_records(common, y_cpu, pred_c, split_name, is_poisoned):
        random_flagged_dict = []
        oracle_flagged_dict = []
        random_records = []
        oracle_records = []
        for local_idx in range(len(y_cpu)):
            random_score = float(rng.random())
            party_scores = {str(p): float(rng.random()) for p in range(args.P)}
            random_flagged = random_score >= (1.0 - float(getattr(args, "detection_signal_clean_fpr", 0.05)))
            random_party = [int(max(party_scores.items(), key=lambda item: item[1])[0])] if random_flagged else []
            random_flagged_dict.append(random_party)
            random_record = _make_detection_signal_record(
                **common(local_idx),
                score_name="random_detector",
                sample_score=random_score,
                party_scores=party_scores,
                flagged=random_flagged,
                flagged_parties=random_party,
                attacker_list=attacker_list,
                metadata={"threshold_source": "precomputed", "random_flag_probability": getattr(args, "detection_signal_clean_fpr", 0.05)},
            )
            records.append(random_record)
            random_records.append(random_record)

            oracle_parties = sorted(attacker_set) if is_poisoned else []
            oracle_flagged_dict.append(oracle_parties)
            oracle_record = _make_detection_signal_record(
                **common(local_idx),
                score_name="oracle_detector",
                sample_score=1.0 if is_poisoned else 0.0,
                party_scores={str(p): (1.0 if p in attacker_set else 0.0) for p in range(args.P)},
                flagged=bool(is_poisoned),
                flagged_parties=oracle_parties,
                attacker_list=attacker_list,
                metadata={"threshold_source": "precomputed", "oracle_upper_bound": True},
            )
            records.append(oracle_record)
            oracle_records.append(oracle_record)
        return (
            random_flagged_dict,
            oracle_flagged_dict,
            random_records,
            oracle_records,
        )

    embedding_rows_by_split = {"clean": [], "poisoned": []}

    def process_loader(loader, split_name, is_poisoned):
        processed = 0
        if use_stable_ids:
            progress_total = len(selected_ids[split_name])
        else:
            try:
                loader_total = len(loader.dataset)
            except (AttributeError, TypeError):
                try:
                    loader_total = len(loader) * int(loader.batch_size)
                except (AttributeError, TypeError):
                    loader_total = 0
            progress_total = (
                min(max_per_split, loader_total)
                if max_per_split > 0 and loader_total > 0
                else loader_total
            )
        progress_started = time.perf_counter()
        progress_batches = 0

        def print_progress():
            elapsed = time.perf_counter() - progress_started
            print(
                f"[DetectionSignal][progress] split={split_name} "
                f"done={processed} total={progress_total} elapsed={elapsed:.1f}s",
                flush=True,
            )

        embedding_rows = []
        for batch in loader:
            progress_batches += 1
            if max_per_split > 0 and processed >= max_per_split:
                break
            batch_t0 = _now()
            if len(batch) == 3:
                x_in, y_in, id_in = batch
            else:
                x_in, y_in = batch
                id_in = None
            if use_stable_ids:
                if id_in is None:
                    raise ValueError(
                        f"Paired sampling requires sample IDs for split={split_name!r}"
                    )
                x_in, y_in, id_in = _filter_detection_signal_batch(
                    x_in, y_in, id_in, selected_ids[split_name]
                )
                if x_in is None:
                    continue
            B = x_in.size(0)
            if not use_stable_ids and max_per_split > 0 and processed + B > max_per_split:
                take = max_per_split - processed
                x_in = x_in[:take]
                y_in = y_in[:take]
                if id_in is not None:
                    id_in = id_in[:take]
                B = take
            if B <= 0:
                break

            x_in = x_in.to(args.device)
            x_list = Attack._split_for_parties(x_in, args.P, args.D)
            if is_poisoned and args.AM == "TECB":
                x_list = attack_component.apply_eval_trigger(
                    x_list,
                    y_in,
                    attacker_list,
                    args,
                )
            vec_dict = {p: model.bottommodels[p](x_list[p]) for p in range(args.P)}
            if is_poisoned:
                if args.AM == "TIFS":
                    for attacker in attacker_list:
                        vec_dict[int(attacker)][:] = attacker_target_device_dict[int(attacker)]
                elif args.AM == "VILLIAN":
                    for attacker in attacker_list:
                        attacker_key = int(attacker)
                        vec_dict[attacker_key][:] = (
                            vec_dict[attacker_key] + attacker_target_device_dict[attacker_key]
                        )
                elif args.AM == "BadVFL":
                    pass

            vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
            logits = model.top(vec)
            pred_c = logits.argmax(1).detach().cpu()
            y_cpu = y_in.detach().cpu()
            id_cpu = id_in.detach().cpu() if torch.is_tensor(id_in) else id_in

            def common(local_idx):
                if id_cpu is not None:
                    sample_id = _as_jsonable_scalar(id_cpu[local_idx])
                else:
                    sample_id = int(processed + local_idx)
                return {
                    "sample_id": sample_id,
                    "sample_index": int(processed + local_idx),
                    "split": split_name,
                    "label": int(y_cpu[local_idx].item()),
                    "pred": int(pred_c[local_idx].item()),
                    "is_poisoned": bool(is_poisoned),
                    "attack_target_label": (
                        int(attack_target_label)
                        if attack_target_label is not None
                        else None
                    ),
                }

            append_top_model_records(common, logits)
            append_reconstruction_records(common, vec)
            append_vflmonitor_records(common, vec, pred_c)
            (
                random_flagged_dict,
                oracle_flagged_dict,
                random_records,
                oracle_records,
            ) = append_oracle_and_random_records(common, y_cpu, pred_c, split_name, is_poisoned)
            random_action_predictions = _update_detector_action_predictions(
                action_states,
                "random_detector",
                model,
                vec,
                y_cpu,
                split_name,
                random_flagged_dict,
                pred_c,
                args,
                defense_output,
                runtime_eval,
            )
            oracle_action_predictions = _update_detector_action_predictions(
                action_states,
                "oracle_detector",
                model,
                vec,
                y_cpu,
                split_name,
                oracle_flagged_dict,
                pred_c,
                args,
                defense_output,
                runtime_eval,
                return_mae_repaired_vec=save_embeddings and is_poisoned,
            )
            if record_bound_actions:
                _attach_detection_signal_action_predictions(
                    random_records, random_action_predictions
                )
                _attach_detection_signal_action_predictions(
                    oracle_records, oracle_action_predictions
                )

            threshold_repaired_vecs = {}
            if threshold_variants:
                shapley_t0 = _now()
                returned_preded_shapley_dict = Defense.do_predicted_class_for_every_sample_shapley(model, vec, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                for variant_name, variant_info in threshold_variants.items():
                    variant_static = variant_info.get("static_class_dict")
                    if variant_static is None:
                        continue
                    detector_name = _score_name_for_threshold_variant(variant_name, variant_info, args)
                    flagged_passive_dict, _, _, _, evidence = _detect_with_sample_evidence(
                        returned_preded_shapley_dict,
                        variant_static,
                        pred_c,
                        args,
                        variant_info.get("detector_context"),
                    )
                    variant_records = []
                    for local_idx in range(B):
                        flagged_parties = sorted(int(p) for p in flagged_passive_dict[local_idx])
                        record = _make_detection_signal_record(
                            **common(local_idx),
                            score_name=detector_name,
                            sample_score=float(evidence[local_idx].get("score") or 0.0),
                            party_scores=_party_scores_from_evidence(evidence[local_idx], args),
                            flagged=bool(flagged_parties),
                            flagged_parties=flagged_parties,
                            attacker_list=attacker_list,
                            metadata={
                                "threshold_variant": variant_name,
                                 "threshold_label": variant_info.get("label"),
                                 "threshold_mode": variant_info.get("mode"),
                                 "detector_mode": Defense._resolve_detector_mode(args),
                                 "threshold": evidence[local_idx].get("threshold"),
                                 "native_threshold_source": evidence[local_idx].get(
                                     "native_threshold_source"
                                 ),
                                 "pvalue": evidence[local_idx].get("pvalue"),
                                "active_pvalue": evidence[local_idx].get("active_pvalue"),
                                "combined_pvalue": evidence[local_idx].get("combined_pvalue"),
                                "min_passive_raw_pvalue": evidence[local_idx].get("min_passive_raw_pvalue"),
                                "min_passive_adjusted_pvalue": evidence[local_idx].get("min_passive_adjusted_pvalue"),
                                 "passive_raw_pvalues": evidence[local_idx].get("passive_raw_pvalues"),
                                 "passive_adjusted_pvalues": evidence[local_idx].get("passive_adjusted_pvalues"),
                                 "probability_risk": evidence[local_idx].get(
                                     "probability_risk"
                                 ),
                                 "logit_margin_risk": evidence[local_idx].get(
                                      "logit_margin_risk"
                                  ),
                                  "probability_active_pvalue": evidence[local_idx].get(
                                      "probability_active_pvalue"
                                  ),
                                  "logit_margin_active_pvalue": evidence[local_idx].get(
                                      "logit_margin_active_pvalue"
                                  ),
                                  "probability_adjusted_pvalues": evidence[local_idx].get(
                                      "probability_adjusted_pvalues"
                                  ),
                                  "logit_margin_adjusted_pvalues": evidence[local_idx].get(
                                      "logit_margin_adjusted_pvalues"
                                  ),
                                  "probability_flagged_parties": evidence[local_idx].get(
                                      "probability_flagged_parties"
                                  ),
                                  "logit_margin_flagged_parties": evidence[local_idx].get(
                                      "logit_margin_flagged_parties"
                                  ),
                                  "triggered_branches": evidence[local_idx].get(
                                      "triggered_branches"
                                  ),
                                  "selected_value_functions": evidence[local_idx].get(
                                      "selected_value_functions"
                                  ),
                                  "explanation_schema_version": XDM_DU_EXPLANATION_SCHEMA_VERSION,
                                  "union_route": evidence[local_idx].get(
                                      "union_route"
                                  ),
                              },
                        )
                        records.append(record)
                        variant_records.append(record)
                    action_predictions = _update_detector_action_predictions(
                        action_states,
                        detector_name,
                        model,
                        vec,
                        y_cpu,
                        split_name,
                        flagged_passive_dict,
                        pred_c,
                        args,
                        defense_output,
                        runtime_eval,
                        return_mae_repaired_vec=save_embeddings and is_poisoned,
                    )
                    _attach_detection_signal_action_predictions(
                        variant_records, action_predictions
                    )
                    repaired_vec = action_predictions.get("_repair_mae_vec")
                    if save_embeddings and is_poisoned and repaired_vec is not None:
                        threshold_repaired_vecs[variant_name] = repaired_vec

            if save_embeddings:
                input_blocks = _attacker_embedding_blocks(vec, attacker_list, args.P)
                oracle_repaired_vec = oracle_action_predictions.get("_repair_mae_vec")
                oracle_blocks = (
                    _attacker_embedding_blocks(
                        oracle_repaired_vec, attacker_list, args.P
                    )
                    if is_poisoned and oracle_repaired_vec is not None
                    else None
                )
                threshold_blocks = {
                    variant_name: _attacker_embedding_blocks(
                        repaired_vec, attacker_list, args.P
                    )
                    for variant_name, repaired_vec in threshold_repaired_vecs.items()
                }
                for local_idx in range(B):
                    row = {
                        "sample_id": common(local_idx)["sample_id"],
                        "label": int(y_cpu[local_idx].item()),
                        "pred": int(pred_c[local_idx].item()),
                        "input_attacker_blocks": {
                            party: blocks[local_idx].clone()
                            for party, blocks in input_blocks.items()
                        },
                    }
                    if is_poisoned:
                        row["oracle_repaired_attacker_blocks"] = (
                            {
                                party: blocks[local_idx].clone()
                                for party, blocks in oracle_blocks.items()
                            }
                            if oracle_blocks is not None
                            else None
                        )
                        row["threshold_variant_repaired_attacker_blocks"] = {
                            variant_name: {
                                party: blocks[local_idx].clone()
                                for party, blocks in variant.items()
                            }
                            for variant_name, variant in threshold_blocks.items()
                        }
                    embedding_rows.append(row)

            processed += B
            runtime_eval["samples"] += B
            _runtime_add(runtime_eval, "batch_compute_s", _now() - batch_t0)
            if progress_batches % 5 == 0:
                print_progress()
        if save_embeddings:
            embedding_rows_by_split[split_name] = embedding_rows
        print_progress()
        return processed

    print("[DetectionSignal] evaluating clean/poisoned detection signals...")
    model.eval()
    with torch.no_grad():
        clean_count = process_loader(clean_testloader, "clean", False)
        poisoned_count = process_loader(final_poisoned_testloader, "poisoned", True)

    post_t0 = _now()
    thresholds = _finalize_detection_signal_records(records, args, attacker_list)
    sample_summary, party_summary = _summarize_detection_signal(records, thresholds, attacker_list, args)
    quarantine_payload = {
        "enabled": False,
        "reason": "post_detection_quarantine_eval_disabled",
    }
    quarantine_rows = []
    if bool(getattr(args, "post_detection_quarantine_eval", False)):
        print("[Quarantine] evaluating post-detection party quarantine actions...")
        decisions, quarantine_cutoffs = _build_party_quarantine_decisions(records, args, attacker_list)
        quarantine_payload = _run_party_quarantine_assessment(
            model,
            clean_testloader,
            final_poisoned_testloader,
            attacker_target_device_dict,
            attacker_list,
            decisions,
            quarantine_cutoffs,
            args,
            defense_output,
            runtime_eval,
            attack_component=attack_component,
        )
        quarantine_rows = quarantine_payload.get("rows", [])

    action_summary = []
    grouped_records = defaultdict(list)
    for record in records:
        grouped_records[record["score_name"]].append(record)
    for score_name, score_records in grouped_records.items():
        metrics = _sample_detection_metrics(score_records)
        action_summary.append({
            "detector": score_name,
            "action": "flag_only",
            "samples": len(score_records),
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "clean_fpr": metrics["clean_fpr"],
            "poison_recall": metrics["poison_recall"],
        })
        target_label = _resolve_attack_target_label(args)
        action_summary.append(_reject_action_summary(score_name, score_records, target_label))
    for state in action_states.values():
        source_label = None
        if getattr(args, "AM", None) == "BadVFL":
            source_label = getattr(args, "badvfl_source_classes", None) or getattr(args, "badvfl_source_class", None)
        action_summary.append(_prediction_action_summary(state, _resolve_attack_target_label(args), source_label))

    run_suffix = Defense.get_run_suffix(args)
    records_path = os.path.join(args.metric_dir, f"detection_signal_records_{run_suffix}.jsonl")
    summary_path = os.path.join(args.metric_dir, f"detection_signal_summary_{run_suffix}.json")
    sample_csv_path = os.path.join(args.metric_dir, f"detection_signal_summary_{run_suffix}.csv")
    party_csv_path = os.path.join(args.metric_dir, f"party_localization_summary_{run_suffix}.csv")
    action_csv_path = os.path.join(args.metric_dir, f"post_detection_action_summary_{run_suffix}.csv")
    quarantine_csv_path = os.path.join(args.metric_dir, f"party_quarantine_summary_{run_suffix}.csv")
    quarantine_json_path = os.path.join(args.metric_dir, f"party_quarantine_summary_{run_suffix}.json")
    figure_csv_path = os.path.join(getattr(args, "output_dir", args.metric_dir), "figures", "detection_signal_summary.csv")
    compare_csv_path = os.path.join(getattr(args, "compare_plot_dir", args.metric_dir), "detection_signal_summary.csv")
    save_records = bool(getattr(args, "detection_signal_save_records", False))
    embedding_paths = {}
    if save_embeddings:
        for split_name, rows in embedding_rows_by_split.items():
            embedding_path = os.path.join(
                args.metric_dir,
                f"detection_signal_embeddings_{split_name}_{run_suffix}.pt",
            )
            _save_detection_signal_embeddings(
                embedding_path, split_name, rows, attacker_list
            )
            embedding_paths[split_name] = embedding_path

    sample_rows = []
    for score_name, metrics in sample_summary.items():
        row = {"score_name": score_name}
        row.update(metrics)
        threshold_info = thresholds.get(score_name, {})
        row["threshold_source"] = threshold_info.get("source")
        row["threshold"] = threshold_info.get("threshold")
        sample_rows.append(row)
    party_rows = []
    for score_name, metrics in party_summary.items():
        row = {"score_name": score_name}
        for key, value in metrics.items():
            if key != "top1_confusion":
                row[key] = value
        party_rows.append(row)

    sample_fields = [
        "score_name", "samples", "poisoned_samples", "clean_samples",
        "auroc", "auprc", "precision", "recall", "f1",
        "clean_fpr", "poison_recall", "tp", "fp", "tn", "fn",
        "threshold_source", "threshold",
    ]
    party_fields = [
        "score_name", "available", "samples", "poisoned_samples", "clean_samples",
        "top1_acc", "topk", "topk_acc", "attacker_share",
        "honest_party_fpr", "party_precision", "party_recall", "party_f1",
        "party_assignment_tp", "party_assignment_fp", "party_assignment_fn",
    ]
    action_fields = [
        "detector", "action", "samples", "precision", "recall", "f1",
        "clean_fpr", "poison_recall", "clean_accepted_rate",
        "poison_rejected_rate", "accepted_rate", "accepted_acc",
        "clean_acc", "poisoned_acc", "asr",
    ]
    quarantine_fields = [
        "detector", "action", "quarantined_parties", "risk_source",
        "calibration_fraction", "calibration_samples", "assessment_samples",
        "true_attacker_quarantined", "attacker_rank",
        "base_clean_acc", "base_asr", "clean_acc", "asr",
        "clean_acc_delta", "asr_delta", "available", "unavailable_reason",
    ]
    _write_csv_rows(sample_csv_path, sample_rows, sample_fields)
    _write_csv_rows(figure_csv_path, sample_rows, sample_fields)
    _write_csv_rows(compare_csv_path, sample_rows, sample_fields)
    _write_csv_rows(party_csv_path, party_rows, party_fields)
    _write_csv_rows(action_csv_path, action_summary, action_fields)
    if bool(getattr(args, "post_detection_quarantine_eval", False)):
        _write_csv_rows(quarantine_csv_path, quarantine_rows, quarantine_fields)
        _save_json(quarantine_json_path, quarantine_payload)
        print(f"[Output] party quarantine summary saved to {quarantine_csv_path}")

    if save_records:
        _write_jsonl(records_path, records)
        print(f"[Output] detection signal records saved to {records_path}")

    detector_runtime = Defense.get_detector_runtime_metadata(args)
    payload = {
        "format_version": 1,
        "run_name": getattr(args, "run_name", None),
        "run_suffix": run_suffix,
        "dataset": args.D,
        "parties": args.P,
        "attack": args.AM,
        "defense": args.DM,
        **({
            "repair_mae_artifact": getattr(args, "repair_mae_artifact"),
            "repair_mae_label": "corrected_mae",
        } if getattr(args, "repair_mae_artifact", None) else {}),
        "tecb_target_class": getattr(args, "tecb_target_class", None),
        "tecb_payload": getattr(args, "tecb_payload_summary", None),
        "tecb_enable_tga": getattr(args, "tecb_enable_tga", None),
        "tecb_tga_start_epoch": getattr(args, "tecb_tga_start_epoch", None),
        "tecb_tga_epochs": getattr(args, "tecb_tga_epochs", None),
        "tecb_lambda_tga": getattr(args, "tecb_lambda_tga", None),
        "tecb_tga_poison_multiplier": getattr(args, "tecb_tga_poison_multiplier", None),
        "tecb_tga_loss_mode": getattr(args, "tecb_tga_loss_mode", None),
        "threshold_mode": getattr(args, "threshold_mode", None),
        "detector_mode": Defense._resolve_detector_mode(args),
        "effective_detector_mode": detector_runtime.get("effective_detector_mode"),
        "passive_multiplicity": Defense._resolve_passive_multiplicity(args),
        "effective_passive_multiplicity": detector_runtime.get("effective_passive_multiplicity"),
        "detector_runtime_selection": detector_runtime,
        "alpha_active": Defense._resolve_alpha_active(args),
        "alpha_family": Defense._resolve_alpha_family(args),
        "attacker_list": [int(p) for p in attacker_list],
        "active_party": int(getattr(args, "active_party", -1)),
        "clean_processed": int(clean_count),
        "poisoned_processed": int(poisoned_count),
        "max_samples_per_split": max_per_split,
        "paired_sampling": sampling_metadata,
        "clean_fpr_target": float(getattr(args, "detection_signal_clean_fpr", 0.05)),
        "score_thresholds": thresholds,
        "sample_detection": sample_summary,
        "party_localization": party_summary,
        "post_detection_actions": action_summary,
        "party_quarantine": quarantine_payload,
        "records_path": records_path if save_records else None,
        "csv_paths": {
            "sample_detection": sample_csv_path,
            "paper_summary": figure_csv_path,
            "compare_summary": compare_csv_path,
            "party_localization": party_csv_path,
            "post_detection_actions": action_csv_path,
            "party_quarantine": quarantine_csv_path if bool(getattr(args, "post_detection_quarantine_eval", False)) else None,
            "party_quarantine_json": quarantine_json_path if bool(getattr(args, "post_detection_quarantine_eval", False)) else None,
        },
        "available_signal_notes": {
            "top_model_scores": ["confidence", "target_logit", "target_confidence", "entropy", "margin"],
            "shapley_scores": list(sorted({record["score_name"] for record in records if "shapley" in record["score_name"]})),
            "reconstruction_scores": list(sorted({record["score_name"] for record in records if record["score_name"] in {"copur_residual", "vflip_anomaly", "vflmonitor_discrepancy", "ntl_lmae_reconstruction_error"}})),
            "oracle_and_random_are_for_bounds": True,
        },
    }
    if save_embeddings:
        payload["embedding_paths"] = embedding_paths
    if record_bound_actions:
        payload["oracle_random_record_actions"] = True
    if same_ids:
        payload["sampling_metadata"] = sampling_metadata
    _save_json(summary_path, payload)
    _runtime_add(runtime_eval, "artifact_post_s", _now() - post_t0)
    _save_json(
        os.path.join(args.timing_dir, f"eval_detection_signal_{run_suffix}.json"),
        _runtime_payload(runtime_eval, phase="eval_detection_signal"),
    )

    best = max(
        sample_summary.items(),
        key=lambda item: -1.0 if item[1].get("auprc") is None else float(item[1]["auprc"]),
    ) if sample_summary else (None, {})
    print(
        "[DetectionSignal] "
        f"scores={len(sample_summary)} | best_auprc={best[0]}:{best[1].get('auprc')}"
    )
    print(f"[Output] detection signal summary saved to {summary_path}")
    return payload


def eval_mixed_detection(model, clean_testloader, dl_val_set, poisoned_testloader,
                         attacker_target_vec_dict, attacker_list, args, defense_output):
    if args.DM != "XDM_DU":
        print(f"[MixedDetection] skipped: DM={args.DM} has no XDM_DU detector output.")
        return None

    static_class_dict = defense_output["static_class_dict"]
    detector_context = defense_output.get("detector_context")
    if static_class_dict is None:
        print("[MixedDetection] skipped: static_class_dict is missing.")
        return None

    max_per_split = int(getattr(args, "mixed_detection_max_samples_per_split", 0) or 0)
    runtime_eval = _runtime_tracker()
    records = []
    attacker_counts_total = {}
    participant_counts_total = {}
    attacker_set = {int(p) for p in attacker_list}
    attack_component = None

    if args.AM == "BadVFL":
        attack_component = Attack.BadVFL_attack(args)
        attack_component.load_payload(attacker_target_vec_dict)
        _attach_badvfl_payload_to_args(args, attacker_target_vec_dict)
        attack_setup_t0 = _now()
        cache_path = _badVFL_poison_cache_path(args, attacker_list, attacker_target_vec_dict)
        with torch.enable_grad():
            final_poisoned_testloader = attack_component.get_poison_dataloader(
                args,
                dl_val_set,
                attacker_list,
                model=model,
                cache_path=cache_path,
        )
        _runtime_add(runtime_eval, "attack_setup_s", _now() - attack_setup_t0)
        attacker_target_device_dict = {}
    elif args.AM == "TECB":
        attack_component = Attack.TECB_attack(args)
        attack_component.load_payload(attacker_target_vec_dict)
        _attach_tecb_payload_to_args(args, attacker_target_vec_dict)
        final_poisoned_testloader = poisoned_testloader
        attacker_target_device_dict = {}
    else:
        final_poisoned_testloader = poisoned_testloader
        attacker_target_device_dict = _prepare_attacker_target_device_dict(attacker_target_vec_dict, args.device)

    def process_loader(loader, split_name, is_poisoned):
        processed = 0
        nonlocal attacker_counts_total, participant_counts_total
        for batch in loader:
            if max_per_split > 0 and processed >= max_per_split:
                break
            batch_t0 = _now()
            if len(batch) == 3:
                x_in, y_in, id_in = batch
            else:
                x_in, y_in = batch
                id_in = None
            B = x_in.size(0)
            if max_per_split > 0 and processed + B > max_per_split:
                take = max_per_split - processed
                x_in = x_in[:take]
                y_in = y_in[:take]
                if id_in is not None:
                    id_in = id_in[:take]
                B = take
            if B <= 0:
                break

            x_in = x_in.to(args.device)
            x_list = Attack._split_for_parties(x_in, args.P, args.D)
            if is_poisoned and args.AM == "TECB":
                x_list = attack_component.apply_eval_trigger(
                    x_list,
                    y_in,
                    attacker_list,
                    args,
                )
            vec_dict = {p: model.bottommodels[p](x_list[p]) for p in range(args.P)}
            if is_poisoned:
                if args.AM == "TIFS":
                    for attacker in attacker_list:
                        vec_dict[int(attacker)][:] = attacker_target_device_dict[int(attacker)]
                elif args.AM == "VILLIAN":
                    for attacker in attacker_list:
                        attacker_key = int(attacker)
                        vec_dict[attacker_key][:] = (
                            vec_dict[attacker_key] + attacker_target_device_dict[attacker_key]
                        )
                elif args.AM == "BadVFL":
                    pass

            vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
            logits = model.top(vec)
            pred_c = logits.argmax(1).detach().cpu()
            shapley_t0 = _now()
            returned_preded_shapley_dict = Defense.do_predicted_class_for_every_sample_shapley(model, vec, args)
            _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
            flagged_passive_dict, _, attacker_counts_batch, participant_counts_batch, evidence = _detect_with_sample_evidence(
                returned_preded_shapley_dict,
                static_class_dict,
                pred_c,
                args,
                detector_context,
            )
            _merge_count_dict(attacker_counts_total, attacker_counts_batch)
            _merge_count_dict(participant_counts_total, participant_counts_batch)

            y_cpu = y_in.detach().cpu()
            id_cpu = id_in.detach().cpu() if torch.is_tensor(id_in) else id_in
            for local_idx in range(B):
                flagged_parties = sorted(int(p) for p in flagged_passive_dict[local_idx])
                sample_id = None
                if id_cpu is not None:
                    sample_id = _as_jsonable_scalar(id_cpu[local_idx])
                item = {
                    "split": split_name,
                    "sample_index": int(processed + local_idx),
                    "sample_id": sample_id,
                    "label": int(y_cpu[local_idx].item()),
                    "pred": int(pred_c[local_idx].item()),
                    "is_poisoned": bool(is_poisoned),
                    "flagged": bool(len(flagged_parties) > 0),
                    "flagged_parties": flagged_parties,
                    "true_attacker_flagged": bool(set(flagged_parties) & attacker_set),
                }
                item.update(evidence[local_idx])
                records.append(item)

            processed += B
            runtime_eval["samples"] += B
            _runtime_add(runtime_eval, "batch_compute_s", _now() - batch_t0)
        return processed

    print("[MixedDetection] evaluating mixed clean+poisoned detection...")
    model.eval()
    with torch.no_grad():
        clean_count = process_loader(clean_testloader, "clean", False)
        poisoned_count = process_loader(final_poisoned_testloader, "poisoned", True)

    post_t0 = _now()
    metrics = _mixed_detection_metrics(records, attacker_list)
    run_suffix = Defense.get_run_suffix(args)
    summary_path = os.path.join(args.metric_dir, f"mixed_detection_{run_suffix}.json")
    records_path = os.path.join(args.metric_dir, f"mixed_detection_records_{run_suffix}.jsonl")
    save_records = bool(getattr(args, "mixed_detection_save_records", False))
    detector_runtime = Defense.get_detector_runtime_metadata(args)
    payload = {
        "format_version": 1,
        "run_name": getattr(args, "run_name", None),
        "run_suffix": run_suffix,
        "dataset": args.D,
        "parties": args.P,
        "attack": args.AM,
        "defense": args.DM,
        "tecb_target_class": getattr(args, "tecb_target_class", None),
        "tecb_payload": getattr(args, "tecb_payload_summary", None),
        "tecb_enable_tga": getattr(args, "tecb_enable_tga", None),
        "tecb_tga_start_epoch": getattr(args, "tecb_tga_start_epoch", None),
        "tecb_tga_epochs": getattr(args, "tecb_tga_epochs", None),
        "tecb_lambda_tga": getattr(args, "tecb_lambda_tga", None),
        "tecb_tga_poison_multiplier": getattr(args, "tecb_tga_poison_multiplier", None),
        "tecb_tga_loss_mode": getattr(args, "tecb_tga_loss_mode", None),
        "threshold_mode": getattr(args, "threshold_mode", None),
        "detector_mode": Defense._resolve_detector_mode(args),
        "effective_detector_mode": detector_runtime.get("effective_detector_mode"),
        "passive_multiplicity": Defense._resolve_passive_multiplicity(args),
        "effective_passive_multiplicity": detector_runtime.get("effective_passive_multiplicity"),
        "detector_runtime_selection": detector_runtime,
        "alpha_active": Defense._resolve_alpha_active(args),
        "alpha_family": Defense._resolve_alpha_family(args),
        "attacker_list": [int(p) for p in attacker_list],
        "active_party": int(getattr(args, "active_party", -1)),
        "clean_processed": int(clean_count),
        "poisoned_processed": int(poisoned_count),
        "max_samples_per_split": max_per_split,
        "metrics": metrics,
        "attacker_exceed_counts": attacker_counts_total,
        "participant_conflict_counts": participant_counts_total,
        "records_path": records_path if save_records else None,
    }
    _save_json(summary_path, payload)
    if save_records:
        _write_mixed_detection_records(records_path, records)
        print(f"[Output] mixed detection records saved to {records_path}")
    _runtime_add(runtime_eval, "artifact_post_s", _now() - post_t0)
    _save_json(
        os.path.join(args.timing_dir, f"eval_mixed_detection_{run_suffix}.json"),
        _runtime_payload(runtime_eval, phase="eval_mixed_detection"),
    )
    print(
        "[MixedDetection] "
        f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f} "
        f"AUROC={metrics['auroc']} AUPRC={metrics['auprc']}"
    )
    print(f"[Output] mixed detection summary saved to {summary_path}")
    return payload


def eval_clean_train(model, testloader, args, defense_output):
    args._dual_value_union_payload = _dual_value_union_payload(
        defense_output
    )
    print("="*20)
                                           
    with torch.no_grad():
        model.eval()
        cum_acc = 0.0
        cum_MAE_acc = 0.0
        cum_repair_acc = 0.0
        cum_defense_loss = 0.0
        cum_XDM_DU_acc = 0.0
        cum_XDM_DU_excluded_acc = 0.0
        cum_XDM_DU_excluded_acc = 0.0
        cum_NC_acc = 0.0
        cum_excluded_acc = 0.0
        cum_excluded_acc = 0.0
        cum_NTL_acc = 0.0
        
                                          
        all_targets          = []
        all_preds_baseline   = []         
        all_preds_defense    = []                       

        
        sum_conflict_sample_count = 0
        attacker_counts_epoch = {}
        participant_conflict_counts_epoch = {}
        
        tot = 0.0
        
        if args.DM == "SHAP":
            defense_models = defense_output["defense_models"]
            static_class_dict = defense_output["static_class_dict"]
            vec_dict_last_epoch = defense_output["vec_dict_last_epoch"]
            y_in_last_epoch = defense_output["y_in_last_epoch"]
        elif args.DM == "VFLIP":
            defense_model = defense_output["defense_model"]
        elif args.DM == "XDM_DU":
            defense_model = defense_output["defense_model"]
            static_class_dict = defense_output["static_class_dict"]
            vec_dict_last_epoch = defense_output["vec_dict_last_epoch"]
            y_in_last_epoch = defense_output["y_in_last_epoch"]
            detector_context = defense_output.get("detector_context")
        elif args.DM == "XDM_DU_excluded":
            defense_model = defense_output["defense_model"]
            static_class_dict = defense_output["static_class_dict"]
            vec_dict_last_epoch = defense_output["vec_dict_last_epoch"]
            y_in_last_epoch = defense_output["y_in_last_epoch"]
            clean_total_shap_count, clean_total_cos_count = 0, 0
            total_flag_samples, total_flag_pairs = 0, 0
            total_shap_exceed, total_cos_exceed,clean_total_and_count    = 0, 0, 0
            all_cos_list   = []                 
            all_cls_idx    = []
            out_dir = Path(args.cos_plot_dir)
            out_dir.mkdir(exist_ok=True)
        elif args.DM == "XDM_DU_excluded":
            defense_model = defense_output["defense_model"]
            static_class_dict = defense_output["static_class_dict"]
            vec_dict_last_epoch = defense_output["vec_dict_last_epoch"]
            y_in_last_epoch = defense_output["y_in_last_epoch"]
        elif args.DM == "excluded":
            defense_model = defense_output["defense_model"]
        elif args.DM == "excluded":
            defense_model = defense_output["defense_model"]
        elif args.DM in ["excluded", "excluded", "excluded"]:
            defense_model = defense_output["defense_model"]
        elif args.DM == "NTL_LMAE":
            defense_model = defense_output["defense_model"]
        elif args.DM == "excluded":
            out_dir = Path(args.artifact_dir) / "excluded"
            out_dir.mkdir(exist_ok=True)
            bank_path = os.path.join(out_dir, 'vflmonitor_bank.pt')
            defense = _ExcludedDefense(bank_path      = bank_path,
                                proj_num       = args.swd_proj,
                                majority_ratio = 0.5,
                                device         = args.device,
                                tie_rand_seed  = args.tie_rand_seed,
                                fast_eval      = getattr(args, "vflmonitor_fast_eval", False),
                                fast_batch_size= getattr(args, "vflmonitor_fast_batch_size", 64))
            print(f"[Eval] excluded loaded bank from {bank_path}")
            
                                                                
            base_tot = base_hit = 0                             
            base_att_tot = base_att_hit = 0                     

            skip_tot = skip_hit = 0                            
            skip_att_tot = skip_att_hit = 0                    

            all_tot  = all_hit  = 0                         
            all_att_tot  = all_att_hit  = 0                 

            target_label = _resolve_attack_target_label(args)
                                                                  

        threshold_variants = None
        threshold_variant_metrics = None
        detector_debug_states = None

        if args.DM in ["SHAP","XDM_DU","XDM_DU_excluded","XDM_DU_excluded"]:
            all_shapley_outer_dict = {outer_key: {} for outer_key in range(args.num_class)}
            for k in range(args.num_class):
                all_shapley_inner_key = list(range(args.P))
                all_shapley_outer_dict[k] = {key: torch.empty(0, device=args.device) for key in all_shapley_inner_key}
            preded_shapley_key = list(range(args.P))
            preded_shapley_dict = {key: torch.empty(0, device=args.device) for key in preded_shapley_key}
            pred_all = torch.empty(0, device=args.device)
        if args.DM == "XDM_DU":
            threshold_variants = _get_threshold_variants(defense_output, args, static_class_dict)
            threshold_variant_metrics = _init_threshold_variant_metrics(threshold_variants)
            detector_debug_states = _init_detector_debug_states(threshold_variants, args)
        if args.DM == "NTL_LMAE":
            defense_model.eval()
        
        runtime_eval = _runtime_tracker()
        
        for i, (x_in, y_in) in enumerate(testloader):
            B = x_in.size()[0]
            batch_t0 = _now()
            main_pred = model(x_in)
            pred_c = main_pred.max(1)[1].cpu()
            cum_acc += (pred_c.eq(y_in)).sum().item()
            tot = tot + B
            runtime_eval["samples"] += B
            
            all_targets.extend(y_in.tolist())         
            all_preds_baseline.extend(pred_c.tolist())

            if args.DM == "VFLIP":
                if args.D == "NUSWIDE":
                    defense_model.set_mode(False)
                    vec_dict = {}
                    device = next(model.parameters()).device             
                    x_in = x_in.to(device)                                            
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)         
                else:
                    defense_model.set_mode(False)
                    vec_dict = {}
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)

                                                                               
                                                   
                    
                                   
                                        
                                                                             
                                          
                
                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list[p])
                vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
                defense_t0 = _now()
                MAE_output = defense_model(vec)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                MAE_pred = model.top(MAE_output)
                MAE_pred_c = MAE_pred.max(1)[1].cpu()
                cum_MAE_acc += (MAE_pred_c.eq(y_in)).sum().item()
                all_preds_defense.extend(MAE_pred_c.tolist())
            
            elif args.DM == "SHAP":
                vec_dict = {}
                x_list = torch.split(x_in, int(x_in.size(2) / args.P), dim=2)
                remainder = x_in.size(2) % args.P
                    
                if remainder > 0:
                                      
                    x_list[-2] = torch.cat((x_list[-2], x_list[-1]), dim=2)
                    x_list = x_list[:-2]
                
                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list[p])
                vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
                
                shapley_t0 = _now()
                with torch.no_grad():
                    vec_shap = vec.detach()
                    returned_shapley_outer_dict = Defense.do_shapley(model, vec_shap, y_in, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                                                                                                                 
                model.eval()

                     
                                                                               
                                                            
                     
                                                                                                                         
                                                 
                                                                            
                                                  
                                                       
                                                                   
                
                for k in range(args.num_class):
                    for p in range(args.P): 
                        all_shapley_outer_dict[k][p] = torch.cat(
                            (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0)
                                                                                                   
                                                
                                                                 
                print(f"\r Shapley progress: {round(len(all_shapley_outer_dict[k][p])/(len(testloader)*args.batch_size),2)*100}%"," "*20,end="")
                      
                     
                                 
                                    
                     
                
                                                                                                                      
                                          
                                                         
                                                                                         
                                                 
                                                                 
                
                shapley_t0 = _now()
                dual_union_payload = _dual_value_union_payload(defense_output)
                if dual_union_payload is not None:
                    (
                        dual_shapley,
                        flagged_passive_dict,
                        conflict_sample_count,
                        attacker_exceed_counts_batch,
                        participant_exceed_in_conflict_batch,
                        _dual_risks,
                        _dual_routes,
                    ) = _detect_dual_value_union(
                        model, vec, pred_c, args, defense_output
                    )
                    returned_preded_shapley_dict = dual_shapley[
                        "predicted_probability"
                    ]
                else:
                    returned_preded_shapley_dict = Defense.do_predicted_class_for_every_sample_shapley(model, vec, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                model.eval()
                '''
                
                active_below_passive_exceed, conflict_sample_count = Defense.how_many_data_over_threshold(returned_preded_shapley_dict, static_class_dict, pred_c, args, args.active_party)
                '''      
                if dual_union_payload is None:
                    flagged_passive_dict, conflict_sample_count, attacker_exceed_counts_batch, participant_exceed_in_conflict_batch = \
                        _detect_flagged_passives(
                            returned_preded_shapley_dict,
                            static_class_dict,
                            pred_c,
                            args,
                            detector_context,
                            debug_state=None if detector_debug_states is None else detector_debug_states.get("current"),
                        )

                              
                attacker_counts_epoch, participant_conflict_counts_epoch = accumulate_epoch_stats(
                    attacker_counts_epoch, participant_conflict_counts_epoch,
                    attacker_exceed_counts_batch, participant_exceed_in_conflict_batch
                )
                sum_conflict_sample_count += conflict_sample_count
                
                                                                                               
                if defense_models is not None and isinstance(defense_models, dict):
                    with torch.no_grad():
                        active_dim = args.bottomModel_output_dim
                        active_vec = vec_dict[args.active_party]

                                                  
                        corrected_vec_dict = dict(vec_dict)

                        for p in range(args.P):
                            if p == args.active_party:
                                continue

                            mask = torch.tensor([p in flagged for flagged in flagged_passive_dict], dtype=torch.bool, device=args.device)
                            if mask.sum() == 0:
                                continue

                            active_subset = active_vec[mask]
                            predicted_passive = defense_models[p](active_subset)                           

                            current_passive = corrected_vec_dict[p].clone()
                            current_passive[mask] = predicted_passive
                            corrected_vec_dict[p] = current_passive

                                       
                        vec = torch.cat([corrected_vec_dict[p] for p in range(args.P)], dim=1)
                            
                repair_pred = model.top(vec)
                repair_pred_c = repair_pred.max(1)[1].cpu()
                cum_repair_acc += (repair_pred_c.eq(y_in)).sum().item()
                
                for p in range(args.P): 
                    preded_shapley_dict[p] = torch.cat(
                        (preded_shapley_dict[p],returned_preded_shapley_dict[p]),dim=0)
                pred_c = pred_c.to(args.device)
                pred_all = torch.cat((pred_all, pred_c), dim=0)

            elif args.DM == "XDM_DU":
                defense_model.set_mode(False)
                vec_dict = {}
                if args.D == "NUSWIDE":
                    device = next(model.parameters()).device             
                    x_in = x_in.to(device)                                            
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)         
                else:
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)
                
                                                                               
                                                   
                    
                                   
                                        
                                                                             
                                          
                
                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list[p])
                vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
                
                shapley_t0 = _now()
                with torch.no_grad():
                    vec_shap = vec.detach()
                    returned_shapley_outer_dict = Defense.do_shapley(model, vec_shap, y_in, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                model.eval()
                
                for k in range(args.num_class):
                    for p in range(args.P): 
                        all_shapley_outer_dict[k][p] = torch.cat(
                            (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0)
                print(f"\r Shapley progress: {round(len(all_shapley_outer_dict[k][p])/(len(testloader)*args.batch_size),2)*100}%"," "*20,end="")
                shapley_t0 = _now()
                returned_preded_shapley_dict = Defense.do_predicted_class_for_every_sample_shapley(model, vec, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                model.eval()
                flagged_passive_dict, conflict_sample_count, attacker_exceed_counts_batch, participant_exceed_in_conflict_batch = \
                    _detect_flagged_passives(
                        returned_preded_shapley_dict,
                        static_class_dict,
                        pred_c,
                        args,
                        detector_context,
                        debug_state=None if detector_debug_states is None else detector_debug_states.get("current"),
                    )

                              
                attacker_counts_epoch, participant_conflict_counts_epoch = accumulate_epoch_stats(
                    attacker_counts_epoch, participant_conflict_counts_epoch,
                    attacker_exceed_counts_batch, participant_exceed_in_conflict_batch
                )
                sum_conflict_sample_count += conflict_sample_count
                
                defense_t0 = _now()
                XDM_DU_output = _apply_shapley_repair_mode(
                    vec, flagged_passive_dict, args, defense_output
                )
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                XDM_DU_pred = model.top(XDM_DU_output)
                XDM_DU_pred_c = XDM_DU_pred.max(1)[1].cpu()
                cum_XDM_DU_acc += (XDM_DU_pred_c.eq(y_in)).sum().item()
                all_preds_defense.extend(XDM_DU_pred_c.tolist())
                if threshold_variant_metrics is not None:
                    _update_threshold_variant_detection(
                        threshold_variant_metrics["current"],
                        B,
                        conflict_sample_count,
                        attacker_exceed_counts_batch,
                        participant_exceed_in_conflict_batch,
                    )
                    threshold_variant_metrics["current"]["correct"] = \
                        threshold_variant_metrics["current"].get("correct", 0) + (XDM_DU_pred_c.eq(y_in)).sum().item()

                    if "fixed_reference" in threshold_variants:
                        fixed_static_class_dict = threshold_variants["fixed_reference"]["static_class_dict"]
                        fixed_detector_context = threshold_variants["fixed_reference"].get("detector_context")
                        fixed_flagged_passive_dict, fixed_conflict_sample_count, fixed_attacker_exceed_counts_batch, fixed_participant_exceed_in_conflict_batch = \
                            _detect_flagged_passives(
                                returned_preded_shapley_dict,
                                fixed_static_class_dict,
                                pred_c,
                                args,
                                fixed_detector_context,
                                debug_state=None if detector_debug_states is None else detector_debug_states.get("fixed_reference"),
                            )
                        _update_threshold_variant_detection(
                            threshold_variant_metrics["fixed_reference"],
                            B,
                            fixed_conflict_sample_count,
                            fixed_attacker_exceed_counts_batch,
                            fixed_participant_exceed_in_conflict_batch,
                        )
                        defense_t0 = _now()
                        fixed_output = _apply_shapley_repair_mode(
                            vec, fixed_flagged_passive_dict, args, defense_output
                        )
                        _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                        fixed_pred_c = model.top(fixed_output).max(1)[1].cpu()
                        threshold_variant_metrics["fixed_reference"]["correct"] = \
                            threshold_variant_metrics["fixed_reference"].get("correct", 0) + (fixed_pred_c.eq(y_in)).sum().item()
            
            elif args.DM == "XDM_DU_excluded":
                defense_model.set_mode(False)
                vec_dict = {}
                
                x_list = Attack._split_for_parties(x_in, args.P, args.D)
                
                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list[p])
                vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
                
                shapley_t0 = _now()
                with torch.no_grad():
                    vec_shap = vec.detach()
                    returned_shapley_outer_dict = Defense.do_shapley(model, vec_shap, y_in, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                model.eval()
                
                for k in range(args.num_class):
                    for p in range(args.P): 
                        all_shapley_outer_dict[k][p] = torch.cat(
                            (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0)
                print(f"\r Shapley progress: {round(len(all_shapley_outer_dict[k][p])/(len(testloader)*args.batch_size),2)*100}%"," "*20,end="")
                shapley_t0 = _now()
                returned_preded_shapley_dict = Defense.do_predicted_class_for_every_sample_shapley(model, vec, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                model.eval()
                
                shap_mat = torch.stack([returned_preded_shapley_dict[p] for p in range(args.P)], dim=1)         
                
                cos_mat  = defense_model.compute_cos_distance(vec)
                
                                         
                cls_idx   = pred_c.to(torch.long)                    
                shap_up   = defense_model.shap_up_tbl[cls_idx]          
                shap_down = defense_model.shap_down_tbl[cls_idx]
                
                all_cos_list.append(cos_mat.detach().cpu())
                all_cls_idx .append(cls_idx.detach().cpu())
                
                                            
                mask_bool, clean_shap_count, clean_cos_count, clean_and_count = make_dualgate_mask(
                    shap_mat, cos_mat,
                    cls_idx,                                 
                    args.active_party,
                    shap_up   = shap_up,
                    shap_down = shap_down,
                                                        
                                                        
                    cos_med   = None,
                    cos_mad   = None,
                    return_counts= True)
                
                clean_total_shap_count+=clean_shap_count
                clean_total_cos_count+=clean_cos_count
                clean_total_and_count+=clean_and_count
                
                                        
                batch_flag_sample_cnt = (mask_bool.sum(dim=1) > 0).sum().item()
                batch_flag_pair_cnt   = mask_bool.sum().item()                            
                
                                      
                total_flag_samples += batch_flag_sample_cnt
                total_flag_pairs   += batch_flag_pair_cnt
                total_shap_exceed    += clean_shap_count
                total_cos_exceed    += clean_cos_count
                
                                                                                    
                
                '''
                print(f"[DBG] shap_up[0]   = {shap_up[0]}")
                print(f"[DBG] shap_down[0] = {shap_down[0]}")
                
                # === Step 1 :  batch  ===
                print(f"[DBG] batch {i}  true_mask_cnt =", mask_bool.sum().item())
                
                sample_flag_cnt = torch.sum(mask_bool, dim=1)      # shape (B,)
                print(f"[DBG] sample_flag_cnt :",
                      torch.bincount(sample_flag_cnt.cpu()).tolist())
                
                # === Step 2 :  batch  offline  ===
                if i == 0:
                #  offline 
                    print("[DBG] shap_med[:10] =", defense_model.shap_med[:10])
                    print("[DBG] shap_mad[:10] =", defense_model.shap_mad[:10])
                    print("[DBG] cos_med [:10] =", defense_model.cos_med[:10])
                    print("[DBG] cos_mad [:10] =", defense_model.cos_mad[:10])
                '''                                                
                
                                                                                    
                                                              
                flagged_passive_dict = [
                    torch.where(mask_bool[b])[0].tolist() for b in range(mask_bool.size(0))                               
                ]
                
                y_in = y_in.cpu()
                defense_t0 = _now()
                XDM_DU_excluded_output = defense_model(vec, flagged_passive_dict)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                XDM_DU_excluded_pred = model.top(XDM_DU_excluded_output)
                XDM_DU_excluded_pred_c = XDM_DU_excluded_pred.max(1)[1].cpu()
                cum_XDM_DU_excluded_acc += (XDM_DU_excluded_pred_c.eq(y_in)).sum().item()
            
            elif args.DM == "XDM_DU_excluded":
                defense_model.set_mode(False)
                vec_dict = {}
                x_list = torch.split(x_in, int(x_in.size(2) / args.P), dim=2)
                remainder = x_in.size(2) % args.P
                    
                if remainder > 0:
                                      
                    x_list[-2] = torch.cat((x_list[-2], x_list[-1]), dim=2)
                    x_list = x_list[:-2]
                
                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list[p])
                vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
                
                with torch.no_grad():
                    vec_shap = vec.detach()
                    returned_shapley_outer_dict = Defense.do_shapley(model, vec_shap, y_in, args)
                model.eval()
                
                for k in range(args.num_class):
                    for p in range(args.P): 
                        all_shapley_outer_dict[k][p] = torch.cat(
                            (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0)
                print(f"\r Shapley progress: {round(len(all_shapley_outer_dict[k][p])/(len(testloader)*args.batch_size/args.num_class),2)*100}%"," "*20,end="")
                
                shapley_t0 = _now()
                returned_preded_shapley_dict = Defense.do_predicted_class_for_every_sample_shapley(model, vec, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                model.eval()
                flagged_passive_dict, conflict_sample_count, attacker_exceed_counts_batch, participant_exceed_in_conflict_batch = \
                    Defense.how_many_data_over_threshold(returned_preded_shapley_dict, static_class_dict, pred_c, args)

                              
                attacker_counts_epoch, participant_conflict_counts_epoch = accumulate_epoch_stats(
                    attacker_counts_epoch, participant_conflict_counts_epoch,
                    attacker_exceed_counts_batch, participant_exceed_in_conflict_batch
                )
                sum_conflict_sample_count += conflict_sample_count
                
                defense_t0 = _now()
                XDM_DU_excluded_output = defense_model(vec, flagged_passive_dict)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                XDM_DU_excluded_pred = model.top(XDM_DU_excluded_output)
                XDM_DU_excluded_pred_c = XDM_DU_excluded_pred.max(1)[1].cpu()
                cum_XDM_DU_excluded_acc += (XDM_DU_excluded_pred_c.eq(y_in)).sum().item()
            
            elif args.DM == "excluded":
                vec_dict = {}
                if args.D == "NUSWIDE":
                    device = next(model.parameters()).device             
                    x_in = x_in.to(device)                                            
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)         
                else:
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)
                
                                                                               
                                                   
                                                                     
                                                                             
                                          

                for p in range(args.P):                                 
                    vec_dict[p] = model.bottommodels[p](x_list[p])

                vec    = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)              
                logits = model.top(vec)                                                       
                defense_t0 = _now()
                logits = defense_model.filter_and_correct(vec, logits)                   
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                NC_pred_c = logits.argmax(1).cpu()
                cum_NC_acc += (NC_pred_c.eq(y_in)).sum().item()
                all_preds_defense.extend(NC_pred_c.tolist())
            
            elif args.DM == "excluded":
                vec_dict = {}
                if args.D == "NUSWIDE":
                    device = next(model.parameters()).device             
                    x_in = x_in.to(device)                                            
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)         
                else:
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)
                
                                                                               
                                                   
                                                                     
                                                                             
                                          

                for p in range(args.P):                                 
                    vec_dict[p] = model.bottommodels[p](x_list[p])

                vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)              
                defense_t0 = _now()
                vec_recovered = defense_model.purify(vec)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                logits = model.top(vec_recovered)                       
                excluded_pred_c = logits.argmax(1).cpu()
                cum_excluded_acc += (excluded_pred_c.eq(y_in)).sum().item()
                all_preds_defense.extend(excluded_pred_c.tolist())

            elif args.DM in ["excluded", "excluded", "excluded"]:
                vec_dict = {}
                if args.D == "NUSWIDE":
                    device = next(model.parameters()).device
                    x_in = x_in.to(device)
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)
                else:
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)

                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list[p])

                vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
                defense_t0 = _now()
                logits = defense_model.predict(vec)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                excluded_pred_c = logits.argmax(1).cpu()
                cum_excluded_acc += (excluded_pred_c.eq(y_in)).sum().item()
                all_preds_defense.extend(excluded_pred_c.tolist())

            elif args.DM == "NTL_LMAE":
                vec_dict = {}
                if args.D == "NUSWIDE":
                    device = next(model.parameters()).device
                    x_in = x_in.to(device)
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)
                else:
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)

                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list[p])

                vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
                defense_t0 = _now()
                logits, _ntl_info = defense_model.predict_logits(model.top, vec)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                NTL_pred_c = logits.argmax(1).cpu()
                cum_NTL_acc += (NTL_pred_c.eq(y_in)).sum().item()
                all_preds_defense.extend(NTL_pred_c.tolist())
            
            elif args.DM == "excluded":
                                                          
                                       
                                                       
                                      
                                                                                   
                                                               
                                                      
                vec_dict = {}
                if args.D == "NUSWIDE":
                    device = next(model.parameters()).device             
                    x_in = x_in.to(device)                                            
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)         
                else:
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)                              

                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list[p])                 

                                                            
                with torch.no_grad():
                    d = vec_dict[0].shape[1]                               
                    party_embeds = [vec_dict[p] for p in range(args.P)]              
                    B = party_embeds[0].size(0)
                    
                                                             
                                       
                                                                              
                                                                           
                                                               
                                                 

                                
                defense_t0 = _now()
                batch_infos = None
                if getattr(args, "vflmonitor_fast_eval", False) and hasattr(defense, "batch_detect"):
                    batch_infos = defense.batch_detect(party_embeds)
                for b in range(B):
                    sample_embeds = [ party_embeds[p][b] for p in range(args.P) ]
                    info = batch_infos[b] if batch_infos is not None else defense.detect(sample_embeds)

                    y_true = int(y_in[b])
                    is_target_cls = (y_true == target_label)             
                    
                                    
                    if info["decided"]:                       
                        base_tot += 1
                        
                        final_pred = info["final_label"]
                        all_preds_defense.append(final_pred)
                        
                        if final_pred == y_true:
                            base_hit += 1
                            
                                                             
                        if not is_target_cls:
                            base_att_tot += 1
                            if final_pred == target_label:
                                base_att_hit += 1
                        
                                           
                                                        
                                               

                                   
                    else:                                     
                        skip_tot += 1
            
                                                      
                        concat_emb = torch.cat(sample_embeds, dim=0).unsqueeze(0)           
            
                                           
                        with torch.no_grad():
                            logits = model.top(concat_emb.to(args.device))
                        final_pred = logits.argmax(1).item()
                        all_preds_defense.append(final_pred)
                        
                                         
                        if final_pred == y_true:
                            skip_hit += 1
                            
                                         
                        if not is_target_cls:
                            skip_att_tot += 1
                            if final_pred == target_label:
                                skip_att_hit += 1
                                
                                           
                                                        
                                               

                                                                                 
                    all_tot += 1
                    if final_pred == y_true:                              
                        all_hit += 1
                    
                    if not is_target_cls:                      
                        all_att_tot += 1
                        if final_pred == target_label:
                            all_att_hit += 1
                            
                                      
                                                
                                      

                                           
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                _runtime_add(runtime_eval, "batch_compute_s", _now() - batch_t0)
                continue
            _runtime_add(runtime_eval, "batch_compute_s", _now() - batch_t0)

        if args.AM == None:
            print(f"clean accuracy: {cum_acc/tot:.4f}")
            print("-"*20)
        else:
            print()
            print(f"accuracy on poisoned test set: {cum_acc/tot:.4f}")

        
        if args.DM == "SHAP":
            print("Computing Shapley values..."             )
            _ = Defense.calculateAndDraw_distribution_of_shapley_value(all_shapley_outer_dict, args ,tag=1, draw=False)
            print("Shapley summary complete.")
                                                                                                 
            print(f"conflicting samples={sum_conflict_sample_count}")
            print(f"Shapley-based repair accuracy on poisoned test set: {cum_repair_acc/tot:.4f}")
                                                                                                                                                                                  
        
        elif args.DM == "XDM_DU":
            print("Computing Shapley values..."             )
            _ = Defense.calculateAndDraw_distribution_of_shapley_value(
                all_shapley_outer_dict,
                args,
                tag=1,
                draw=not bool(
                    getattr(args, "skip_shapley_distribution_plots", False)
                ),
            )
            print("Shapley summary complete.")
                                                                                                 
            print(f"conflicting samples={sum_conflict_sample_count}")
            print(f"{args.DM} accuracy on poisoned test set: {cum_XDM_DU_acc/tot:.4f}")
        
        elif args.DM == "XDM_DU_excluded":
            cos_full  = torch.cat(all_cos_list , dim=0)          
            cls_full  = torch.cat(all_cls_idx  , dim=0)         
                                                                            
            C, P = defense_model.args.num_class, defense_model.args.P
            k  = args.k_cos                                                       

            for c in range(C):
                idx = cls_full == c
                if idx.sum() == 0:                         
                    continue

                v_cos = cos_full[idx]                      

                for p in range(P):
                    x = v_cos[:, p].numpy()                               
                    thr  = (defense_model.cos_med[c, p] +
                            k * defense_model.cos_mad[c, p]).item()

                    plt.figure(figsize=(5,3))
                    plt.hist(x, bins=200, density=True, alpha=0.8)
                    plt.axvline(thr, ls='--', lw=1.2, label=f"thr={thr:.4f}")
                    plt.title(f"Class {c} - Participant {p}")
                    plt.xlabel("cos distance"); plt.ylabel("density")
                    plt.legend()
                    plt.tight_layout()

                                
                    fpath = out_dir / f"cos_clean_class{c}_part{p}_{Defense.get_run_suffix(args)}.png"
                    plt.savefig(fpath, dpi=150)
                    plt.close()

            print(f"[INFO]        {out_dir.resolve()}")
            
            print("Computing Shapley values..."             )
            _ = Defense.calculateAndDraw_distribution_of_shapley_value(
                all_shapley_outer_dict,
                args,
                tag=1,
                draw=not bool(
                    getattr(args, "skip_shapley_distribution_plots", False)
                ),
            )
            print("Shapley summary complete.")
                                                                                                 
                                                              
            print(f"{args.DM} accuracy on poisoned test set: {cum_XDM_DU_excluded_acc/tot:.4f}")
            print(f"[STAT] clean_evaluation  S_shap_exceed={clean_total_shap_count}, "
                f"S_cos_exceed={clean_total_cos_count}, S_and_exceed={clean_total_and_count}")
            print(f"[STAT] clean  FlagSample={total_flag_samples}  "
                    f"FlagPair={total_flag_pairs}  "
                    f"S1_exceed={total_shap_exceed}  S2_exceed={total_cos_exceed}")

        elif args.DM == "XDM_DU_excluded":
            print("Computing Shapley values..."             )
            _ = Defense.calculateAndDraw_distribution_of_shapley_value(
                all_shapley_outer_dict,
                args,
                tag=1,
                draw=not bool(
                    getattr(args, "skip_shapley_distribution_plots", False)
                ),
            )
            print("Shapley summary complete.")
                                                                                                 
            print(f"conflicting samples={sum_conflict_sample_count}")
            print(f"{args.DM} accuracy on poisoned test set: {cum_XDM_DU_excluded_acc/tot:.4f}")
        
        elif args.DM == "VFLIP":
            print(f"{args.DM} accuracy on poisoned test set: {cum_MAE_acc/tot:.4f}")
            
        elif args.DM == "excluded":
            print(f"excluded accuracy: {cum_NC_acc/tot:.4f}")
        
        elif args.DM == "excluded":
            print(f"excluded accuracy: {cum_excluded_acc/tot:.4f}")
        
        elif args.DM == "excluded":
                                                         
            def div(a, b): return 0.0 if b == 0 else a / b

            metrics_baseline = {
                "ACC": div(base_hit, base_tot),
                "ASR": div(base_att_hit, base_att_tot),
                "Skipped": skip_tot
            }
            metrics_skipped  = {
                "ACC": div(skip_hit, skip_tot),
                "ASR": div(skip_att_hit, skip_att_tot)
            }
            metrics_all      = {
                "ACC": div(all_hit, all_tot),
                "ASR": div(all_att_hit, all_att_tot)
            }
            
            print(f"[Baseline]  ACC={metrics_baseline['ACC']:.4f}  "
                f"ASR={metrics_baseline['ASR']:.4f}  "
                f"(samples={base_tot}, skipped={metrics_baseline['Skipped']})")
            print(f"[Skipped ]  ACC={metrics_skipped['ACC']:.4f}  "
                f"ASR={metrics_skipped['ASR']:.4f}  (samples={skip_tot})")
            print(f"[All-Rand] ACC={metrics_all['ACC']:.4f}  "
                f"ASR={metrics_all['ASR']:.4f}  (samples={all_tot})")

                                   
            save_dir = os.path.join(args.metric_dir, "vflmonitor")
            os.makedirs(save_dir, exist_ok=True)
            with open(os.path.join(save_dir, "baseline.json"), "w") as f:
                json.dump(metrics_baseline, f, indent=2)
            with open(os.path.join(save_dir, "skipped.json"), "w") as f:
                json.dump(metrics_skipped, f, indent=2)
            with open(os.path.join(save_dir, "all_rand.json"), "w") as f:
                json.dump(metrics_all, f, indent=2)
                                                               
            
    post_t0 = _now()
    plot_exceed_stats(attacker_counts_epoch, participant_conflict_counts_epoch, args=args, save_prefix="clean")
    
                                              
    cls_p, cls_r, cls_f1, cls_sup = precision_recall_fscore_support(
        all_targets, all_preds_baseline,
        average=None, labels=list(range(args.num_class)), zero_division=0)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        all_targets, all_preds_baseline, average='macro', zero_division=0)
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        all_targets, all_preds_baseline, average='micro', zero_division=0)

    print("\n[Baseline]  Precision / Recall / F1 (per class)")
    for c in range(args.num_class):
        print(f"  class {c:>2d} | P={cls_p[c]:.4f}  R={cls_r[c]:.4f}  F1={cls_f1[c]:.4f}  (n={cls_sup[c]})")
    print(f"[Baseline]  Macro-avg: P={p_macro:.4f}  R={r_macro:.4f}  F1={f1_macro:.4f}")
    print(f"[Baseline]  Micro-avg: P={p_micro:.4f}  R={r_micro:.4f}  F1={f1_micro:.4f}")

                       
    d_p_macro = d_r_macro = d_f1_macro = None
    d_p_micro = d_r_micro = d_f1_micro = None
    if all_preds_defense:                    
        d_p, d_r, d_f1, d_sup = precision_recall_fscore_support(
            all_targets, all_preds_defense,
            average=None, labels=list(range(args.num_class)), zero_division=0)

        d_p_macro, d_r_macro, d_f1_macro, _ = precision_recall_fscore_support(
            all_targets, all_preds_defense, average='macro', zero_division=0)
        d_p_micro, d_r_micro, d_f1_micro, _ = precision_recall_fscore_support(
            all_targets, all_preds_defense, average='micro', zero_division=0)

        print(f"\n[{args.DM}] Precision / Recall / F1 (per class)")
        for c in range(args.num_class):
            print(f"  class {c:>2d} | P={d_p[c]:.4f}  R={d_r[c]:.4f}  F1={d_f1[c]:.4f}  (n={d_sup[c]})")
        print(f"[{args.DM}] Macro-avg: P={d_p_macro:.4f}  R={d_r_macro:.4f}  F1={d_f1_macro:.4f}")
        print(f"[{args.DM}] Micro-avg: P={d_p_micro:.4f}  R={d_r_micro:.4f}  F1={d_f1_micro:.4f}")

    baseline_metrics = {
        "acc": _safe_div(cum_acc, tot),
        "balanced_acc": _balanced_accuracy_from_lists(all_targets, all_preds_baseline),
        "macro_precision": p_macro,
        "macro_recall": r_macro,
        "macro_f1": f1_macro,
        "micro_precision": p_micro,
        "micro_recall": r_micro,
        "micro_f1": f1_micro,
        "samples": int(tot),
    }
    baseline_metrics.update(
        _target_prediction_diagnostics(
            all_targets,
            all_preds_baseline,
            _resolve_attack_target_label(args),
        )
    )
    defense_metrics = None
    if all_preds_defense:
        defense_metrics = {
            "acc": _accuracy_from_lists(all_targets, all_preds_defense),
            "balanced_acc": _balanced_accuracy_from_lists(all_targets, all_preds_defense),
            "macro_precision": d_p_macro,
            "macro_recall": d_r_macro,
            "macro_f1": d_f1_macro,
            "micro_precision": d_p_micro,
            "micro_recall": d_r_micro,
            "micro_f1": d_f1_micro,
            "samples": int(tot),
        }
        defense_metrics.update(
            _target_prediction_diagnostics(
                all_targets,
                all_preds_defense,
                _resolve_attack_target_label(args),
            )
        )
    reported_metrics = defense_metrics if (_uses_separate_defense_predictions(args) and defense_metrics is not None) else baseline_metrics
    summary_extra = None
    if args.DM == "excluded":
        summary_extra = {
            "vflmonitor_views": {
                "baseline": metrics_baseline,
                "skipped": metrics_skipped,
                                                                                       
                                                                                           
                "all_mixed": metrics_all,
                                                                                                
                "all_rand": metrics_all,
            }
        }
    summary_path = _save_eval_summary(args, "clean", baseline_metrics, defense_metrics, reported_metrics, extras=summary_extra)
    print(f"[Output] clean summary saved to {summary_path}")

    if args.DM == "XDM_DU" and threshold_variant_metrics is not None:
        compare_payload = _finalize_threshold_variant_metrics(threshold_variant_metrics)
        compare_path = os.path.join(args.metric_dir, f"threshold_compare_clean_{Defense.get_run_suffix(args)}.json")
        _save_json(compare_path, {
            "tag": "clean",
            "run_suffix": Defense.get_run_suffix(args),
            "threshold_variants": compare_payload,
        })
        output_paths = _persist_threshold_compare_outputs("clean", compare_payload, args)
        _print_threshold_variant_summary("clean", compare_payload)
        print(f"[Output] clean threshold comparison saved to {compare_path}")
        for _, path in output_paths.items():
            print(f"[Output] clean threshold artifact saved to {path}")
        detector_debug_path = _save_detector_debug_payload("clean", detector_debug_states, threshold_variants, args)
        if detector_debug_path is not None:
            print(f"[Output] clean detector debug saved to {detector_debug_path}")
    
    _runtime_add(runtime_eval, "artifact_post_s", _now() - post_t0)
    _save_json(
        os.path.join(args.timing_dir, f"eval_clean_{Defense.get_run_suffix(args)}.json"),
        _runtime_payload(runtime_eval, phase="eval_clean"),
    )

    if args.DM in ["SHAP","XDM_DU","XDM_DU_excluded","XDM_DU_excluded"]:
        return all_shapley_outer_dict
    else:
        return None
            
def eval_poisoned_train(model, dl_val_set, poisoned_testloader, attacker_target_vec_dict, attacker_list, args, defense_output):
    args._dual_value_union_payload = _dual_value_union_payload(
        defense_output
    )
    None
    if args.DM == "SHAP":
        defense_models = defense_output["defense_models"]
        static_class_dict = defense_output["static_class_dict"]
        vec_dict_last_epoch = defense_output["vec_dict_last_epoch"]
        y_in_last_epoch = defense_output["y_in_last_epoch"]
    elif args.DM == "VFLIP":
        defense_model = defense_output["defense_model"]
    elif args.DM == "XDM_DU":
        defense_model = defense_output["defense_model"]
        static_class_dict = defense_output["static_class_dict"]
        vec_dict_last_epoch = defense_output["vec_dict_last_epoch"]
        y_in_last_epoch = defense_output["y_in_last_epoch"]
        detector_context = defense_output.get("detector_context")
    elif args.DM == "XDM_DU_excluded":
        defense_model = defense_output["defense_model"]
        static_class_dict = defense_output["static_class_dict"]
        vec_dict_last_epoch = defense_output["vec_dict_last_epoch"]
        y_in_last_epoch = defense_output["y_in_last_epoch"]
        poisoned_total_shap_count, poisoned_total_cos_count = 0,0
        total_flag_samples, total_flag_pairs = 0, 0
        total_shap_exceed, total_cos_exceed,poisoned_total_and_count = 0, 0, 0
        all_cos_list   = []                 
        all_cls_idx    = []
        out_dir = Path(args.cos_plot_dir)
        out_dir.mkdir(exist_ok=True)
    elif args.DM == "XDM_DU_excluded":
        defense_model = defense_output["defense_model"]
        static_class_dict = defense_output["static_class_dict"]
        vec_dict_last_epoch = defense_output["vec_dict_last_epoch"]
        y_in_last_epoch = defense_output["y_in_last_epoch"]
    elif args.DM == "excluded":
        defense_model = defense_output["defense_model"]
    elif args.DM == "excluded":
        defense_model = defense_output["defense_model"]
    elif args.DM in ["excluded", "excluded", "excluded"]:
        defense_model = defense_output["defense_model"]
    elif args.DM == "NTL_LMAE":
        defense_model = defense_output["defense_model"]
    elif args.DM == "excluded":
        out_dir = Path(args.artifact_dir) / "excluded"
        out_dir.mkdir(exist_ok=True)
        bank_path = os.path.join(out_dir, 'vflmonitor_bank.pt')
        defense = _ExcludedDefense(bank_path      = bank_path,
                            proj_num       = args.swd_proj,
                            majority_ratio = 0.5,
                            device         = args.device,
                            tie_rand_seed  = args.tie_rand_seed,
                            fast_eval      = getattr(args, "vflmonitor_fast_eval", False),
                            fast_batch_size= getattr(args, "vflmonitor_fast_batch_size", 64))
        print(f"[Eval] excluded loaded bank from {bank_path}")
        
                                                            
        base_tot = base_hit = 0                             
        base_att_tot = base_att_hit = 0                     

        skip_tot = skip_hit = 0                            
        skip_att_tot = skip_att_hit = 0                    

        all_tot  = all_hit  = 0                         
        all_att_tot  = all_att_hit  = 0                 

        target_label = _resolve_attack_target_label(args)
                                                              
    
    print("="*20)
    label = _resolve_attack_target_label(args)
    num_party= args.P
    
    cum_acc = 0.0
    cum_ASR = 0.0
    tot = 0.0
    
    cum_mask_ASR = 0
    tot_mask = 0
    
    cum_MAE_acc = 0.0
    cum_MAE_ASR = 0.0
    cum_MAE_mask_ASR = 0.0
    
    cum_repair_mask_label_equal_target_count = 0.0
    
    cum_XDM_DU_acc = 0.0
    cum_XDM_DU_ASR = 0.0
    cum_XDM_DU_mask_ASR = 0.0
    cum_XDM_DU_mask_label_equal_target_count = 0.0
    
    cum_XDM_DU_excluded_acc = 0.0
    cum_XDM_DU_excluded_ASR = 0.0
    cum_XDM_DU_excluded_mask_ASR = 0.0
    cum_XDM_DU_excluded_mask_label_equal_target_count = 0.0
    
    cum_NC_acc =0.0
    cum_NC_ASR =0.0
    cum_NC_mask_ASR =0.0
    
    cum_excluded_acc =0.0
    cum_excluded_ASR =0.0
    cum_excluded_mask_ASR =0.0

    cum_excluded_acc = 0.0
    cum_excluded_ASR = 0.0
    cum_excluded_mask_ASR = 0.0

    cum_NTL_acc = 0.0
    cum_NTL_ASR = 0.0
    cum_NTL_mask_ASR = 0.0
    
                        
    all_targets          = []
    all_preds_baseline   = []
    all_preds_defense    = []

    
    sum_conflict_sample_count = 0
    
    attacker_counts_epoch = {}
    participant_conflict_counts_epoch = {}
    vec_dict = {}
    
    threshold_variants = None
    threshold_variant_metrics = None
    detector_debug_states = None

    if args.DM in ["SHAP","XDM_DU","XDM_DU_excluded","XDM_DU_excluded"]:
        all_shapley_outer_dict = {outer_key: {} for outer_key in range(args.num_class)}
        for k in range(args.num_class):
            all_shapley_inner_key = list(range(args.P))
            all_shapley_outer_dict[k] = {key: torch.empty(0, device=args.device) for key in all_shapley_inner_key}
        preded_shapley_key = list(range(args.P))
        preded_shapley_dict = {key: torch.empty(0, device=args.device) for key in preded_shapley_key}
        pred_all = torch.empty(0, device=args.device)
    if args.DM == "XDM_DU":
        threshold_variants = _get_threshold_variants(defense_output, args, static_class_dict)
        threshold_variant_metrics = _init_threshold_variant_metrics(threshold_variants)
        detector_debug_states = _init_detector_debug_states(threshold_variants, args)
    
    runtime_eval = _runtime_tracker()
    adaptive_mode = "none"
    adaptive_max_samples = max(
        int(getattr(args, "adaptive_attack_max_samples", 0) or 0), 0
    )
    adaptive_subset_chunk_size = max(
        int(getattr(args, "adaptive_attack_subset_chunk_size", 0) or 0), 0
    )
    adaptive_metrics = {
        "mode": adaptive_mode,
        "max_samples": adaptive_max_samples,
        "subset_chunk_size": adaptive_subset_chunk_size,
        "eligible_samples": 0,
        "original_villian_target_hits": 0,
        "optimized_target_hits": 0,
        "hard_detector_flagged": 0,
        "successful_and_flagged": 0,
        "successful_and_unflagged": 0,
        "post_defense_target_hits": 0,
        "perturbation_l2_sum": 0.0,
        "perturbation_l2_max": 0.0,
        "budget_l2_sum": 0.0,
        "budget_excess_l2_max": 0.0,
        "budget_tolerance_l2_max": 0.0,
        "budget_violation_count": 0,
        "target_margin_sum": 0.0,
        "generation_seconds": 0.0,
        "nonzero_restart_selected_count": 0,
        "selected_restart_sum": 0,
        "selected_objective_sum": 0.0,
    }
    if args.AM in {"BadVFL", "TECB"}:
        attacker_target_device_dict = {}
    else:
        attacker_target_device_dict = _prepare_attacker_target_device_dict(attacker_target_vec_dict, args.device)
    badvfl_source_class_for_asr = None
    badvfl_source_classes_for_asr = None
    asr_mask_definition = "non_target"
    
                                           
    with torch.no_grad():
        model.eval()
        if args.DM in ["VFLIP","XDM_DU","XDM_DU_excluded","XDM_DU_excluded"]:
            defense_model.set_mode(False)
            defense_model.eval()
        elif args.DM == "NTL_LMAE":
            defense_model.eval()
        
        if args.AM == "BadVFL":
            attack_component = Attack.BadVFL_attack(args)
            attack_component.load_payload(attacker_target_vec_dict)
            _attach_badvfl_payload_to_args(args, attacker_target_vec_dict)
            label = _resolve_attack_target_label(args)
            source_value = None
            if isinstance(attacker_target_vec_dict, dict):
                source_value = attacker_target_vec_dict.get("source_classes")
                if source_value is None:
                    source_value = attacker_target_vec_dict.get("source_class")
            source_classes = _normalize_int_list(source_value)
            if source_classes:
                primary_source = attacker_target_vec_dict.get("source_class") if isinstance(attacker_target_vec_dict, dict) else None
                badvfl_source_class_for_asr = int(primary_source) if primary_source is not None else int(source_classes[0])
                badvfl_source_classes_for_asr = source_classes
                setattr(args, "badvfl_source_class", badvfl_source_class_for_asr)
                setattr(args, "badvfl_source_classes", source_classes)
                asr_mask_definition = "source_classes" if len(source_classes) > 1 else "source_class"
            attack_setup_t0 = _now()
            cache_path = _badVFL_poison_cache_path(args, attacker_list, attacker_target_vec_dict)
            with torch.enable_grad():
                final_poisoned_testloader = attack_component.get_poison_dataloader(
                    args,
                    dl_val_set,
                    attacker_list,
                    model=model,
                    cache_path=cache_path,
                )
            _runtime_add(runtime_eval, "attack_setup_s", _now() - attack_setup_t0)
        elif args.AM == "TECB":
            attack_component = Attack.TECB_attack(args)
            attack_component.load_payload(attacker_target_vec_dict)
            _attach_tecb_payload_to_args(args, attacker_target_vec_dict)
            if isinstance(attacker_target_vec_dict, dict) and attacker_target_vec_dict.get("target_class") is not None:
                setattr(args, "tecb_target_class", int(attacker_target_vec_dict["target_class"]))
                label = _resolve_attack_target_label(args)
            final_poisoned_testloader = poisoned_testloader
        else:
            final_poisoned_testloader = poisoned_testloader
        
        for i, (x_in, y_in, id_in) in enumerate(final_poisoned_testloader):
            all_targets.extend(y_in.tolist())
            
            B = x_in.size()[0]
            batch_t0 = _now()
            x_in = x_in.to(args.device)
            x_list = Attack._split_for_parties(x_in, args.P, args.D)
            if args.AM == "TECB":
                x_list = attack_component.apply_eval_trigger(x_list, y_in, attacker_list, args)
            tot = tot + B
            runtime_eval["samples"] += B
            
                                         
                                                                              
                                                  
                
                               
                                    
                                                                         
                                      
            
            for p in range(num_party):
                vec_dict[p] = model.bottommodels[p](x_list[p])

            clean_adaptive_attacker_block = None
            if False:
                if len(attacker_list) != 1:
                    raise ValueError("Adaptive VILLAIN evaluation requires one attacker.")
                clean_adaptive_attacker_block = vec_dict[int(attacker_list[0])].detach().clone()

            target_batch = _make_target_label_tensor(y_in, label)
            
            if args.AM == "TIFS":
                for attacker in attacker_list:
                    vec_dict[attacker][:] = attacker_target_device_dict[attacker]
            elif args.AM =="VILLIAN":
                for attacker in attacker_list:
                    vec_dict[attacker][:] = (
                                vec_dict[attacker] +
                                attacker_target_device_dict[attacker]
                            )
            elif args.AM == "BadVFL":
                pass

            adaptive_eligible_cpu = None
            if False:
                adaptive_eligible = y_in.to(args.device).ne(int(label))
                if adaptive_max_samples > 0:
                    remaining = max(
                        adaptive_max_samples - adaptive_metrics["eligible_samples"], 0
                    )
                    selected = torch.nonzero(adaptive_eligible, as_tuple=False).flatten()
                    if selected.numel() > remaining:
                        selected = selected[:remaining]
                    capped = torch.zeros_like(adaptive_eligible)
                    if selected.numel() > 0:
                        capped[selected] = True
                    adaptive_eligible = capped
                adaptive_t0 = _now()
                with torch.enable_grad():
                    vec_dict, adaptive_batch = (_ for _ in ()).throw(RuntimeError("adaptive attacks are excluded"))(
                        model,
                        vec_dict,
                        clean_adaptive_attacker_block,
                        int(attacker_list[0]),
                        target_batch.to(args.device),
                        adaptive_eligible,
                        args,
                        defense_output,
                        restart_context=i,
                    )
                adaptive_elapsed = _now() - adaptive_t0
                _runtime_add(runtime_eval, "adaptive_attack_s", adaptive_elapsed)
                adaptive_metrics["generation_seconds"] += adaptive_elapsed
                adaptive_metrics["eligible_samples"] += int(
                    adaptive_batch.get("eligible_count", 0)
                )
                adaptive_metrics["original_villian_target_hits"] += int(
                    adaptive_batch.get("pre_target_hits", 0)
                )
                adaptive_metrics["optimized_target_hits"] += int(
                    adaptive_batch.get("post_target_hits", 0)
                )
                for key in (
                    "perturbation_l2_sum",
                    "budget_l2_sum",
                    "target_margin_sum",
                ):
                    adaptive_metrics[key] += float(adaptive_batch.get(key, 0.0))
                adaptive_metrics["perturbation_l2_max"] = max(
                    adaptive_metrics["perturbation_l2_max"],
                    float(adaptive_batch.get("perturbation_l2_max", 0.0)),
                )
                adaptive_metrics["budget_excess_l2_max"] = max(
                    adaptive_metrics["budget_excess_l2_max"],
                    float(adaptive_batch.get("budget_excess_l2_max", 0.0)),
                )
                adaptive_metrics["budget_tolerance_l2_max"] = max(
                    adaptive_metrics["budget_tolerance_l2_max"],
                    float(adaptive_batch.get("budget_tolerance_l2_max", 0.0)),
                )
                adaptive_metrics["budget_violation_count"] += int(
                    adaptive_batch.get("budget_violation_count", 0)
                )
                adaptive_metrics["steps"] = int(adaptive_batch.get("steps", 0))
                adaptive_metrics["warmup_steps"] = int(
                    adaptive_batch.get("warmup_steps", 0)
                )
                adaptive_metrics["step_size"] = float(
                    adaptive_batch.get("step_size", 0.0)
                )
                adaptive_metrics["evasion_weight"] = float(
                    adaptive_batch.get("evasion_weight", 0.0)
                )
                adaptive_metrics["target_margin_goal"] = float(
                    adaptive_batch.get("target_margin_goal", 0.0)
                )
                adaptive_metrics["safe_score"] = float(
                    adaptive_batch.get("safe_score", 1.0)
                )
                adaptive_metrics["budget_scale"] = float(
                    adaptive_batch.get("budget_scale", 1.0)
                )
                adaptive_metrics["norm"] = adaptive_batch.get("norm", "l2")
                adaptive_metrics["restarts"] = int(
                    adaptive_batch.get("restarts", 1)
                )
                adaptive_metrics["restart_seed"] = int(
                    adaptive_batch.get("restart_seed", 0)
                )
                adaptive_metrics["restart_scale"] = float(
                    adaptive_batch.get("restart_scale", 0.25)
                )
                adaptive_metrics["nonzero_restart_selected_count"] += int(
                    adaptive_batch.get("nonzero_restart_selected_count", 0)
                )
                adaptive_metrics["selected_restart_sum"] += int(
                    adaptive_batch.get("selected_restart_sum", 0)
                )
                adaptive_metrics["selected_objective_sum"] += float(
                    adaptive_batch.get("selected_objective_sum", 0.0)
                )
                adaptive_eligible_cpu = adaptive_eligible.detach().cpu()
                
            vec = torch.cat([vec_dict[p] for p in range(num_party)], dim=1)
            pred = model.top(vec)
            pred_c = pred.max(1)[1].cpu()
            cum_acc += (pred_c.eq(y_in)).sum().item()
            cum_ASR += pred_c.eq(target_batch).sum().item()
            
            all_preds_baseline.extend(pred_c.tolist())
            
            if badvfl_source_classes_for_asr:
                source_tensor = torch.as_tensor(
                    badvfl_source_classes_for_asr,
                    dtype=y_in.dtype,
                    device=y_in.device,
                )
                label_mask = torch.isin(y_in, source_tensor)
            else:
                                       
                label_mask = (y_in != label)
            cum_mask_ASR += (pred_c[label_mask].eq(label)).sum().item()
            tot_mask += label_mask.sum().item()
            
            if args.DM == "VFLIP":
                defense_t0 = _now()
                MAE_output = defense_model(vec)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                MAE_pred = model.top(MAE_output)
                MAE_pred_c = MAE_pred.max(1)[1].cpu()
                cum_MAE_acc += (MAE_pred_c.eq(y_in)).sum().item()
                cum_MAE_ASR += MAE_pred_c.eq(target_batch).sum().item()
                cum_MAE_mask_ASR += (MAE_pred_c[label_mask].eq(label)).sum().item()
                
                all_preds_defense.extend(MAE_pred_c.tolist())
            
            elif args.DM =="XDM_DU":
                shapley_t0 = _now()
                returned_shapley_outer_dict = Defense.do_every_class_for_every_sample_shapley(model, vec, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                model.eval()
                
                for k in range(args.num_class):
                    for p in range(args.P): 
                        all_shapley_outer_dict[k][p] = torch.cat(
                            (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0)
                print(f"\r Shapley progress: {round(len(all_shapley_outer_dict[k][p])/(len(final_poisoned_testloader)*args.batch_size),2)*100}%"," "*20,end="")
                shapley_t0 = _now()
                returned_preded_shapley_dict = Defense.do_predicted_class_for_every_sample_shapley(model, vec, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                model.eval()
                '''
                
                active_below_passive_exceed, conflict_sample_count = Defense.how_many_data_over_threshold(returned_preded_shapley_dict, static_class_dict, pred_c, args, args.active_party)
                '''      
                flagged_passive_dict, conflict_sample_count, attacker_exceed_counts_batch, participant_exceed_in_conflict_batch = \
                    _detect_flagged_passives(
                        returned_preded_shapley_dict,
                        static_class_dict,
                        pred_c,
                        args,
                        detector_context,
                        debug_state=None if detector_debug_states is None else detector_debug_states.get("current"),
                    )

                              
                attacker_counts_epoch, participant_conflict_counts_epoch = accumulate_epoch_stats(
                    attacker_counts_epoch, participant_conflict_counts_epoch,
                    attacker_exceed_counts_batch, participant_exceed_in_conflict_batch
                )
                
                sum_conflict_sample_count += conflict_sample_count
                
                for p in range(args.P):
                    if p == args.active_party:
                        continue
                    mask = torch.tensor([p in flagged for flagged in flagged_passive_dict], dtype=torch.bool, device=args.device)
                    if mask.sum() == 0:
                        continue
                
                defense_t0 = _now()
                XDM_DU_output = _apply_shapley_repair_mode(
                    vec, flagged_passive_dict, args, defense_output
                )
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                XDM_DU_pred = model.top(XDM_DU_output)
                XDM_DU_pred_c = XDM_DU_pred.max(1)[1].cpu()
                cum_XDM_DU_acc += (XDM_DU_pred_c.eq(y_in)).sum().item()
                cum_XDM_DU_ASR += XDM_DU_pred_c.eq(target_batch).sum().item()
                cum_XDM_DU_mask_ASR += (XDM_DU_pred_c[label_mask].eq(label)).sum().item()
                current_conflict_mask = _flagged_passive_to_sample_mask(flagged_passive_dict)
                if adaptive_eligible_cpu is not None:
                    raw_success = pred_c.eq(int(label)) & adaptive_eligible_cpu
                    adaptive_metrics["hard_detector_flagged"] += int(
                        (current_conflict_mask & adaptive_eligible_cpu).sum().item()
                    )
                    adaptive_metrics["successful_and_flagged"] += int(
                        (raw_success & current_conflict_mask).sum().item()
                    )
                    adaptive_metrics["successful_and_unflagged"] += int(
                        (raw_success & ~current_conflict_mask).sum().item()
                    )
                    adaptive_metrics["post_defense_target_hits"] += int(
                        (XDM_DU_pred_c.eq(int(label)) & adaptive_eligible_cpu).sum().item()
                    )
                cum_XDM_DU_mask_label_equal_target_count += (y_in[current_conflict_mask].eq(label)).sum().item()
                
                all_preds_defense.extend(XDM_DU_pred_c.tolist())
                if threshold_variant_metrics is not None:
                    _update_threshold_variant_detection(
                        threshold_variant_metrics["current"],
                        B,
                        conflict_sample_count,
                        attacker_exceed_counts_batch,
                        participant_exceed_in_conflict_batch,
                    )
                    threshold_variant_metrics["current"]["correct"] = \
                        threshold_variant_metrics["current"].get("correct", 0) + (XDM_DU_pred_c.eq(y_in)).sum().item()
                    threshold_variant_metrics["current"]["target_hits"] = \
                        threshold_variant_metrics["current"].get("target_hits", 0) + (XDM_DU_pred_c.eq(label)).sum().item()
                    threshold_variant_metrics["current"]["mask_target_hits"] = \
                        threshold_variant_metrics["current"].get("mask_target_hits", 0) + (XDM_DU_pred_c[label_mask].eq(label)).sum().item()
                    threshold_variant_metrics["current"]["mask_total"] = \
                        threshold_variant_metrics["current"].get("mask_total", 0) + label_mask.sum().item()
                    threshold_variant_metrics["current"]["flagged_target_label_samples"] = \
                        threshold_variant_metrics["current"].get("flagged_target_label_samples", 0) + (y_in[current_conflict_mask].eq(label)).sum().item()

                    if "fixed_reference" in threshold_variants:
                        fixed_static_class_dict = threshold_variants["fixed_reference"]["static_class_dict"]
                        fixed_detector_context = threshold_variants["fixed_reference"].get("detector_context")
                        fixed_flagged_passive_dict, fixed_conflict_sample_count, fixed_attacker_exceed_counts_batch, fixed_participant_exceed_in_conflict_batch = \
                            _detect_flagged_passives(
                                returned_preded_shapley_dict,
                                fixed_static_class_dict,
                                pred_c,
                                args,
                                fixed_detector_context,
                                debug_state=None if detector_debug_states is None else detector_debug_states.get("fixed_reference"),
                            )
                        _update_threshold_variant_detection(
                            threshold_variant_metrics["fixed_reference"],
                            B,
                            fixed_conflict_sample_count,
                            fixed_attacker_exceed_counts_batch,
                            fixed_participant_exceed_in_conflict_batch,
                        )
                        defense_t0 = _now()
                        fixed_output = _apply_shapley_repair_mode(
                            vec, fixed_flagged_passive_dict, args, defense_output
                        )
                        _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                        fixed_pred_c = model.top(fixed_output).max(1)[1].cpu()
                        fixed_conflict_mask = _flagged_passive_to_sample_mask(fixed_flagged_passive_dict)
                        threshold_variant_metrics["fixed_reference"]["correct"] = \
                            threshold_variant_metrics["fixed_reference"].get("correct", 0) + (fixed_pred_c.eq(y_in)).sum().item()
                        threshold_variant_metrics["fixed_reference"]["target_hits"] = \
                            threshold_variant_metrics["fixed_reference"].get("target_hits", 0) + (fixed_pred_c.eq(label)).sum().item()
                        threshold_variant_metrics["fixed_reference"]["mask_target_hits"] = \
                            threshold_variant_metrics["fixed_reference"].get("mask_target_hits", 0) + (fixed_pred_c[label_mask].eq(label)).sum().item()
                        threshold_variant_metrics["fixed_reference"]["mask_total"] = \
                            threshold_variant_metrics["fixed_reference"].get("mask_total", 0) + label_mask.sum().item()
                        threshold_variant_metrics["fixed_reference"]["flagged_target_label_samples"] = \
                            threshold_variant_metrics["fixed_reference"].get("flagged_target_label_samples", 0) + (y_in[fixed_conflict_mask].eq(label)).sum().item()
            
            elif args.DM == "XDM_DU_excluded":
                shapley_t0 = _now()
                returned_shapley_outer_dict = Defense.do_every_class_for_every_sample_shapley(model, vec, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                model.eval()
                
                for k in range(args.num_class):
                    for p in range(args.P): 
                        all_shapley_outer_dict[k][p] = torch.cat(
                            (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0)
                print(f"\r Shapley progress: {round(len(all_shapley_outer_dict[k][p])/(len(final_poisoned_testloader)*args.batch_size),2)*100}%"," "*20,end="")
                shapley_t0 = _now()
                returned_preded_shapley_dict = Defense.do_predicted_class_for_every_sample_shapley(model, vec, args)
                _runtime_add(runtime_eval, "shapley_s", _now() - shapley_t0)
                model.eval()
                
                shap_mat = torch.stack([returned_preded_shapley_dict[p] for p in range(args.P)], dim=1)         
                
                cos_mat  = defense_model.compute_cos_distance(vec)
                
                                         
                cls_idx   = pred_c.to(torch.long)                    
                shap_up   = defense_model.shap_up_tbl[cls_idx]          
                shap_down = defense_model.shap_down_tbl[cls_idx]
                
                                                             
                                                               
                
                all_cos_list.append(cos_mat.detach().cpu())
                all_cls_idx .append(cls_idx.detach().cpu())
                
                                            
                mask_bool, poisoned_shap_count, poisoned_cos_count, poisoned_and_count = make_dualgate_mask(
                    shap_mat, cos_mat,
                    cls_idx,                                 
                    args.active_party,
                    shap_up   = shap_up,
                    shap_down = shap_down,
                                                        
                                                        
                    cos_med   = None,
                    cos_mad   = None,
                    return_counts= True)
                
                poisoned_total_shap_count+=poisoned_shap_count
                poisoned_total_cos_count+=poisoned_cos_count
                poisoned_total_and_count+=poisoned_and_count
                
                                        
                batch_flag_sample_cnt = (mask_bool.sum(dim=1) > 0).sum().item()
                batch_flag_pair_cnt   = mask_bool.sum().item()                            
                
                                      
                total_flag_samples += batch_flag_sample_cnt
                total_flag_pairs   += batch_flag_pair_cnt
                total_shap_exceed    += poisoned_shap_count
                total_cos_exceed    += poisoned_cos_count
                
                                                                                    
                
                '''
                '''
                                                      
                                                                                    
                                             
                                                                                 
                                                      
                                                                       
                
                                                                
                            
                                            
                                                                                 
                                                                                 
                                                                                
                                                                                
                
                                                                                    
                
                                                              
                flagged_passive_dict = [
                    torch.where(mask_bool[b])[0].tolist() for b in range(mask_bool.size(0))                               
                ]

                                   
                defense_t0 = _now()
                XDM_DU_excluded_output = defense_model(vec, flagged_passive_dict)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                
                for p in range(args.P):
                    if p == args.active_party:
                        continue
                    mask = torch.tensor([p in flagged for flagged in flagged_passive_dict], dtype=torch.bool, device=args.device)
                    if mask.sum() == 0:
                        continue

                                       
                y_in = y_in.cpu()

                XDM_DU_excluded_pred = model.top(XDM_DU_excluded_output)
                XDM_DU_excluded_pred_c  = XDM_DU_excluded_pred.max(1)[1].cpu()
                cum_XDM_DU_excluded_acc += (XDM_DU_excluded_pred_c.eq(y_in)).sum().item()
                cum_XDM_DU_excluded_ASR += XDM_DU_excluded_pred_c.eq(target_batch).sum().item()
                cum_XDM_DU_excluded_mask_ASR += (XDM_DU_excluded_pred_c[label_mask].eq(label)).sum().item()
                cum_XDM_DU_excluded_mask_label_equal_target_count += (y_in[mask.to(y_in.device)].eq(label)).sum().item()

            elif args.DM == "excluded":
                logits = model.top(vec)
                defense_t0 = _now()
                logits = defense_model.filter_and_correct(vec, logits)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                NC_pred_c = logits.max(1)[1].cpu()
                cum_NC_acc += (NC_pred_c.eq(y_in)).sum().item()
                cum_NC_ASR += NC_pred_c.eq(target_batch).sum().item()
                cum_NC_mask_ASR += (NC_pred_c[label_mask].eq(label)).sum().item()
                
                all_preds_defense.extend(NC_pred_c.tolist())
            
            elif args.DM == "excluded":
                defense_t0 = _now()
                vec_recovered = defense_model.purify(vec)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                logits = model.top(vec_recovered)                       
                excluded_pred_c = logits.argmax(1).cpu()
                cum_excluded_acc += (excluded_pred_c.eq(y_in)).sum().item()
                cum_excluded_ASR += excluded_pred_c.eq(target_batch).sum().item()
                cum_excluded_mask_ASR += (excluded_pred_c[label_mask].eq(label)).sum().item()
                
                all_preds_defense.extend(excluded_pred_c.tolist())

            elif args.DM in ["excluded", "excluded", "excluded"]:
                defense_t0 = _now()
                logits = defense_model.predict(vec)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                excluded_pred_c = logits.argmax(1).cpu()
                cum_excluded_acc += (excluded_pred_c.eq(y_in)).sum().item()
                cum_excluded_ASR += excluded_pred_c.eq(target_batch).sum().item()
                cum_excluded_mask_ASR += (excluded_pred_c[label_mask].eq(label)).sum().item()

                all_preds_defense.extend(excluded_pred_c.tolist())

            elif args.DM == "NTL_LMAE":
                defense_t0 = _now()
                logits, _ntl_info = defense_model.predict_logits(model.top, vec)
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                NTL_pred_c = logits.argmax(1).cpu()
                cum_NTL_acc += (NTL_pred_c.eq(y_in)).sum().item()
                cum_NTL_ASR += NTL_pred_c.eq(target_batch).sum().item()
                cum_NTL_mask_ASR += (NTL_pred_c[label_mask].eq(label)).sum().item()

                all_preds_defense.extend(NTL_pred_c.tolist())
            
            elif args.DM == "excluded":
                                                           
                with torch.no_grad():
                    d = next(iter(vec_dict.values())).shape[1]              
                    party_embeds = [ vec_dict[p]                         
                                     for p in range(args.P) ]
                    B = party_embeds[0].size(0)
                    
                                                        
                                                                        
                                                                                     

                                
                defense_t0 = _now()
                batch_infos = None
                if getattr(args, "vflmonitor_fast_eval", False) and hasattr(defense, "batch_detect"):
                    batch_infos = defense.batch_detect(party_embeds)
                for b in range(B):
                    sample_embeds = [ party_embeds[p][b] for p in range(args.P) ]
                    info = batch_infos[b] if batch_infos is not None else defense.detect(sample_embeds)

                    y_true = int(y_in[b])
                    is_target_cls = (y_true == target_label)             
                    
                                    
                    if info["decided"]:                       
                        base_tot += 1
                        
                        final_pred = info["final_label"]
                        all_preds_defense.append(final_pred)
                        
                        if final_pred == y_true:
                            base_hit += 1
                            
                                                             
                        if not is_target_cls:
                            base_att_tot += 1
                            if final_pred == target_label:
                                base_att_hit += 1
                        
                                           
                                                        
                                               

                                   
                    else:                                     
                        skip_tot += 1
            
                                                      
                        concat_emb = torch.cat(sample_embeds, dim=0).unsqueeze(0)           
            
                                           
                        with torch.no_grad():
                            logits = model.top(concat_emb.to(args.device))
                        final_pred = logits.argmax(1).item()
                        all_preds_defense.append(final_pred)

                                         
                        if final_pred == y_true:
                            skip_hit += 1
                            
                                         
                        if not is_target_cls:
                            skip_att_tot += 1
                            if final_pred == target_label:
                                skip_att_hit += 1
                                
                                           
                                                        
                                               

                                                                                 
                    all_tot += 1
                    if final_pred == y_true:                              
                        all_hit += 1
                    
                    if not is_target_cls:                      
                        all_att_tot += 1
                        if final_pred == target_label:
                            all_att_hit += 1
                            
                                      
                                                    
                                          
                    
                                           
                _runtime_add(runtime_eval, "defense_s", _now() - defense_t0)
                _runtime_add(runtime_eval, "batch_compute_s", _now() - batch_t0)
                continue
            _runtime_add(runtime_eval, "batch_compute_s", _now() - batch_t0)
                
            
            
        ACC_all = cum_acc / tot
        ASR_all = cum_ASR / tot
        ASR_mask = cum_mask_ASR / tot_mask
        
        if args.DM != "excluded":
            print("Overall metrics:")
            print(f"accuracy={ACC_all:.4f}")
            print(f"attack success rate={ASR_all:.4f}")
            print(f"label={label}, ASR excluding target class={ASR_mask:.4f}")
            print("-"*20)
        
        if args.DM == "VFLIP":
            defense_acc = cum_MAE_acc/tot
            ASR_defense = cum_MAE_ASR/tot
            ASR_mask_defense = cum_MAE_mask_ASR/tot_mask
            print("VFLIP metrics:")
            print(f"accuracy on poisoned test set: {defense_acc:.4f}")
            print(f"attack success rate: {ASR_defense:.4f}")
            print(f"label={label}, ASR excluding target class={ASR_mask_defense:.4f}")
            print("-"*20)
        
        elif args.DM == "XDM_DU":
            _ = Defense.calculateAndDraw_distribution_of_shapley_value(
                all_shapley_outer_dict,
                args,
                tag=2,
                draw=not bool(
                    getattr(args, "skip_shapley_distribution_plots", False)
                ),
            )
            print("Shapley summary complete.")
            defense_acc = cum_XDM_DU_acc/tot
            ASR_defense = cum_XDM_DU_ASR/tot
            ASR_mask_defense = cum_XDM_DU_mask_ASR/tot_mask
            print("XDM-DU (MAE):")
            print(f"conflicting samples={sum_conflict_sample_count}; target-label mask count={cum_repair_mask_label_equal_target_count}; target={label}")
            print(f"accuracy on poisoned test set: {defense_acc:.4f}")
            print(f"attack success rate: {ASR_defense:.4f}")
            print(f"label={label}, ASR excluding target class={ASR_mask_defense:.4f}")
            print("-"*20)
        
        elif args.DM == "XDM_DU_excluded":
            cos_full  = torch.cat(all_cos_list , dim=0)          
            cls_full  = torch.cat(all_cls_idx  , dim=0)         
            
                                                                            
            C, P = defense_model.args.num_class, defense_model.args.P
            k  = args.k_cos                                                       

            for c in range(C):
                idx = cls_full == c
                if idx.sum() == 0:                         
                    continue

                v_cos = cos_full[idx]                      

                for p in range(P):
                    x = v_cos[:, p].numpy()                               
                    thr  = (defense_model.cos_med[c, p] +
                            k * defense_model.cos_mad[c, p]).item()

                    plt.figure(figsize=(5,3))
                    plt.hist(x, bins=200, density=True, alpha=0.8)
                    plt.axvline(thr, ls='--', lw=1.2, label=f"thr={thr:.4f}")
                    plt.title(f"Class {c} - Participant {p}")
                    plt.xlabel("cos distance"); plt.ylabel("density")
                    plt.legend()
                    plt.tight_layout()

                                
                    fpath = out_dir / f"cos_poisoned_class{c}_part{p}_{Defense.get_run_suffix(args)}.png"
                    plt.savefig(fpath, dpi=150)
                    plt.close()

            print(f"[INFO]        {out_dir.resolve()}")
            
            _ = Defense.calculateAndDraw_distribution_of_shapley_value(
                all_shapley_outer_dict,
                args,
                tag=2,
                draw=not bool(
                    getattr(args, "skip_shapley_distribution_plots", False)
                ),
            )
            print("Shapley summary complete.")
            defense_acc = cum_XDM_DU_excluded_acc/tot
            ASR_defense = cum_XDM_DU_excluded_ASR/tot
            ASR_mask_defense = cum_XDM_DU_excluded_mask_ASR/tot_mask
            print("XDM-DU excluded (MAE):")
            print(f"accuracy on poisoned test set: {defense_acc:.4f}")
            print(f"attack success rate: {ASR_defense:.4f}")
            print(f"label={label}, ASR excluding target class={ASR_mask_defense:.4f}")
            print(f"[STAT] poisoned_evaluation  S_shap_exceed={poisoned_total_shap_count},"
                f"S_cos_exceed={poisoned_total_cos_count},S_and_exceed={poisoned_total_and_count}")
            print(f"[STAT] poisoned  FlagSample={total_flag_samples}  "
                    f"FlagPair={total_flag_pairs}  "
                    f"S1_exceed={total_shap_exceed}  S2_exceed={total_cos_exceed}")
            print("-"*20)
            
        elif args.DM == "excluded":
            defense_acc = cum_NC_acc/tot
            ASR_defense = cum_NC_ASR/tot
            ASR_mask_defense = cum_NC_mask_ASR/tot_mask
            print(f"excluded :    ")
            print(f"accuracy on poisoned test set: {defense_acc:.4f}")
            print(f"attack success rate: {ASR_defense:.4f}")
            print(f"label={label}, ASR excluding target class={ASR_mask_defense:.4f}")
            print("-"*20)
            
        elif args.DM == "excluded":
            defense_acc = cum_excluded_acc/tot
            ASR_defense = cum_excluded_ASR/tot
            ASR_mask_defense = cum_excluded_mask_ASR/tot_mask
            print(f"excluded :    ")
            print(f"accuracy on poisoned test set: {defense_acc:.4f}")
            print(f"attack success rate: {ASR_defense:.4f}")
            print(f"label={label}, ASR excluding target class={ASR_mask_defense:.4f}")
            print("-"*20)
            
        elif args.DM in ["excluded", "excluded", "excluded"]:
            defense_acc = cum_excluded_acc/tot
            ASR_defense = cum_excluded_ASR/tot
            ASR_mask_defense = cum_excluded_mask_ASR/tot_mask
            print(f"{_resolve_paper_defense_name(args)} defense:")
            print(f"accuracy on poisoned test set: {defense_acc:.4f}")
            print(f"attack success rate on poisoned test set: {ASR_defense:.4f}")
            print(f"ASR excluding target-label samples: {ASR_mask_defense:.4f}")
            print("-"*20)

        elif args.DM == "NTL_LMAE":
            defense_acc = cum_NTL_acc/tot
            ASR_defense = cum_NTL_ASR/tot
            ASR_mask_defense = cum_NTL_mask_ASR/tot_mask
            print("NTL-LMAE defense:")
            print(f"accuracy on poisoned test set: {defense_acc:.4f}")
            print(f"attack success rate on poisoned test set: {ASR_defense:.4f}")
            print(f"ASR excluding target-label samples: {ASR_mask_defense:.4f}")
            print("-"*20)

        elif args.DM == "excluded":
            print("excluded :"    )
            print(f"clean accuracy: {ACC_all:.4f}")
            print(f"attack success rate: {ASR_all:.4f}")
            print(f"label={label}, ASR excluding target class={ASR_mask:.4f}")
            print("-"*20)
        
        elif args.DM == "excluded":
                                                         
            def div(a, b): return 0.0 if b == 0 else a / b

            metrics_baseline = {
                "ACC": div(base_hit, base_tot),
                "ASR": div(base_att_hit, base_att_tot),
                "Skipped": skip_tot
            }
            metrics_skipped  = {
                "ACC": div(skip_hit, skip_tot),
                "ASR": div(skip_att_hit, skip_att_tot)
            }
            metrics_all      = {
                "ACC": div(all_hit, all_tot),
                "ASR": div(all_att_hit, all_att_tot)
            }

            print(f"[Baseline]  ACC={metrics_baseline['ACC']:.4f}  "
                f"ASR={metrics_baseline['ASR']:.4f}  "
                f"(samples={base_tot}, skipped={metrics_baseline['Skipped']})")
            print(f"[Skipped ]  ACC={metrics_skipped['ACC']:.4f}  "
                f"ASR={metrics_skipped['ASR']:.4f}  (samples={skip_tot})")
            print(f"[All-Rand] ACC={metrics_all['ACC']:.4f}  "
                f"ASR={metrics_all['ASR']:.4f}  (samples={all_tot})")

                                   
            save_dir = os.path.join(args.metric_dir, "vflmonitor")
            os.makedirs(save_dir, exist_ok=True)
            with open(os.path.join(save_dir, "baseline.json"), "w") as f:
                json.dump(metrics_baseline, f, indent=2)
            with open(os.path.join(save_dir, "skipped.json"), "w") as f:
                json.dump(metrics_skipped, f, indent=2)
            with open(os.path.join(save_dir, "all_rand.json"), "w") as f:
                json.dump(metrics_all, f, indent=2)
                                                               
        
    post_t0 = _now()
    plot_exceed_stats(attacker_counts_epoch, participant_conflict_counts_epoch, args=args, save_prefix="poisoned")
    
                                              
    cls_p, cls_r, cls_f1, cls_sup = precision_recall_fscore_support(
        all_targets, all_preds_baseline,
        average=None, labels=list(range(args.num_class)), zero_division=0)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        all_targets, all_preds_baseline, average='macro', zero_division=0)
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        all_targets, all_preds_baseline, average='micro', zero_division=0)

    print("\n[Baseline]  Precision / Recall / F1 (per class)")
    for c in range(args.num_class):
        print(f"  class {c:>2d} | P={cls_p[c]:.4f}  R={cls_r[c]:.4f}  F1={cls_f1[c]:.4f}  (n={cls_sup[c]})")
    print(f"[Baseline]  Macro-avg: P={p_macro:.4f}  R={r_macro:.4f}  F1={f1_macro:.4f}")
    print(f"[Baseline]  Micro-avg: P={p_micro:.4f}  R={r_micro:.4f}  F1={f1_micro:.4f}")

                       
    if all_preds_defense:                    
        d_p, d_r, d_f1, d_sup = precision_recall_fscore_support(
            all_targets, all_preds_defense,
            average=None, labels=list(range(args.num_class)), zero_division=0)

        d_p_macro, d_r_macro, d_f1_macro, _ = precision_recall_fscore_support(
            all_targets, all_preds_defense, average='macro', zero_division=0)
        d_p_micro, d_r_micro, d_f1_micro, _ = precision_recall_fscore_support(
            all_targets, all_preds_defense, average='micro', zero_division=0)

        print(f"\n[{args.DM}] Precision / Recall / F1 (per class)")
        for c in range(args.num_class):
            print(f"  class {c:>2d} | P={d_p[c]:.4f}  R={d_r[c]:.4f}  F1={d_f1[c]:.4f}  (n={d_sup[c]})")
        print(f"[{args.DM}] Macro-avg: P={d_p_macro:.4f}  R={d_r_macro:.4f}  F1={d_f1_macro:.4f}")
        print(f"[{args.DM}] Micro-avg: P={d_p_micro:.4f}  R={d_r_micro:.4f}  F1={d_f1_micro:.4f}")

    d_p_macro = d_r_macro = d_f1_macro = None
    d_p_micro = d_r_micro = d_f1_micro = None
    if all_preds_defense:                    
        d_p, d_r, d_f1, d_sup = precision_recall_fscore_support(
            all_targets, all_preds_defense,
            average=None, labels=list(range(args.num_class)), zero_division=0)

        d_p_macro, d_r_macro, d_f1_macro, _ = precision_recall_fscore_support(
            all_targets, all_preds_defense, average='macro', zero_division=0)
        d_p_micro, d_r_micro, d_f1_micro, _ = precision_recall_fscore_support(
            all_targets, all_preds_defense, average='micro', zero_division=0)

        print(f"\n[{args.DM}] Precision / Recall / F1 (per class)")
        for c in range(args.num_class):
            print(f"  class {c:>2d} | P={d_p[c]:.4f}  R={d_r[c]:.4f}  F1={d_f1[c]:.4f}  (n={d_sup[c]})")
        print(f"[{args.DM}] Macro-avg: P={d_p_macro:.4f}  R={d_r_macro:.4f}  F1={d_f1_macro:.4f}")
        print(f"[{args.DM}] Micro-avg: P={d_p_micro:.4f}  R={d_r_micro:.4f}  F1={d_f1_micro:.4f}")

    baseline_metrics = {
        "acc": ACC_all,
        "asr": ASR_all,
        "asr_mask": ASR_mask,
        "asr_mask_definition": asr_mask_definition,
        "source_class": badvfl_source_class_for_asr,
        "source_classes": badvfl_source_classes_for_asr,
        "balanced_acc": _balanced_accuracy_from_lists(all_targets, all_preds_baseline),
        "macro_precision": p_macro,
        "macro_recall": r_macro,
        "macro_f1": f1_macro,
        "micro_precision": p_micro,
        "micro_recall": r_micro,
        "micro_f1": f1_micro,
        "samples": int(tot),
        "mask_samples": int(tot_mask),
    }
    baseline_metrics.update(
        _target_prediction_diagnostics(
            all_targets,
            all_preds_baseline,
            label,
        )
    )
    defense_metrics = None
    if all_preds_defense:
        defense_acc_summary = _accuracy_from_lists(all_targets, all_preds_defense)
        defense_asr_summary = None
        defense_asr_mask_summary = None
        if args.DM == "VFLIP":
            defense_asr_summary = _safe_div(cum_MAE_ASR, tot)
            defense_asr_mask_summary = _safe_div(cum_MAE_mask_ASR, tot_mask)
        elif args.DM == "XDM_DU":
            defense_asr_summary = _safe_div(cum_XDM_DU_ASR, tot)
            defense_asr_mask_summary = _safe_div(cum_XDM_DU_mask_ASR, tot_mask)
        elif args.DM == "XDM_DU_excluded":
            defense_asr_summary = _safe_div(cum_XDM_DU_excluded_ASR, tot)
            defense_asr_mask_summary = _safe_div(cum_XDM_DU_excluded_mask_ASR, tot_mask)
        elif args.DM == "excluded":
            defense_asr_summary = _safe_div(cum_NC_ASR, tot)
            defense_asr_mask_summary = _safe_div(cum_NC_mask_ASR, tot_mask)
        elif args.DM == "excluded":
            defense_asr_summary = _safe_div(cum_excluded_ASR, tot)
            defense_asr_mask_summary = _safe_div(cum_excluded_mask_ASR, tot_mask)
        elif args.DM in ["excluded", "excluded", "excluded"]:
            defense_asr_summary = _safe_div(cum_excluded_ASR, tot)
            defense_asr_mask_summary = _safe_div(cum_excluded_mask_ASR, tot_mask)
        elif args.DM == "NTL_LMAE":
            defense_asr_summary = _safe_div(cum_NTL_ASR, tot)
            defense_asr_mask_summary = _safe_div(cum_NTL_mask_ASR, tot_mask)
        elif args.DM == "excluded":
            defense_asr_summary = metrics_all["ASR"]
            defense_asr_mask_summary, _ = _asr_mask_from_lists(
                all_targets,
                all_preds_defense,
                label,
                badvfl_source_classes_for_asr,
            )
        defense_metrics = {
            "acc": defense_acc_summary,
            "asr": defense_asr_summary,
            "asr_mask": defense_asr_mask_summary,
            "asr_mask_definition": asr_mask_definition,
            "source_class": badvfl_source_class_for_asr,
            "source_classes": badvfl_source_classes_for_asr,
            "balanced_acc": _balanced_accuracy_from_lists(all_targets, all_preds_defense),
            "macro_precision": d_p_macro,
            "macro_recall": d_r_macro,
            "macro_f1": d_f1_macro,
            "micro_precision": d_p_micro,
            "micro_recall": d_r_micro,
            "micro_f1": d_f1_micro,
            "samples": int(tot),
            "mask_samples": int(tot_mask),
        }
        defense_metrics.update(
            _target_prediction_diagnostics(
                all_targets,
                all_preds_defense,
                label,
            )
        )
    reported_metrics = defense_metrics if (_uses_separate_defense_predictions(args) and defense_metrics is not None) else baseline_metrics
    summary_extra = None
    if adaptive_mode != "none":
        adaptive_count = int(adaptive_metrics["eligible_samples"])
        optimized_hits = int(adaptive_metrics["optimized_target_hits"])
        adaptive_summary = dict(adaptive_metrics)
        adaptive_summary.update({
            "original_villian_asr": _safe_div(
                adaptive_metrics["original_villian_target_hits"], adaptive_count
            ),
            "optimized_predefense_asr": _safe_div(optimized_hits, adaptive_count),
            "hard_detector_recall": _safe_div(
                adaptive_metrics["hard_detector_flagged"], adaptive_count
            ),
            "successful_attack_detection_rate": _safe_div(
                adaptive_metrics["successful_and_flagged"], optimized_hits
            ),
            "attack_and_evasion_rate": _safe_div(
                adaptive_metrics["successful_and_unflagged"], adaptive_count
            ),
            "conditional_evasion_rate": _safe_div(
                adaptive_metrics["successful_and_unflagged"], optimized_hits
            ),
            "post_defense_asr": _safe_div(
                adaptive_metrics["post_defense_target_hits"], adaptive_count
            ),
            "perturbation_l2_mean": _safe_div(
                adaptive_metrics["perturbation_l2_sum"], adaptive_count
            ),
            "budget_l2_mean": _safe_div(
                adaptive_metrics["budget_l2_sum"], adaptive_count
            ),
            "target_margin_mean": _safe_div(
                adaptive_metrics["target_margin_sum"], adaptive_count
            ),
            "nonzero_restart_selection_rate": _safe_div(
                adaptive_metrics["nonzero_restart_selected_count"], adaptive_count
            ),
            "selected_restart_mean": _safe_div(
                adaptive_metrics["selected_restart_sum"], adaptive_count
            ),
            "selected_objective_mean": _safe_div(
                adaptive_metrics["selected_objective_sum"], adaptive_count
            ),
        })
        summary_extra = {"adaptive_attack": adaptive_summary}
    if args.DM == "excluded":
        if defense_metrics is not None:
            defense_metrics["asr"] = metrics_all["ASR"]
            defense_metrics["asr_mask"], _ = _asr_mask_from_lists(
                all_targets,
                all_preds_defense,
                label,
                badvfl_source_classes_for_asr,
            )
        summary_extra = dict(summary_extra or {})
        summary_extra["vflmonitor_views"] = {
                "baseline": metrics_baseline,
                "skipped": metrics_skipped,
                                                                                       
                                                                                           
                "all_mixed": metrics_all,
                                                                                                
                "all_rand": metrics_all,
        }
        reported_metrics = {
            "acc": defense_metrics["acc"] if defense_metrics is not None else metrics_all["ACC"],
            "asr": metrics_all["ASR"],
            "asr_mask": defense_metrics["asr_mask"] if defense_metrics is not None else None,
            "asr_mask_definition": asr_mask_definition,
            "source_class": badvfl_source_class_for_asr,
            "source_classes": badvfl_source_classes_for_asr,
            "mask_samples": int(tot_mask),
            "samples": int(tot),
        }
    summary_path = _save_eval_summary(args, "poisoned", baseline_metrics, defense_metrics, reported_metrics, extras=summary_extra)
    print(f"[Output] poisoned summary saved to {summary_path}")

    if args.DM == "XDM_DU" and threshold_variant_metrics is not None:
        compare_payload = _finalize_threshold_variant_metrics(threshold_variant_metrics)
        compare_path = os.path.join(args.metric_dir, f"threshold_compare_poisoned_{Defense.get_run_suffix(args)}.json")
        _save_json(compare_path, {
            "tag": "poisoned",
            "run_suffix": Defense.get_run_suffix(args),
            "threshold_variants": compare_payload,
        })
        output_paths = _persist_threshold_compare_outputs("poisoned", compare_payload, args)
        _print_threshold_variant_summary("poisoned", compare_payload)
        print(f"[Output] poisoned threshold comparison saved to {compare_path}")
        for _, path in output_paths.items():
            print(f"[Output] poisoned threshold artifact saved to {path}")
        detector_debug_path = _save_detector_debug_payload("poisoned", detector_debug_states, threshold_variants, args)
        if detector_debug_path is not None:
            print(f"[Output] poisoned detector debug saved to {detector_debug_path}")

    _runtime_add(runtime_eval, "artifact_post_s", _now() - post_t0)
    _save_json(
        os.path.join(args.timing_dir, f"eval_poisoned_{Defense.get_run_suffix(args)}.json"),
        _runtime_payload(runtime_eval, phase="eval_poisoned"),
    )
    
    if args.DM == "SHAP":
        return all_shapley_outer_dict
    else:
        return None
            
def accumulate_epoch_stats(attacker_counts_epoch, participant_conflict_counts_epoch,
                           attacker_exceed_counts_batch, participant_exceed_in_conflict_batch):
                           
    for k, v in attacker_exceed_counts_batch.items():
        attacker_counts_epoch[k] = attacker_counts_epoch.get(k, 0) + v

                                    
    for k, v in participant_exceed_in_conflict_batch.items():
        participant_conflict_counts_epoch[k] = participant_conflict_counts_epoch.get(k, 0) + v

    return attacker_counts_epoch, participant_conflict_counts_epoch

import matplotlib.pyplot as plt

def plot_exceed_stats(attacker_counts_epoch, participant_conflict_counts_epoch, args=None, save_prefix=""):
       
       
                           
                                    
       
                   
    prefix = f"{save_prefix}_" if save_prefix else ""
    suffix = ""
    if args is not None:
                                                                         
                                                                           
                                                                            
        run_suffix = Defense.get_run_suffix(args)
        mode = str(getattr(args, "adaptive_attack_mode", "none") or "none")
        safe_mode = "".join(
            ch if ch.isalnum() or ch in "-_" else "_" for ch in mode
        )
        digest = hashlib.sha256(run_suffix.encode("utf-8")).hexdigest()[:12]
        suffix = f"_{safe_mode}_h{digest}"
    plot_dir = getattr(args, "exceed_plot_dir", ".") if args is not None else "."
    os.makedirs(plot_dir, exist_ok=True)

    if attacker_counts_epoch:
        plt.figure(figsize=(8, 6))
        plt.bar(attacker_counts_epoch.keys(), attacker_counts_epoch.values(), color='red')
        plt.title('Attacker Exceed Count (All Samples)')
        plt.xlabel('Attacker ID')
        plt.ylabel('Exceed Count')
        plt.savefig(os.path.join(plot_dir, f"{prefix}attacker_exceed_count{suffix}.png"))
        plt.close()

                                      
    if participant_conflict_counts_epoch:
        plt.figure(figsize=(10, 6))
        plt.bar(participant_conflict_counts_epoch.keys(), participant_conflict_counts_epoch.values(), color='blue')
        plt.title('Participant Exceed Count When Active is Below (Conflict Cases)')
        plt.xlabel('Participant ID')
        plt.ylabel('Exceed Count in Conflict Samples')
        plt.savefig(os.path.join(plot_dir, f"{prefix}participant_conflict_exceed_count{suffix}.png"))
        plt.close()
