import data
import time
import os
import json
import math
import hashlib
import itertools
from functools import reduce
import random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torchvision.transforms as transforms
from collections import defaultdict

class NeedMoreEpochs(Exception):
    pass
class TotalNumberWrong(Exception):
    pass

def get_start_defense_epoch(args):
    if args.DM in {"VFLIP", "XDM_DU"}:
        s_d_e = args.epochs-20
    else:
        s_d_e = args.epochs-20
    if s_d_e <= 0:
        raise NeedMoreEpochs("Please make sure the number of epochs more than 20")
    return s_d_e

def get_shapley_samples(trn_x, trn_y, num_sample, label):
    targets = []
    t = label
    print(f" label x     {t} x sample")
    for idx in range(len(trn_y)):
        if trn_y[idx] == t:
            targets.append(trn_x[idx]['id'])

    sample_id = random.sample(targets, num_sample)
    sample_x = []
    label = []
    for idx in sample_id:
        sample_x.append(trn_x[idx])
        label.append(trn_y[idx])
    shapley_set = data.CIFAR10(sample_x,label)
    shapley_id = torch.tensor(sample_id)
    return shapley_set, shapley_id

_MC_PURE_ALPHA_BASE = 1.0
_DEFAULT_PARTY_RATIO_GAMMA = 1.0
_DEFAULT_CONFLICT_AGG_MODE = "legacy_any"
_DEFAULT_CONFLICT_SCORE_THRESHOLD = 1.0
_BASELINE_PARTY_RATIO_GAMMA = 1.0
_BASELINE_CONFLICT_AGG_MODE = "legacy_any"
_EXACT_SHAPLEY_CACHE = {}
_THRESHOLD_TABLE_CACHE = {}
_LAST_SUBSET_PROBS_CACHE = {}
_LAST_SUBSET_LOGITS_CACHE = {}
_LAST_SUBSET_TOP2_CACHE = {}


def _resolve_threshold_mode(args):
    mode = getattr(args, "threshold_mode", "fixed_alpha")
    if mode in {"fixed_alpha", "adaptive_qs", "adaptive_mc", "adaptive_mc_pure"}:
        return mode
    return "fixed_alpha"


def _resolve_detector_mode(args):
    mode = getattr(args, "detector_mode", "joint_fisher")
    if mode in {
        "joint_threshold", "joint_pvalue", "joint_fisher",
        "passive_threshold", "passive_pvalue",
        "passive_maxT", "joint_maxT",
    }:
        return mode
    return "joint_fisher"


def _uses_mc_pvalue_detector(args):
    return _resolve_detector_mode(args) in {
        "joint_pvalue", "joint_fisher", "passive_pvalue",
        "passive_maxT", "joint_maxT",
    }


def _uses_max_statistic_detector(args):
    return _resolve_detector_mode(args) in {"passive_maxT", "joint_maxT"}


def _resolve_passive_multiplicity(args):
    mode = getattr(args, "passive_multiplicity", "by")
    if mode in {"none", "holm", "by", "auto"}:
        return mode
    return "by"


def _resolve_active_party_evidence(args):
    mode = getattr(args, "active_party_evidence", "enabled")
    if mode in {"enabled", "disabled"}:
        return mode
    return "enabled"


def _without_active_party_evidence(detector_mode):
    mapping = {
        "joint_threshold": "passive_threshold",
        "joint_pvalue": "passive_pvalue",
        "joint_fisher": "passive_pvalue",
        "joint_maxT": "passive_maxT",
    }
    return mapping.get(detector_mode, detector_mode)


def _auto_maxT_detector_mode(detector_mode):
    mapping = {
        "joint_pvalue": "joint_maxT",
        "joint_fisher": "joint_maxT",
        "passive_pvalue": "passive_maxT",
    }
    return mapping.get(detector_mode)


def _detector_feasibility_from_context(detector_context, args):
    if not isinstance(detector_context, dict):
        return {}
    existing = detector_context.get("feasibility")
    class_party_stats = detector_context.get("class_party_stats", {})
    if not isinstance(class_party_stats, dict):
        class_party_stats = {}
    if not class_party_stats and not (isinstance(existing, dict) and existing):
        return {}

    active_party = int(getattr(args, "active_party", 0))
    passive_parties = [p for p in range(int(args.P)) if p != active_party]
    m = len(passive_parties)
    harmonic_m = sum(1.0 / j for j in range(1, m + 1)) if m > 0 else 1.0
    alpha_family = _resolve_alpha_family(args)
    feasibility = {}
    class_keys = class_party_stats.keys() if class_party_stats else existing.keys()
    for class_idx in class_keys:
        party_stats = class_party_stats.get(class_idx, {})
        lengths = []
        if isinstance(party_stats, dict) and party_stats:
            lengths = [
                int(stats.get("n", len(stats.get("z_plus_reference", []))))
                for stats in party_stats.values()
            ]
        existing_row = existing.get(class_idx, {}) if isinstance(existing, dict) else {}
        if not lengths and isinstance(existing_row, dict):
            lengths = [int(existing_row.get("n_reference", 0))]
        aligned_n = min(lengths, default=0)
        p_min = 1.0 if aligned_n <= 0 else 1.0 / float(aligned_n + 1)
        by_min_adjusted = min(1.0, p_min * max(m, 1) * harmonic_m)
        holm_min_adjusted = min(1.0, p_min * max(m, 1))
        feasibility[class_idx] = {
            "class": int(class_idx),
            "feasibility_definition": "rank1_sparse_single_passive_empirical_resolution",
            "n_reference": int(aligned_n),
            "reference_lengths_aligned": bool(lengths) and len(set(lengths)) == 1,
            "passive_tests": int(m),
            "harmonic_m": float(harmonic_m),
            "minimum_empirical_p": float(p_min),
            "minimum_by_adjusted_p": float(by_min_adjusted),
            "minimum_holm_adjusted_p": float(holm_min_adjusted),
            "alpha_family": float(alpha_family),
            "by_feasible": bool(by_min_adjusted <= alpha_family),
            "holm_feasible": bool(holm_min_adjusted <= alpha_family),
            "maxT_feasible": bool(p_min <= alpha_family),
        }
    return feasibility


def resolve_detector_runtime(args, detector_context=None):
    requested_detector_mode = _resolve_detector_mode(args)
    requested_multiplicity = _resolve_passive_multiplicity(args)
    active_party_evidence = _resolve_active_party_evidence(args)
    effective_requested_mode = (
        _without_active_party_evidence(requested_detector_mode)
        if active_party_evidence == "disabled"
        else requested_detector_mode
    )
    selection = {
        "requested_detector_mode": requested_detector_mode,
        "requested_passive_multiplicity": requested_multiplicity,
        "effective_detector_mode": effective_requested_mode,
        "effective_passive_multiplicity": requested_multiplicity,
        "selection_source": "explicit_configuration",
        "selection_reason": "requested multiplicity is used directly",
        "feasibility_definition": "rank1_sparse_single_passive_empirical_resolution",
        "all_classes_by_feasible": None,
        "all_classes_holm_feasible": None,
        "all_classes_maxT_feasible": None,
        "class_count": 0,
        "infeasible_by_classes": [],
        "infeasible_holm_classes": [],
        "infeasible_maxT_classes": [],
        "active_party_evidence": active_party_evidence,
    }
    if active_party_evidence == "disabled" and effective_requested_mode != requested_detector_mode:
        selection.update({
            "selection_source": "active_party_evidence_ablation",
            "selection_reason": (
                f"active-party evidence is disabled; {requested_detector_mode} "
                f"is evaluated as {effective_requested_mode}"
            ),
        })
    if requested_multiplicity != "auto":
        return selection

    if effective_requested_mode in {"passive_maxT", "joint_maxT"}:
        selection.update({
            "effective_passive_multiplicity": "none",
            "selection_source": "explicit_maxT_detector",
            "selection_reason": "explicit maxT detector does not use p-value multiplicity correction",
        })
        return selection

    maxT_mode = _auto_maxT_detector_mode(effective_requested_mode)
    if maxT_mode is None:
        raise ValueError(
            "passive_multiplicity=auto requires detector_mode in "
            "{joint_pvalue, joint_fisher, passive_pvalue, passive_maxT, joint_maxT}"
        )

    feasibility = _detector_feasibility_from_context(detector_context, args)
    expected_classes = int(getattr(args, "num_class", 0) or 0)
    if not feasibility or (expected_classes > 0 and len(feasibility) != expected_classes):
        raise ValueError(
            "passive_multiplicity=auto requires finite-reference feasibility "
            f"for every class; found {len(feasibility)}, expected {expected_classes or 'unknown'}"
        )

    rows = list(feasibility.values())
    infeasible_by = sorted(int(row["class"]) for row in rows if not row.get("by_feasible", False))
    infeasible_holm = sorted(int(row["class"]) for row in rows if not row.get("holm_feasible", False))
    infeasible_maxT = sorted(int(row["class"]) for row in rows if not row.get("maxT_feasible", False))
    all_by = not infeasible_by
    all_holm = not infeasible_holm
    all_maxT = not infeasible_maxT
    selection.update({
        "selection_source": "finite_empirical_sparse_signal_resolution",
        "class_count": len(rows),
        "all_classes_by_feasible": all_by,
        "all_classes_holm_feasible": all_holm,
        "all_classes_maxT_feasible": all_maxT,
        "infeasible_by_classes": infeasible_by,
        "infeasible_holm_classes": infeasible_holm,
        "infeasible_maxT_classes": infeasible_maxT,
    })

    if all_by:
        selection.update({
            "effective_passive_multiplicity": "by",
            "selection_reason": (
                "BY can resolve an isolated rank-1 passive signal at alpha_family "
                "for every class"
            ),
        })
    elif all_holm:
        selection.update({
            "effective_passive_multiplicity": "holm",
            "selection_reason": (
                "BY cannot resolve an isolated rank-1 passive signal for at least one "
                "class, while Holm can resolve it for every class"
            ),
        })
    elif all_maxT:
        selection.update({
            "effective_detector_mode": maxT_mode,
            "effective_passive_multiplicity": "none",
            "selection_reason": (
                "BY and Holm cannot resolve an isolated rank-1 passive signal for at "
                "least one class; maxT empirical family calibration is attainable "
                "for every class"
            ),
        })
    else:
        raise ValueError(
            "No valid family calibration is attainable at the requested alpha_family: "
            f"BY failures={infeasible_by}, Holm failures={infeasible_holm}, "
            f"maxT failures={infeasible_maxT}. Increase clean reference size."
        )
    return selection


def apply_detector_runtime_selection(args, detector_context=None):
    selection = resolve_detector_runtime(args, detector_context)
    args.effective_detector_mode = selection["effective_detector_mode"]
    args.effective_passive_multiplicity = selection["effective_passive_multiplicity"]
    args.detector_runtime_selection = selection
    return selection


def get_detector_runtime_metadata(args, detector_context=None):
    requested_detector_mode = _resolve_detector_mode(args)
    requested_multiplicity = _resolve_passive_multiplicity(args)
    if detector_context is not None:
        return resolve_detector_runtime(args, detector_context)

    selection = getattr(args, "detector_runtime_selection", None)
    if (
        isinstance(selection, dict)
        and selection.get("requested_detector_mode") == requested_detector_mode
        and selection.get("requested_passive_multiplicity") == requested_multiplicity
        and selection.get("active_party_evidence", "enabled")
        == _resolve_active_party_evidence(args)
    ):
        return dict(selection)

    active_party_evidence = _resolve_active_party_evidence(args)
    effective_detector_mode = (
        _without_active_party_evidence(requested_detector_mode)
        if active_party_evidence == "disabled"
        else requested_detector_mode
    )
    effective_multiplicity = requested_multiplicity
    selection_source = "explicit_configuration"
    selection_reason = "requested multiplicity is used directly"
    if requested_multiplicity == "auto":
        effective_detector_mode = None
        effective_multiplicity = None
        selection_source = "pending_clean_reference_context"
        selection_reason = "auto selection has not been resolved from clean reference data"

        return {
            "requested_detector_mode": requested_detector_mode,
            "requested_passive_multiplicity": requested_multiplicity,
            "effective_detector_mode": effective_detector_mode,
            "effective_passive_multiplicity": effective_multiplicity,
            "selection_source": selection_source,
            "selection_reason": selection_reason,
            "active_party_evidence": active_party_evidence,
            "feasibility_definition": "rank1_sparse_single_passive_empirical_resolution",
        }

    return {
        "requested_detector_mode": requested_detector_mode,
        "requested_passive_multiplicity": requested_multiplicity,
        "effective_detector_mode": effective_detector_mode,
        "effective_passive_multiplicity": effective_multiplicity,
        "selection_source": selection_source,
        "selection_reason": selection_reason,
        "active_party_evidence": active_party_evidence,
        "feasibility_definition": "rank1_sparse_single_passive_empirical_resolution",
    }


def _resolve_alpha_active(args):
    return float(getattr(args, "alpha_active", 0.05))


def _resolve_alpha_family(args):
    return float(getattr(args, "alpha_family", 0.05))


def _resolve_shapley_value_function(args):
    value_function = getattr(args, "shapley_value_function", "predicted_probability")
    if value_function in {"predicted_probability", "logit_margin"}:
        return value_function
    return "predicted_probability"


def _resolve_dual_value_union(args):
    return bool(getattr(args, "dual_value_union", False))


def _resolve_dual_value_mode(args):
    mode = getattr(args, "dual_value_mode", "union")
    if mode in {"union", "probability_only", "margin_only"}:
        return mode
    return "union"


def _resolve_reference_conditioning(args):
    mode = getattr(args, "reference_conditioning", "class")
    if mode in {"class", "pooled"}:
        return mode
    return "class"


def _selected_dual_value_functions(args=None, mode=None):
    mode = mode or _resolve_dual_value_mode(args)
    if mode == "probability_only":
        return ("predicted_probability",)
    if mode == "margin_only":
        return ("logit_margin",)
    return ("predicted_probability", "logit_margin")


def _resolve_repair_mode(args):
    mode = getattr(args, "repair_mode", "selective_mae")
    if mode in {"none", "mask_only", "selective_mae", "all_mae"}:
        return mode
    return "selective_mae"


def _resolve_drop_baseline(args):
    baseline = getattr(args, "drop_baseline", "zero")
    if baseline in {"zero", "training_mean"}:
        return baseline
    return "zero"


def _resolve_alpha_base(args, mode=None):
    mode = mode or _resolve_threshold_mode(args)
    if mode == "adaptive_mc_pure":
        mc_alpha_base = getattr(args, "mc_alpha_base", None)
        if mc_alpha_base is not None:
            return float(mc_alpha_base)
        return _MC_PURE_ALPHA_BASE
    return _resolve_fixed_alpha(args)


def _resolve_alpha_base_source(args, mode=None):
    mode = mode or _resolve_threshold_mode(args)
    if mode == "adaptive_mc_pure":
        if getattr(args, "mc_alpha_base", None) is not None:
            return "mc_alpha_base"
        return "internal_mc_pure"
    if getattr(args, "alpha0", None) is not None:
        return "alpha0"
    if getattr(args, "shap_alpha", None) is not None:
        return "shap_alpha"
    return "heuristic_default"


def _resolve_lambda_mode(args=None, mode=None):
    mode = mode or _resolve_threshold_mode(args)
    if mode in {"adaptive_qs", "adaptive_mc", "adaptive_mc_pure"}:
        return "adaptive_auto_tanh"
    return "not_used"

def _use_mc_enhanced_calibration(args, mode=None):
    mode = mode or _resolve_threshold_mode(args)
    return mode == "adaptive_mc_pure"

def _resolve_party_ratio_gamma(args):
    return _BASELINE_PARTY_RATIO_GAMMA

def _resolve_conflict_agg_mode(args):
    return _BASELINE_CONFLICT_AGG_MODE

def _resolve_conflict_score_threshold(args):
    return _DEFAULT_CONFLICT_SCORE_THRESHOLD


def _resolve_party_ratio(args):
    base_ratio = math.log(args.P, 2) if getattr(args, "P", 1) > 1 else 1.0
    gamma = _resolve_party_ratio_gamma(args)
    return max(base_ratio ** gamma, 1e-8)

def _safe_tag_value(value):
    text = str(value)
    for src, dst in [(" ", ""), (".", "p"), ("-", "m"), ("/", "_"), ("\\", "_"), (":", "_")]:
        text = text.replace(src, dst)
    return text

def get_run_suffix(args, compact=True):
    mode = _resolve_threshold_mode(args)
    alpha_base = _resolve_alpha_base(args, mode)
    alpha_tag = "ab" if mode == "adaptive_mc_pure" else "a0"
    detector_mode = _resolve_detector_mode(args)
    parts = [
        f"D{_safe_tag_value(getattr(args, 'D', 'NA'))}",
        f"P{_safe_tag_value(getattr(args, 'P', 'NA'))}",
        f"E{_safe_tag_value(getattr(args, 'epochs', 'NA'))}",
        f"AM{_safe_tag_value(getattr(args, 'AM', 'NA'))}",
        f"AN{_safe_tag_value(getattr(args, 'AN', 'NA'))}",
        f"AL{_safe_tag_value(getattr(args, 'AL', 'NA'))}",
        f"DM{_safe_tag_value(getattr(args, 'DM', 'NA'))}",
        f"Y{_safe_tag_value(getattr(args, 'label', 'NA'))}",
        f"BS{_safe_tag_value(getattr(args, 'batch_size', 'NA'))}",
        f"TM{_safe_tag_value(mode)}",
        f"{alpha_tag}{_safe_tag_value(f'{alpha_base:.4f}')}",
    ]
    train_augment = str(getattr(args, "train_augment", "none") or "none")
    if train_augment != "none":
        parts.append(f"TA{_safe_tag_value(train_augment)}")
    top_model_arch = getattr(args, "top_model_arch", "legacy") or "legacy"
    if top_model_arch != "legacy":
        parts.append(f"TOP{_safe_tag_value(top_model_arch)}")
    party_dropout_p = float(getattr(args, "party_dropout_p", 0.0))
    if party_dropout_p > 0.0:
        party_dropout_mode = getattr(args, "party_dropout_mode", "independent")
        parts.append(
            f"PD{_safe_tag_value(party_dropout_mode)}{_safe_tag_value(f'{party_dropout_p:.4f}')}"
        )
    if bool(getattr(args, "vflmonitor_fast_eval", False)):
        parts.append("VFMfast")
        parts.append(f"VFMB{_safe_tag_value(getattr(args, 'vflmonitor_fast_batch_size', 64))}")
    if mode in {"adaptive_qs", "adaptive_mc", "adaptive_mc_pure"}:
        parts.append("lamauto")
        parts.append("shrinkoff")
    if mode in {"adaptive_mc", "adaptive_mc_pure"}:
        parts.append(f"mcp{_safe_tag_value(getattr(args, 'mc_max_pairs', 200000))}")
    if detector_mode != "joint_threshold":
        parts.append(f"DET{_safe_tag_value(detector_mode)}")
        parts.append(f"PM{_safe_tag_value(_resolve_passive_multiplicity(args))}")
        parts.append(f"AA{_safe_tag_value(f'{_resolve_alpha_active(args):.4f}')}")
        parts.append(f"AF{_safe_tag_value(f'{_resolve_alpha_family(args):.4f}')}")
    if _resolve_active_party_evidence(args) == "disabled":
        parts.append("APEoff")
    if bool(getattr(args, "train_time_shapley_repair", False)):
        train_time_lambda = float(getattr(args, "train_time_shapley_lambda", 0.5))
        parts.append("TTSR")
        parts.append(f"TTSAct{_safe_tag_value(getattr(args, 'train_time_shapley_action', 'mask_zero'))}")
        parts.append(f"TTSK{_safe_tag_value(getattr(args, 'train_time_shapley_top_k', 1))}")
        parts.append(f"TTSInt{_safe_tag_value(getattr(args, 'train_time_shapley_update_interval', 5))}")
        parts.append(f"TTSCalB{_safe_tag_value(getattr(args, 'train_time_shapley_calibration_batches', 4))}")
        max_samples = int(getattr(args, "train_time_shapley_calibration_max_samples_per_batch", 0))
        if max_samples > 0:
            parts.append(f"TTSMaxS{_safe_tag_value(max_samples)}")
        parts.append(f"TTSLam{_safe_tag_value(f'{train_time_lambda:.4f}')}")
    value_function = _resolve_shapley_value_function(args)
    if value_function != "predicted_probability":
        parts.append(f"SVF{_safe_tag_value(value_function)}")
    if _resolve_dual_value_union(args):
        dual_target_fpr = float(
            getattr(args, "dual_union_target_fpr", 0.03)
        )
        dual_folds = int(
            getattr(args, "dual_union_calibration_folds", 5)
        )
        parts.append("DVU")
        dual_value_mode = _resolve_dual_value_mode(args)
        if dual_value_mode != "union":
            parts.append(f"DVM{_safe_tag_value(dual_value_mode)}")
        parts.append(f"DVUFPR{_safe_tag_value(f'{dual_target_fpr:.4f}')}")
        parts.append(f"DVUK{_safe_tag_value(dual_folds)}")
    if _resolve_reference_conditioning(args) == "pooled":
        parts.append("REFpooled")
    adaptive_mode = str(
        getattr(args, "adaptive_attack_mode", "none") or "none"
    ).lower()
    if adaptive_mode != "none":
        parts.append(f"ADV{_safe_tag_value(adaptive_mode)}")
        parts.append(
            f"ADVStep{_safe_tag_value(getattr(args, 'adaptive_attack_steps', 20))}"
        )
        parts.append(
            f"ADVWarm{_safe_tag_value(getattr(args, 'adaptive_attack_warmup_steps', 5))}"
        )
        parts.append(
            "ADVTM"
            + _safe_tag_value(
                f"{float(getattr(args, 'adaptive_attack_target_margin', 1.0)):.4f}"
            )
        )
        parts.append(
            "ADVSafe"
            + _safe_tag_value(
                f"{float(getattr(args, 'adaptive_attack_safe_score', 1.0)):.4f}"
            )
        )
        requested_step_size = float(
            getattr(args, "adaptive_attack_step_size", 0.0)
        )
        parts.append(
            f"ADVSS{_safe_tag_value(f'{requested_step_size:.6f}')}"
        )
        max_samples = int(getattr(args, "adaptive_attack_max_samples", 0) or 0)
        if max_samples > 0:
            parts.append(f"ADVMaxS{_safe_tag_value(max_samples)}")
        subset_chunk = int(
            getattr(args, "adaptive_attack_subset_chunk_size", 0) or 0
        )
        if subset_chunk > 0:
            parts.append(f"ADVChunk{_safe_tag_value(subset_chunk)}")
        budget_scale = float(getattr(args, "adaptive_attack_budget_scale", 1.0))
        parts.append(f"ADVBud{_safe_tag_value(f'{budget_scale:.4f}')}")
        if adaptive_mode == "detector_aware":
            evasion_weight = float(
                getattr(args, "adaptive_attack_evasion_weight", 1.0)
            )
            parts.append(f"ADVW{_safe_tag_value(f'{evasion_weight:.4f}')}")
    repair_mode = _resolve_repair_mode(args)
    if repair_mode != "selective_mae":
        parts.append(f"RM{_safe_tag_value(repair_mode)}")
        if repair_mode == "mask_only":
            parts.append(f"DB{_safe_tag_value(_resolve_drop_baseline(args))}")
    bm_alloc = getattr(args, "bm_alloc", "active_gets_dur")
    if getattr(args, "D", None) == "BM" and bm_alloc != "active_gets_dur":
        parts.append(f"BMAlloc{_safe_tag_value(bm_alloc)}")
    full_suffix = "_".join(parts)
    if adaptive_mode == "none" or not compact:
        return full_suffix

                                                                            
                                                                             
                                                                            
                                                                            
                                                     
    digest = hashlib.sha256(full_suffix.encode("utf-8")).hexdigest()[:16]
    compact_budget = _safe_tag_value(
        f"{float(getattr(args, 'adaptive_attack_budget_scale', 1.0)):.4f}"
    )
    compact_parts = [
        f"D{_safe_tag_value(getattr(args, 'D', 'NA'))}",
        f"P{_safe_tag_value(getattr(args, 'P', 'NA'))}",
        f"AM{_safe_tag_value(getattr(args, 'AM', 'NA'))}",
        f"DM{_safe_tag_value(getattr(args, 'DM', 'NA'))}",
        f"Y{_safe_tag_value(getattr(args, 'label', 'NA'))}",
        f"ADV{_safe_tag_value(adaptive_mode)}",
        f"S{_safe_tag_value(getattr(args, 'adaptive_attack_steps', 20))}",
        f"B{compact_budget}",
    ]
    if adaptive_mode == "detector_aware":
        compact_weight = _safe_tag_value(
            f"{float(getattr(args, 'adaptive_attack_evasion_weight', 1.0)):.4f}"
        )
        compact_parts.append(f"W{compact_weight}")
    compact_parts.append(f"h{digest}")
    return "_".join(compact_parts)

def get_output_subdir(args, attr_name, fallback_subdir):
    path = getattr(args, attr_name, None)
    if path is not None:
        os.makedirs(path, exist_ok=True)
        return path

    base_dir = getattr(args, "output_dir", ".")
    path = os.path.join(base_dir, fallback_subdir)
    os.makedirs(path, exist_ok=True)
    return path

def save_static_class_dict_json(static_class_dict, args, save_dir="timings", prefix="train_thresholds"):
    save_dir = getattr(args, "threshold_dir", save_dir)
    os.makedirs(save_dir, exist_ok=True)
    threshold_mode = _resolve_threshold_mode(args)
    payload = {
        "meta": {
            "dataset": getattr(args, "D", None),
            "parties": getattr(args, "P", None),
            "epochs": getattr(args, "epochs", None),
            "attack": getattr(args, "AM", None),
            "defense": getattr(args, "DM", None),
            "target_label": getattr(args, "label", None),
            "threshold_mode": threshold_mode,
            "alpha0_resolved": None if threshold_mode == "adaptive_mc_pure" else _resolve_fixed_alpha(args),
            "alpha_base_resolved": _resolve_alpha_base(args, threshold_mode),
            "alpha_base_source": _resolve_alpha_base_source(args, threshold_mode),
            "lambda_mode": _resolve_lambda_mode(args, threshold_mode),
            "party_ratio_gamma": _resolve_party_ratio_gamma(args),
            "conflict_agg_mode": _resolve_conflict_agg_mode(args),
            "conflict_score_threshold": _resolve_conflict_score_threshold(args),
            "lambda_skew_arg": getattr(args, "lambda_skew", None),
            "n0_arg": getattr(args, "n0", None),
            "shrinkage": "disabled",
            "mc_max_pairs": getattr(args, "mc_max_pairs", None),
            "detector_mode": _resolve_detector_mode(args),
            "active_party_evidence": _resolve_active_party_evidence(args),
            "reference_conditioning": _resolve_reference_conditioning(args),
            "dual_value_mode": _resolve_dual_value_mode(args),
            "shapley_value_function": _resolve_shapley_value_function(args),
            "passive_multiplicity": _resolve_passive_multiplicity(args),
            "alpha_active": _resolve_alpha_active(args),
            "alpha_family": _resolve_alpha_family(args),
        },
        "thresholds": static_class_dict,
    }
    path = os.path.join(save_dir, f"{prefix}_{get_run_suffix(args)}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path

def _resolve_fixed_alpha(args):
    alpha0 = getattr(args, "alpha0", None)
    if alpha0 is not None:
        return float(alpha0)

    shap_alpha = getattr(args, "shap_alpha", None)
    if shap_alpha is not None:
        return float(shap_alpha)

    dataset = getattr(args, "D", None)
    attack = getattr(args, "AM", None)

    if dataset == "CIFAR10":
        if attack == "TIFS":
            return 1.7
        if attack == "VILLIAN":
            return 2.0
    elif dataset == "CINIC10":
        if attack == "TIFS":
            return 1.3
        if attack == "VILLIAN":
            return 1.5
    else:
        if attack == "TIFS":
            return 1.3
        if attack == "VILLIAN":
            return 1.5

    return 1.5

def _compute_quartile_skewness(q1_value, median_value, q3_value, eps=1e-12):
    denom = q3_value - q1_value
    if abs(denom) <= eps:
        return 0.0
    return float(((q3_value - median_value) - (median_value - q1_value)) / denom)

def _compute_medcouple(values, max_pairs=200000, rng_seed=42):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 3:
        return None, "mc_degenerate"

    values.sort()
    median_value = np.median(values)
    left = values[values <= median_value]
    right = values[values >= median_value]

    if left.size == 0 or right.size == 0:
        return None, "mc_empty"

    pair_count = int(left.size) * int(right.size)
    sampled = pair_count > max_pairs

    if sampled:
        rng = np.random.default_rng(rng_seed)
        sample_count = max(1, min(max_pairs, pair_count))
        left_vals = left[rng.integers(0, left.size, size=sample_count)]
        right_vals = right[rng.integers(0, right.size, size=sample_count)]
        numer = right_vals + left_vals - (2.0 * median_value)
        denom = right_vals - left_vals
    else:
        numer = right[None, :] + left[:, None] - (2.0 * median_value)
        denom = right[None, :] - left[:, None]

    h_vals = np.zeros_like(denom, dtype=np.float64)
    valid = np.abs(denom) > 1e-12
    h_vals[valid] = numer[valid] / denom[valid]
    h_vals = np.clip(np.asarray(h_vals, dtype=np.float64).reshape(-1), -1.0, 1.0)

    if h_vals.size == 0:
        return None, "mc_invalid"

    return float(np.median(h_vals)), ("mc_sampled" if sampled else "mc_exact")

def _compute_adaptive_lambda(skew_value, eps=1e-12):
    abs_skew = abs(float(skew_value))
    if abs_skew <= eps:
        return 1.0, "auto_tanh_abs_skew"
    return float(np.tanh(abs_skew) / abs_skew), "auto_tanh_abs_skew"


def _compute_dual_alpha(alpha_base, skew_value):
    alpha_base = max(float(alpha_base), 1e-8)
    skew_tilde = float(skew_value)
    lambda_value, lambda_source = _compute_adaptive_lambda(skew_tilde)
    exp_arg = float(np.clip(lambda_value * skew_tilde, -20.0, 20.0))

    alpha_l = max(alpha_base * math.exp(exp_arg), 1e-8)
    alpha_u = max(alpha_base * math.exp(-exp_arg), 1e-8)
    return alpha_l, alpha_u, skew_tilde, lambda_value, lambda_source


def _estimate_skew_for_values(values, q1_value, median_value, q3_value, args, class_id, party_id, mode):
    if mode == "adaptive_qs":
        return _compute_quartile_skewness(q1_value, median_value, q3_value), "quartile_skewness"

    if mode in {"adaptive_mc", "adaptive_mc_pure"}:
        mc_seed = int(getattr(args, "tie_rand_seed", 42)) + class_id * 1009 + party_id * 917
        mc_max_pairs = max(int(getattr(args, "mc_max_pairs", 200000)), 1)
        mc_value, mc_source = _compute_medcouple(values, max_pairs=mc_max_pairs, rng_seed=mc_seed)
        if mc_value is None:
            skew_value = _compute_quartile_skewness(q1_value, median_value, q3_value)
            return skew_value, f"{mc_source}_qs_fallback"
        return mc_value, mc_source

    return 0.0, "fixed_alpha"

def _build_shap_threshold_record(values, args, class_id, party_id):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]

    mode = _resolve_threshold_mode(args)
    alpha_base = max(_resolve_alpha_base(args, mode), 1e-8)
    alpha_base_source = _resolve_alpha_base_source(args, mode)
    lambda_mode = _resolve_lambda_mode(args, mode)
    ratio = _resolve_party_ratio(args)

    if values.size == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "variance": 0.0,
            "mad": 0.0,
            "q1": 0.0,
            "q3": 0.0,
            "d1": 0.0,
            "d3": 0.0,
            "ratio": ratio,
            "threshold_mode": mode,
            "skew_source": "empty",
            "alpha_base": alpha_base,
            "alpha_base_source": alpha_base_source,
            "lambda_mode": lambda_mode,
            "lambda_source": "not_used",
            "lambda_value": 0.0,
            "shrinkage_applied": False,
            "alpha_l": alpha_base,
            "alpha_u": alpha_base,
            "skew": 0.0,
            "skew_tilde": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "up_threshold": 0.0,
            "down_threshold": 0.0
        }

    mean_value = float(np.mean(values))
    median_value = float(np.median(values))
    std_dev = float(np.std(values))
    variance = float(np.var(values))
    mad_value = float(np.median(np.abs(values - median_value)))
    q1_value = float(np.percentile(values, 25))
    q3_value = float(np.percentile(values, 75))
    up_distance = float(q3_value - median_value)
    down_distance = float(median_value - q1_value)

    skew_value = 0.0
    skew_source = "fixed_alpha"
    lambda_value = 0.0
    lambda_source = "not_used"
    if mode in {"adaptive_qs", "adaptive_mc", "adaptive_mc_pure"}:
        skew_value, skew_source = _estimate_skew_for_values(
            values, q1_value, median_value, q3_value, args, class_id, party_id, mode
        )
        alpha_l, alpha_u, skew_tilde, lambda_value, lambda_source = _compute_dual_alpha(alpha_base, skew_value)
    else:
        alpha_l = alpha_base
        alpha_u = alpha_base
        skew_tilde = 0.0

    upper = float(median_value + up_distance / (ratio * alpha_u))
    lower = float(median_value - down_distance / (ratio * alpha_l))

    return {
        "n": int(values.size),
        "mean": mean_value,
        "median": median_value,
        "std": std_dev,
        "variance": variance,
        "mad": mad_value,
        "q1": q1_value,
        "q3": q3_value,
        "d1": down_distance,
        "d3": up_distance,
        "ratio": ratio,
        "threshold_mode": mode,
        "skew_source": skew_source,
        "alpha_base": alpha_base,
        "alpha_base_source": alpha_base_source,
        "lambda_mode": lambda_mode,
        "lambda_source": lambda_source,
        "lambda_value": float(lambda_value),
        "shrinkage_applied": False,
        "alpha_l": float(alpha_l),
        "alpha_u": float(alpha_u),
        "skew": float(skew_value),
        "skew_tilde": float(skew_tilde),
        "lower": lower,
        "upper": upper,
        "up_threshold": upper,
        "down_threshold": lower
    }


def _device_cache_key(device):
    index = getattr(device, "index", None)
    return f"{device.type}:{index if index is not None else 'none'}"


def _resolve_shapley_subset_chunk_size(batch_size, total_subsets, target_vectors=8192):
    batch_size = max(int(batch_size), 1)
    chunk_size = max(1, target_vectors // batch_size)
    return min(int(total_subsets), chunk_size)


def _subset_cache_key(model, vec):
    return (
        id(model.top),
        id(vec),
        int(getattr(vec, "_version", 0)),
        tuple(vec.shape),
        _device_cache_key(vec.device),
    )


def _get_subset_cache(cache, key, model, vec):
    entry = cache.get(key)
    if entry is None:
        return None
    if (
        entry["model_top"] is not model.top
        or entry["vec"] is not vec
        or entry["version"] != int(getattr(vec, "_version", 0))
        or entry["shape"] != tuple(vec.shape)
        or entry["device"] != _device_cache_key(vec.device)
    ):
        return None
    return entry["value"]


def _set_subset_cache(cache, key, model, vec, value):
    cache.clear()
    cache[key] = {
                                                                              
        "model_top": model.top,
        "vec": vec,
        "version": int(getattr(vec, "_version", 0)),
        "shape": tuple(vec.shape),
        "device": _device_cache_key(vec.device),
        "value": value,
    }


def _get_exact_shapley_cache(args, device):
    key = (int(args.P), int(args.bottomModel_output_dim), _device_cache_key(device))
    cached = _EXACT_SHAPLEY_CACHE.get(key)
    if cached is not None:
        return cached

    num_parties = int(args.P)
    dim_per_party = int(args.bottomModel_output_dim)
    num_subsets = 1 << num_parties

    include_matrix = torch.tensor(
        [[(subset >> participant) & 1 for participant in range(num_parties)] for subset in range(num_subsets)],
        dtype=torch.bool,
        device=device,
    )
    feature_keep_mask = include_matrix.repeat_interleave(dim_per_party, dim=1)

    factorials = [math.factorial(i) for i in range(num_parties + 1)]
    shapley_transform = torch.zeros((num_parties, num_subsets), dtype=torch.float32, device=device)
    factorial_n = float(factorials[num_parties])
    for participant in range(num_parties):
        for subset in range(num_subsets):
            if subset & (1 << participant):
                continue
            subset_size = int(subset.bit_count())
            weight = (factorials[subset_size] * factorials[num_parties - subset_size - 1]) / factorial_n
            shapley_transform[participant, subset | (1 << participant)] += weight
            shapley_transform[participant, subset] -= weight

    cached = {
        "num_subsets": num_subsets,
        "full_subset_index": num_subsets - 1,
        "feature_keep_mask": feature_keep_mask,
        "shapley_transform": shapley_transform,
    }
    _EXACT_SHAPLEY_CACHE[key] = cached
    return cached


@torch.no_grad()
def _collect_subset_logits(model, vec, args):
    cache_key = _subset_cache_key(model, vec)
    cached_logits = _get_subset_cache(_LAST_SUBSET_LOGITS_CACHE, cache_key, model, vec)
    if cached_logits is not None:
        return cached_logits

    cache = _get_exact_shapley_cache(args, vec.device)
    keep_masks = cache["feature_keep_mask"]
    num_subsets = cache["num_subsets"]
    batch_size, feature_dim = vec.shape
    chunk_size = _resolve_shapley_subset_chunk_size(batch_size, num_subsets)

    logits_chunks = []
    top_model = model.top
    was_training = top_model.training
    top_model.eval()
    try:
        for start in range(0, num_subsets, chunk_size):
            end = min(start + chunk_size, num_subsets)
            keep_chunk = keep_masks[start:end].to(dtype=vec.dtype)
            masked_inputs = vec.unsqueeze(0) * keep_chunk.unsqueeze(1)
            logits = top_model(masked_inputs.reshape(-1, feature_dim))
            logits_chunks.append(logits.reshape(end - start, batch_size, -1))
    finally:
        top_model.train(was_training)

    logits = torch.cat(logits_chunks, dim=0)
    _set_subset_cache(_LAST_SUBSET_LOGITS_CACHE, cache_key, model, vec, logits)
    return logits


@torch.no_grad()
def _collect_subset_probabilities(model, vec, args):
    cache_key = _subset_cache_key(model, vec)
    cached_probs = _get_subset_cache(_LAST_SUBSET_PROBS_CACHE, cache_key, model, vec)
    if cached_probs is not None:
        return cached_probs
    probs = torch.softmax(_collect_subset_logits(model, vec, args), dim=2)
    _LAST_SUBSET_LOGITS_CACHE.clear()
    _LAST_SUBSET_TOP2_CACHE.clear()
    _set_subset_cache(_LAST_SUBSET_PROBS_CACHE, cache_key, model, vec, probs)
    return probs


def _collect_subset_top2_logits(model, vec, args):
    cache_key = _subset_cache_key(model, vec)
    cached = _get_subset_cache(_LAST_SUBSET_TOP2_CACHE, cache_key, model, vec)
    if cached is not None:
        return cached
    top2 = _collect_subset_logits(model, vec, args).topk(k=2, dim=2)
    _set_subset_cache(_LAST_SUBSET_TOP2_CACHE, cache_key, model, vec, top2)
    return top2


def _class_value_tensor(model, vec, args, class_idx):
    if _resolve_shapley_value_function(args) == "predicted_probability":
        return _collect_subset_probabilities(model, vec, args)[:, :, int(class_idx)]

    logits = _collect_subset_logits(model, vec, args)
    target = logits[:, :, int(class_idx)]
    top2_values, top2_indices = _collect_subset_top2_logits(model, vec, args)
    best_other = torch.where(
        top2_indices[:, :, 0].eq(int(class_idx)),
        top2_values[:, :, 1],
        top2_values[:, :, 0],
    )
    return target - best_other


def _apply_exact_shapley_transform(prob_tensor, args):
    if prob_tensor.numel() == 0:
        return torch.empty((args.P, 0), dtype=prob_tensor.dtype, device=prob_tensor.device)

    transform = _get_exact_shapley_cache(args, prob_tensor.device)["shapley_transform"].to(dtype=prob_tensor.dtype)
    return transform @ prob_tensor


def _get_threshold_tables(static_class_dict, args, device):
    key = (id(static_class_dict), int(args.num_class), int(args.P), _device_cache_key(device))
    cached = _THRESHOLD_TABLE_CACHE.get(key)
    if cached is not None and (
        cached["static_class_dict"] is static_class_dict
        and cached["num_class"] == int(args.num_class)
        and cached["parties"] == int(args.P)
        and cached["device"] == _device_cache_key(device)
    ):
        return cached

    up_tbl = torch.zeros((args.num_class, args.P), dtype=torch.float32, device=device)
    down_tbl = torch.zeros_like(up_tbl)
    for cls_idx in range(args.num_class):
        for participant in range(args.P):
            thresholds = static_class_dict[cls_idx][participant]
            up_tbl[cls_idx, participant] = float(thresholds["up_threshold"])
            down_tbl[cls_idx, participant] = float(thresholds["down_threshold"])

    cached = {
        "static_class_dict": static_class_dict,
        "num_class": int(args.num_class),
        "parties": int(args.P),
        "device": _device_cache_key(device),
        "up": up_tbl,
        "down": down_tbl,
    }
    _THRESHOLD_TABLE_CACHE[key] = cached
    return cached


def _to_cpu_float_tensor(values):
    if torch.is_tensor(values):
        return values.detach().to(device="cpu", dtype=torch.float32).flatten()
    return torch.as_tensor(values, dtype=torch.float32, device="cpu").flatten()


def _reference_values(all_shapley_outer_dict, class_idx, participant, args):
                                                                 

                                                                             
                                                                              
       
    if _resolve_reference_conditioning(args) == "class":
        return all_shapley_outer_dict[class_idx][participant]
    values = [
        all_shapley_outer_dict[source_class][participant]
        for source_class in range(int(args.num_class))
    ]
    if not values:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(values, dim=0)


def build_mc_pvalue_detector_context(all_shapley_outer_dict, static_class_dict, args):
    if all_shapley_outer_dict is None or static_class_dict is None:
        return None

    eps = 1e-8
    class_party_stats = {class_idx: {} for class_idx in range(args.num_class)}
    for class_idx in range(args.num_class):
        for participant in range(args.P):
            record = static_class_dict[class_idx][participant]
            values = _to_cpu_float_tensor(
                _reference_values(
                    all_shapley_outer_dict, class_idx, participant, args
                )
            )
            median_value = float(record.get("median", 0.0))
            w_l = max(median_value - float(record.get("down_threshold", median_value)), eps)
            w_u = max(float(record.get("up_threshold", median_value)) - median_value, eps)

            if values.numel() > 0:
                z_plus_ref = (values - median_value) / w_u
                z_minus_ref = (median_value - values) / w_l
            else:
                z_plus_ref = torch.empty(0, dtype=torch.float32)
                z_minus_ref = torch.empty(0, dtype=torch.float32)

            class_party_stats[class_idx][participant] = {
                "median": median_value,
                "w_l": float(w_l),
                "w_u": float(w_u),
                "z_plus_reference": z_plus_ref,
                "z_minus_reference": z_minus_ref,
                "n": int(values.numel()),
            }

    active_party = int(getattr(args, "active_party", 0))
    passive_parties = [p for p in range(int(args.P)) if p != active_party]
    max_stat_reference = {}
    feasibility = {}
    alpha_family = _resolve_alpha_family(args)
    m = len(passive_parties)
    harmonic_m = sum(1.0 / j for j in range(1, m + 1)) if m > 0 else 1.0

    for class_idx in range(args.num_class):
        party_stats = class_party_stats[class_idx]
        reference_lengths = [
            int(party_stats[p]["n"]) for p in range(int(args.P)) if p in party_stats
        ]
        aligned_n = min(reference_lengths, default=0)
        same_length = bool(reference_lengths) and len(set(reference_lengths)) == 1

        passive_rows = []
        for participant in passive_parties:
            stats = party_stats.get(participant)
            if stats is None or aligned_n <= 0:
                continue
            passive_rows.append(
                torch.clamp(stats["z_plus_reference"][:aligned_n], min=0.0)
            )
        if passive_rows:
            passive_matrix = torch.stack(passive_rows, dim=1)
            passive_max = passive_matrix.max(dim=1).values
        else:
            passive_max = torch.empty(0, dtype=torch.float32)

        active_stats = party_stats.get(active_party)
        if active_stats is not None and aligned_n > 0:
            active_lower = torch.clamp(
                active_stats["z_minus_reference"][:aligned_n],
                min=0.0,
            )
        else:
            active_lower = torch.zeros(aligned_n, dtype=torch.float32)
        joint_max = passive_max + active_lower[:passive_max.numel()]

        max_stat_reference[class_idx] = {
            "n": int(passive_max.numel()),
            "aligned": bool(same_length),
            "passive_parties": [int(p) for p in passive_parties],
            "passive_max_reference": passive_max,
            "joint_max_reference": joint_max,
        }

        p_min = 1.0 if aligned_n <= 0 else 1.0 / float(aligned_n + 1)
        by_min_adjusted = min(1.0, p_min * max(m, 1) * harmonic_m)
        holm_min_adjusted = min(1.0, p_min * max(m, 1))
        class_feasibility = {
            "class": int(class_idx),
            "feasibility_definition": "rank1_sparse_single_passive_empirical_resolution",
            "n_reference": int(aligned_n),
            "reference_lengths_aligned": bool(same_length),
            "passive_tests": int(m),
            "harmonic_m": float(harmonic_m),
            "minimum_empirical_p": float(p_min),
            "minimum_by_adjusted_p": float(by_min_adjusted),
            "minimum_holm_adjusted_p": float(holm_min_adjusted),
            "alpha_family": float(alpha_family),
            "by_feasible": bool(by_min_adjusted <= alpha_family),
            "holm_feasible": bool(holm_min_adjusted <= alpha_family),
            "maxT_feasible": bool(p_min <= alpha_family),
        }
        feasibility[class_idx] = class_feasibility
        if not same_length:
            print(
                f"[Detector][Warn] class={class_idx} reference lengths are not aligned: "
                f"{reference_lengths}; maxT uses n={aligned_n}."
            )
        if _resolve_passive_multiplicity(args) == "by" and not class_feasibility["by_feasible"]:
            print(
                f"[Detector][Warn] class={class_idx} BY cannot resolve an isolated "
                f"rank-1 passive signal at finite empirical resolution: "
                f"min_adjusted_p={by_min_adjusted:.6g} > alpha={alpha_family:.6g}."
            )

    detector_context = {
        "detector_mode": _resolve_detector_mode(args),
        "score_space": "mc_z",
        "passive_multiplicity": _resolve_passive_multiplicity(args),
        "alpha_active": _resolve_alpha_active(args),
        "alpha_family": _resolve_alpha_family(args),
        "reference_conditioning": _resolve_reference_conditioning(args),
        "class_party_stats": class_party_stats,
        "max_stat_reference": max_stat_reference,
        "feasibility": feasibility,
    }
    selection = apply_detector_runtime_selection(args, detector_context)
    detector_context["multiplicity_selection"] = selection
    detector_context["effective_detector_mode"] = selection["effective_detector_mode"]
    detector_context["effective_passive_multiplicity"] = selection["effective_passive_multiplicity"]
    if _resolve_passive_multiplicity(args) == "auto":
        print(
            "[Detector][Auto] "
            f"requested={selection['requested_detector_mode']}+auto | "
            f"effective={selection['effective_detector_mode']}+"
            f"{selection['effective_passive_multiplicity']} | "
            f"reason={selection['selection_reason']}"
        )
    return detector_context


def empirical_upper_tail_pvalue(test_score, ref_scores):
    ref = _to_cpu_float_tensor(ref_scores)
    if ref.numel() == 0:
        return 1.0
    exceed_count = int((ref >= float(test_score)).sum().item())
    return float((1 + exceed_count) / (ref.numel() + 1))


def ensure_max_stat_reference(detector_context, args):
                                                                                        
    if detector_context is None:
        return None
    existing = detector_context.get("max_stat_reference")
    if existing:
        return detector_context

    class_party_stats = detector_context.get("class_party_stats", {})
    active_party = int(getattr(args, "active_party", 0))
    passive_parties = [p for p in range(int(args.P)) if p != active_party]
    max_stat_reference = {}
    for class_idx, party_stats in class_party_stats.items():
        lengths = [
            int(stats.get("n", len(stats.get("z_plus_reference", []))))
            for stats in party_stats.values()
        ]
        aligned_n = min(lengths, default=0)
        passive_rows = []
        for participant in passive_parties:
            stats = party_stats.get(participant)
            if stats is None or aligned_n <= 0:
                continue
            passive_rows.append(
                torch.clamp(
                    _to_cpu_float_tensor(stats["z_plus_reference"])[:aligned_n],
                    min=0.0,
                )
            )
        passive_max = (
            torch.stack(passive_rows, dim=1).max(dim=1).values
            if passive_rows else torch.empty(0, dtype=torch.float32)
        )
        active_stats = party_stats.get(active_party)
        active_lower = (
            torch.clamp(
                _to_cpu_float_tensor(active_stats["z_minus_reference"])[:aligned_n],
                min=0.0,
            )
            if active_stats is not None and aligned_n > 0
            else torch.zeros(aligned_n, dtype=torch.float32)
        )
        max_stat_reference[class_idx] = {
            "n": int(passive_max.numel()),
            "aligned": len(set(lengths)) <= 1,
            "passive_parties": [int(p) for p in passive_parties],
            "passive_max_reference": passive_max,
            "joint_max_reference": passive_max + active_lower[:passive_max.numel()],
        }
    detector_context["max_stat_reference"] = max_stat_reference
    return detector_context


def combine_two_pvalues_fisher(pvalue_a, pvalue_b, eps=1e-12):
    p_a = min(max(float(pvalue_a), eps), 1.0)
    p_b = min(max(float(pvalue_b), eps), 1.0)
    product = p_a * p_b
    return float(min(1.0, product * (1.0 - math.log(product))))


def adjust_pvalues_holm(pvals):
    if not pvals:
        return {}

    ordered = sorted(((key, float(val)) for key, val in pvals.items()), key=lambda item: item[1])
    m = len(ordered)
    adjusted = [0.0] * m
    running_max = 0.0
    for idx, (_, pval) in enumerate(ordered):
        candidate = min(1.0, (m - idx) * pval)
        running_max = max(running_max, candidate)
        adjusted[idx] = running_max
    return {ordered[idx][0]: adjusted[idx] for idx in range(m)}


def adjust_pvalues_by(pvals):
    if not pvals:
        return {}

    ordered = sorted(((key, float(val)) for key, val in pvals.items()), key=lambda item: item[1])
    m = len(ordered)
    harmonic_m = sum(1.0 / j for j in range(1, m + 1))
    adjusted = [0.0] * m
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        _, pval = ordered[idx]
        rank = idx + 1
        candidate = min(1.0, pval * m * harmonic_m / rank)
        running_min = min(running_min, candidate)
        adjusted[idx] = running_min
    return {ordered[idx][0]: adjusted[idx] for idx in range(m)}


def _adjust_passive_pvalues(pvals, method):
    method = str(method or "holm").lower()
    if method == "none":
        return {key: min(max(float(val), 0.0), 1.0) for key, val in pvals.items()}
    if method == "by":
        return adjust_pvalues_by(pvals)
    if method == "auto":
        raise ValueError("auto multiplicity must be resolved before p-value adjustment")
    return adjust_pvalues_holm(pvals)


def compute_mc_pvalue_sample_evidence(
    preded_shapley_dict,
    pred_c,
    args,
    detector_context,
):
                                                        

                                                                         
                                                                            
                                                               
       
    if detector_context is None:
        raise ValueError("MC p-value evidence requires detector_context")
    runtime = resolve_detector_runtime(args, detector_context)
    detector_mode = runtime["effective_detector_mode"]
    if detector_mode not in {
        "joint_pvalue", "joint_fisher", "passive_pvalue",
        "passive_maxT", "joint_maxT",
    }:
        raise ValueError(
            "Calibrated sample evidence currently supports joint_pvalue, "
            "joint_fisher, passive_pvalue, passive_maxT, and joint_maxT; "
            f"got {detector_mode!r}"
        )

    multiplicity = runtime["effective_passive_multiplicity"]
    active_party = int(args.active_party)
    passive_parties = [
        participant for participant in range(int(args.P))
        if participant != active_party
    ]
    class_party_stats = detector_context.get("class_party_stats", {})
    if detector_mode in {"passive_maxT", "joint_maxT"}:
        detector_context = ensure_max_stat_reference(detector_context, args)
    max_stat_reference = detector_context.get("max_stat_reference", {})
    evidence = []
    eps = 1e-300

    for sample_idx in range(len(pred_c)):
        label_value = pred_c[sample_idx]
        label = (
            int(label_value.item())
            if isinstance(label_value, torch.Tensor)
            else int(label_value)
        )
        party_stats = class_party_stats.get(label, {})
        active_stats = party_stats.get(active_party)
        if active_stats is None:
            evidence.append({
                "risk": 0.0,
                "gate_pvalue": 1.0,
                "active_pvalue": 1.0,
                "combined_pvalue": 1.0,
                "min_passive_adjusted_pvalue": 1.0,
                "passive_raw_pvalues": {},
                "passive_adjusted_pvalues": {},
                "party_risks": {},
            })
            continue

        active_phi = float(
            preded_shapley_dict[active_party][sample_idx]
            .detach().cpu().item()
        )
        active_score = (
            float(active_stats["median"]) - active_phi
        ) / max(float(active_stats["w_l"]), 1e-8)
        active_pvalue = empirical_upper_tail_pvalue(
            active_score,
            active_stats["z_minus_reference"],
        )

        passive_raw = {}
        passive_adjusted = {}
        party_scores = {}
        for participant in passive_parties:
            stats = party_stats.get(participant)
            if stats is None:
                continue
            passive_phi = float(
                preded_shapley_dict[participant][sample_idx]
                .detach().cpu().item()
            )
            passive_score = (
                passive_phi - float(stats["median"])
            ) / max(float(stats["w_u"]), 1e-8)
            passive_score = max(0.0, passive_score)
            party_scores[participant] = passive_score
            passive_raw[participant] = empirical_upper_tail_pvalue(
                passive_score,
                stats["z_plus_reference"],
            )
        if detector_mode in {"passive_maxT", "joint_maxT"}:
            reference_key = (
                "joint_max_reference"
                if detector_mode == "joint_maxT"
                else "passive_max_reference"
            )
            family_reference = (
                max_stat_reference.get(label, {}).get(
                    reference_key, torch.empty(0)
                )
            )
            for participant, passive_score in party_scores.items():
                test_score = (
                    passive_score + max(0.0, active_score)
                    if detector_mode == "joint_maxT"
                    else passive_score
                )
                passive_adjusted[participant] = empirical_upper_tail_pvalue(
                    test_score,
                    family_reference,
                )
        else:
            passive_adjusted = _adjust_passive_pvalues(
                passive_raw,
                multiplicity,
            )
        min_passive = min(passive_adjusted.values(), default=1.0)
        combined_pvalue = combine_two_pvalues_fisher(
            active_pvalue,
            min_passive,
        )
        if detector_mode in {"passive_pvalue", "passive_maxT", "joint_maxT"}:
            gate_pvalue = min_passive
        elif detector_mode == "joint_pvalue":
            gate_pvalue = max(active_pvalue, min_passive)
        else:
                                                                              
                                                                
            gate_pvalue = max(min_passive, combined_pvalue)

        evidence.append({
            "risk": float(-math.log10(max(gate_pvalue, eps))),
            "gate_pvalue": float(gate_pvalue),
            "active_pvalue": float(active_pvalue),
            "combined_pvalue": float(combined_pvalue),
            "min_passive_adjusted_pvalue": float(min_passive),
            "passive_raw_pvalues": {
                int(key): float(value) for key, value in passive_raw.items()
            },
            "passive_adjusted_pvalues": {
                int(key): float(value)
                for key, value in passive_adjusted.items()
            },
            "party_risks": {
                int(key): float(-math.log10(max(float(value), eps)))
                for key, value in passive_adjusted.items()
            },
        })
    return evidence


def calibrated_flags_from_mc_evidence(evidence, risk_threshold):
                                                                                
    threshold = float(risk_threshold)
    flagged = []
    for row in evidence:
        if float(row.get("risk", 0.0)) < threshold:
            flagged.append(set())
            continue
        selected = {
            int(party)
            for party, risk in (row.get("party_risks") or {}).items()
            if float(risk) >= threshold
        }
        flagged.append(selected)
    return flagged


def calibrated_risk_threshold(risks, target_fpr):
                                                                                  
    target = float(target_fpr)
    if not 0.0 < target < 0.5:
        raise ValueError("target_fpr must be between 0 and 0.5")
    values = np.sort(np.asarray(list(risks), dtype=float))
    if values.size == 0:
        raise ValueError("No calibration risks were provided")
    allowed = int(math.floor(target * values.size))
    if allowed <= 0:
        return float(np.nextafter(values[-1], np.inf))
    descending = values[::-1]
    threshold = float(descending[min(allowed - 1, descending.size - 1)])
    if int((values >= threshold).sum()) > allowed:
        threshold = float(np.nextafter(threshold, np.inf))
    return threshold


def calibrated_value_branch_decisions(evidence_by_value, risk_threshold):
                                                                              
    if not evidence_by_value:
        raise ValueError("At least one calibrated value branch is required")
    lengths = {len(rows) for rows in evidence_by_value.values()}
    if len(lengths) != 1:
        raise ValueError("Selected value-branch evidence lengths do not match")
    flags_by_value = {
        value_function: calibrated_flags_from_mc_evidence(rows, risk_threshold)
        for value_function, rows in evidence_by_value.items()
    }
    risks = []
    flags = []
    routes = []
    sample_count = next(iter(lengths))
    for index in range(sample_count):
        branch_risks = {
            value_function: float(rows[index].get("risk", 0.0))
            for value_function, rows in evidence_by_value.items()
        }
        max_risk = max(branch_risks.values())
        selected_routes = sorted(
            value_function
            for value_function, risk in branch_risks.items()
            if risk == max_risk
        )
        selected_parties = set()
        for value_function, branch_flags in flags_by_value.items():
            selected_parties.update(branch_flags[index])
        risks.append(max_risk)
        flags.append(selected_parties)
        routes.append(selected_routes[0] if len(selected_routes) == 1 else "tie")
    return risks, flags, routes


def dual_value_union_decisions(
    probability_evidence,
    logit_evidence,
    risk_threshold,
    selected_value_functions=None,
):
                                                                              
    selected = tuple(selected_value_functions or (
        "predicted_probability", "logit_margin"
    ))
    available = {
        "predicted_probability": probability_evidence,
        "logit_margin": logit_evidence,
    }
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"Unknown value branches: {sorted(unknown)}")
    return calibrated_value_branch_decisions(
        {value_function: available[value_function] for value_function in selected},
        risk_threshold,
    )


def _debug_hist_add(hist, key, delta=1):
    key = str(key)
    hist[key] = hist.get(key, 0) + int(delta)


def _debug_summarize_float_list(values):
    if not values:
        return {
            "count": 0,
            "min": None,
            "q05": None,
            "q25": None,
            "median": None,
            "q75": None,
            "q95": None,
            "max": None,
            "mean": None,
        }

    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "q05": float(np.quantile(arr, 0.05)),
        "q25": float(np.quantile(arr, 0.25)),
        "median": float(np.quantile(arr, 0.50)),
        "q75": float(np.quantile(arr, 0.75)),
        "q95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def make_joint_pvalue_debug_state(args, variant_name=None, max_records=0, detector_context=None):
    selection = resolve_detector_runtime(args, detector_context)
    return {
        "variant_name": variant_name,
        "detector_mode": selection["effective_detector_mode"],
        "passive_multiplicity": selection["effective_passive_multiplicity"],
        "requested_detector_mode": selection["requested_detector_mode"],
        "requested_passive_multiplicity": selection["requested_passive_multiplicity"],
        "multiplicity_selection": selection,
        "alpha_active": _resolve_alpha_active(args),
        "alpha_family": _resolve_alpha_family(args),
        "max_records": max(int(max_records), 0),
        "samples": 0,
        "active_gate_pass": 0,
        "combined_gate_pass": 0,
        "passive_gate_pass": 0,
        "joint_flagged": 0,
        "attacker_significant_samples": 0,
        "attacker_joint_flagged_samples": 0,
        "pred_label_hist": {},
        "significant_passive_hist": {},
        "significant_party_hist": {},
        "active_pvalues": [],
        "combined_pvalues": [],
        "min_passive_raw_pvalues": [],
        "min_passive_adjusted_pvalues": [],
        "attacker_raw_pvalues": [],
        "attacker_adjusted_pvalues": [],
        "records": [],
    }


def _append_joint_pvalue_debug_record(
    debug_state,
    sample_idx,
    label,
    active_pvalue,
    passive_raw_pvalues,
    passive_adjusted_pvalues,
    significant_passives,
    attacker_list,
    active_gate_pass,
    combined_pvalue,
    combined_gate_pass,
    passive_gate_pass,
    joint_flagged,
):
    if debug_state is None:
        return

    attacker_party_ids = {int(p) for p in attacker_list}
    attacker_raw = [
        float(passive_raw_pvalues[p])
        for p in passive_raw_pvalues
        if int(p) in attacker_party_ids
    ]
    attacker_adjusted = [
        float(passive_adjusted_pvalues[p])
        for p in passive_adjusted_pvalues
        if int(p) in attacker_party_ids
    ]

    min_passive_raw = min((float(v) for v in passive_raw_pvalues.values()), default=1.0)
    min_passive_adjusted = min((float(v) for v in passive_adjusted_pvalues.values()), default=1.0)
    min_attacker_raw = min(attacker_raw) if attacker_raw else 1.0
    min_attacker_adjusted = min(attacker_adjusted) if attacker_adjusted else 1.0
    significant_attacker_passives = sorted(
        int(p) for p in significant_passives if int(p) in attacker_party_ids
    )

    debug_state["samples"] += 1
    if active_gate_pass:
        debug_state["active_gate_pass"] += 1
    if combined_gate_pass:
        debug_state["combined_gate_pass"] += 1
    if passive_gate_pass:
        debug_state["passive_gate_pass"] += 1
    if joint_flagged:
        debug_state["joint_flagged"] += 1
    if significant_attacker_passives:
        debug_state["attacker_significant_samples"] += 1
    if joint_flagged and significant_attacker_passives:
        debug_state["attacker_joint_flagged_samples"] += 1

    _debug_hist_add(debug_state["pred_label_hist"], int(label))
    _debug_hist_add(debug_state["significant_passive_hist"], len(significant_passives))
    for participant in significant_passives:
        _debug_hist_add(debug_state["significant_party_hist"], int(participant))

    debug_state["active_pvalues"].append(float(active_pvalue))
    debug_state["combined_pvalues"].append(float(combined_pvalue))
    debug_state["min_passive_raw_pvalues"].append(float(min_passive_raw))
    debug_state["min_passive_adjusted_pvalues"].append(float(min_passive_adjusted))
    debug_state["attacker_raw_pvalues"].append(float(min_attacker_raw))
    debug_state["attacker_adjusted_pvalues"].append(float(min_attacker_adjusted))

    if len(debug_state["records"]) >= debug_state["max_records"]:
        return

    debug_state["records"].append({
        "sample_index": int(sample_idx),
        "predicted_label": int(label),
        "active_pvalue": float(active_pvalue),
        "combined_pvalue": float(combined_pvalue),
        "min_passive_raw_pvalue": float(min_passive_raw),
        "min_passive_adjusted_pvalue": float(min_passive_adjusted),
        "min_attacker_raw_pvalue": float(min_attacker_raw),
        "min_attacker_adjusted_pvalue": float(min_attacker_adjusted),
        "active_gate_pass": bool(active_gate_pass),
        "combined_gate_pass": bool(combined_gate_pass),
        "passive_gate_pass": bool(passive_gate_pass),
        "joint_flagged": bool(joint_flagged),
        "significant_passives": [int(p) for p in sorted(significant_passives)],
        "significant_attacker_passives": significant_attacker_passives,
        "passive_raw_pvalues": {str(k): float(v) for k, v in passive_raw_pvalues.items()},
        "passive_adjusted_pvalues": {str(k): float(v) for k, v in passive_adjusted_pvalues.items()},
    })


def finalize_joint_pvalue_debug_state(debug_state):
    if debug_state is None:
        return None

    samples = max(int(debug_state.get("samples", 0)), 1)
    return {
        "variant_name": debug_state.get("variant_name"),
        "detector_mode": debug_state.get("detector_mode"),
        "passive_multiplicity": debug_state.get("passive_multiplicity"),
        "requested_detector_mode": debug_state.get("requested_detector_mode"),
        "requested_passive_multiplicity": debug_state.get("requested_passive_multiplicity"),
        "multiplicity_selection": debug_state.get("multiplicity_selection"),
        "alpha_active": debug_state.get("alpha_active"),
        "alpha_family": debug_state.get("alpha_family"),
        "samples": int(debug_state.get("samples", 0)),
        "active_gate_pass": int(debug_state.get("active_gate_pass", 0)),
        "combined_gate_pass": int(debug_state.get("combined_gate_pass", 0)),
        "passive_gate_pass": int(debug_state.get("passive_gate_pass", 0)),
        "joint_flagged": int(debug_state.get("joint_flagged", 0)),
        "attacker_significant_samples": int(debug_state.get("attacker_significant_samples", 0)),
        "attacker_joint_flagged_samples": int(debug_state.get("attacker_joint_flagged_samples", 0)),
        "active_gate_rate": float(debug_state.get("active_gate_pass", 0)) / samples,
        "combined_gate_rate": float(debug_state.get("combined_gate_pass", 0)) / samples,
        "passive_gate_rate": float(debug_state.get("passive_gate_pass", 0)) / samples,
        "joint_flagged_rate": float(debug_state.get("joint_flagged", 0)) / samples,
        "attacker_significant_rate": float(debug_state.get("attacker_significant_samples", 0)) / samples,
        "attacker_joint_flagged_rate": float(debug_state.get("attacker_joint_flagged_samples", 0)) / samples,
        "pred_label_hist": debug_state.get("pred_label_hist", {}),
        "significant_passive_hist": debug_state.get("significant_passive_hist", {}),
        "significant_party_hist": debug_state.get("significant_party_hist", {}),
        "pvalue_summary": {
            "active_pvalue": _debug_summarize_float_list(debug_state.get("active_pvalues", [])),
            "combined_pvalue": _debug_summarize_float_list(debug_state.get("combined_pvalues", [])),
            "min_passive_raw_pvalue": _debug_summarize_float_list(debug_state.get("min_passive_raw_pvalues", [])),
            "min_passive_adjusted_pvalue": _debug_summarize_float_list(debug_state.get("min_passive_adjusted_pvalues", [])),
            "attacker_raw_pvalue": _debug_summarize_float_list(debug_state.get("attacker_raw_pvalues", [])),
            "attacker_adjusted_pvalue": _debug_summarize_float_list(debug_state.get("attacker_adjusted_pvalues", [])),
        },
        "records_saved": len(debug_state.get("records", [])),
        "sample_records": debug_state.get("records", []),
    }


def _joint_pvalue_how_many_data_over_threshold(
    preded_shapley_dict,
    static_class_dict,
    pred_c,
    args,
    detector_context,
    debug_state=None,
):
    if detector_context is None:
        raise ValueError("MC p-value detectors require detector_context with reference score distributions")

    num_samples = len(pred_c)
    runtime_selection = resolve_detector_runtime(args, detector_context)
    detector_mode = runtime_selection["effective_detector_mode"]
    active_party = int(args.active_party)
    passive_party_list = [p for p in range(args.P) if p != active_party]
    attacker_list = list(getattr(args, "attacker_list", []))
    alpha_active = _resolve_alpha_active(args)
    alpha_family = _resolve_alpha_family(args)
    passive_multiplicity = runtime_selection["effective_passive_multiplicity"]
    class_party_stats = detector_context.get("class_party_stats", {})

    flagged_passive_dict = [set() for _ in range(num_samples)]
    attacker_exceed_counts = {p: 0 for p in attacker_list}
    participant_exceed_in_conflict = {p: 0 for p in range(args.P)}
    conflict_sample_count = 0

    for sample_idx in range(num_samples):
        label = pred_c[sample_idx].item() if isinstance(pred_c[sample_idx], torch.Tensor) else int(pred_c[sample_idx])
        party_stats = class_party_stats.get(label, {})
        active_stats = party_stats.get(active_party)
        if active_stats is None:
            continue

        active_phi = float(preded_shapley_dict[active_party][sample_idx].detach().cpu().item())
        active_lower_score = (float(active_stats["median"]) - active_phi) / max(float(active_stats["w_l"]), 1e-8)
        active_pvalue = empirical_upper_tail_pvalue(active_lower_score, active_stats["z_minus_reference"])

        passive_raw_pvalues = {}
        passive_adjusted_pvalues = {}
        for participant in passive_party_list:
            stats = party_stats.get(participant)
            if stats is None:
                continue
            passive_phi = float(preded_shapley_dict[participant][sample_idx].detach().cpu().item())
            upper_score = (passive_phi - float(stats["median"])) / max(float(stats["w_u"]), 1e-8)
            passive_raw_pvalues[participant] = empirical_upper_tail_pvalue(upper_score, stats["z_plus_reference"])

        passive_adjusted_pvalues = _adjust_passive_pvalues(passive_raw_pvalues, passive_multiplicity)

        significant_passives = {
            participant
            for participant, pvalue in passive_adjusted_pvalues.items()
            if pvalue <= alpha_family
        }
        active_gate_pass = active_pvalue <= alpha_active
        passive_gate_pass = len(significant_passives) > 0
        min_passive_adjusted_pvalue = min(
            (float(pvalue) for pvalue in passive_adjusted_pvalues.values()),
            default=1.0,
        )
        if detector_mode == "joint_fisher":
            combined_pvalue = combine_two_pvalues_fisher(active_pvalue, min_passive_adjusted_pvalue)
            combined_gate_pass = combined_pvalue <= alpha_family
            joint_flagged = passive_gate_pass and combined_gate_pass
        elif detector_mode == "passive_pvalue":
            combined_pvalue = min_passive_adjusted_pvalue
            combined_gate_pass = passive_gate_pass
            joint_flagged = passive_gate_pass
        else:
            combined_pvalue = active_pvalue
            combined_gate_pass = active_gate_pass
            joint_flagged = active_gate_pass and passive_gate_pass
        for participant in significant_passives:
            if participant in attacker_exceed_counts:
                attacker_exceed_counts[participant] += 1

        _append_joint_pvalue_debug_record(
            debug_state=debug_state,
            sample_idx=sample_idx,
            label=label,
            active_pvalue=active_pvalue,
            passive_raw_pvalues=passive_raw_pvalues,
            passive_adjusted_pvalues=passive_adjusted_pvalues,
            significant_passives=significant_passives,
            attacker_list=attacker_list,
            active_gate_pass=active_gate_pass,
            combined_pvalue=combined_pvalue,
            combined_gate_pass=combined_gate_pass,
            passive_gate_pass=passive_gate_pass,
            joint_flagged=joint_flagged,
        )

        if not joint_flagged:
            continue

        flagged_passive_dict[sample_idx] = set(significant_passives)
        conflict_sample_count += 1
        for participant in significant_passives:
            participant_exceed_in_conflict[participant] += 1

    return (
        flagged_passive_dict,
        conflict_sample_count,
        attacker_exceed_counts,
        participant_exceed_in_conflict,
    )


def _max_statistic_how_many_data_over_threshold(
    preded_shapley_dict,
    static_class_dict,
    pred_c,
    args,
    detector_context,
    debug_state=None,
):
    if detector_context is None:
        raise ValueError("maxT detectors require detector_context with aligned reference scores")
    detector_context = ensure_max_stat_reference(detector_context, args)

    num_samples = len(pred_c)
    runtime_selection = resolve_detector_runtime(args, detector_context)
    detector_mode = runtime_selection["effective_detector_mode"]
    active_party = int(args.active_party)
    passive_party_list = [p for p in range(args.P) if p != active_party]
    attacker_list = [int(p) for p in getattr(args, "attacker_list", [])]
    alpha_family = _resolve_alpha_family(args)
    class_party_stats = detector_context.get("class_party_stats", {})
    max_stat_reference = detector_context.get("max_stat_reference", {})

    flagged_passive_dict = [set() for _ in range(num_samples)]
    attacker_exceed_counts = {p: 0 for p in attacker_list}
    participant_exceed_in_conflict = {p: 0 for p in range(args.P)}
    conflict_sample_count = 0

    for sample_idx in range(num_samples):
        label_value = pred_c[sample_idx]
        label = int(label_value.item()) if isinstance(label_value, torch.Tensor) else int(label_value)
        party_stats = class_party_stats.get(label, {})
        max_ref_stats = max_stat_reference.get(label, {})
        active_stats = party_stats.get(active_party)
        if active_stats is None:
            continue

        active_phi = float(preded_shapley_dict[active_party][sample_idx].detach().cpu().item())
        active_score = max(
            0.0,
            (float(active_stats["median"]) - active_phi) / max(float(active_stats["w_l"]), 1e-8),
        )
        active_pvalue = empirical_upper_tail_pvalue(
            active_score,
            active_stats["z_minus_reference"],
        )

        reference_key = (
            "joint_max_reference" if detector_mode == "joint_maxT"
            else "passive_max_reference"
        )
        family_reference = max_ref_stats.get(reference_key, torch.empty(0))
        passive_raw_pvalues = {}
        passive_adjusted_pvalues = {}
        for participant in passive_party_list:
            stats = party_stats.get(participant)
            if stats is None:
                continue
            passive_phi = float(preded_shapley_dict[participant][sample_idx].detach().cpu().item())
            passive_score = max(
                0.0,
                (passive_phi - float(stats["median"])) / max(float(stats["w_u"]), 1e-8),
            )
            test_score = passive_score + active_score if detector_mode == "joint_maxT" else passive_score
            passive_raw_pvalues[participant] = empirical_upper_tail_pvalue(
                passive_score,
                stats["z_plus_reference"],
            )
            passive_adjusted_pvalues[participant] = empirical_upper_tail_pvalue(
                test_score,
                family_reference,
            )

        significant_passives = {
            participant
            for participant, pvalue in passive_adjusted_pvalues.items()
            if float(pvalue) <= alpha_family
        }
        passive_gate_pass = bool(significant_passives)
        combined_pvalue = min(passive_adjusted_pvalues.values(), default=1.0)
        active_gate_pass = active_pvalue <= _resolve_alpha_active(args)
        joint_flagged = passive_gate_pass

        for participant in significant_passives:
            if participant in attacker_exceed_counts:
                attacker_exceed_counts[participant] += 1

        _append_joint_pvalue_debug_record(
            debug_state=debug_state,
            sample_idx=sample_idx,
            label=label,
            active_pvalue=active_pvalue,
            passive_raw_pvalues=passive_raw_pvalues,
            passive_adjusted_pvalues=passive_adjusted_pvalues,
            significant_passives=significant_passives,
            attacker_list=attacker_list,
            active_gate_pass=active_gate_pass,
            combined_pvalue=combined_pvalue,
            combined_gate_pass=passive_gate_pass,
            passive_gate_pass=passive_gate_pass,
            joint_flagged=joint_flagged,
        )

        if not joint_flagged:
            continue
        flagged_passive_dict[sample_idx] = set(significant_passives)
        conflict_sample_count += 1
        for participant in significant_passives:
            participant_exceed_in_conflict[participant] += 1

    return (
        flagged_passive_dict,
        conflict_sample_count,
        attacker_exceed_counts,
        participant_exceed_in_conflict,
    )

@torch.no_grad()
def _legacy_do_shapley(model, vec, y_in, args):
            
            
    shapley_outer_dict = {outer_key: {} for outer_key in range(args.num_class)}        
    returned_shapley_outer_dict = {outer_key: {} for outer_key in range(args.num_class)}
    class_count_into_for_number_list = [0 for _ in range(args.num_class)]
    count_number_list = [0 for _ in range(args.num_class)]
    vec_base = vec.detach().clone()                    
    num_combinations = 2**args.P
    
    for i in range(args.num_class):
                                                    
        with torch.inference_mode(mode=True):
            model.eval()
            for p in range(args.P+1):
                combinations = []
                combinations.extend(list(itertools.combinations(list(range(args.P)),p)))
                for combination in combinations:
                                        
                    vec_clone = vec_base.clone()
                                                           
                    indices = (torch.arange(args.bottomModel_output_dim * args.P) // args.bottomModel_output_dim)
                    combination_tensor = torch.tensor(combination, dtype=indices.dtype, device=indices.device)
                                     
                    mask = torch.isin(indices, combination_tensor).view(1, -1)                
                    mask = mask.expand(vec.size(0), -1)              
                    vec_clone[mask] = 0
                    
                    label_mask = (y_in == i)
                    pred = model.top(vec_clone[label_mask])
                    softmax = nn.Softmax(dim=1)
                    pred_softmax = softmax(pred)
                    log_pred_softmax = pred_softmax[:,i]
                    
                    count_number_list[i]+= log_pred_softmax.shape[0]
                                                                        
                                                                                                
                    
                                   
                    
                                                          
                    
                    if class_count_into_for_number_list[i]==0:     
                        shapley_inner_key = list(range(args.P))+["Prob"]          
                        shapley_outer_dict[i] = {key: [1] for key in shapley_inner_key if key != "Prob"}            
                        
                                                                    
                        shapley_outer_dict[i]["Prob"] = [torch.empty(0, device=vec.device)] * num_combinations

                        pred_base = model.top(vec_base[label_mask])
                        pred_softmax_base = softmax(pred_base)
                        log_pred_softmax_base = pred_softmax_base[:, i]
                        shapley_outer_dict[i]["Prob"][0] = log_pred_softmax_base         
                        
                    else:
                        if len(shapley_outer_dict[i][0]) < num_combinations:                
                            for participant in range(args.P):
                                if participant in combination:
                                    shapley_outer_dict[i][participant].append(0)
                                else:
                                    shapley_outer_dict[i][participant].append(1)
                                    
                            row_number= class_count_into_for_number_list[i]%num_combinations
                            
                            shapley_outer_dict[i]["Prob"][row_number] = torch.cat(
                                (shapley_outer_dict[i]["Prob"][row_number], log_pred_softmax), dim=0
                            )
                            
                                                                                    
                                                                                                 
                            
                                                                                                                                    
                        else:
                                                                                      
                                                   
                            for m in range(len(shapley_outer_dict[i][0])):
                                count = 0
                                for part in range(args.P):
                                    if (part in combination) != (shapley_outer_dict[i][part][m]):
                                                                                                                  
                                        count+=1
                                if count == args.P:
                                                                                                 
                                                                                            
                                    row_number= class_count_into_for_number_list[i]%num_combinations
                                                                                            
                                                                                                           
                                    '''
                                    shapley_outer_dict[i]["Prob"][row_number] = torch.cat(
                                        (shapley_outer_dict[i]["Prob"][row_number], log_pred_softmax), dim=0
                                    )
                                    '''                             
                                    zero_tensor = torch.zeros_like(log_pred_softmax)
                            
                                    shapley_outer_dict[i]["Prob"][row_number] = torch.cat(
                                        (shapley_outer_dict[i]["Prob"][row_number], zero_tensor), dim=0
                                    )
                                    
                                                                                                       
                                                                                                      
                                                                                                                                             
                                                         
                                               
                                                          
                                                       
                                                                                                                 
                                                             
                    class_count_into_for_number_list[i]+=1
                                   
        
        returned_shapley_inner_key = list(range(args.P))
        returned_shapley_outer_dict[i] = {key: torch.empty(0, device=vec.device) for key in returned_shapley_inner_key}
        for m in range(len(shapley_outer_dict[i][0])):
            shapley_outer_dict[i]["Prob"][m] = shapley_outer_dict[i]["Prob"][m].cpu()
        shapley_dataframe = pd.DataFrame.from_dict(shapley_outer_dict[i])
                                  
        list_each_participant_shapley_in_this_batch = calculate_each_participant_shap_in_one_batch(shapley_dataframe,args)
        for p in range(args.P):
                                                      
                                                                   
            returned_shapley_outer_dict[i][p] = torch.cat(
                (returned_shapley_outer_dict[i][p], list_each_participant_shapley_in_this_batch[p].to(args.device)), dim=0)
                                                                          
        
    model.train()
    return returned_shapley_outer_dict

@torch.no_grad()
def do_shapley(model, vec, y_in, args):
    y_device = y_in.to(device=vec.device, dtype=torch.long) if torch.is_tensor(y_in) \
        else torch.as_tensor(y_in, device=vec.device, dtype=torch.long)
    returned_shapley_outer_dict = {outer_key: {} for outer_key in range(args.num_class)}

    for class_idx in range(args.num_class):
        label_mask = (y_device == class_idx)
        returned_shapley_outer_dict[class_idx] = {
            participant: torch.empty(0, dtype=vec.dtype, device=vec.device)
            for participant in range(args.P)
        }
        if not torch.any(label_mask):
            continue

        class_values = _class_value_tensor(model, vec, args, class_idx)[:, label_mask]
        class_shapley = _apply_exact_shapley_transform(class_values, args)
        for participant in range(args.P):
            returned_shapley_outer_dict[class_idx][participant] = class_shapley[participant]

    return returned_shapley_outer_dict

def _legacy_do_every_class_for_every_sample_shapley(model, vec, args):
       
         
               
                                              
       
            
            
    shapley_outer_dict = {outer_key: {} for outer_key in range(args.num_class)}        
    returned_shapley_outer_dict = {outer_key: {} for outer_key in range(args.num_class)}
    class_count_into_for_number_list = [0 for _ in range(args.num_class)]
    count_number_list = [0 for _ in range(args.num_class)]
    vec_base = vec.detach().clone()                    
    num_combinations = 2**args.P
    
    for i in range(args.num_class):
                                                    
        with torch.inference_mode(mode=True):
            model.eval()
            for p in range(args.P+1):
                combinations = []
                combinations.extend(list(itertools.combinations(list(range(args.P)),p)))
                for combination in combinations:
                                        
                    vec_clone = vec_base.clone()
                                                           
                    indices = (torch.arange(args.bottomModel_output_dim * args.P) // args.bottomModel_output_dim)
                    combination_tensor = torch.tensor(combination, dtype=indices.dtype, device=indices.device)
                                     
                    mask = torch.isin(indices, combination_tensor).view(1, -1)                
                    mask = mask.expand(vec.size(0), -1)              
                    vec_clone[mask] = 0
                    
                                              
                    pred = model.top(vec_clone)
                    softmax = nn.Softmax(dim=1)
                    pred_softmax = softmax(pred)
                    log_pred_softmax = pred_softmax[:,i]
                    
                    count_number_list[i]+= log_pred_softmax.shape[0]
                                                                        
                                                                                                
                    
                                   
                    
                                                          
                    
                    if class_count_into_for_number_list[i]==0:     
                        shapley_inner_key = list(range(args.P))+["Prob"]          
                        shapley_outer_dict[i] = {key: [1] for key in shapley_inner_key if key != "Prob"}            
                        
                                                                    
                        shapley_outer_dict[i]["Prob"] = [torch.empty(0, device=vec.device)] * num_combinations

                        pred_base = model.top(vec_base)
                        pred_softmax_base = softmax(pred_base)
                        log_pred_softmax_base = pred_softmax_base[:, i]
                        shapley_outer_dict[i]["Prob"][0] = log_pred_softmax_base         
                        
                    else:
                        if len(shapley_outer_dict[i][0]) < num_combinations:                
                            for participant in range(args.P):
                                if participant in combination:
                                    shapley_outer_dict[i][participant].append(0)
                                else:
                                    shapley_outer_dict[i][participant].append(1)
                                    
                            row_number= class_count_into_for_number_list[i]%num_combinations
                            shapley_outer_dict[i]["Prob"][row_number] = torch.cat(
                                (shapley_outer_dict[i]["Prob"][row_number], log_pred_softmax), dim=0
                            )
                                                                                    
                                                                                                 
                            
                                                                                                                                    
                        else:
                                                                                      
                                                   
                            for m in range(len(shapley_outer_dict[i][0])):
                                count = 0
                                for part in range(args.P):
                                    if (part in combination) != (shapley_outer_dict[i][part][m]):
                                                                                                                  
                                        count+=1
                                if count == args.P:
                                                                                                 
                                                                                            
                                    row_number= class_count_into_for_number_list[i]%num_combinations
                                                                                            
                                                                                                           
                                    shapley_outer_dict[i]["Prob"][row_number] = torch.cat(
                                        (shapley_outer_dict[i]["Prob"][row_number], log_pred_softmax), dim=0
                        )
                                                                                                       
                                                                                                      
                                                                                                                                             
                                                         
                                               
                                                          
                                                       
                                                                                                                 
                                                             
                    class_count_into_for_number_list[i]+=1
                                   
        
        returned_shapley_inner_key = list(range(args.P))
        returned_shapley_outer_dict[i] = {key: torch.empty(0, device=vec.device) for key in returned_shapley_inner_key}
        for m in range(len(shapley_outer_dict[i][0])):
            shapley_outer_dict[i]["Prob"][m] = shapley_outer_dict[i]["Prob"][m].cpu()
        shapley_dataframe = pd.DataFrame.from_dict(shapley_outer_dict[i])
                                  
        list_each_participant_shapley_in_this_batch = calculate_each_participant_shap_in_one_batch(shapley_dataframe,args)
        for p in range(args.P):
                                                      
                                                                   
            returned_shapley_outer_dict[i][p] = torch.cat(
                (returned_shapley_outer_dict[i][p], list_each_participant_shapley_in_this_batch[p].to(args.device)), dim=0)
                                                                          
    return returned_shapley_outer_dict

def factorial(n):
    if n == 0:
        return 1
    else:
        return n*factorial(n-1)


@torch.no_grad()
def do_every_class_for_every_sample_shapley(model, vec, args):
    returned_shapley_outer_dict = {outer_key: {} for outer_key in range(args.num_class)}

    for class_idx in range(args.num_class):
        class_values = _class_value_tensor(model, vec, args, class_idx)
        class_shapley = _apply_exact_shapley_transform(class_values, args)
        returned_shapley_outer_dict[class_idx] = {
            participant: class_shapley[participant]
            for participant in range(args.P)
        }

    return returned_shapley_outer_dict

                                                                            
                                                                              
                                                   
                                   
                  
               
                                                             
                                                                  
                                                                   
                                                                                             
                                                                                               
            
                                                                                       
                                                                                      
                                                                        
                                                                                         
                                                                                           
                                                                         
            
                                                                               
                                                       
                                                                                                               
            
                                   
                                                                                                          
                                                                                  
                                  
                                  
                                  
                                                                             
                                                                            
                                                                 
                                     
                                               
                                                                    
                                                                                                     
                                                                                               
                                 
                                                      
                                                                                                                             
                    
                                
                                                                                                        
                       
                                  
                                                                                                     
                                                       
                              
    
                               
                                                                                             
                     
            
                                                        

                   

import pandas as pd
import numpy as np
import torch
from math import factorial
from typing import List, Union

TensorLike = Union[torch.Tensor, np.ndarray, float]

def calculate_each_participant_shap_in_one_batch(
        shapley_dataframe: pd.DataFrame,
        args,
        normalize: str | None = None,
        eps: float = 1e-12
    ):
       
                                     
    
              
              
                                    
                                               
                    
                             
                                    
                                          
                                                      
               
                    
       
                                          
    first_vec = shapley_dataframe["Prob"].iloc[0]
    if isinstance(first_vec, torch.Tensor):
        zero_vec = torch.zeros_like(first_vec, dtype=torch.float64)
    elif isinstance(first_vec, np.ndarray):
        zero_vec = np.zeros_like(first_vec, dtype=np.float64)
    else:                                 
        zero_vec = 0.0

    shap_values: List[TensorLike] = [
        zero_vec.clone() if isinstance(zero_vec, torch.Tensor)
        else (zero_vec.copy() if isinstance(zero_vec, np.ndarray) else 0.0)
        for _ in range(args.P)
    ]

                                                
    for participant in shapley_dataframe.columns:
        if participant == "Prob":
            continue

        df_in  = shapley_dataframe[shapley_dataframe[participant] == 1].reset_index(drop=True)
        df_out = shapley_dataframe[shapley_dataframe[participant] == 0].reset_index(drop=True)

        df_in  = df_in .drop(participant, axis=1).copy()
        df_out = df_out.drop(participant, axis=1).copy()
        df_in ["WithACC"]    = df_in .pop("Prob")
        df_out["WithoutACC"] = df_out.pop("Prob")

        other_cols = list(df_in.columns); other_cols.remove("WithACC")
        sheet = pd.merge(df_in, df_out, on=other_cols)

        n = args.P
        for _, row in sheet.iterrows():
            s = (row[other_cols] == 1).sum() + 1
            weight = factorial(s-1) * factorial(n-s) / factorial(n)
            contrib = row["WithACC"] - row["WithoutACC"]
            shap_values[int(participant)] += weight * contrib

                                                  
    if normalize == "proportion":
                                
        stacked = torch.stack(shap_values) if isinstance(shap_values[0], torch.Tensor) \
                  else np.stack(shap_values, axis=0)

                            
        min_val = stacked.min(dim=0).values if isinstance(stacked, torch.Tensor) else stacked.min(axis=0)
        shift   = (-min_val).clamp(min=0) + eps if isinstance(stacked, torch.Tensor) \
                  else np.clip(-min_val, a_min=0, a_max=None) + eps
        shifted = stacked + shift                                  

                    
        denom = shifted.sum(dim=0) if isinstance(shifted, torch.Tensor) else shifted.sum(axis=0)
        proportion = shifted / denom                               

        shap_values = [v for v in proportion]                 

    return shap_values

''' P-Shapley values
import torch
import numpy as np
import pandas as pd
from math import factorial
from typing import List

# Mish activation.
def mish(x):
    return x * torch.tanh(torch.nn.functional.softplus(x))

def calculate_each_participant_shap_in_one_batch(
        shapley_dataframe: pd.DataFrame,
        args,
        normalize: str | None = None,
        eps: float = 1e-12
    ):
    """
    Compute batch P-Shapley values with the Mish transform.

    Parameters
    ----------
    shapley_dataframe : pd.DataFrame
        'Prob' contains tensor, ndarray, or float values.
    args : Namespace
        args.P is the number of participants.
    normalize : {"proportion", None}
        - None: raw Shapley values.
        - "proportion": normalized Shapley values.
    eps : float
        eps is a small positive constant.
    """
    # ---------- (0)  ----------
    first_vec = shapley_dataframe["Prob"].iloc[0]
    if isinstance(first_vec, torch.Tensor):
        zero_vec = torch.zeros_like(first_vec, dtype=torch.float64)
    elif isinstance(first_vec, np.ndarray):
        zero_vec = np.zeros_like(first_vec, dtype=np.float64)
    else:
        zero_vec = 0.0

    shap_values: List = [
        zero_vec.clone() if isinstance(zero_vec, torch.Tensor)
        else (zero_vec.copy() if isinstance(zero_vec, np.ndarray) else 0.0)
        for _ in range(args.P)
    ]

    # ---------- (1)  Shapley ----------
    for participant in shapley_dataframe.columns:
        if participant == "Prob":
            continue

        df_in  = shapley_dataframe[shapley_dataframe[participant] == 1].reset_index(drop=True)
        df_out = shapley_dataframe[shapley_dataframe[participant] == 0].reset_index(drop=True)

        df_in  = df_in.drop(participant, axis=1).copy()
        df_out = df_out.drop(participant, axis=1).copy()

        # Apply Mish activation to tensor-valued probabilities.
        if isinstance(first_vec, torch.Tensor):
            df_in["WithACC"] = df_in.pop("Prob").apply(lambda x: mish(x))
            df_out["WithoutACC"] = df_out.pop("Prob").apply(lambda x: mish(x))
        else:
            df_in["WithACC"] = df_in.pop("Prob")
            df_out["WithoutACC"] = df_out.pop("Prob")


        other_cols = list(df_in.columns); other_cols.remove("WithACC")
        sheet = pd.merge(df_in, df_out, on=other_cols)

        n = args.P
        for _, row in sheet.iterrows():
            s = (row[other_cols] == 1).sum() + 1
            weight = factorial(s-1) * factorial(n-s) / factorial(n)
            contrib = row["WithACC"] - row["WithoutACC"]
            shap_values[int(participant)] += weight * contrib

    # ---------- (2) proportion ----------
    if normalize == "proportion":
        stacked = torch.stack(shap_values) if isinstance(shap_values[0], torch.Tensor) \
                  else np.stack(shap_values, axis=0)

        min_val = stacked.min(dim=0).values if isinstance(stacked, torch.Tensor) else stacked.min(axis=0)
        shift   = (-min_val).clamp(min=0) + eps if isinstance(stacked, torch.Tensor) \
                  else np.clip(-min_val, a_min=0, a_max=None) + eps
        shifted = stacked + shift

        denom = shifted.sum(dim=0) if isinstance(shifted, torch.Tensor) else shifted.sum(axis=0)
        proportion = shifted / denom

        shap_values = [v for v in proportion]

    return shap_values
'''                                                                                   


def calculateAndDraw_distribution_of_shapley_value(all_shapley_outer_dict, args, tag=0, draw=False, id_in_class=None, steal_id_in_class=None, variant_label=None):
    static_class_dict = {outer_key: {} for outer_key in range(args.num_class)}
    static_participant_key = list(range(args.P))
    run_suffix = get_run_suffix(args)
    plot_dir = get_output_subdir(args, "shap_plot_dir", os.path.join("plots", "shapley"))
    variant_suffix = f"_{_safe_tag_value(variant_label)}" if variant_label else ""
    pooled_records = None
    if _resolve_reference_conditioning(args) == "pooled":
        pooled_records = {}
        for participant in range(args.P):
            pooled_values = (
                _reference_values(
                    all_shapley_outer_dict, 0, participant, args
                ).detach().cpu().numpy()
            )
            pooled_records[participant] = _build_shap_threshold_record(
                pooled_values, args, 0, participant
            )
                     

    for i in range(args.num_class):
        static_class_dict[i] = {key: {} for key in static_participant_key}
        
        can_draw_steal_split = (
            draw and
            _resolve_reference_conditioning(args) == "class" and
            tag == 0 and
            i == args.label and
            id_in_class is not None and
            steal_id_in_class is not None
        )
        if can_draw_steal_split:
            steal_index_in_class = [id_ in steal_id_in_class for id_ in id_in_class]
            steal_mask = torch.tensor(steal_index_in_class, dtype=torch.bool)
            non_steal_mask = ~steal_mask
        
        for j in range(args.P):
            values = (
                _reference_values(all_shapley_outer_dict, i, j, args)
                .detach().cpu().numpy()
            )
            stats = (
                dict(pooled_records[j])
                if pooled_records is not None
                else _build_shap_threshold_record(values, args, i, j)
            )
            static_class_dict[i][j] = stats
            median_value = stats["median"]
            q1_value = stats["q1"]
            q3_value = stats["q3"]
            up_threshold = stats["up_threshold"]
            down_threshold = stats["down_threshold"]
            
            if draw:
                plt.figure(figsize=(10, 6))
                sns.histplot(values, bins=50, kde=True, color='skyblue')
                
                                                             
                plt.axvline(median_value, color='blue', linestyle='--', label=f'Median: {median_value:.4f}')
                plt.axvline(down_threshold, color='green', linestyle='-.', label=f'Down Threshold: {down_threshold:.4f}')
                plt.axvline(up_threshold, color='green', linestyle='-.', label=f'Up Threshold: {up_threshold:.4f}')
                                                                                                                                             
                                                                                                                                             
                                                                                                    
                                                                                                   
                
                plt.title(f'Shapley Value Distribution (Class {i}, P {j})')
                plt.xlabel('Value')
                plt.ylabel('Frequency')
                plt.legend()
                if tag == 0:
                    filename = os.path.join(plot_dir, f'train_class_{i}_P_{j}_distribution{variant_suffix}_{run_suffix}.png')
                elif tag == 1:
                    filename = os.path.join(plot_dir, f'test_class_{i}_P_{j}_distribution{variant_suffix}_{run_suffix}.png')
                else:
                    filename = os.path.join(plot_dir, f'poisoned_class_{i}_P_{j}_distribution{variant_suffix}_{run_suffix}.png')
                plt.savefig(filename)
                plt.close()
                
                if can_draw_steal_split:
                    steal_values = all_shapley_outer_dict[i][j][steal_mask].cpu().numpy()
                    non_steal_values = all_shapley_outer_dict[i][j][non_steal_mask].cpu().numpy()
                    
                    plt.figure(figsize=(10, 6))
                    sns.histplot(steal_values, bins=50, kde=True, color='red', label='Poisoned')
                    sns.histplot(non_steal_values, bins=50, kde=True, color='blue', label='Clean')
                    plt.title(f'Steal vs Non-Steal Samples - Class {i} P {j}')
                    plt.xlabel('Value')
                    plt.ylabel('Frequency')
                    plt.legend()
                    plt.savefig(os.path.join(plot_dir, f'class_{i}_P_{j}_steal_vs_non_steal{variant_suffix}_{run_suffix}.png'))
                    plt.close()
    if tag == 0:
        return static_class_dict
    else:
        return 0

def cal_shapley_distribution(counter_dict, args):
       
                                           
                            
                       
                                 
                                                         

         
                                                                                 
                   
                      
                                    
                                                            
       
    attacker_list = args.attacker_list
    total_participants = args.P
    standard = args.num_class - 1        
    counter_np = {p: counter_dict[p].cpu().numpy() for p in range(total_participants)}
    num_samples = len(next(iter(counter_np.values())))
    
    for p in range(total_participants):
        mask = (counter_np[p] == standard)
        indices = np.where(mask)[0]                      
        num_detected = len(indices)
        perc = round(num_detected / num_samples * 100, 2)
                                                                    
        
        if num_detected == 0:
            continue
        
        overall_counts = defaultdict(int)
        normal_counts = defaultdict(int)
        other_attacker_counts = defaultdict(int)
        
        for idx in indices:
            for other_p in range(total_participants):
                if other_p == p:
                    continue
                cnt_val = int(counter_np[other_p][idx])
                cnt_val = max(0, min(cnt_val, standard))
                overall_counts[cnt_val] += 1
                if other_p in attacker_list:
                    other_attacker_counts[cnt_val] += 1
                else:
                    normal_counts[cnt_val] += 1
        
        total_normal = total_participants - len(attacker_list)
        total_other_attacker = max(len(attacker_list) - 1, 0)
                                           
        
        x_vals = list(range(standard + 1))
        overall_arr = np.array([overall_counts[v] for v in x_vals])
        normal_arr = np.array([normal_counts[v] for v in x_vals])
        attacker_arr = np.array([other_attacker_counts[v] for v in x_vals])
        
        plt.figure(figsize=(10, 6))
        plt.bar(x_vals, attacker_arr, color='red', label='Attacker')
        plt.bar(x_vals, normal_arr, bottom=attacker_arr, color='blue', label='Normal participant')
        plt.xlabel('The setting Shapley Value ')
        plt.ylabel('Nmmber of participants')
        plt.title(f'The Distribution when participant {p} over the Shapley Value threshold')
        plt.legend()
        misc_dir = get_output_subdir(args, "misc_plot_dir", os.path.join("plots", "misc"))
        plt.savefig(os.path.join(misc_dir, f'participant_{p}_{get_run_suffix(args)}.png'))
        plt.close()
        
                          
                                                                                       
                                                                                     
                                                                                               
                                                   
                                                                                  
                                                                              
                                          
                                                                                            
                   
                                            
                                     

def _legacy_do_predicted_class_for_every_sample_shapley(model, vec, args):
       
                              
               
                                                                                      
       
    returned_preded_shapley_key = list(range(args.P))
    returned_preded_shapley_dict = {key: torch.empty(0, device=vec.device) for key in returned_preded_shapley_key}
             
    vec_base = vec.detach().clone()
    
                                   
    with torch.inference_mode():
        model.eval()
        base_pred = model.top(vec_base)
        softmax = nn.Softmax(dim=1)
        base_softmax = softmax(base_pred)
                                   
        predicted_class = base_softmax.argmax(dim=1)                        
    
    num_combinations = 2**args.P
                                                
    shapley_dict = {key: [] for key in list(range(args.P)) + ["Prob"]}
    
                                                                   
    base_prob = base_softmax[torch.arange(vec.size(0)), predicted_class].cpu()
    shapley_dict["Prob"].append(base_prob)
    for participant in range(args.P):
        shapley_dict[participant].append(1)               
    
                             
    for p in range(1, args.P+1):                    
        for combination in itertools.combinations(range(args.P), p):
            vec_clone = vec_base.clone()
                                                     
            indices = (torch.arange(args.bottomModel_output_dim * args.P, device=vec.device) //
                       args.bottomModel_output_dim)
            combination_tensor = torch.tensor(combination, dtype=indices.dtype, device=indices.device)
            mask = torch.isin(indices, combination_tensor).view(1, -1)
            mask = mask.expand(vec.size(0), -1)
            vec_clone[mask] = 0
            
            with torch.inference_mode():
                pred = model.top(vec_clone)
                pred_softmax = softmax(pred)
                                    
            sample_indices = torch.arange(vec.size(0), device=vec.device)
            prob_values = pred_softmax[sample_indices, predicted_class].cpu()
            shapley_dict["Prob"].append(prob_values)
            
                                                                 
            for participant in range(args.P):
                flag = 0 if participant in combination else 1
                shapley_dict[participant].append(flag)
    
                                                   
    shapley_dataframe = pd.DataFrame(shapley_dict)
    list_each_participant_shapley = calculate_each_participant_shap_in_one_batch(shapley_dataframe, args)
    for p in range(args.P):
                                                  
                                                               
        returned_preded_shapley_dict[p] = torch.cat(
            (returned_preded_shapley_dict[p], list_each_participant_shapley[p].to(args.device)), dim=0)
                                                                          
    return returned_preded_shapley_dict


@torch.no_grad()
def do_predicted_class_for_every_sample_shapley(model, vec, args):
    if _resolve_dual_value_union(args):
        dual = do_predicted_class_dual_value_shapley(model, vec, args)
        result = dict(dual["predicted_probability"])
        result["_dual_logit_margin"] = dual["logit_margin"]
        result["_dual_predicted_class"] = dual["predicted_class"]
        return result

    cache = _get_exact_shapley_cache(args, vec.device)
    full_subset_index = cache["full_subset_index"]

    if _resolve_shapley_value_function(args) == "predicted_probability":
        values = _collect_subset_probabilities(model, vec, args)
        predicted_class = values[full_subset_index].argmax(dim=1)
        gather_index = predicted_class.view(1, -1, 1).expand(values.size(0), -1, 1)
        target_values = values.gather(2, gather_index).squeeze(2)
    else:
        logits = _collect_subset_logits(model, vec, args)
        predicted_class = logits[full_subset_index].argmax(dim=1)
        gather_index = predicted_class.view(1, -1, 1).expand(logits.size(0), -1, 1)
        target_logits = logits.gather(2, gather_index).squeeze(2)
        top2_values, top2_indices = _collect_subset_top2_logits(model, vec, args)
        target_expanded = predicted_class.view(1, -1).expand(logits.size(0), -1)
        best_other = torch.where(
            top2_indices[:, :, 0].eq(target_expanded),
            top2_values[:, :, 1],
            top2_values[:, :, 0],
        )
        target_values = target_logits - best_other

    shapley_tensor = _apply_exact_shapley_transform(target_values, args)

    return {
        participant: shapley_tensor[participant]
        for participant in range(args.P)
    }


@torch.no_grad()
def do_predicted_class_dual_value_shapley(model, vec, args):
                                                                                  
    cache = _get_exact_shapley_cache(args, vec.device)
    full_subset_index = cache["full_subset_index"]
    logits = _collect_subset_logits(model, vec, args)
    probabilities = torch.softmax(logits, dim=2)
    predicted_class = logits[full_subset_index].argmax(dim=1)
    gather_index = predicted_class.view(1, -1, 1).expand(
        logits.size(0), -1, 1
    )

    probability_values = probabilities.gather(
        2, gather_index
    ).squeeze(2)
    target_logits = logits.gather(2, gather_index).squeeze(2)
    top2 = logits.topk(k=2, dim=2)
    target_expanded = predicted_class.view(1, -1).expand(
        logits.size(0), -1
    )
    best_other = torch.where(
        top2.indices[:, :, 0].eq(target_expanded),
        top2.values[:, :, 1],
        top2.values[:, :, 0],
    )
    margin_values = target_logits - best_other

    probability_shapley = _apply_exact_shapley_transform(
        probability_values, args
    )
    margin_shapley = _apply_exact_shapley_transform(
        margin_values, args
    )
    return {
        "predicted_probability": {
            participant: probability_shapley[participant]
            for participant in range(args.P)
        },
        "logit_margin": {
            participant: margin_shapley[participant]
            for participant in range(args.P)
        },
        "predicted_class": predicted_class,
    }


@torch.no_grad()
def do_dual_value_shapley(model, vec, y_in, args):
                                                                                        
    y_device = (
        y_in.to(device=vec.device, dtype=torch.long)
        if torch.is_tensor(y_in)
        else torch.as_tensor(y_in, device=vec.device, dtype=torch.long)
    )
    cache = _get_exact_shapley_cache(args, vec.device)
    full_subset_index = cache["full_subset_index"]
    logits = _collect_subset_logits(model, vec, args)
    probabilities = torch.softmax(logits, dim=2)
    top2 = logits.topk(k=2, dim=2)

    references = {
        value_function: {
            class_idx: {
                participant: torch.empty(
                    0, dtype=vec.dtype, device=vec.device
                )
                for participant in range(args.P)
            }
            for class_idx in range(args.num_class)
        }
        for value_function in ("predicted_probability", "logit_margin")
    }
    for class_idx in range(args.num_class):
        label_mask = y_device.eq(class_idx)
        if not torch.any(label_mask):
            continue
        probability_values = probabilities[:, label_mask, class_idx]
        target_logits = logits[:, label_mask, class_idx]
        best_other = torch.where(
            top2.indices[:, label_mask, 0].eq(class_idx),
            top2.values[:, label_mask, 1],
            top2.values[:, label_mask, 0],
        )
        margin_values = target_logits - best_other
        probability_shapley = _apply_exact_shapley_transform(
            probability_values, args
        )
        margin_shapley = _apply_exact_shapley_transform(
            margin_values, args
        )
        for participant in range(args.P):
            references["predicted_probability"][class_idx][participant] = (
                probability_shapley[participant]
            )
            references["logit_margin"][class_idx][participant] = (
                margin_shapley[participant]
            )

    predicted_class = logits[full_subset_index].argmax(dim=1)
    gather_index = predicted_class.view(1, -1, 1).expand(
        logits.size(0), -1, 1
    )
    predicted_probability_values = probabilities.gather(
        2, gather_index
    ).squeeze(2)
    predicted_target_logits = logits.gather(2, gather_index).squeeze(2)
    predicted_expanded = predicted_class.view(1, -1).expand(
        logits.size(0), -1
    )
    predicted_best_other = torch.where(
        top2.indices[:, :, 0].eq(predicted_expanded),
        top2.values[:, :, 1],
        top2.values[:, :, 0],
    )
    predicted_margin_values = predicted_target_logits - predicted_best_other
    predicted_probability_shapley = _apply_exact_shapley_transform(
        predicted_probability_values, args
    )
    predicted_margin_shapley = _apply_exact_shapley_transform(
        predicted_margin_values, args
    )
    predicted = {
        "predicted_probability": {
            participant: predicted_probability_shapley[participant]
            for participant in range(args.P)
        },
        "logit_margin": {
            participant: predicted_margin_shapley[participant]
            for participant in range(args.P)
        },
    }
    return {
        "references": references,
        "predicted": predicted,
        "predicted_class": predicted_class,
    }


def _legacy_how_many_data_over_threshold(preded_shapley_dict, static_class_dict, pred_c, args):
       
                     
       
                                                              
                                                                   
                                                                
                                                                          
       
    active_party = args.active_party
    num_samples = len(pred_c)
    passive_party_list = [p for p in range(args.P) if p != active_party]
    attacker_list = args.attacker_list

    flagged_passive_dict = [set() for _ in range(num_samples)]
    conflict_sample_count = 0
    attacker_exceed_counts = {p: 0 for p in attacker_list}
    participant_exceed_in_conflict = {p: 0 for p in range(args.P)}

    for i in range(num_samples):
        label = pred_c[i].item() if isinstance(pred_c[i], torch.Tensor) else int(pred_c[i])
        sample_status = {}

        for p in range(args.P):
            shap_val = preded_shapley_dict[p][i]
            thresholds = static_class_dict[label][p]
            up_threshold = thresholds['up_threshold']
            down_threshold = thresholds['down_threshold']

            if shap_val > up_threshold:
                sample_status[p] = 'exceed'
                if p in attacker_list:
                    attacker_exceed_counts[p] += 1
            elif shap_val < down_threshold:
                sample_status[p] = 'below'
            else:
                sample_status[p] = 'within'

                                                  
        if sample_status[active_party] == 'below':
            for p in passive_party_list:
                if sample_status[p] == 'exceed':
                    flagged_passive_dict[i].add(p)
                    participant_exceed_in_conflict[p] += 1
            if len(flagged_passive_dict[i]) > 0:
                conflict_sample_count += 1

    return (
        flagged_passive_dict,
        conflict_sample_count,
        attacker_exceed_counts,
        participant_exceed_in_conflict
    )


def how_many_data_over_threshold(preded_shapley_dict, static_class_dict, pred_c, args, detector_context=None, debug_state=None):
       
                                 
                             
                        
                                                                                            
                     
                                                                                       
                                                                    
                     
                                                                                        
                                                                                                       
                       
                                                                                  
                                                                                   
                          
                                                                                          
                     
                                                                                    
                   
                                                                                              
       
    runtime_selection = resolve_detector_runtime(args, detector_context)
    effective_detector_mode = runtime_selection["effective_detector_mode"]

    if effective_detector_mode in {"passive_maxT", "joint_maxT"}:
        return _max_statistic_how_many_data_over_threshold(
            preded_shapley_dict,
            static_class_dict,
            pred_c,
            args,
            detector_context,
            debug_state=debug_state,
        )

    if effective_detector_mode in {"joint_pvalue", "joint_fisher", "passive_pvalue"}:
        return _joint_pvalue_how_many_data_over_threshold(
            preded_shapley_dict,
            static_class_dict,
            pred_c,
            args,
            detector_context,
            debug_state=debug_state,
        )

    device = next(iter(preded_shapley_dict.values())).device
    num_samples = len(pred_c)
    active_party = int(args.active_party)
    passive_party_list = [p for p in range(args.P) if p != active_party]
    attacker_list = list(getattr(args, "attacker_list", []))
    conflict_agg_mode = _resolve_conflict_agg_mode(args)
    conflict_score_threshold = _resolve_conflict_score_threshold(args)

    if num_samples == 0:
        return [set() for _ in range(0)], 0, {p: 0 for p in attacker_list}, {p: 0 for p in range(args.P)}

    shap_tensor = torch.stack([preded_shapley_dict[p] for p in range(args.P)], dim=1)
    pred_labels = pred_c.to(device=device, dtype=torch.long) if torch.is_tensor(pred_c) else torch.as_tensor(pred_c, device=device, dtype=torch.long)

    threshold_tables = _get_threshold_tables(static_class_dict, args, device)
    up_thresholds = threshold_tables["up"][pred_labels]
    down_thresholds = threshold_tables["down"][pred_labels]

    exceed_mask = shap_tensor > up_thresholds
    below_mask = shap_tensor < down_thresholds

    flagged_passive_dict = [set() for _ in range(num_samples)]
    attacker_exceed_counts = {p: 0 for p in attacker_list}
    participant_exceed_in_conflict = {p: 0 for p in range(args.P)}

    if attacker_list:
        attacker_idx = torch.as_tensor(attacker_list, device=device, dtype=torch.long)
        attacker_counts = exceed_mask[:, attacker_idx].sum(dim=0).tolist()
        for idx, participant in enumerate(attacker_list):
            attacker_exceed_counts[participant] = int(attacker_counts[idx])

    if not passive_party_list:
        return flagged_passive_dict, 0, attacker_exceed_counts, participant_exceed_in_conflict

    passive_idx = torch.as_tensor(passive_party_list, device=device, dtype=torch.long)
    passive_exceed = exceed_mask[:, passive_idx]
    active_below = below_mask[:, active_party]
    if effective_detector_mode == "passive_threshold":
        passive_selected = passive_exceed
        conflict_rows = passive_selected.any(dim=1)
    elif conflict_agg_mode == "legacy_any":
        passive_selected = passive_exceed & active_below.unsqueeze(1)
        conflict_rows = passive_selected.any(dim=1)
    else:
        threshold_span = (up_thresholds - down_thresholds).abs().clamp_min(1e-8)
        passive_scores = (
            (shap_tensor[:, passive_idx] - up_thresholds[:, passive_idx]) / threshold_span[:, passive_idx]
        ).clamp_min(0.0)
        passive_selected = (passive_scores >= conflict_score_threshold) & active_below.unsqueeze(1)
        conflict_rows = passive_selected.any(dim=1)

    conflict_sample_count = int(conflict_rows.sum().item())

    passive_conflict_counts = passive_selected.sum(dim=0).tolist()
    for idx, participant in enumerate(passive_party_list):
        participant_exceed_in_conflict[participant] = int(passive_conflict_counts[idx])

    conflict_indices = torch.nonzero(conflict_rows, as_tuple=False).flatten().tolist()
    if conflict_indices:
        passive_conflict_matrix = passive_selected[conflict_indices]
        for row_offset, sample_idx in enumerate(conflict_indices):
            flagged_local = torch.nonzero(passive_conflict_matrix[row_offset], as_tuple=False).flatten().tolist()
            flagged_passive_dict[sample_idx] = {passive_party_list[pos] for pos in flagged_local}

    return flagged_passive_dict, conflict_sample_count, attacker_exceed_counts, participant_exceed_in_conflict
    
def detect_how_much_sample_shapley_s0_in_P(all_shapley_outer_dict, args, tag=0):
       
        
                 
                         
                            
                                   
       
    counter_dict = {key: torch.empty(0, device=args.device) for key in list(range(args.P))}
    for j in range(args.P):
        tensor_list=[]
        for i in range(args.num_class):
            if tag != 0:
                                                                
                tensor_list.append(all_shapley_outer_dict[i][j])
                                 
                            
                       

        if tag != 0: 
                                         
            masks = [tensor < 0 for tensor in tensor_list]
            '''
            # Count negative Shapley values for this sample batch.
            '''             
            negative_counts = sum(masks)
            counter_dict[j] = torch.cat((counter_dict[j],negative_counts), dim=0)
                                         
                          
                                                   
                                                                                                   
                                       
    if tag ==3:
        return counter_dict
    else:
        cal_shapley_distribution(counter_dict,args)
        return 0

'''

'''           
