                       
   
            

                        
                                                            
                           
                             
                                                              
                                          
                             
                                   
                                                      
                                                             
                                                               

                
                                
                                                                       
                                                  
                                                                     

            
                                                                                         
   

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import time
import itertools
import os
import copy
import random
from datetime import datetime
import matplotlib.pyplot as plt

                        
import train_model_structure as tms                                                
import defense_model_structure as dms                                         
import Attack                                                              
import Defense                                                     
from reference_cleaning import (
    ashman_removal_masks,
    single_target_top_d_removal_masks,
    FUSED_MODES, fused_removal_masks, fused_oracle_diagnostics, certified_exclusion_masks,
)
from reference_threshold_rules import calibrated_relative_rule, load_critical_table
from reference_purity import (
    purity_gated_removal_masks, purity_calibration_exclusion_masks,
)
import data                                                                       
from train_augmentation import augment_training_batch, validate_train_augmentation
from dualgate_utils import compute_cos_robust_stats
from ntl_lmae_defense import NTLLMAEDefense

import json, time, os

LEGACY_FULL_PROTOCOL = "legacy_full"
SHARED_BASE_PROTOCOL = "shared_base"
LEGACY_TOP_MODEL_ARCH = "legacy"
UBD_BN_TOP_MODEL_ARCH = "ubd_bn"
TOP_MODEL_ARCH_CHOICES = (LEGACY_TOP_MODEL_ARCH, UBD_BN_TOP_MODEL_ARCH)
TRAINING_COUPLED_DEFENSES = set()
SHARED_BASE_POSTHOC_DEFENSES = {"VFLIP", "XDM_DU", "NTL_LMAE"}
COPUR_TRAIN_SOURCE_CHOICES = ("oracle_clean", "clean_val", "no_oracle")
CHECKPOINT_SAVE_POLICY_CHOICES = ("all", "base_and_training_coupled")
DEFAULT_CHECKPOINT_SAVE_POLICY = "base_and_training_coupled"
NEWEST_CHECKPOINT_METHODS = {"NONE"}
BADVFL_IMPLEMENTATION_VERSION = "pair_selection_v6_oracle_label_source"
TECB_IMPLEMENTATION_VERSION = "tecb_cbp_tga_loss_v2"
CLASS_WEIGHT_MODE_CHOICES = ("none", "balanced")
ORACLE_VILLIAN_TRIGGER_SOURCE = "oracle_villian"
ORACLE_ATTACK_DELTA_TRIGGER_SOURCE = "oracle_attack_delta"


                                                           
                
                                                           
def _now():
                                                              
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()

def _save_json(path, data):
                                           
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def _append_jsonl(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")

def _set_global_seed(seed):
                                                            
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)

def _resolve_party_roles(args):
                                                                                    
    num_party = int(args.P)
    num_attacker = int(args.AN)
    if num_party < 2:
        raise ValueError("VFL requires at least two parties")
    if num_attacker < 1 or num_attacker >= num_party:
        raise ValueError(f"Invalid attacker count AN={num_attacker} for P={num_party}")

    location = str(args.AL)
    if location == "F":
        attacker_list = list(range(num_attacker))
    elif location == "L":
        attacker_list = list(range(num_party - num_attacker, num_party))
    elif location == "C":
        first = int((num_party - num_attacker) / 2)
        attacker_list = list(range(first, first + num_attacker))
    else:
        rng = np.random.default_rng(int(getattr(args, "seed", 42)))
        attacker_list = sorted(
            int(p) for p in rng.choice(num_party, size=num_attacker, replace=False).tolist()
        )

    attacker_set = set(attacker_list)
    start = (max(attacker_list) + 1) % num_party
    active_party = next(
        ((start + offset) % num_party for offset in range(num_party)
         if ((start + offset) % num_party) not in attacker_set),
        None,
    )
    if active_party is None:
        raise ValueError("Could not resolve a non-attacker active party")

    passive_party = [p for p in range(num_party) if p != active_party]
    return attacker_list, int(active_party), passive_party

def _attach_party_roles(args):
    existing_attackers = getattr(args, "attacker_list", None)
    existing_active = getattr(args, "active_party", None)
    if existing_attackers is not None and existing_active is not None:
        attacker_list = [int(p) for p in existing_attackers]
        active_party = int(existing_active)
        passive_party = [
            int(p) for p in getattr(args, "passive_party", range(int(args.P)))
            if int(p) != active_party
        ]
    else:
        attacker_list, active_party, passive_party = _resolve_party_roles(args)

    args.attacker_list = attacker_list
    args.active_party = active_party
    args.passive_party = passive_party
    return attacker_list, active_party, passive_party


def _make_attack_component(attack_method, args, aux_x, aux_y):
    if attack_method == "None":
        return None
    if attack_method == "TIFS":
        return Attack.TIFS_attack(args)
    if attack_method == "VILLIAN":
        return Attack.VILLIAN_attack(args)
    if attack_method == "TECB":
        return Attack.TECB_attack(args)
    if attack_method == "BadVFL":
        component = Attack.BadVFL_attack(args)
        component.set_auxiliary_data(aux_x, aux_y)
        return component
    raise ValueError(f"Unsupported attack method {attack_method!r}")


def _select_attack_samples(attack_component, trn_x, trn_y, args):
    if attack_component is None:
        if int(args.start_poison_epoch) < int(args.epochs):
            raise ValueError("AM=None must skip the poisoning phase for every training epoch")
        return None, torch.empty(0, dtype=torch.long)
    return attack_component.steal_samples(trn_x, trn_y, args)


def _top_model_training_input(model, embeddings, args):
                                                                                     
    drop_probability = float(getattr(args, "party_dropout_p", 0.0))
    if drop_probability == 0.0 or not model.training:
        return embeddings
    return tms.apply_party_dropout(
        embeddings,
        num_parties=int(args.P),
        embedding_dim=int(args.bottomModel_output_dim),
        active_party=int(args.active_party),
        drop_probability=drop_probability,
        mode=getattr(args, "party_dropout_mode", "independent"),
        training=True,
    )

def _resolve_output_root(output_root):
    repo_root = os.path.dirname(os.path.abspath(__file__))
    resolved = output_root or os.path.join(repo_root, "experiments", "results", "outputs")
    if not os.path.isabs(resolved):
        resolved = os.path.join(repo_root, resolved)
    return os.path.abspath(resolved)

def _resolve_checkpoint_root(checkpoint_root):
    repo_root = os.path.dirname(os.path.abspath(__file__))
    resolved = checkpoint_root or os.path.join(repo_root, "experiments", "checkpoint")
    if not os.path.isabs(resolved):
        resolved = os.path.join(repo_root, resolved)
    return os.path.abspath(resolved)

def _resolve_protocol(args):
    protocol = getattr(args, "protocol", None) or SHARED_BASE_PROTOCOL
    if protocol not in {LEGACY_FULL_PROTOCOL, SHARED_BASE_PROTOCOL}:
        raise ValueError(f"Unsupported protocol {protocol!r}")
    return protocol

def _resolve_top_model_arch(args):
    arch = getattr(args, "top_model_arch", None) or LEGACY_TOP_MODEL_ARCH
    if arch not in TOP_MODEL_ARCH_CHOICES:
        raise ValueError(f"Unsupported top_model_arch {arch!r}")
    return arch

def _is_training_coupled_defense(defense_method):
    return str(defense_method) in TRAINING_COUPLED_DEFENSES

def _is_shared_base_posthoc_defense(defense_method):
    return str(defense_method) in SHARED_BASE_POSTHOC_DEFENSES

def _resolve_checkpoint_save_policy(args):
    policy = getattr(args, "checkpoint_save_policy", DEFAULT_CHECKPOINT_SAVE_POLICY) or DEFAULT_CHECKPOINT_SAVE_POLICY
    if policy not in CHECKPOINT_SAVE_POLICY_CHOICES:
        raise ValueError(
            f"Unsupported checkpoint_save_policy={policy!r}. "
            f"Expected one of {CHECKPOINT_SAVE_POLICY_CHOICES}."
        )
    return policy

def _should_save_run_checkpoint(args):
    policy = _resolve_checkpoint_save_policy(args)
    if policy == "all":
        return True
    if bool(getattr(args, "train_time_shapley_repair", False)):
        return True
    if policy == "base_and_training_coupled":
        return getattr(args, "DM", None) == "NONE" or _is_training_coupled_defense(getattr(args, "DM", None))
    return True

def _should_run_legacy_full_pipeline(args):
    if bool(getattr(args, "train_time_shapley_repair", False)):
        return True
    if _resolve_protocol(args) == LEGACY_FULL_PROTOCOL:
        return True
    if args.DM == "NONE":
        return True
    if _is_training_coupled_defense(args.DM):
        return True
    if not _is_shared_base_posthoc_defense(args.DM):
        return True
    return False

def _attach_output_dirs(args, output_dir):
    args.output_dir = output_dir
    args.timing_dir = os.path.join(output_dir, "timings")
    args.threshold_dir = os.path.join(output_dir, "thresholds")
    args.metric_dir = os.path.join(output_dir, "metrics")
    args.artifact_dir = os.path.join(output_dir, "artifacts")
    args.checkpoint_root = _resolve_checkpoint_root(getattr(args, "checkpoint_root", None))
    args.checkpoint_dir = os.path.join(args.checkpoint_root, getattr(args, "run_name", os.path.basename(output_dir)))
    args.plot_root_dir = os.path.join(output_dir, "plots")
    args.shap_plot_dir = os.path.join(args.plot_root_dir, "shapley")
    args.exceed_plot_dir = os.path.join(args.plot_root_dir, "exceed")
    args.cos_plot_dir = os.path.join(args.plot_root_dir, "cos")
    args.misc_plot_dir = os.path.join(args.plot_root_dir, "misc")
    args.compare_plot_dir = os.path.join(args.plot_root_dir, "compare")

    for path in [
        args.output_dir,
        args.timing_dir,
        args.threshold_dir,
        args.metric_dir,
        args.artifact_dir,
        args.plot_root_dir,
        args.shap_plot_dir,
        args.exceed_plot_dir,
        args.cos_plot_dir,
        args.misc_plot_dir,
        args.compare_plot_dir,
    ]:
        os.makedirs(path, exist_ok=True)

def _prepare_output_dirs(args):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_suffix = Defense.get_run_suffix(args)
    run_name = f"{timestamp}_{run_suffix}"
    output_root = _resolve_output_root(getattr(args, "output_root", None))
    output_dir = os.path.join(output_root, run_name)

    args.run_timestamp = timestamp
    args.run_suffix = run_suffix
    args.run_name = run_name
    _attach_output_dirs(args, output_dir)

def _attach_existing_output_dirs(args, output_dir):
    args.output_dir = os.path.abspath(output_dir)
    if getattr(args, "run_suffix", None) is None:
        args.run_suffix = Defense.get_run_suffix(args)
    if getattr(args, "run_name", None) is None:
        args.run_name = os.path.basename(args.output_dir)
    _attach_output_dirs(args, args.output_dir)

def _runtime_tracker():
    return {
        "batch_compute_s": 0.0,
        "attack_setup_s": 0.0,
        "defense_s": 0.0,
        "shapley_s": 0.0,
        "offline_defense_s": 0.0,
        "threshold_compute_s": 0.0,
        "artifact_post_s": 0.0,
        "checkpoint_io_s": 0.0,
        "samples": 0,
    }

def _runtime_add(tracker, key, elapsed):
    tracker[key] = tracker.get(key, 0.0) + float(elapsed)

def _runtime_payload(tracker, phase):
    samples = int(tracker.get("samples", 0))
    sample_denom = max(samples, 1)
    compute_total = (
        float(tracker.get("batch_compute_s", 0.0)) +
        float(tracker.get("attack_setup_s", 0.0)) +
        float(tracker.get("offline_defense_s", 0.0)) +
        float(tracker.get("threshold_compute_s", 0.0))
    )
    wall_total = compute_total + float(tracker.get("artifact_post_s", 0.0)) + float(tracker.get("checkpoint_io_s", 0.0))
    defense_total = float(tracker.get("defense_s", 0.0)) + float(tracker.get("offline_defense_s", 0.0))
    payload = {
        "format_version": 2,
        "phase": phase,
        "samples": samples,
        "wall_total_s": wall_total,
        "compute_total_s": compute_total,
        "notes": {
            "batch_compute_s_is_primary": True,
            "defense_s_and_shapley_s_are_markers_inside_batch_compute_when_present": True,
        },
        "breakdown_s": {
            "batch_compute_s": float(tracker.get("batch_compute_s", 0.0)),
            "attack_setup_s": float(tracker.get("attack_setup_s", 0.0)),
            "defense_s": float(tracker.get("defense_s", 0.0)),
            "shapley_s": float(tracker.get("shapley_s", 0.0)),
            "offline_defense_s": float(tracker.get("offline_defense_s", 0.0)),
            "threshold_compute_s": float(tracker.get("threshold_compute_s", 0.0)),
            "artifact_post_s": float(tracker.get("artifact_post_s", 0.0)),
            "checkpoint_io_s": float(tracker.get("checkpoint_io_s", 0.0)),
        },
        "per_sample_ms": {
            "wall_total": (wall_total / sample_denom) * 1000.0,
            "compute_total": (compute_total / sample_denom) * 1000.0,
            "defense_total": (defense_total / sample_denom) * 1000.0,
            "shapley_total": (float(tracker.get("shapley_s", 0.0)) / sample_denom) * 1000.0,
        },
                                                                                  
        "total_model_s": compute_total,
        "total_mae_s": defense_total,
        "total_shapley_s": float(tracker.get("shapley_s", 0.0)),
        "avg_model_ms_per_sample": (compute_total / sample_denom) * 1000.0,
        "avg_mae_ms_per_sample": (defense_total / sample_denom) * 1000.0,
        "avg_shapley_ms_per_sample": (float(tracker.get("shapley_s", 0.0)) / sample_denom) * 1000.0,
    }
    return payload

def _state_dict_to_cpu(module):
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}

def _serialize_checkpoint_value(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value).cpu()
    if isinstance(value, dict):
        return {key: _serialize_checkpoint_value(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_checkpoint_value(val) for val in value]
    if isinstance(value, np.generic):
        return value.item()
    return value

def _move_checkpoint_value_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_checkpoint_value_to_device(val, device) for key, val in value.items()}
    if isinstance(value, list):
        return [_move_checkpoint_value_to_device(val, device) for val in value]
    return value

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

def _summarize_badvfl_payload(payload):
    if not isinstance(payload, dict):
        return None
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
            summary[key] = _serialize_checkpoint_value(value)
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
    for key, count_key in [("poison_ids", "poison_id_count"), ("source_ids", "source_id_count")]:
        value = payload.get(key)
        if value is not None:
            summary[count_key] = len(value)
            summary[f"{key}_head"] = [int(v) for v in list(value[:10])]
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

def _summarize_tecb_payload(payload):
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
    delta_summary = {}
    for attacker, delta in delta_dict.items():
        delta_summary[str(int(attacker))] = _tensor_stat_summary(delta)

    params = payload.get("tecb_params") or {}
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
        "tecb_params": _serialize_checkpoint_value(params),
    }

def _attach_tecb_payload_to_args(args, payload):
    if getattr(args, "AM", None) != "TECB" or not isinstance(payload, dict):
        return
    summary = _summarize_tecb_payload(payload)
    if summary is None:
        return
    if payload.get("target_class") is not None:
        args.tecb_target_class = int(payload["target_class"])
    args.tecb_known_target_id_count = int(summary.get("known_target_id_count", 0))
    args.tecb_delta_parties = summary.get("delta_parties", [])
    args.tecb_payload_summary = summary

def _attach_badvfl_payload_to_args(args, payload):
    if getattr(args, "AM", None) != "BadVFL" or not isinstance(payload, dict):
        return
    if payload.get("source_class") is not None:
        args.badvfl_source_class = int(payload["source_class"])
    source_classes = payload.get("source_classes")
    if source_classes is not None:
        args.badvfl_source_classes = _normalize_int_list(source_classes)
    elif payload.get("source_class") is not None:
        args.badvfl_source_classes = [int(payload["source_class"])]
    if payload.get("target_class") is not None:
        args.badvfl_target_class = int(payload["target_class"])
    if payload.get("requested_target_class") is not None:
        args.badvfl_requested_target_class = int(payload["requested_target_class"])
    if payload.get("label_source") is not None:
        args.badvfl_label_source = payload["label_source"]
    if payload.get("lia_accuracy") is not None:
        args.badvfl_lia_accuracy = float(payload["lia_accuracy"])
    poison_ids = payload.get("poison_ids")
    if poison_ids is not None:
        args.badvfl_poison_id_count = len(poison_ids)
    args.badvfl_payload_summary = _summarize_badvfl_payload(payload)

def _attach_attack_payload_to_args(args, payload):
    _attach_badvfl_payload_to_args(args, payload)
    _attach_tecb_payload_to_args(args, payload)

def _to_cpu_long_tensor(value):
    if torch.is_tensor(value):
        return value.detach().to(device="cpu", dtype=torch.long)
    return torch.as_tensor(value, dtype=torch.long, device="cpu")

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

def _target_for_indexed_assignment(target_tensor, num_indices):
    count = int(num_indices)
    if count <= 0:
        return target_tensor
    if target_tensor.ndim == 1:
        return target_tensor.unsqueeze(0).expand(count, -1)
    if target_tensor.ndim == 2:
        if int(target_tensor.size(0)) == count:
            return target_tensor
        return target_tensor[:1].expand(count, -1)
    return target_tensor.reshape(1, -1).expand(count, -1)

def _resolve_latent_oracle_source(args, source_attr, default_source):
    source = str(getattr(args, source_attr, default_source) or default_source).lower()
    aliases = {
        "oracle": ORACLE_VILLIAN_TRIGGER_SOURCE,
        "oracle_villain": ORACLE_VILLIAN_TRIGGER_SOURCE,
        "attack_delta": ORACLE_ATTACK_DELTA_TRIGGER_SOURCE,
        "oracle_delta": ORACLE_ATTACK_DELTA_TRIGGER_SOURCE,
        "oracle_embedding_delta": ORACLE_ATTACK_DELTA_TRIGGER_SOURCE,
        "embedding_delta": ORACLE_ATTACK_DELTA_TRIGGER_SOURCE,
    }
    return aliases.get(source, source)

def _build_villian_oracle_trigger(args, input_dim, attacker_target_vec_dict, attacker_list,
                                  source_attr, default_source, log_prefix):
    if getattr(args, "AM", None) != "VILLIAN":
        return None
    source = _resolve_latent_oracle_source(args, source_attr, default_source)
    if source != ORACLE_VILLIAN_TRIGGER_SOURCE:
        return None

    per_party = int(getattr(args, "bottomModel_output_dim", 0) or 0)
    parties = int(getattr(args, "P", 0) or 0)
    if per_party <= 0 or parties <= 0:
        print(f"[{log_prefix}][Warn] cannot build oracle VILLAIN trigger because party dimensions are unavailable.")
        return None

    trigger = torch.zeros(int(input_dim), dtype=torch.float32)
    used_parties = []
    payload = attacker_target_vec_dict or {}
    for attacker in attacker_list or []:
        attacker = int(attacker)
        target = payload.get(attacker)
        if target is None:
            target = payload.get(str(attacker))
        if target is None:
            continue
        tensor = target.detach().float().cpu().flatten() if torch.is_tensor(target) else torch.as_tensor(target, dtype=torch.float32).flatten()
        start = attacker * per_party
        end = min(start + per_party, int(input_dim))
        if start < 0 or start >= int(input_dim) or end <= start:
            continue
        length = min(end - start, int(tensor.numel()))
        if length <= 0:
            continue
        trigger[start:start + length] = tensor[:length]
        used_parties.append(attacker)

    if not used_parties:
        print(f"[{log_prefix}][Warn] oracle_villian requested but attacker_target_vec_dict has no usable trigger vectors.")
        return None
    print(f"[{log_prefix}] built oracle VILLAIN trigger from attacker parties={used_parties}")
    return trigger

def _needs_oracle_attack_delta_collection(args):
    if getattr(args, "DM", None) == "UBD":
        return _resolve_latent_oracle_source(args, "ubd_trigger_source", "lcc") == ORACLE_ATTACK_DELTA_TRIGGER_SOURCE
    if getattr(args, "DM", None) in {"BTI_DBF", "BTI_DBF_P"}:
        return _resolve_latent_oracle_source(args, "bti_trigger_source", "generator") == ORACLE_ATTACK_DELTA_TRIGGER_SOURCE
    return False

def _record_oracle_attack_delta(state, clean_vec, attacked_vec, poison_mask):
    if clean_vec is None or attacked_vec is None or poison_mask is None:
        return
    mask = poison_mask.to(device=attacked_vec.device, dtype=torch.bool)
    if mask.numel() != int(attacked_vec.size(0)) or not mask.any():
        return
    delta = (attacked_vec[mask] - clean_vec[mask]).detach().cpu()
    if delta.numel() == 0:
        return
    if state.get("oracle_attack_delta_sum") is None:
        state["oracle_attack_delta_sum"] = torch.zeros(delta.size(1), dtype=torch.float32)
        state["oracle_attack_delta_abs_sum"] = torch.zeros(delta.size(1), dtype=torch.float32)
    state["oracle_attack_delta_sum"] += delta.float().sum(dim=0)
    state["oracle_attack_delta_abs_sum"] += delta.float().abs().sum(dim=0)
    state["oracle_attack_delta_count"] = int(state.get("oracle_attack_delta_count", 0)) + int(delta.size(0))
    state["oracle_attack_delta_batches"] = int(state.get("oracle_attack_delta_batches", 0)) + 1

def _build_oracle_attack_delta_trigger(args, input_dim, state, log_prefix):
    count = int((state or {}).get("oracle_attack_delta_count", 0))
    delta_sum = None if state is None else state.get("oracle_attack_delta_sum")
    if count <= 0 or delta_sum is None:
        print(f"[{log_prefix}][Warn] oracle_attack_delta requested but no poisoned replay deltas were collected.")
        return None

    trigger = (delta_sum.float() / float(count)).contiguous()
    if int(trigger.numel()) != int(input_dim):
        print(
            f"[{log_prefix}][Warn] oracle_attack_delta dim={int(trigger.numel())} "
            f"does not match input_dim={int(input_dim)}."
        )
        return None

    abs_sum = state.get("oracle_attack_delta_abs_sum")
    mean_abs = float((abs_sum.float() / float(count)).mean().item()) if torch.is_tensor(abs_sum) else float(trigger.abs().mean().item())
    payload = {
        "source": ORACLE_ATTACK_DELTA_TRIGGER_SOURCE,
        "attack": getattr(args, "AM", None),
        "defense": getattr(args, "DM", None),
        "samples": count,
        "batches": int(state.get("oracle_attack_delta_batches", 0)),
        "input_dim": int(input_dim),
        "l2": float(trigger.norm(p=2).item()),
        "mean": float(trigger.mean().item()),
        "mean_abs": mean_abs,
        "max_abs": float(trigger.abs().max().item()),
    }
    artifact_path = os.path.join(
        args.artifact_dir,
        f"oracle_attack_delta_{str(getattr(args, 'DM', 'defense')).lower()}_{Defense.get_run_suffix(args)}.json",
    )
    _save_json(artifact_path, payload)
    state["oracle_attack_delta_artifact_path"] = artifact_path
    print(
        f"[{log_prefix}] built oracle_attack_delta | samples={count} | "
        f"l2={payload['l2']:.4f} | mean_abs={payload['mean_abs']:.6f} | artifact={artifact_path}"
    )
    return trigger

def _build_defense_oracle_trigger(args, input_dim, attacker_target_vec_dict, attacker_list,
                                  state, source_attr, default_source, log_prefix):
    source = _resolve_latent_oracle_source(args, source_attr, default_source)
    if source == ORACLE_VILLIAN_TRIGGER_SOURCE:
        return _build_villian_oracle_trigger(
            args,
            input_dim,
            attacker_target_vec_dict,
            attacker_list,
            source_attr=source_attr,
            default_source=default_source,
            log_prefix=log_prefix,
        )
    if source == ORACLE_ATTACK_DELTA_TRIGGER_SOURCE:
        return _build_oracle_attack_delta_trigger(args, input_dim, state, log_prefix)
    return None

def _build_ubd_oracle_trigger(args, input_dim, attacker_target_vec_dict, attacker_list, state=None):
    return _build_defense_oracle_trigger(
        args,
        input_dim,
        attacker_target_vec_dict,
        attacker_list,
        state,
        source_attr="ubd_trigger_source",
        default_source="lcc",
        log_prefix="UBD",
    )

def _build_bti_oracle_trigger(args, input_dim, attacker_target_vec_dict, attacker_list, state=None):
    return _build_defense_oracle_trigger(
        args,
        input_dim,
        attacker_target_vec_dict,
        attacker_list,
        state,
        source_attr="bti_trigger_source",
        default_source="generator",
        log_prefix="BTI",
    )

def _build_ubd_villian_oracle_trigger(args, input_dim, attacker_target_vec_dict, attacker_list):
    return _build_villian_oracle_trigger(
        args,
        input_dim,
        attacker_target_vec_dict,
        attacker_list,
        source_attr="ubd_trigger_source",
        default_source="lcc",
        log_prefix="UBD",
    )

def _build_bti_villian_oracle_trigger(args, input_dim, attacker_target_vec_dict, attacker_list):
    return _build_villian_oracle_trigger(
        args,
        input_dim,
        attacker_target_vec_dict,
        attacker_list,
        source_attr="bti_trigger_source",
        default_source="generator",
        log_prefix="BTI",
    )

def _compute_batch_condition_indices(id_in, y_in, steal_id_cpu, target_label):
    id_cpu = _to_cpu_long_tensor(id_in)
    poison_mask = torch.isin(id_cpu, steal_id_cpu)

    if torch.is_tensor(y_in):
        label_mask = y_in.detach()
        if label_mask.device.type != "cpu":
            label_mask = label_mask.cpu()
        label_mask = label_mask.to(dtype=torch.long).eq(int(target_label))
    else:
        label_mask = torch.as_tensor(y_in, dtype=torch.long).eq(int(target_label))

    return (
        torch.nonzero(poison_mask, as_tuple=False).flatten(),
        torch.nonzero(label_mask, as_tuple=False).flatten(),
        poison_mask,
    )


def _resolve_posthoc_condition_target_label(args):
                                                                                 
    target_label = getattr(args, "badvfl_target_class", None)
    if target_label is None:
        target_label = getattr(args, "tecb_target_class", None)
    if target_label is None:
        target_label = getattr(args, "label", 0)
    return int(target_label)

def _offset_local_indices(indices, batch_index, batch_size):
    if indices.numel() == 0:
        return []
    offset = int(batch_index) * int(batch_size)
    return (indices.to(dtype=torch.long) + offset).tolist()

def _load_json_if_exists(path):
    if path is None:
        return None
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _save_dataset_audit_if_available(args):
    audit_getter = getattr(data, "get_last_dataset_audit", None)
    audit = audit_getter() if callable(audit_getter) else None
    if not audit:
        args.dataset_audit_path = None
        return None
    path = os.path.join(args.artifact_dir, f"dataset_audit_{args.D}_{Defense.get_run_suffix(args)}.json")
    _save_json(path, audit)
    args.dataset_audit_path = path
    print(f"[Output] dataset audit saved to {path}")
    return path

def _labels_to_cpu_long(labels):
    if torch.is_tensor(labels):
        return labels.detach().to(device="cpu", dtype=torch.long).flatten()
    if isinstance(labels, np.ndarray):
        return torch.as_tensor(labels, dtype=torch.long, device="cpu").flatten()
    return torch.as_tensor([int(v) for v in labels], dtype=torch.long, device="cpu")

def _attach_supervised_class_weights(args, labels):
    mode = getattr(args, "class_weight_mode", "none") or "none"
    if mode not in CLASS_WEIGHT_MODE_CHOICES:
        raise ValueError(f"Unsupported class_weight_mode={mode!r}. Expected one of {CLASS_WEIGHT_MODE_CHOICES}.")

    args.class_weight_tensor = None
    args.class_weight_counts = None
    args.class_weight_values = None
    if mode == "none":
        return None

    y = _labels_to_cpu_long(labels)
    num_class = int(args.num_class)
    counts = torch.bincount(y, minlength=num_class).to(dtype=torch.float32)
    if counts.numel() > num_class:
        raise ValueError(f"Found labels outside [0, {num_class - 1}] while building class weights.")

    weights = counts.sum().clamp_min(1.0) / (counts.clamp_min(1.0) * float(num_class))
    power = float(getattr(args, "class_weight_power", 1.0))
    if power != 1.0:
        weights = weights.pow(power)

    max_weight = float(getattr(args, "class_weight_max", 0.0) or 0.0)
    if max_weight > 0.0:
        weights = weights.clamp(max=max_weight)

    weights = weights / weights.mean().clamp_min(1e-12)
    args.class_weight_tensor = weights.detach().cpu()
    args.class_weight_counts = [int(v) for v in counts.to(dtype=torch.long).tolist()]
    args.class_weight_values = [float(v) for v in weights.tolist()]

    print(
        f"[ClassWeight] mode={mode} | power={power:.3f} | max={max_weight:.3f} | "
        f"counts={args.class_weight_counts} | weights={[round(v, 4) for v in args.class_weight_values]}"
    )
    return args.class_weight_tensor

def _supervised_ce_loss(logits, labels, args, reduction="mean"):
    target = labels.to(device=logits.device, dtype=torch.long) if torch.is_tensor(labels) else torch.as_tensor(labels, device=logits.device, dtype=torch.long)
    class_weight = getattr(args, "class_weight_tensor", None)
    if class_weight is not None:
        class_weight = class_weight.to(device=logits.device, dtype=logits.dtype)
    return F.cross_entropy(logits, target, weight=class_weight, reduction=reduction)

def _save_posthoc_defense_diagnostics(args, defense_model):
    if defense_model is None or not hasattr(defense_model, "diagnostics"):
        return None
    run_suffix = Defense.get_run_suffix(args)
    path = os.path.join(args.metric_dir, f"posthoc_defense_diagnostics_{run_suffix}.json")
    payload = defense_model.diagnostics()
    payload.update({
        "method": args.DM,
        "dataset": args.D,
        "attack": args.AM,
        "parties": int(args.P),
        "seed": int(getattr(args, "seed", 0)),
        "target_label": int(getattr(args, "label", 0)),
        "run_suffix": run_suffix,
    })
    _save_json(path, payload)
    return path


def _append_neural_cleanse_clean_reference(
    embedding_batches,
    labels,
    joint_embedding,
    batch_labels,
    poison_mask,
):
                                                                     

                                                                             
                                                                             
                                                                          
                                                                      
       

    clean_mask = (~poison_mask).detach().to(dtype=torch.bool)
    clean_mask_device = clean_mask.to(joint_embedding.device)
    if not clean_mask_device.any():
        return
    embedding_batches.append(
        joint_embedding[clean_mask_device].detach().cpu()
    )
    labels.extend(
        batch_labels.detach().cpu()[clean_mask.cpu()].to(dtype=torch.long).tolist()
    )


def _resolve_abl_isolation_epoch(args):
                                                                      

    start_epoch = int(args.start_poison_epoch)
    total_epochs = int(args.epochs)
    if total_epochs - start_epoch < 3:
        raise ValueError(
            "ABL needs at least three poisoning epochs: one LGA epoch, one "
            "fixed-model isolation pass, and one GGA epoch."
        )

    configured = getattr(args, "abl_turn_epoch", None)
    if configured is None:
        unlearning_epochs = max(1, int(getattr(args, "abl_unlearning_epochs", 5)))
        isolation_epoch = total_epochs - unlearning_epochs - 1
        isolation_epoch = max(start_epoch + 1, isolation_epoch)
    else:
        isolation_epoch = int(configured)

    if not start_epoch < isolation_epoch < total_epochs - 1:
        raise ValueError(
            "ABL isolation epoch must leave at least one LGA and one GGA "
            f"epoch: start={start_epoch}, isolation={isolation_epoch}, "
            f"total={total_epochs}."
        )
    args.abl_effective_isolation_epoch = int(isolation_epoch)
    args.abl_effective_switch_epoch = int(isolation_epoch + 1)
    return int(isolation_epoch)

def _resolve_copur_train_source(args):
    source = getattr(args, "copur_train_source", "oracle_clean") or "oracle_clean"
    if source not in COPUR_TRAIN_SOURCE_CHOICES:
        raise ValueError(
            f"Unsupported copur_train_source={source!r}. "
            f"Expected one of {COPUR_TRAIN_SOURCE_CHOICES}."
        )
    return source

def _sample_indices_deterministic(indices, count, seed):
    count = int(count)
    if count <= 0 or indices.numel() == 0:
        return indices[:0]
    if indices.numel() <= count:
        return indices
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    perm = torch.randperm(indices.numel(), generator=generator)
    return indices[perm[:count]]

def _select_copur_clean_val_indices(labels, clean_mask, args, preds=None):
    ratio = float(getattr(args, "copur_clean_val_ratio", 0.05))
    min_per_class = int(getattr(args, "copur_min_val_per_class", 8))
    max_per_class = int(getattr(args, "copur_max_val_per_class", 512))
    require_correct = bool(getattr(args, "copur_clean_val_require_correct", False))

    y = labels.detach().to(dtype=torch.long, device="cpu")
    mask_clean = clean_mask.detach().to(dtype=torch.bool, device="cpu")
    pred_cpu = None if preds is None else preds.detach().to(dtype=torch.long, device="cpu")

    selected = []
    class_counts = {}
    for cls in range(int(args.num_class)):
        class_mask = mask_clean & y.eq(cls)
        if require_correct and pred_cpu is not None:
            preferred = class_mask & pred_cpu.eq(cls)
            if preferred.sum().item() >= min_per_class:
                class_mask = preferred
        indices = torch.nonzero(class_mask, as_tuple=False).flatten()
        if indices.numel() == 0:
            class_counts[str(cls)] = 0
            continue

        count = int(round(indices.numel() * ratio))
        if min_per_class > 0:
            count = max(min_per_class, count)
        if max_per_class > 0:
            count = min(max_per_class, count)
        count = min(int(indices.numel()), max(1, count))
        sampled = _sample_indices_deterministic(
            indices,
            count,
            int(getattr(args, "seed", 0)) + 7103 + cls,
        )
        selected.append(sampled)
        class_counts[str(cls)] = int(sampled.numel())

    if not selected:
        return torch.empty(0, dtype=torch.long), class_counts
    return torch.cat(selected, dim=0), class_counts

def _build_copur_train_tensor(H_all, y_all, clean_mask_all, H_oracle_clean, args, preds_all=None, context="train"):
    source = _resolve_copur_train_source(args)
    metadata = {
        "source": source,
        "context": context,
        "ratio": float(getattr(args, "copur_clean_val_ratio", 0.05)),
        "min_val_per_class": int(getattr(args, "copur_min_val_per_class", 8)),
        "max_val_per_class": int(getattr(args, "copur_max_val_per_class", 512)),
        "clean_val_require_correct": bool(getattr(args, "copur_clean_val_require_correct", False)),
        "total_replayed_embeddings": 0 if H_all is None else int(H_all.size(0)),
        "oracle_clean_embeddings": 0 if H_oracle_clean is None else int(H_oracle_clean.size(0)),
    }

    if source == "oracle_clean":
        if H_oracle_clean is None or H_oracle_clean.size(0) == 0:
            raise ValueError(f"{context} CoPur oracle_clean did not collect any clean embeddings.")
        selected = H_oracle_clean
        metadata["selected_count"] = int(selected.size(0))
        metadata["selection_note"] = "Uses poison ids to exclude poisoned training samples; this is an oracle clean-AE upper bound."
    else:
        if H_all is None or H_all.size(0) == 0:
            raise ValueError(f"{context} CoPur {source} did not collect replay embeddings.")
        if source == "no_oracle":
            selected = H_all
            metadata["selected_count"] = int(selected.size(0))
            metadata["selection_note"] = "Uses all replayed training embeddings without poison-id filtering."
        elif source == "clean_val":
            if y_all is None or clean_mask_all is None:
                raise ValueError(f"{context} CoPur clean_val requires labels and clean masks.")
            selected_idx, class_counts = _select_copur_clean_val_indices(
                y_all,
                clean_mask_all,
                args,
                preds=preds_all,
            )
            if selected_idx.numel() == 0:
                raise ValueError(f"{context} CoPur clean_val could not sample a clean validation subset.")
            selected = H_all[selected_idx]
            metadata["selected_count"] = int(selected.size(0))
            metadata["class_counts"] = class_counts
            metadata["selection_note"] = (
                "Uses a small trusted clean calibration subset. In simulation the subset is drawn from "
                "non-poisoned replay ids to emulate a protected clean validation budget."
            )
        else:
            raise AssertionError(f"Unhandled CoPur source {source!r}")

    artifact_path = os.path.join(
        args.artifact_dir,
        f"copur_train_source_{Defense.get_run_suffix(args)}.json",
    )
    _save_json(artifact_path, metadata)
    print(
        f"[CoPur] train_source={source} | selected={metadata['selected_count']} | "
        f"artifact={artifact_path}"
    )
    return selected, metadata

def _save_run_report(args):
    run_suffix = Defense.get_run_suffix(args)
    detector_runtime = Defense.get_detector_runtime_metadata(args)
    report = {
        "run_name": getattr(args, "run_name", None),
        "run_suffix": run_suffix,
        "protocol": _resolve_protocol(args),
        "dataset": args.D,
        "parties": args.P,
        "top_model_arch": _resolve_top_model_arch(args),
        "attack": args.AM,
        "defense": args.DM,
        "shap_reference_source": getattr(args, "shap_reference_source", "clean_snapshot"),
        "reference_cleaning": getattr(args, "reference_cleaning", "none"),
        "reference_calibration": getattr(args, "reference_calibration", "kept"),
        "reference_cleaning_d_min": getattr(args, "reference_cleaning_d_min", 3.5),
        "reference_cleaning_max_fraction": getattr(args, "reference_cleaning_max_fraction", 0.5),
        "reference_cleaning_diagnostics_path": getattr(args, "reference_cleaning_diagnostics_path", None),
        "reference_contamination": getattr(args, "reference_contamination", None),
        "badvfl_sweep_case_tag": getattr(args, "badvfl_sweep_case_tag", None),
        "target_label": getattr(args, "label", None),
        "badvfl_source_class": getattr(args, "badvfl_source_class", None),
        "badvfl_source_classes": getattr(args, "badvfl_source_classes", None),
        "badvfl_target_class": getattr(args, "badvfl_target_class", None),
        "badvfl_requested_target_class": getattr(args, "badvfl_requested_target_class", None),
        "badvfl_lia_accuracy": getattr(args, "badvfl_lia_accuracy", None),
        "badvfl_poison_id_count": getattr(args, "badvfl_poison_id_count", None),
        "badvfl_payload": getattr(args, "badvfl_payload_summary", None),
        "badvfl_implementation_version": BADVFL_IMPLEMENTATION_VERSION if getattr(args, "AM", None) == "BadVFL" else None,
        "tecb_implementation_version": TECB_IMPLEMENTATION_VERSION if getattr(args, "AM", None) == "TECB" else None,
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
        "badvfl_rn": getattr(args, "badvfl_rn", None),
        "badvfl_selection": getattr(args, "badvfl_selection", None),
        "badvfl_label_source": getattr(args, "badvfl_label_source", None),
        "badvfl_probe_top_k": getattr(args, "badvfl_probe_top_k", None),
        "badvfl_forced_source_classes": getattr(args, "badvfl_forced_source_classes", None),
        "badvfl_forced_target_class": getattr(args, "badvfl_forced_target_class", None),
        "badvfl_min_target_pool": getattr(args, "badvfl_min_target_pool", None),
        "badvfl_target_pool_fallback": getattr(args, "badvfl_target_pool_fallback", None),
        "badvfl_aux_per_class": getattr(args, "badvfl_aux_per_class", None),
        "badvfl_window_size": getattr(args, "badvfl_window_size", None),
        "badvfl_trigger_strength": getattr(args, "badvfl_trigger_strength", None),
        "badvfl_trigger_objective": getattr(args, "badvfl_trigger_objective", None),
        "badvfl_trigger_steps": getattr(args, "badvfl_trigger_steps", None),
        "badvfl_trigger_lr": getattr(args, "badvfl_trigger_lr", None),
        "badvfl_target_loss_weight": getattr(args, "badvfl_target_loss_weight", None),
        "badvfl_eval_scope": getattr(args, "badvfl_eval_scope", None),
        "badvfl_eval_trigger_mode": getattr(
            args, "badvfl_eval_trigger_mode", None
        ),
        "badvfl_eval_trigger_batch_size": getattr(
            args, "badvfl_eval_trigger_batch_size", None
        ),
        "badvfl_eval_trigger_verify_samples": getattr(
            args, "badvfl_eval_trigger_verify_samples", None
        ),
        "badvfl_eval_trigger_verify_atol": getattr(
            args, "badvfl_eval_trigger_verify_atol", None
        ),
        "badvfl_disable_eval_cache": getattr(args, "badvfl_disable_eval_cache", None),
        "badvfl_eval_cache_root": getattr(args, "badvfl_eval_cache_root", None),
        "badvfl_surrogate_epochs": getattr(args, "badvfl_surrogate_epochs", None),
        "badvfl_surrogate_hidden": getattr(args, "badvfl_surrogate_hidden", None),
        "badvfl_tabular_trigger_fraction": getattr(args, "badvfl_tabular_trigger_fraction", None),
        "badvfl_tabular_trigger_std_mult": getattr(args, "badvfl_tabular_trigger_std_mult", None),
        "badvfl_class_pair_max_samples": getattr(args, "badvfl_class_pair_max_samples", None),
        "badvfl_poison_count": getattr(args, "badvfl_poison_count", None),
        "badvfl_budget_min_target_ratio": getattr(args, "badvfl_budget_min_target_ratio", None),
        "badvfl_budget_min_source_ratio": getattr(args, "badvfl_budget_min_source_ratio", None),
        "badvfl_budget_min_poison_count": getattr(args, "badvfl_budget_min_poison_count", None),
        "threshold_mode": getattr(args, "threshold_mode", None),
        "detector_mode": Defense._resolve_detector_mode(args),
        "skip_shapley_distribution_plots": bool(
            getattr(args, "skip_shapley_distribution_plots", False)
        ),
        "effective_detector_mode": detector_runtime.get("effective_detector_mode"),
        "shapley_value_function": Defense._resolve_shapley_value_function(args),
        "dual_value_union": Defense._resolve_dual_value_union(args),
        "dual_value_mode": Defense._resolve_dual_value_mode(args),
        "reference_conditioning": Defense._resolve_reference_conditioning(args),
        "active_party_evidence": Defense._resolve_active_party_evidence(args),
        "dual_union_target_fpr": getattr(args, "dual_union_target_fpr", None),
        "dual_union_calibration_folds": getattr(args, "dual_union_calibration_folds", None),
        "dual_union_calibration_max_samples": getattr(args, "dual_union_calibration_max_samples", None),
        "adaptive_attack_mode": getattr(args, "adaptive_attack_mode", "none"),
        "adaptive_attack_steps": getattr(args, "adaptive_attack_steps", None),
        "adaptive_attack_warmup_steps": getattr(args, "adaptive_attack_warmup_steps", None),
        "adaptive_attack_step_size": getattr(args, "adaptive_attack_step_size", None),
        "adaptive_attack_target_margin": getattr(args, "adaptive_attack_target_margin", None),
        "adaptive_attack_evasion_weight": getattr(args, "adaptive_attack_evasion_weight", None),
        "adaptive_attack_safe_score": getattr(args, "adaptive_attack_safe_score", None),
        "adaptive_attack_budget_scale": getattr(args, "adaptive_attack_budget_scale", None),
        "adaptive_attack_norm": getattr(args, "adaptive_attack_norm", None),
        "adaptive_attack_max_samples": getattr(args, "adaptive_attack_max_samples", None),
        "adaptive_attack_subset_chunk_size": getattr(args, "adaptive_attack_subset_chunk_size", None),
        "repair_mode": Defense._resolve_repair_mode(args),
        "drop_baseline": Defense._resolve_drop_baseline(args),
        "passive_multiplicity": Defense._resolve_passive_multiplicity(args),
        "effective_passive_multiplicity": detector_runtime.get("effective_passive_multiplicity"),
        "detector_runtime_selection": detector_runtime,
        "alpha_active": Defense._resolve_alpha_active(args),
        "alpha_family": Defense._resolve_alpha_family(args),
        "seed": getattr(args, "seed", None),
        "lr_main": getattr(args, "lr_main", None),
        "class_weight_mode": getattr(args, "class_weight_mode", None),
        "class_weight_power": getattr(args, "class_weight_power", None),
        "class_weight_max": getattr(args, "class_weight_max", None),
        "class_weight_counts": getattr(args, "class_weight_counts", None),
        "class_weight_values": getattr(args, "class_weight_values", None),
        "dataset_audit_path": getattr(args, "dataset_audit_path", None),
        "detector_feasibility_path": getattr(args, "detector_feasibility_path", None),
        "batch_size": getattr(args, "batch_size", None),
        "epochs": getattr(args, "epochs", None),
        "poison_ratio": getattr(args, "poison_ratio", None),
        "vflmonitor_fast_eval": getattr(args, "vflmonitor_fast_eval", None),
        "vflmonitor_fast_batch_size": getattr(args, "vflmonitor_fast_batch_size", None),
        "copur_train_source": getattr(args, "copur_train_source", None),
        "copur_clean_val_ratio": getattr(args, "copur_clean_val_ratio", None),
        "mixed_detection_eval": getattr(args, "mixed_detection_eval", None),
        "mixed_detection_max_samples_per_split": getattr(args, "mixed_detection_max_samples_per_split", None),
        "detection_signal_benchmark": getattr(args, "detection_signal_benchmark", None),
        "detection_signal_max_samples_per_split": getattr(args, "detection_signal_max_samples_per_split", None),
        "detection_signal_paired_sampling": getattr(args, "detection_signal_paired_sampling", None),
        "detection_signal_same_ids": getattr(args, "detection_signal_same_ids", None),
        "detection_signal_sampling_seed": getattr(args, "detection_signal_sampling_seed", None),
        "detection_signal_oracle_record_actions": getattr(args, "detection_signal_oracle_record_actions", None),
        "detection_signal_save_embeddings": getattr(args, "detection_signal_save_embeddings", None),
        "detection_signal_clean_fpr": getattr(args, "detection_signal_clean_fpr", None),
        "post_detection_quarantine_eval": getattr(args, "post_detection_quarantine_eval", None),
        "quarantine_split_fraction": getattr(args, "quarantine_split_fraction", None),
        "quarantine_policy": getattr(args, "quarantine_policy", None),
        "quarantine_candidate_parties": getattr(args, "quarantine_candidate_parties", None),
        "quarantine_top_k": getattr(args, "quarantine_top_k", None),
        "quarantine_actions": getattr(args, "quarantine_actions", None),
        "quarantine_include_bounds": getattr(args, "quarantine_include_bounds", None),
        "train_time_shapley_repair": getattr(args, "train_time_shapley_repair", None),
        "train_time_shapley_action": getattr(args, "train_time_shapley_action", None),
        "train_time_shapley_start_epoch": getattr(args, "train_time_shapley_start_epoch", None),
        "train_time_shapley_update_interval": getattr(args, "train_time_shapley_update_interval", None),
        "train_time_shapley_calibration_batches": getattr(args, "train_time_shapley_calibration_batches", None),
        "train_time_shapley_calibration_max_samples_per_batch": getattr(args, "train_time_shapley_calibration_max_samples_per_batch", None),
        "train_time_shapley_top_k": getattr(args, "train_time_shapley_top_k", None),
        "train_time_shapley_lambda": getattr(args, "train_time_shapley_lambda", None),
        "train_time_shapley_consistency_lambda": getattr(args, "train_time_shapley_consistency_lambda", None),
        "checkpoint_save_policy": _resolve_checkpoint_save_policy(args),
        "ubd_val_require_correct": getattr(args, "ubd_val_require_correct", None),
        "ubd_trigger_source": getattr(args, "ubd_trigger_source", None),
        "ubd_lcc_party_mode": getattr(args, "ubd_lcc_party_mode", None),
        "ubd_oracle_trigger_scale": getattr(args, "ubd_oracle_trigger_scale", None),
        "ubd_force_target_class": getattr(args, "ubd_force_target_class", None),
        "ubd_lambda_margin": getattr(args, "ubd_lambda_margin", None),
        "ubd_anti_target_margin": getattr(args, "ubd_anti_target_margin", None),
        "ubd_lp_trigger_aug_copies": getattr(args, "ubd_lp_trigger_aug_copies", None),
        "ubd_lp_trigger_scale_min": getattr(args, "ubd_lp_trigger_scale_min", None),
        "ubd_lp_trigger_scale_max": getattr(args, "ubd_lp_trigger_scale_max", None),
        "ubd_lp_trigger_jitter_std": getattr(args, "ubd_lp_trigger_jitter_std", None),
        "bti_trigger_source": getattr(args, "bti_trigger_source", None),
        "bti_oracle_trigger_scale": getattr(args, "bti_oracle_trigger_scale", None),
        "bti_trigger_aug_copies": getattr(args, "bti_trigger_aug_copies", None),
        "bti_trigger_scale_min": getattr(args, "bti_trigger_scale_min", None),
        "bti_trigger_scale_max": getattr(args, "bti_trigger_scale_max", None),
        "bti_trigger_jitter_std": getattr(args, "bti_trigger_jitter_std", None),
        "bti_lambda_margin": getattr(args, "bti_lambda_margin", None),
        "bti_anti_target_margin": getattr(args, "bti_anti_target_margin", None),
        "bti_unlearn_eval_interval": getattr(args, "bti_unlearn_eval_interval", None),
        "alpha_base": Defense._resolve_alpha_base(args),
        "party_ratio_gamma": Defense._resolve_party_ratio_gamma(args),
        "conflict_agg_mode": Defense._resolve_conflict_agg_mode(args),
        "conflict_score_threshold": Defense._resolve_conflict_score_threshold(args),
        "output_dir": getattr(args, "output_dir", None),
        "base_reference": {
            "run_dir": getattr(args, "base_run_dir", None),
            "run_name": getattr(args, "base_run_name", None),
            "run_suffix": getattr(args, "base_run_suffix", None),
            "checkpoint_path": getattr(args, "base_checkpoint_path", None),
        },
        "paths": {
            "manifest": os.path.join(args.output_dir, "run_manifest.json"),
            "checkpoint": getattr(args, "checkpoint_path", None),
            "checkpoint_alias": getattr(args, "checkpoint_alias_path", None),
            "checkpoint_dir": getattr(args, "checkpoint_dir", None),
            "train_timing": os.path.join(args.timing_dir, f"train_overall_{run_suffix}.json"),
            "clean_timing": os.path.join(args.timing_dir, f"eval_clean_{run_suffix}.json"),
            "poisoned_timing": os.path.join(args.timing_dir, f"eval_poisoned_{run_suffix}.json"),
            "detection_signal_timing": os.path.join(args.timing_dir, f"eval_detection_signal_{run_suffix}.json"),
            "clean_summary": os.path.join(args.metric_dir, f"summary_clean_{run_suffix}.json"),
            "poisoned_summary": os.path.join(args.metric_dir, f"summary_poisoned_{run_suffix}.json"),
            "threshold_compare_clean": os.path.join(args.metric_dir, f"threshold_compare_clean_{run_suffix}.json"),
            "threshold_compare_poisoned": os.path.join(args.metric_dir, f"threshold_compare_poisoned_{run_suffix}.json"),
            "mixed_detection": os.path.join(args.metric_dir, f"mixed_detection_{run_suffix}.json"),
            "mixed_detection_records": os.path.join(args.metric_dir, f"mixed_detection_records_{run_suffix}.jsonl"),
            "detection_signal": os.path.join(args.metric_dir, f"detection_signal_summary_{run_suffix}.json"),
            "detection_signal_records": os.path.join(args.metric_dir, f"detection_signal_records_{run_suffix}.jsonl"),
            "detection_signal_csv": os.path.join(args.metric_dir, f"detection_signal_summary_{run_suffix}.csv"),
            "detection_signal_figure_csv": os.path.join(args.output_dir, "figures", "detection_signal_summary.csv"),
            "tecb_epoch_stats": os.path.join(args.metric_dir, f"tecb_epoch_stats_{run_suffix}.jsonl"),
            "party_localization_csv": os.path.join(args.metric_dir, f"party_localization_summary_{run_suffix}.csv"),
            "post_detection_action_csv": os.path.join(args.metric_dir, f"post_detection_action_summary_{run_suffix}.csv"),
            "party_quarantine": os.path.join(args.metric_dir, f"party_quarantine_summary_{run_suffix}.csv"),
            "party_quarantine_csv": os.path.join(args.metric_dir, f"party_quarantine_summary_{run_suffix}.csv"),
            "party_quarantine_json": os.path.join(args.metric_dir, f"party_quarantine_summary_{run_suffix}.json"),
            "threshold_variant_manifest": os.path.join(args.threshold_dir, f"threshold_variant_manifest_{run_suffix}.json"),
            "posthoc_defense_diagnostics": getattr(
                args,
                "posthoc_defense_diagnostics_path",
                os.path.join(args.metric_dir, f"posthoc_defense_diagnostics_{run_suffix}.json"),
            ),
            "dataset_audit": getattr(
                args,
                "dataset_audit_path",
                os.path.join(args.artifact_dir, f"dataset_audit_{args.D}_{run_suffix}.json"),
            ),
            "detector_feasibility": getattr(
                args,
                "detector_feasibility_path",
                os.path.join(args.threshold_dir, f"detector_feasibility_{run_suffix}.json"),
            ),
        },
    }

    report["train_timing"] = _load_json_if_exists(report["paths"]["train_timing"])
    report["clean_timing"] = _load_json_if_exists(report["paths"]["clean_timing"])
    report["poisoned_timing"] = _load_json_if_exists(report["paths"]["poisoned_timing"])
    report["detection_signal_timing"] = _load_json_if_exists(report["paths"]["detection_signal_timing"])
    report["clean_summary"] = _load_json_if_exists(report["paths"]["clean_summary"])
    report["poisoned_summary"] = _load_json_if_exists(report["paths"]["poisoned_summary"])
    report["threshold_compare_clean"] = _load_json_if_exists(report["paths"]["threshold_compare_clean"])
    report["threshold_compare_poisoned"] = _load_json_if_exists(report["paths"]["threshold_compare_poisoned"])
    report["mixed_detection"] = _load_json_if_exists(report["paths"]["mixed_detection"])
    report["detection_signal"] = _load_json_if_exists(report["paths"]["detection_signal"])
    report["party_quarantine"] = _load_json_if_exists(report["paths"]["party_quarantine_json"])
    report["threshold_variant_manifest"] = _load_json_if_exists(report["paths"]["threshold_variant_manifest"])
    report["posthoc_defense_diagnostics"] = _load_json_if_exists(report["paths"]["posthoc_defense_diagnostics"])
    report["dataset_audit"] = _load_json_if_exists(report["paths"]["dataset_audit"])
    report["detector_feasibility"] = _load_json_if_exists(report["paths"]["detector_feasibility"])

    path = os.path.join(args.metric_dir, f"run_report_{run_suffix}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return path

def _save_run_manifest(args):
    threshold_mode = Defense._resolve_threshold_mode(args)
    detector_runtime = Defense.get_detector_runtime_metadata(args)
    manifest = {
        "run_timestamp": getattr(args, "run_timestamp", None),
        "run_name": getattr(args, "run_name", None),
        "run_suffix": getattr(args, "run_suffix", None),
        "protocol": _resolve_protocol(args),
        "dataset": args.D,
        "parties": args.P,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "poison_ratio": getattr(args, "poison_ratio", None),
        "bottomModel_output_dim": getattr(args, "bottomModel_output_dim", None),
        "party_dropout_p": float(getattr(args, "party_dropout_p", 0.0)),
        "party_dropout_mode": getattr(args, "party_dropout_mode", "independent"),
        "image_bottom_arch": getattr(args, "image_bottom_arch", None),
        "train_augment": getattr(args, "train_augment", "none"),
        "top_model_arch": _resolve_top_model_arch(args),
        "act": getattr(args, "act", None),
        "seed": getattr(args, "seed", None),
        "tie_rand_seed": getattr(args, "tie_rand_seed", None),
        "lr_main": getattr(args, "lr_main", None),
        "class_weight_mode": getattr(args, "class_weight_mode", None),
        "class_weight_power": getattr(args, "class_weight_power", None),
        "class_weight_max": getattr(args, "class_weight_max", None),
        "class_weight_counts": getattr(args, "class_weight_counts", None),
        "class_weight_values": getattr(args, "class_weight_values", None),
        "dataset_audit_path": getattr(args, "dataset_audit_path", None),
        "detector_feasibility_path": getattr(args, "detector_feasibility_path", None),
        "attack": args.AM,
        "attacker_count": args.AN,
        "attacker_location": args.AL,
        "attacker_list": getattr(args, "attacker_list", None),
        "active_party": getattr(args, "active_party", None),
        "passive_party": getattr(args, "passive_party", None),
        "defense": args.DM,
        "shap_reference_source": getattr(args, "shap_reference_source", "clean_snapshot"),
        "reference_cleaning": getattr(args, "reference_cleaning", "none"),
        "reference_calibration": getattr(args, "reference_calibration", "kept"),
        "reference_cleaning_d_min": getattr(args, "reference_cleaning_d_min", 3.5),
        "reference_cleaning_max_fraction": getattr(args, "reference_cleaning_max_fraction", 0.5),
        "reference_cleaning_diagnostics_path": getattr(args, "reference_cleaning_diagnostics_path", None),
        "reference_contamination": getattr(args, "reference_contamination", None),
        "badvfl_sweep_case_tag": getattr(args, "badvfl_sweep_case_tag", None),
        "target_label": args.label,
        "badvfl_source_class": getattr(args, "badvfl_source_class", None),
        "badvfl_source_classes": getattr(args, "badvfl_source_classes", None),
        "badvfl_target_class": getattr(args, "badvfl_target_class", None),
        "badvfl_requested_target_class": getattr(args, "badvfl_requested_target_class", None),
        "badvfl_lia_accuracy": getattr(args, "badvfl_lia_accuracy", None),
        "badvfl_poison_id_count": getattr(args, "badvfl_poison_id_count", None),
        "badvfl_payload": getattr(args, "badvfl_payload_summary", None),
        "badvfl_implementation_version": BADVFL_IMPLEMENTATION_VERSION if getattr(args, "AM", None) == "BadVFL" else None,
        "tecb_implementation_version": TECB_IMPLEMENTATION_VERSION if getattr(args, "AM", None) == "TECB" else None,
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
        "threshold_mode": threshold_mode,
        "detector_mode": Defense._resolve_detector_mode(args),
        "skip_shapley_distribution_plots": bool(
            getattr(args, "skip_shapley_distribution_plots", False)
        ),
        "effective_detector_mode": detector_runtime.get("effective_detector_mode"),
        "shapley_value_function": Defense._resolve_shapley_value_function(args),
        "dual_value_union": Defense._resolve_dual_value_union(args),
        "dual_value_mode": Defense._resolve_dual_value_mode(args),
        "reference_conditioning": Defense._resolve_reference_conditioning(args),
        "active_party_evidence": Defense._resolve_active_party_evidence(args),
        "dual_union_target_fpr": getattr(args, "dual_union_target_fpr", None),
        "dual_union_calibration_folds": getattr(args, "dual_union_calibration_folds", None),
        "dual_union_calibration_max_samples": getattr(args, "dual_union_calibration_max_samples", None),
        "adaptive_attack_mode": getattr(args, "adaptive_attack_mode", "none"),
        "adaptive_attack_steps": getattr(args, "adaptive_attack_steps", None),
        "adaptive_attack_warmup_steps": getattr(args, "adaptive_attack_warmup_steps", None),
        "adaptive_attack_step_size": getattr(args, "adaptive_attack_step_size", None),
        "adaptive_attack_target_margin": getattr(args, "adaptive_attack_target_margin", None),
        "adaptive_attack_evasion_weight": getattr(args, "adaptive_attack_evasion_weight", None),
        "adaptive_attack_safe_score": getattr(args, "adaptive_attack_safe_score", None),
        "adaptive_attack_budget_scale": getattr(args, "adaptive_attack_budget_scale", None),
        "adaptive_attack_norm": getattr(args, "adaptive_attack_norm", None),
        "adaptive_attack_max_samples": getattr(args, "adaptive_attack_max_samples", None),
        "adaptive_attack_subset_chunk_size": getattr(args, "adaptive_attack_subset_chunk_size", None),
        "repair_mode": Defense._resolve_repair_mode(args),
        "drop_baseline": Defense._resolve_drop_baseline(args),
        "passive_multiplicity": Defense._resolve_passive_multiplicity(args),
        "effective_passive_multiplicity": detector_runtime.get("effective_passive_multiplicity"),
        "detector_runtime_selection": detector_runtime,
        "alpha_active": Defense._resolve_alpha_active(args),
        "alpha_family": Defense._resolve_alpha_family(args),
        "alpha0": getattr(args, "alpha0", None),
        "shap_alpha": getattr(args, "shap_alpha", None),
        "reference_alpha": getattr(args, "reference_alpha", None),
        "mc_alpha_base": getattr(args, "mc_alpha_base", None),
        "alpha_base_resolved": Defense._resolve_alpha_base(args, threshold_mode),
        "alpha_base_source": Defense._resolve_alpha_base_source(args, threshold_mode),
        "lambda_mode": Defense._resolve_lambda_mode(args, threshold_mode),
        "party_ratio_gamma": Defense._resolve_party_ratio_gamma(args),
        "conflict_agg_mode": Defense._resolve_conflict_agg_mode(args),
        "conflict_score_threshold": Defense._resolve_conflict_score_threshold(args),
        "lambda_skew_arg": getattr(args, "lambda_skew", None),
        "n0_arg": getattr(args, "n0", None),
        "shrinkage": "disabled",
        "mc_max_pairs": getattr(args, "mc_max_pairs", None),
        "badvfl_rn": getattr(args, "badvfl_rn", None),
        "badvfl_selection": getattr(args, "badvfl_selection", None),
        "badvfl_label_source": getattr(args, "badvfl_label_source", None),
        "badvfl_probe_top_k": getattr(args, "badvfl_probe_top_k", None),
        "badvfl_forced_source_classes": getattr(args, "badvfl_forced_source_classes", None),
        "badvfl_forced_target_class": getattr(args, "badvfl_forced_target_class", None),
        "badvfl_min_target_pool": getattr(args, "badvfl_min_target_pool", None),
        "badvfl_target_pool_fallback": getattr(args, "badvfl_target_pool_fallback", None),
        "badvfl_aux_per_class": getattr(args, "badvfl_aux_per_class", None),
        "badvfl_window_size": getattr(args, "badvfl_window_size", None),
        "badvfl_trigger_strength": getattr(args, "badvfl_trigger_strength", None),
        "badvfl_trigger_objective": getattr(args, "badvfl_trigger_objective", None),
        "badvfl_trigger_steps": getattr(args, "badvfl_trigger_steps", None),
        "badvfl_trigger_lr": getattr(args, "badvfl_trigger_lr", None),
        "badvfl_target_loss_weight": getattr(args, "badvfl_target_loss_weight", None),
        "badvfl_eval_scope": getattr(args, "badvfl_eval_scope", None),
        "badvfl_eval_trigger_mode": getattr(
            args, "badvfl_eval_trigger_mode", None
        ),
        "badvfl_eval_trigger_batch_size": getattr(
            args, "badvfl_eval_trigger_batch_size", None
        ),
        "badvfl_eval_trigger_verify_samples": getattr(
            args, "badvfl_eval_trigger_verify_samples", None
        ),
        "badvfl_eval_trigger_verify_atol": getattr(
            args, "badvfl_eval_trigger_verify_atol", None
        ),
        "badvfl_disable_eval_cache": getattr(args, "badvfl_disable_eval_cache", None),
        "badvfl_eval_cache_root": getattr(args, "badvfl_eval_cache_root", None),
        "badvfl_surrogate_epochs": getattr(args, "badvfl_surrogate_epochs", None),
        "badvfl_surrogate_hidden": getattr(args, "badvfl_surrogate_hidden", None),
        "badvfl_tabular_trigger_fraction": getattr(args, "badvfl_tabular_trigger_fraction", None),
        "badvfl_tabular_trigger_std_mult": getattr(args, "badvfl_tabular_trigger_std_mult", None),
        "badvfl_class_pair_max_samples": getattr(args, "badvfl_class_pair_max_samples", None),
        "badvfl_poison_count": getattr(args, "badvfl_poison_count", None),
        "badvfl_budget_min_target_ratio": getattr(args, "badvfl_budget_min_target_ratio", None),
        "badvfl_budget_min_source_ratio": getattr(args, "badvfl_budget_min_source_ratio", None),
        "badvfl_budget_min_poison_count": getattr(args, "badvfl_budget_min_poison_count", None),
        "abl_gamma": getattr(args, "abl_gamma", None),
        "abl_percent": getattr(args, "abl_percent", None),
        "abl_turn_epoch": getattr(args, "abl_turn_epoch", None),
        "abl_unlearning_epochs": getattr(args, "abl_unlearning_epochs", None),
        "abl_unlearn_weight": getattr(args, "abl_unlearn_weight", None),
        "abl_lga_granularity": getattr(args, "abl_lga_granularity", None),
        "abl_effective_isolation_epoch": getattr(args, "abl_effective_isolation_epoch", None),
        "abl_effective_switch_epoch": getattr(args, "abl_effective_switch_epoch", None),
        "nc_lambda": getattr(args, "nc_lambda", None),
        "nc_steps": getattr(args, "nc_steps", None),
        "nc_batch": getattr(args, "nc_batch", None),
        "nc_max_samples_per_label": getattr(args, "nc_max_samples_per_label", None),
        "nc_batches_per_step": getattr(args, "nc_batches_per_step", None),
        "nc_trigger_lr": getattr(args, "nc_trigger_lr", None),
        "nc_attack_success_threshold": getattr(args, "nc_attack_success_threshold", None),
        "nc_patience": getattr(args, "nc_patience", None),
        "nc_cost_multiplier": getattr(args, "nc_cost_multiplier", None),
        "nc_mad_T": getattr(args, "nc_mad_T", None),
        "nc_mitigation": getattr(args, "nc_mitigation", None),
        "nc_unlearn_epochs": getattr(args, "nc_unlearn_epochs", None),
        "nc_unlearn_fraction": getattr(args, "nc_unlearn_fraction", None),
        "nc_unlearn_trigger_fraction": getattr(args, "nc_unlearn_trigger_fraction", None),
        "nc_unlearn_lr": getattr(args, "nc_unlearn_lr", None),
        "nc_unlearn_weight_decay": getattr(args, "nc_unlearn_weight_decay", None),
        "copur_delta": getattr(args, "copur_delta", None),
        "copur_tau": getattr(args, "copur_tau", None),
        "copur_iter": getattr(args, "copur_iter", None),
        "copur_train_source": getattr(args, "copur_train_source", None),
        "copur_clean_val_ratio": getattr(args, "copur_clean_val_ratio", None),
        "copur_min_val_per_class": getattr(args, "copur_min_val_per_class", None),
        "copur_max_val_per_class": getattr(args, "copur_max_val_per_class", None),
        "copur_clean_val_require_correct": getattr(args, "copur_clean_val_require_correct", None),
        "mixed_detection_eval": getattr(args, "mixed_detection_eval", None),
        "mixed_detection_max_samples_per_split": getattr(args, "mixed_detection_max_samples_per_split", None),
        "mixed_detection_save_records": getattr(args, "mixed_detection_save_records", None),
        "detection_signal_benchmark": getattr(args, "detection_signal_benchmark", None),
        "detection_signal_max_samples_per_split": getattr(args, "detection_signal_max_samples_per_split", None),
        "detection_signal_paired_sampling": getattr(args, "detection_signal_paired_sampling", None),
        "detection_signal_same_ids": getattr(args, "detection_signal_same_ids", None),
        "detection_signal_sampling_seed": getattr(args, "detection_signal_sampling_seed", None),
        "detection_signal_save_records": getattr(args, "detection_signal_save_records", None),
        "detection_signal_oracle_record_actions": getattr(args, "detection_signal_oracle_record_actions", None),
        "detection_signal_save_embeddings": getattr(args, "detection_signal_save_embeddings", None),
        "detection_signal_clean_fpr": getattr(args, "detection_signal_clean_fpr", None),
        "post_detection_quarantine_eval": getattr(args, "post_detection_quarantine_eval", None),
        "quarantine_split_fraction": getattr(args, "quarantine_split_fraction", None),
        "quarantine_policy": getattr(args, "quarantine_policy", None),
        "quarantine_candidate_parties": getattr(args, "quarantine_candidate_parties", None),
        "quarantine_top_k": getattr(args, "quarantine_top_k", None),
        "quarantine_actions": getattr(args, "quarantine_actions", None),
        "quarantine_include_bounds": getattr(args, "quarantine_include_bounds", None),
        "train_time_shapley_repair": getattr(args, "train_time_shapley_repair", None),
        "train_time_shapley_action": getattr(args, "train_time_shapley_action", None),
        "train_time_shapley_start_epoch": getattr(args, "train_time_shapley_start_epoch", None),
        "train_time_shapley_update_interval": getattr(args, "train_time_shapley_update_interval", None),
        "train_time_shapley_calibration_batches": getattr(args, "train_time_shapley_calibration_batches", None),
        "train_time_shapley_calibration_max_samples_per_batch": getattr(args, "train_time_shapley_calibration_max_samples_per_batch", None),
        "train_time_shapley_top_k": getattr(args, "train_time_shapley_top_k", None),
        "train_time_shapley_lambda": getattr(args, "train_time_shapley_lambda", None),
        "train_time_shapley_consistency_lambda": getattr(args, "train_time_shapley_consistency_lambda", None),
        "ubd_val_ratio": getattr(args, "ubd_val_ratio", None),
        "ubd_val_require_correct": getattr(args, "ubd_val_require_correct", None),
        "ubd_min_val_per_class": getattr(args, "ubd_min_val_per_class", None),
        "ubd_max_val_per_class": getattr(args, "ubd_max_val_per_class", None),
        "ubd_max_lcc_per_class": getattr(args, "ubd_max_lcc_per_class", None),
        "ubd_kmeans_iters": getattr(args, "ubd_kmeans_iters", None),
        "ubd_trigger_scale": getattr(args, "ubd_trigger_scale", None),
        "ubd_trigger_source": getattr(args, "ubd_trigger_source", None),
        "ubd_lcc_party_mode": getattr(args, "ubd_lcc_party_mode", None),
        "ubd_oracle_trigger_scale": getattr(args, "ubd_oracle_trigger_scale", None),
        "ubd_force_target_class": getattr(args, "ubd_force_target_class", None),
        "ubd_lp_epochs": getattr(args, "ubd_lp_epochs", None),
        "ubd_lp_batch_size": getattr(args, "ubd_lp_batch_size", None),
        "ubd_lp_eval_interval": getattr(args, "ubd_lp_eval_interval", None),
        "ubd_lp_lr": getattr(args, "ubd_lp_lr", None),
        "ubd_lambda_clean": getattr(args, "ubd_lambda_clean", None),
        "ubd_lambda_filter": getattr(args, "ubd_lambda_filter", None),
        "ubd_lambda_maintain": getattr(args, "ubd_lambda_maintain", None),
        "ubd_lambda_margin": getattr(args, "ubd_lambda_margin", None),
        "ubd_anti_target_margin": getattr(args, "ubd_anti_target_margin", None),
        "ubd_lambda_bn": getattr(args, "ubd_lambda_bn", None),
        "ubd_lp_trigger_aug_copies": getattr(args, "ubd_lp_trigger_aug_copies", None),
        "ubd_lp_trigger_scale_min": getattr(args, "ubd_lp_trigger_scale_min", None),
        "ubd_lp_trigger_scale_max": getattr(args, "ubd_lp_trigger_scale_max", None),
        "ubd_lp_trigger_jitter_std": getattr(args, "ubd_lp_trigger_jitter_std", None),
        "bti_trigger_source": getattr(args, "bti_trigger_source", None),
        "bti_oracle_trigger_scale": getattr(args, "bti_oracle_trigger_scale", None),
        "bti_trigger_aug_copies": getattr(args, "bti_trigger_aug_copies", None),
        "bti_trigger_scale_min": getattr(args, "bti_trigger_scale_min", None),
        "bti_trigger_scale_max": getattr(args, "bti_trigger_scale_max", None),
        "bti_trigger_jitter_std": getattr(args, "bti_trigger_jitter_std", None),
        "bti_lambda_margin": getattr(args, "bti_lambda_margin", None),
        "bti_anti_target_margin": getattr(args, "bti_anti_target_margin", None),
        "bti_unlearn_eval_interval": getattr(args, "bti_unlearn_eval_interval", None),
        "bti_val_ratio": getattr(args, "bti_val_ratio", None),
        "bti_min_val_per_class": getattr(args, "bti_min_val_per_class", None),
        "bti_max_val_per_class": getattr(args, "bti_max_val_per_class", None),
        "bti_mask_epochs": getattr(args, "bti_mask_epochs", None),
        "bti_gen_epochs": getattr(args, "bti_gen_epochs", None),
        "bti_unlearn_epochs": getattr(args, "bti_unlearn_epochs", None),
        "bti_batch_size": getattr(args, "bti_batch_size", None),
        "bti_mask_lr": getattr(args, "bti_mask_lr", None),
        "bti_gen_lr": getattr(args, "bti_gen_lr", None),
        "bti_unlearn_lr": getattr(args, "bti_unlearn_lr", None),
        "bti_gen_hidden": getattr(args, "bti_gen_hidden", None),
        "bti_gen_dropout": getattr(args, "bti_gen_dropout", None),
        "bti_norm_bound": getattr(args, "bti_norm_bound", None),
        "bti_mask_l1": getattr(args, "bti_mask_l1", None),
        "bti_lambda_benign": getattr(args, "bti_lambda_benign", None),
        "bti_lambda_backdoor": getattr(args, "bti_lambda_backdoor", None),
        "bti_lambda_norm": getattr(args, "bti_lambda_norm", None),
        "bti_lambda_clean": getattr(args, "bti_lambda_clean", None),
        "bti_lambda_gen_ce": getattr(args, "bti_lambda_gen_ce", None),
        "bti_lambda_anti_target": getattr(args, "bti_lambda_anti_target", None),
        "bti_lambda_target": getattr(args, "bti_lambda_target", None),
        "bti_lambda_distill": getattr(args, "bti_lambda_distill", None),
        "bti_lambda_bn": getattr(args, "bti_lambda_bn", None),
        "bti_party_aware": getattr(args, "bti_party_aware", None),
        "bti_use_known_label": getattr(args, "bti_use_known_label", None),
        "bti_poison_fraction": getattr(args, "bti_poison_fraction", None),
        "bti_p_epochs": getattr(args, "bti_p_epochs", None),
        "bti_p_lr": getattr(args, "bti_p_lr", None),
        "bti_p_norm_bound": getattr(args, "bti_p_norm_bound", None),
        "bti_lambda_p_clean": getattr(args, "bti_lambda_p_clean", None),
        "bti_lambda_p_gen": getattr(args, "bti_lambda_p_gen", None),
        "bti_lambda_p_identity": getattr(args, "bti_lambda_p_identity", None),
        "bti_lambda_p_anti_target": getattr(args, "bti_lambda_p_anti_target", None),
        "bti_lambda_p_benign": getattr(args, "bti_lambda_p_benign", None),
        "mae_dim": getattr(args, "mae_dim", None),
        "mae_epochs": getattr(args, "mae_epochs", None),
        "k_cos": getattr(args, "k_cos", None),
        "swd_proj": getattr(args, "swd_proj", None),
        "vflmonitor_fast_eval": getattr(args, "vflmonitor_fast_eval", None),
        "vflmonitor_fast_batch_size": getattr(args, "vflmonitor_fast_batch_size", None),
        "center_loss_weight": getattr(args, "center_loss_weight", None),
        "bm_alloc": getattr(args, "bm_alloc", None),
        "output_root": getattr(args, "output_root", None),
        "output_dir": getattr(args, "output_dir", None),
        "base_run_dir": getattr(args, "base_run_dir", None),
        "base_run_name": getattr(args, "base_run_name", None),
        "base_run_suffix": getattr(args, "base_run_suffix", None),
        "base_checkpoint_path": getattr(args, "base_checkpoint_path", None),
        "checkpoint_path": getattr(args, "checkpoint_path", None),
        "checkpoint_alias_path": getattr(args, "checkpoint_alias_path", None),
        "checkpoint_root": getattr(args, "checkpoint_root", None),
        "checkpoint_save_policy": _resolve_checkpoint_save_policy(args),
    }
    _save_json(os.path.join(args.output_dir, "run_manifest.json"), manifest)

def _print_run_configuration(args, attacker_list, active_party, passive_party, steal_count, num_train_samples, num_train_batches):
    threshold_mode = Defense._resolve_threshold_mode(args)
    detector_mode = Defense._resolve_detector_mode(args)
    resolved_alpha_base = Defense._resolve_alpha_base(args, threshold_mode)
    lambda_mode = Defense._resolve_lambda_mode(args, threshold_mode)
    attacker_ids = [int(x) for x in attacker_list]
    alpha_label = "alpha_base(internal)" if threshold_mode == "adaptive_mc_pure" else "alpha0(base)"

    print("=" * 88)
    print(
        f"[Run] dataset={args.D} | parties={args.P} | classes={args.num_class} | epochs={args.epochs} | "
        f"batch_size={args.batch_size} | lr_main={getattr(args, 'lr_main', 2e-3):.4g} | "
        f"seed={getattr(args, 'seed', 'na')} | top_model_arch={_resolve_top_model_arch(args)} | device={args.device}"
    )
    print(
        f"[Run] attack={args.AM} | attackers={attacker_ids} | attacker_count={args.AN} | "
        f"attacker_loc={args.AL} | poison_start_epoch={args.start_poison_epoch} | "
        f"target_label={args.label} | steal_samples={steal_count} | "
        f"train_augment={getattr(args, 'train_augment', 'none')}"
    )
    print(
        f"[Run] defense={args.DM} | threshold_mode={threshold_mode} | {alpha_label}={resolved_alpha_base:.4f} | "
        f"lambda_mode={lambda_mode} | shrinkage=off | "
        f"mc_max_pairs={int(getattr(args, 'mc_max_pairs', 200000))}"
    )
    print(
        f"[Run] detector_mode={detector_mode} | passive_multiplicity={Defense._resolve_passive_multiplicity(args)} | "
        f"alpha_active={Defense._resolve_alpha_active(args):.4f} | alpha_family={Defense._resolve_alpha_family(args):.4f} | "
        f"shapley_value_function={Defense._resolve_shapley_value_function(args)} | "
        f"repair_mode={Defense._resolve_repair_mode(args)} | drop_baseline={Defense._resolve_drop_baseline(args)}"
    )
    if Defense._resolve_passive_multiplicity(args) == "auto":
        print("[Run] auto multiplicity will select BY -> Holm -> maxT from clean-reference feasibility.")
    if getattr(args, "reference_alpha", None) is not None:
        print(f"[Run] fixed_reference_alpha={float(args.reference_alpha):.4f}")
    if threshold_mode == "adaptive_mc_pure":
        print("[Run] adaptive_mc_pure uses the reverted legacy aggregation path and ignores gamma/severity-gate tuning.")
    if threshold_mode in {"adaptive_qs", "adaptive_mc", "adaptive_mc_pure"}:
        print("[Run] adaptive lambda is auto-computed from skew; lambda_skew/n0 args are ignored.")
    if getattr(args, "AM", None) == "TECB":
        print(
            "[Run][TECB] "
            f"known_target_count={getattr(args, 'tecb_known_target_count', None)} | "
            f"known_target_ratio={getattr(args, 'tecb_known_target_ratio', None)} | "
            f"cbp_start={getattr(args, 'tecb_cbp_start_epoch', None)} | "
            f"cbp_epochs={getattr(args, 'tecb_cbp_epochs', None)} | "
            f"enable_tga={getattr(args, 'tecb_enable_tga', None)} | "
            f"tga_start={getattr(args, 'tecb_tga_start_epoch', None)} | "
            f"tga_epochs={getattr(args, 'tecb_tga_epochs', None)} | "
            f"lambda_tga={getattr(args, 'tecb_lambda_tga', None)} | "
            f"tga_poison_multiplier={getattr(args, 'tecb_tga_poison_multiplier', None)} | "
            f"tga_loss_mode={getattr(args, 'tecb_tga_loss_mode', None)} | "
            f"eps={getattr(args, 'tecb_eps', None)} | "
            f"alpha={getattr(args, 'tecb_alpha', None)} | "
            f"delta_init={getattr(args, 'tecb_delta_init', None)} | "
            f"eval_scope={getattr(args, 'tecb_eval_scope', None)}"
        )
    print(
        f"[Run] active_party={active_party} | passive_party={passive_party} | bottom_dim={args.bottomModel_output_dim} | "
        f"act_flag={args.act} | train_samples={num_train_samples} | train_batches={num_train_batches}"
    )
    print(f"[Run] artifact_suffix={Defense.get_run_suffix(args)}")
    print(f"[Run] output_dir={args.output_dir}")
    print(f"[Run] checkpoint_dir={getattr(args, 'checkpoint_dir', None)}")
    if getattr(args, "poison_ratio", None) is not None:
        print(f"[Run] poison_ratio={args.poison_ratio}")
    print("=" * 88)

def _print_epoch_summary(epoch, total_epochs, phase, cum_loss, cum_acc, tot, epoch_start_time, extra_fields=None):
    samples = int(tot)
    denom = max(float(tot), 1.0)
    elapsed = _now() - epoch_start_time
    fields = [
        f"[Epoch {epoch+1}/{total_epochs}]",
        f"phase={phase}",
        f"samples={samples}",
        f"CE={cum_loss/denom:.4f}",
        f"ACC={cum_acc/denom:.4f}",
        f"elapsed={elapsed:.2f}s",
    ]
    if extra_fields:
        for key, value in extra_fields.items():
            fields.append(f"{key}={value}")
    print(" | ".join(fields))

def _maybe_train_ntl_lmae_parallel(args, defense_model, ntl_optimizer, vec, runtime_train=None):
    if args.DM != "NTL_LMAE" or not getattr(args, "ntl_parallel_train", False):
        return None
    if defense_model is None or ntl_optimizer is None or vec is None:
        return None
    t0 = _now()
    loss_value = defense_model.parallel_train_step(vec, ntl_optimizer)
    if runtime_train is not None:
        _runtime_add(runtime_train, "defense_s", _now() - t0)
    return loss_value

def _add_ntl_lmae_epoch_fields(extra_fields, args, cum_ntl_loss, ntl_count):
    if args.DM == "NTL_LMAE" and getattr(args, "ntl_parallel_train", False) and ntl_count > 0:
        extra_fields["ntl_lmae_loss"] = f"{cum_ntl_loss / max(float(ntl_count), 1.0):.6f}"

def _print_threshold_preview(static_class_dict, args, attacker_list, active_party):
    if static_class_dict is None:
        return

    target_class = int(getattr(args, "badvfl_target_class", args.label))
    if target_class not in static_class_dict:
        return

    preview_parties = []
    if 0 <= int(active_party) < args.P:
        preview_parties.append(int(active_party))
    for p in attacker_list:
        p = int(p)
        if 0 <= p < args.P and p not in preview_parties:
            preview_parties.append(p)
    for p in range(args.P):
        if p not in preview_parties:
            preview_parties.append(p)
    preview_parties = preview_parties[: min(args.P, 4)]

    print(f"[Threshold] preview_class={target_class} | mode={Defense._resolve_threshold_mode(args)}")
    for p in preview_parties:
        record = static_class_dict[target_class][p]
        print(
            f"[Threshold] class={target_class} | party={p} | n={record.get('n', 0)} | "
            f"source={record.get('skew_source', 'na')} | skew={record.get('skew', 0.0):.4f} | "
            f"skew_tilde={record.get('skew_tilde', 0.0):.4f} | lambda={record.get('lambda_value', 0.0):.4f} | "
            f"alpha_l={record.get('alpha_l', 0.0):.4f} | "
            f"alpha_u={record.get('alpha_u', 0.0):.4f} | lower={record.get('down_threshold', 0.0):.4f} | "
            f"upper={record.get('up_threshold', 0.0):.4f}"
        )

def _should_skip_bn_batch(batch_size, stage):
    size = int(batch_size)
    if size > 1:
        return False
    print(f"[Warn] skip {stage} batch with size={size} because BatchNorm requires at least 2 samples.")
    return True

def _need_train_shap_collection(args):
    return args.DM in ["SHAP", "XDM_DU", "XDM_DU_excluded", "XDM_DU_D"]

def _snapshot_clean_concat_embedding(vec_dict, num_party):
                                                                                               
    return torch.cat([vec_dict[p].detach() for p in range(num_party)], dim=1)

def _select_shapley_reference_embedding(
    clean_snapshot, received_embedding, args, clean_input_embedding=None
):
                                                                                     
    source = getattr(args, "shap_reference_source", "clean_snapshot")
    if source == "clean_snapshot":
        if clean_snapshot is None:
            raise RuntimeError("clean Shapley embedding snapshot is missing")
        return clean_snapshot
    if source == "received":
        if received_embedding is None:
            raise RuntimeError("received Shapley embedding is missing")
                                                                                      
        return received_embedding.detach()
    if source == "clean_input":
        reference = clean_input_embedding if clean_input_embedding is not None else clean_snapshot
        if reference is None:
            raise RuntimeError("clean-input Shapley embedding snapshot is missing")
        return reference
    raise ValueError(
        f"Unsupported Shapley reference source {source!r}; "
        "expected 'clean_snapshot', 'clean_input', or 'received'."
    )


def _snapshot_shared_base_reference_embeddings(vec_dict, clean_vec_dict, num_party):
                                                                             

                                                                                  
                                                                               
                                                                             
                                                 
       
    snapshot = _snapshot_clean_concat_embedding(vec_dict, num_party)
    clean_input = (
        _snapshot_clean_concat_embedding(clean_vec_dict, num_party)
        if clean_vec_dict is not None else None
    )
    return snapshot, clean_input

def _train_time_shapley_repair_enabled(args):
    return (
        bool(getattr(args, "train_time_shapley_repair", False)) and
        getattr(args, "DM", None) in {"XDM_DU", "XDM_DU_D"}
    )

def _resolve_train_time_shapley_start_epoch(args, start_poison_epoch):
    configured = int(getattr(args, "train_time_shapley_start_epoch", -1))
    if configured >= 0:
        return configured
    return int(start_poison_epoch)

def _should_update_train_time_shapley_policy(epoch, args, start_poison_epoch, current_policy):
    if not _train_time_shapley_repair_enabled(args):
        return False
    start_epoch = _resolve_train_time_shapley_start_epoch(args, start_poison_epoch)
    if int(epoch) < start_epoch:
        return False
    interval = max(1, int(getattr(args, "train_time_shapley_update_interval", 5)))
    if current_policy is None:
        return True
    return ((int(epoch) - start_epoch) % interval) == 0

def _train_time_candidate_parties(args):
    active_party = getattr(args, "active_party", None)
    if active_party is not None:
        candidates = [p for p in range(int(args.P)) if p != int(active_party)]
        if candidates:
            return candidates
    return list(range(int(args.P)))

def _mask_parties_for_all_samples(vec, parties, args):
    masked = vec.clone()
    d = int(args.bottomModel_output_dim)
    for party in parties:
        party = int(party)
        start, end = party * d, (party + 1) * d
        masked[:, start:end] = 0
    return masked

def _apply_embedding_attack_for_train_time(vec_dict, attack_method, attacker_list, attacker_target_device_dict,
                                           condition_idx, args):
    if condition_idx.numel() == 0:
        return
    condition_idx_device = condition_idx.to(device=args.device)
    if attack_method == "TIFS":
        for attacker in attacker_list:
            attacker_key = int(attacker)
            if attacker_key in attacker_target_device_dict:
                vec_dict[attacker_key][condition_idx_device] = _target_for_indexed_assignment(
                    attacker_target_device_dict[attacker_key],
                    condition_idx_device.numel(),
                )
    elif attack_method == "VILLIAN":
        for attacker in attacker_list:
            attacker_key = int(attacker)
            if attacker_key in attacker_target_device_dict:
                vec_dict[attacker_key][condition_idx_device] = (
                    vec_dict[attacker_key][condition_idx_device] +
                    attacker_target_device_dict[attacker_key]
                )

def _resolve_train_time_shapley_calibration_max_samples(args):
    configured = int(getattr(args, "train_time_shapley_calibration_max_samples_per_batch", 0))
    if configured > 0:
        return configured
                                                                                  
                                                                              
    if int(getattr(args, "P", 1)) >= 16:
        return 64
    return 0

def _slice_train_time_shapley_calibration_batch(x_in, y_in, id_in, max_samples):
    max_samples = int(max_samples)
    if max_samples <= 0 or int(x_in.size(0)) <= max_samples:
        return x_in, y_in, id_in, int(x_in.size(0))
    x_in = x_in[:max_samples]
    if torch.is_tensor(y_in):
        y_in = y_in[:max_samples]
    else:
        y_in = y_in[:max_samples]
    if id_in is not None:
        if torch.is_tensor(id_in):
            id_in = id_in[:max_samples]
        else:
            id_in = id_in[:max_samples]
    return x_in, y_in, id_in, max_samples

def _build_train_time_shapley_policy(model, poisoned_trainloader, args, attack_method, attack_component,
                                     attacker_list, attacker_target_device_dict, steal_id_cpu,
                                     epoch, runtime_train):
    calibration_batches = max(1, int(getattr(args, "train_time_shapley_calibration_batches", 4)))
    max_samples_per_batch = _resolve_train_time_shapley_calibration_max_samples(args)
    top_k = max(1, int(getattr(args, "train_time_shapley_top_k", 1)))
    candidates = _train_time_candidate_parties(args)
    if not candidates:
        return {"available": False, "reason": "no_candidate_parties", "epoch": int(epoch)}

    all_shapley_outer_dict = {outer_key: {} for outer_key in range(int(args.num_class))}
    for k in range(int(args.num_class)):
        all_shapley_outer_dict[k] = {
            key: torch.empty(0, device=args.device) for key in range(int(args.P))
        }

    calibration_vecs = []
    batches = 0
    model.eval()
    for batch in poisoned_trainloader:
        if batches >= calibration_batches:
            break
        if len(batch) == 3:
            x_in, y_in, id_in = batch
        else:
            x_in, y_in = batch
            id_in = None
        B = x_in.size(0)
        if _should_skip_bn_batch(B, f"{args.D}/train_time_shapley_policy"):
            continue

        batch_t0 = _now()
        x_in, y_in, id_in, B = _slice_train_time_shapley_calibration_batch(
            x_in, y_in, id_in, max_samples_per_batch
        )
        x_in = x_in.to(args.device)
        x_list_clean = Attack._split_for_parties(x_in, args.P, args.D)
        x_list = [part.clone() for part in x_list_clean]
        if attack_method == "BadVFL":
            x_list = attack_component.apply_batch_poison(x_list, id_in, attacker_list)

        with torch.no_grad():
            vec_dict = {p: model.bottommodels[p](x_list[p]) for p in range(int(args.P))}
            vec_shap_clean = _snapshot_clean_concat_embedding(vec_dict, int(args.P))
            vec_shap_input = None
            if getattr(args, "shap_reference_source", "clean_snapshot") == "clean_input":
                clean_dict = {
                    p: model.bottommodels[p](x_list_clean[p])
                    for p in range(int(args.P))
                }
                vec_shap_input = _snapshot_clean_concat_embedding(clean_dict, int(args.P))

            if id_in is None:
                condition_idx = torch.empty(0, dtype=torch.long, device="cpu")
            else:
                condition_idx, _, _ = _compute_batch_condition_indices(
                    id_in, y_in, steal_id_cpu, getattr(args, "badvfl_target_class", args.label)
                )
            _apply_embedding_attack_for_train_time(
                vec_dict,
                attack_method,
                attacker_list,
                attacker_target_device_dict,
                condition_idx,
                args,
            )
            vec = torch.cat([vec_dict[p] for p in range(int(args.P))], dim=1).detach()
            vec_shap_reference = _select_shapley_reference_embedding(
                vec_shap_clean, vec, args, clean_input_embedding=vec_shap_input
            )
            returned_shapley_outer_dict = Defense.do_shapley(model, vec_shap_reference, y_in, args)
        for k in range(int(args.num_class)):
            for p in range(int(args.P)):
                all_shapley_outer_dict[k][p] = torch.cat(
                    (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0
                )
        calibration_vecs.append(vec)
        batches += 1
        _runtime_add(runtime_train, "shapley_s", _now() - batch_t0)

    if batches == 0 or not calibration_vecs:
        return {"available": False, "reason": "no_calibration_batches", "epoch": int(epoch)}

    threshold_t0 = _now()
    static_class_dict = Defense.calculateAndDraw_distribution_of_shapley_value(
        all_shapley_outer_dict,
        args,
        tag=0,
        draw=False,
    )
    detector_context = None
    if Defense._uses_mc_pvalue_detector(args):
        detector_context = Defense.build_mc_pvalue_detector_context(
            all_shapley_outer_dict,
            static_class_dict,
            args,
        )
    _runtime_add(runtime_train, "threshold_compute_s", _now() - threshold_t0)

    risk = {int(p): 0.0 for p in candidates}
    fallback_risk = {int(p): 0.0 for p in candidates}
    abs_fallback_risk = {int(p): 0.0 for p in candidates}
    flagged_samples = 0
    total_samples = 0
    for vec in calibration_vecs:
        with torch.no_grad():
            logits = model.top(vec)
            pred_c = logits.argmax(1).detach().cpu()
            preded_shapley_dict = Defense.do_predicted_class_for_every_sample_shapley(model, vec, args)
            flagged_passive_dict, _, _, _ = Defense.how_many_data_over_threshold(
                preded_shapley_dict,
                static_class_dict,
                pred_c,
                args,
                detector_context=detector_context,
            )
        total_samples += int(vec.size(0))
        for flagged in flagged_passive_dict:
            flagged_set = {int(p) for p in flagged}
            if flagged_set:
                flagged_samples += 1
            for party in flagged_set:
                if party in risk:
                    risk[party] += 1.0
        for party in candidates:
            values = preded_shapley_dict[int(party)].detach()
            fallback_risk[int(party)] += float(values.clamp_min(0).mean().item())
            abs_fallback_risk[int(party)] += float(values.abs().mean().item())

    risk_source = "flagged_counts"
    if max(risk.values(), default=0.0) <= 0.0:
        risk_source = "predicted_shapley_fallback"
        risk = fallback_risk
        if max(risk.values(), default=0.0) <= 0.0:
            risk_source = "abs_predicted_shapley_fallback"
            risk = abs_fallback_risk

    ranked = sorted(risk.items(), key=lambda item: (-float(item[1]), int(item[0])))
    parties = [int(p) for p, _ in ranked[:min(top_k, len(ranked))]]
    policy = {
        "available": bool(parties),
        "reason": None if parties else "empty_ranked_parties",
        "epoch": int(epoch),
        "parties": parties,
        "party_risk": {str(int(p)): float(v) for p, v in risk.items()},
        "ranked_parties": [{"party": int(p), "risk": float(v)} for p, v in ranked],
        "risk_source": risk_source,
        "calibration_batches": int(batches),
        "calibration_samples": int(total_samples),
        "calibration_flagged_samples": int(flagged_samples),
        "candidate_parties": [int(p) for p in candidates],
        "calibration_max_samples_per_batch": int(max_samples_per_batch),
        "top_k": int(top_k),
    }
    artifact_path = os.path.join(
        args.artifact_dir,
        f"train_time_shapley_policy_epoch{int(epoch) + 1}_{Defense.get_run_suffix(args)}.json",
    )
    _save_json(artifact_path, policy)
    policy["artifact_path"] = artifact_path
    print(
        f"[TrainTimeShapley] epoch={int(epoch) + 1} | parties={parties} | "
        f"risk_source={risk_source} | flagged={flagged_samples}/{total_samples} | artifact={artifact_path}"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.train()
    return policy

def _train_time_shapley_augmentation_loss(model, vec, labels, main_pred, policy, args):
    if not _train_time_shapley_repair_enabled(args):
        return None, {}
    if not isinstance(policy, dict) or not policy.get("available") or not policy.get("parties"):
        return None, {}
    action = getattr(args, "train_time_shapley_action", "mask_zero")
    if action != "mask_zero":
        raise ValueError(f"Unsupported train_time_shapley_action={action!r}. First implementation supports mask_zero.")

    masked_vec = _mask_parties_for_all_samples(vec, policy["parties"], args)
    aug_logits = model.top(masked_vec)
    aug_ce = _supervised_ce_loss(aug_logits, labels, args)
    weighted_loss = float(getattr(args, "train_time_shapley_lambda", 0.5)) * aug_ce

    consistency_lambda = float(getattr(args, "train_time_shapley_consistency_lambda", 0.0))
    consistency_loss = torch.tensor(0.0, device=vec.device)
    if consistency_lambda > 0.0 and main_pred is not None:
        consistency_loss = F.kl_div(
            F.log_softmax(aug_logits, dim=1),
            F.softmax(main_pred.detach(), dim=1),
            reduction="batchmean",
        )
        weighted_loss = weighted_loss + consistency_lambda * consistency_loss

    return weighted_loss, {
        "aug_ce": float(aug_ce.detach().cpu().item()),
        "consistency": float(consistency_loss.detach().cpu().item()),
        "weighted_loss": float(weighted_loss.detach().cpu().item()),
        "parties": ",".join(str(int(p)) for p in policy.get("parties", [])),
        "risk_source": policy.get("risk_source"),
    }

def _add_train_time_shapley_epoch_fields(extra_fields, policy, cum_train_time_aug_loss, tot, args):
    if not _train_time_shapley_repair_enabled(args):
        return
    extra_fields["tts_aug_loss"] = f"{float(cum_train_time_aug_loss) / max(float(tot), 1.0):.4f}"
    if isinstance(policy, dict) and policy.get("available"):
        extra_fields["tts_party"] = ",".join(str(int(p)) for p in policy.get("parties", []))
        extra_fields["tts_source"] = str(policy.get("risk_source", "unknown"))
    else:
        extra_fields["tts_party"] = "none"
        extra_fields["tts_source"] = "unavailable"

def _make_fixed_reference_args(args):
    ref_args = copy.copy(args)
    ref_args.threshold_mode = "fixed_alpha"
    ref_args.alpha0 = None
    if getattr(args, "reference_alpha", None) is not None:
        ref_args.shap_alpha = float(args.reference_alpha)
    elif getattr(args, "shap_alpha", None) is not None:
        ref_args.shap_alpha = float(args.shap_alpha)
    else:
        ref_args.shap_alpha = float(Defense._resolve_fixed_alpha(args))
    return ref_args

def _build_threshold_variants(all_shapley_outer_dict, args, main_static_class_dict, main_detector_context=None):
    variants = {
        "current": {
            "label": f"{args.threshold_mode}",
            "static_class_dict": main_static_class_dict,
            "mode": args.threshold_mode,
            "alpha_base": Defense._resolve_alpha_base(args, args.threshold_mode),
            "alpha_base_source": Defense._resolve_alpha_base_source(args, args.threshold_mode),
            "detector_context": main_detector_context,
        }
    }

    if (
        getattr(args, "threshold_mode", "fixed_alpha") != "fixed_alpha"
        and not bool(
            getattr(args, "skip_threshold_reference_variant", False)
        )
    ):
        ref_args = _make_fixed_reference_args(args)
        fixed_ref_dict = Defense.calculateAndDraw_distribution_of_shapley_value(
            all_shapley_outer_dict,
            ref_args,
            tag=0,
            draw=False,
        )
        fixed_ref_path = Defense.save_static_class_dict_json(
            fixed_ref_dict,
            ref_args,
            prefix="train_thresholds_fixed_reference"
        )
        fixed_detector_context = None
        if Defense._uses_mc_pvalue_detector(args):
            fixed_detector_context = Defense.build_mc_pvalue_detector_context(
                all_shapley_outer_dict,
                fixed_ref_dict,
                ref_args,
            )
        variants["fixed_reference"] = {
            "label": f"fixed_alpha_ref({Defense._resolve_fixed_alpha(ref_args):.4f})",
            "static_class_dict": fixed_ref_dict,
            "mode": "fixed_alpha",
            "alpha_base": Defense._resolve_fixed_alpha(ref_args),
            "alpha_base_source": Defense._resolve_alpha_base_source(ref_args, "fixed_alpha"),
            "threshold_json": fixed_ref_path,
            "detector_context": fixed_detector_context,
        }
    return variants

def _summarize_threshold_variants(threshold_variants, args):
    payload = {}
    for name, info in threshold_variants.items():
        detector_context = info.get("detector_context") or {}
        detector_runtime = Defense.get_detector_runtime_metadata(args, detector_context)
        payload[name] = {
            "label": info.get("label"),
            "mode": info.get("mode"),
            "alpha_base": info.get("alpha_base"),
            "alpha_base_source": info.get("alpha_base_source"),
            "threshold_json": info.get("threshold_json"),
            "detector_mode": Defense._resolve_detector_mode(args),
            "effective_detector_mode": detector_runtime.get("effective_detector_mode"),
            "passive_multiplicity": Defense._resolve_passive_multiplicity(args),
            "effective_passive_multiplicity": detector_runtime.get("effective_passive_multiplicity"),
            "detector_runtime_selection": detector_runtime,
            "detector_feasibility": detector_context.get("feasibility"),
        }
    path = os.path.join(args.threshold_dir, f"threshold_variant_manifest_{Defense.get_run_suffix(args)}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    feasibility_path = os.path.join(
        args.threshold_dir,
        f"detector_feasibility_{Defense.get_run_suffix(args)}.json",
    )
    _save_json(
        feasibility_path,
        {
            "detector_mode": Defense._resolve_detector_mode(args),
            "passive_multiplicity": Defense._resolve_passive_multiplicity(args),
            "detector_runtime_selection": payload.get("current", {}).get("detector_runtime_selection"),
            "alpha_family": Defense._resolve_alpha_family(args),
            "variants": {
                name: info.get("detector_feasibility")
                for name, info in payload.items()
            },
        },
    )
    args.detector_feasibility_path = feasibility_path
    return path


def _save_threshold_variant_train_visuals(threshold_variants, args):
    if not threshold_variants:
        return None

    target_class = int(getattr(args, "badvfl_target_class", args.label))
    variant_items = []
    for name, info in threshold_variants.items():
        static_class_dict = info.get("static_class_dict")
        if static_class_dict is None or target_class not in static_class_dict:
            continue
        variant_items.append((name, info))

    if not variant_items:
        return None

    parties = np.arange(args.P)
    width = 0.8 / max(len(variant_items), 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metric_defs = [
        ("down_threshold", "Lower Threshold"),
        ("up_threshold", "Upper Threshold"),
        ("alpha_l", "Alpha L"),
        ("alpha_u", "Alpha U"),
    ]

    for ax, (metric_key, title) in zip(axes.flat, metric_defs):
        for idx, (_, info) in enumerate(variant_items):
            static_class_dict = info["static_class_dict"]
            values = [static_class_dict[target_class][p].get(metric_key, 0.0) for p in range(args.P)]
            offsets = parties - 0.4 + (width / 2.0) + (idx * width)
            ax.bar(offsets, values, width=width, label=info.get("label"))
        ax.set_title(f"{title} by Party")
        ax.set_xticks(parties)
        ax.set_xticklabels([f"P{p}" for p in range(args.P)])
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=max(1, len(labels)))
    fig.suptitle(f"Threshold Variant Overview for Target Class {target_class}")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    plot_path = os.path.join(
        args.compare_plot_dir,
        f"train_threshold_variant_overview_class_{target_class}_{Defense.get_run_suffix(args)}.png"
    )
    fig.savefig(plot_path)
    plt.close(fig)
    return plot_path

def _resolve_existing_checkpoint_path(run_dir, manifest=None):
    run_dir = os.path.abspath(run_dir)
    manifest = manifest or _load_json_if_exists(os.path.join(run_dir, "run_manifest.json")) or {}
    manifest_path = manifest.get("checkpoint_path")
    if manifest_path and os.path.exists(manifest_path):
        return manifest_path
    if manifest_path and not os.path.isabs(manifest_path):
        candidate = os.path.abspath(os.path.join(run_dir, manifest_path))
        if os.path.exists(candidate):
            return candidate
    run_suffix = manifest.get("run_suffix")
    if run_suffix:
        candidate = os.path.join(run_dir, "checkpoints", f"run_bundle_{run_suffix}.pt")
        if os.path.exists(candidate):
            return candidate
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    if os.path.isdir(checkpoint_dir):
        candidates = sorted(
            os.path.join(checkpoint_dir, name)
            for name in os.listdir(checkpoint_dir)
            if name.startswith("run_bundle_") and name.endswith(".pt")
        )
        if len(candidates) == 1:
            return candidates[0]
    raise FileNotFoundError(f"checkpoint not found under {run_dir}")

def _scenario_identity_dict(args):
    identity = {
        "dataset": getattr(args, "D", None),
        "parties": getattr(args, "P", None),
        "epochs": getattr(args, "epochs", None),
        "batch_size": getattr(args, "batch_size", None),
        "seed": getattr(args, "seed", None),
        "lr_main": getattr(args, "lr_main", None),
        "class_weight_mode": getattr(args, "class_weight_mode", None),
        "class_weight_power": getattr(args, "class_weight_power", None),
        "class_weight_max": getattr(args, "class_weight_max", None),
        "attack": getattr(args, "AM", None),
        "attacker_count": getattr(args, "AN", None),
        "attacker_location": getattr(args, "AL", None),
        "target_label": getattr(args, "label", None),
        "poison_ratio": getattr(args, "poison_ratio", None),
        "bottomModel_output_dim": getattr(args, "bottomModel_output_dim", None),
        "image_bottom_arch": getattr(args, "image_bottom_arch", None),
        "train_augment": getattr(args, "train_augment", "none"),
        "top_model_arch": _resolve_top_model_arch(args),
        "party_dropout_p": float(getattr(args, "party_dropout_p", 0.0)),
        "party_dropout_mode": getattr(args, "party_dropout_mode", "independent"),
        "bm_alloc": getattr(args, "bm_alloc", None),
        "train_time_shapley_repair": getattr(args, "train_time_shapley_repair", None),
        "train_time_shapley_action": getattr(args, "train_time_shapley_action", None),
        "train_time_shapley_start_epoch": getattr(args, "train_time_shapley_start_epoch", None),
        "train_time_shapley_update_interval": getattr(args, "train_time_shapley_update_interval", None),
        "train_time_shapley_calibration_batches": getattr(args, "train_time_shapley_calibration_batches", None),
        "train_time_shapley_calibration_max_samples_per_batch": getattr(args, "train_time_shapley_calibration_max_samples_per_batch", None),
        "train_time_shapley_top_k": getattr(args, "train_time_shapley_top_k", None),
        "train_time_shapley_lambda": getattr(args, "train_time_shapley_lambda", None),
        "train_time_shapley_consistency_lambda": getattr(args, "train_time_shapley_consistency_lambda", None),
    }
    if getattr(args, "AM", None) == "BadVFL":
        identity.update({
            "badvfl_implementation_version": BADVFL_IMPLEMENTATION_VERSION,
            "badvfl_rn": getattr(args, "badvfl_rn", None),
            "badvfl_selection": getattr(args, "badvfl_selection", None),
            "badvfl_label_source": getattr(args, "badvfl_label_source", None),
            "badvfl_probe_top_k": getattr(args, "badvfl_probe_top_k", None),
            "badvfl_forced_source_classes": getattr(args, "badvfl_forced_source_classes", None),
            "badvfl_forced_target_class": getattr(args, "badvfl_forced_target_class", None),
            "badvfl_min_target_pool": getattr(args, "badvfl_min_target_pool", None),
            "badvfl_target_pool_fallback": getattr(args, "badvfl_target_pool_fallback", None),
            "badvfl_aux_per_class": getattr(args, "badvfl_aux_per_class", None),
            "badvfl_window_size": getattr(args, "badvfl_window_size", None),
            "badvfl_trigger_strength": getattr(args, "badvfl_trigger_strength", None),
            "badvfl_trigger_objective": getattr(args, "badvfl_trigger_objective", None),
            "badvfl_trigger_steps": getattr(args, "badvfl_trigger_steps", None),
            "badvfl_trigger_lr": getattr(args, "badvfl_trigger_lr", None),
            "badvfl_target_loss_weight": getattr(args, "badvfl_target_loss_weight", None),
            "badvfl_eval_scope": getattr(args, "badvfl_eval_scope", None),
            "badvfl_surrogate_epochs": getattr(args, "badvfl_surrogate_epochs", None),
            "badvfl_surrogate_hidden": getattr(args, "badvfl_surrogate_hidden", None),
            "badvfl_tabular_trigger_fraction": getattr(args, "badvfl_tabular_trigger_fraction", None),
            "badvfl_tabular_trigger_std_mult": getattr(args, "badvfl_tabular_trigger_std_mult", None),
            "badvfl_class_pair_max_samples": getattr(args, "badvfl_class_pair_max_samples", None),
            "badvfl_poison_count": getattr(args, "badvfl_poison_count", None),
            "badvfl_budget_min_target_ratio": getattr(args, "badvfl_budget_min_target_ratio", None),
            "badvfl_budget_min_source_ratio": getattr(args, "badvfl_budget_min_source_ratio", None),
            "badvfl_budget_min_poison_count": getattr(args, "badvfl_budget_min_poison_count", None),
        })
    if getattr(args, "AM", None) == "TECB":
        identity.update({
            "tecb_implementation_version": TECB_IMPLEMENTATION_VERSION,
            "tecb_known_target_count": getattr(args, "tecb_known_target_count", None),
            "tecb_known_target_ratio": getattr(args, "tecb_known_target_ratio", None),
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
        })
    return identity

def _shared_base_registry_path(args):
    return os.path.join(
        _resolve_output_root(getattr(args, "output_root", None)),
        "_shared_base_registry.json",
    )

def _shared_base_scenario_key(args):
    return json.dumps(_scenario_identity_dict(args), sort_keys=True, separators=(",", ":"))

def _safe_checkpoint_token(value):
    text = "none" if value is None else str(value)
    safe = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_", "."):
            safe.append(ch)
        else:
            safe.append("_")
    token = "".join(safe).strip("._")
    return token or "none"

def _checkpoint_alias_method_key(method):
    return _safe_checkpoint_token(str(method or "unknown").lower())

def _checkpoint_alias_dir(args, method=None):
    method_key = _checkpoint_alias_method_key(method or getattr(args, "DM", None))
    party_token = f"P{_safe_checkpoint_token(getattr(args, 'P', None))}"
    seed_token = f"seed{_safe_checkpoint_token(getattr(args, 'seed', None))}"
    return os.path.join(
        _resolve_checkpoint_root(getattr(args, "checkpoint_root", None)),
        "newest",
        _safe_checkpoint_token(getattr(args, "D", None)),
        _safe_checkpoint_token(getattr(args, "AM", None)),
        party_token,
        seed_token,
        method_key,
    )

def _checkpoint_alias_metadata_path(args, method=None):
    return os.path.join(_checkpoint_alias_dir(args, method=method), "checkpoint.json")

def _checkpoint_alias_link_path(args, method=None):
    return os.path.join(_checkpoint_alias_dir(args, method=method), "latest.pt")

def _should_track_newest_checkpoint(args):
    return str(getattr(args, "DM", None)) in NEWEST_CHECKPOINT_METHODS

def _alias_scenario_matches(alias_payload, args):
    scenario = (alias_payload or {}).get("scenario_identity")
    if not isinstance(scenario, dict):
        return False
    optional_keys = {
        "image_bottom_arch",
        "badvfl_rn",
        "badvfl_selection",
        "badvfl_label_source",
        "badvfl_probe_top_k",
        "badvfl_forced_source_classes",
        "badvfl_forced_target_class",
        "badvfl_min_target_pool",
        "badvfl_target_pool_fallback",
        "badvfl_aux_per_class",
        "badvfl_window_size",
        "badvfl_trigger_strength",
        "badvfl_trigger_objective",
        "badvfl_trigger_steps",
        "badvfl_trigger_lr",
        "badvfl_target_loss_weight",
        "badvfl_eval_scope",
        "badvfl_surrogate_epochs",
        "badvfl_surrogate_hidden",
        "badvfl_tabular_trigger_fraction",
        "badvfl_tabular_trigger_std_mult",
        "badvfl_class_pair_max_samples",
        "badvfl_poison_count",
        "badvfl_budget_min_target_ratio",
        "badvfl_budget_min_source_ratio",
        "badvfl_budget_min_poison_count",
    }
    for key, expected in _scenario_identity_dict(args).items():
        actual = scenario.get(key)
        expected = _with_scenario_default_for_missing(key, expected)
        actual = _with_scenario_default_for_missing(key, actual)
        if actual is None and key in optional_keys:
            continue
        if not _match_manifest_value(expected, actual):
            return False
    return True

def _try_refresh_latest_hardlink(source_path, link_path):
    result = {
        "latest_pt_path": os.path.abspath(link_path),
        "latest_pt_kind": None,
        "latest_pt_error": None,
    }
    try:
        source_abs = os.path.abspath(source_path)
        link_abs = os.path.abspath(link_path)
        if source_abs == link_abs:
            result["latest_pt_kind"] = "source"
            return result

        os.makedirs(os.path.dirname(link_abs), exist_ok=True)
        if os.path.lexists(link_abs):
            os.remove(link_abs)
        os.link(source_abs, link_abs)
        result["latest_pt_kind"] = "hardlink"
    except OSError as exc:
        result["latest_pt_error"] = str(exc)
    return result

def _write_checkpoint_alias(args, checkpoint_path):
    if checkpoint_path is None or not _should_track_newest_checkpoint(args):
        return None

    method = str(getattr(args, "DM", None))
    alias_dir = _checkpoint_alias_dir(args, method=method)
    os.makedirs(alias_dir, exist_ok=True)

    link_info = _try_refresh_latest_hardlink(
        checkpoint_path,
        _checkpoint_alias_link_path(args, method=method),
    )
    checkpoint_abs = os.path.abspath(checkpoint_path)
    latest_path = link_info.get("latest_pt_path")
    usable_latest_path = latest_path if latest_path and os.path.exists(latest_path) else None
    alias_payload = {
        "format_version": 1,
        "method": method,
        "method_key": _checkpoint_alias_method_key(method),
        "checkpoint_path": checkpoint_abs,
        "preferred_checkpoint_path": usable_latest_path or checkpoint_abs,
        "run_dir": os.path.abspath(getattr(args, "output_dir", "")) if getattr(args, "output_dir", None) else None,
        "run_name": getattr(args, "run_name", None),
        "run_suffix": Defense.get_run_suffix(args),
        "run_timestamp": getattr(args, "run_timestamp", None),
        "scenario_identity": _scenario_identity_dict(args),
        "checkpoint_root": _resolve_checkpoint_root(getattr(args, "checkpoint_root", None)),
        "alias_dir": os.path.abspath(alias_dir),
        "latest_pt_path": usable_latest_path,
        "latest_pt_kind": link_info.get("latest_pt_kind"),
        "latest_pt_error": link_info.get("latest_pt_error"),
    }

    metadata_path = _checkpoint_alias_metadata_path(args, method=method)
    _save_json(metadata_path, alias_payload)
    with open(os.path.join(alias_dir, "checkpoint_path.txt"), "w", encoding="utf-8") as f:
        f.write((usable_latest_path or checkpoint_abs) + "\n")
    print(f"[Output] newest checkpoint alias updated at {metadata_path}")
    if link_info.get("latest_pt_error"):
        print(f"[Warn] latest.pt hardlink not created: {link_info['latest_pt_error']}")
    return metadata_path

def _load_checkpoint_alias(args, method):
    path = _checkpoint_alias_metadata_path(args, method=method)
    payload = _load_json_if_exists(path)
    if not isinstance(payload, dict):
        return None
    payload["_metadata_path"] = path
    return payload

def _resolve_alias_checkpoint_path(alias_payload):
    candidates = [
        alias_payload.get("preferred_checkpoint_path"),
        alias_payload.get("checkpoint_path"),
        alias_payload.get("latest_pt_path"),
    ]
    alias_dir = alias_payload.get("alias_dir")
    if alias_dir:
        candidates.append(os.path.join(alias_dir, "latest.pt"))
    metadata_path = alias_payload.get("_metadata_path")
    if metadata_path:
        metadata_dir = os.path.dirname(os.path.abspath(metadata_path))
        candidates.append(os.path.join(metadata_dir, "latest.pt"))
        pointer_path = os.path.join(metadata_dir, "checkpoint_path.txt")
        if os.path.exists(pointer_path):
            try:
                with open(pointer_path, "r", encoding="utf-8") as f:
                    candidates.append(f.read().strip())
            except OSError:
                pass
    for path in candidates:
        if not path:
            continue
        path = os.path.abspath(path)
        if os.path.exists(path):
            return path
    return None

def _lookup_newest_shared_base_checkpoint(args):
    alias_payload = _load_checkpoint_alias(args, "NONE")
    if alias_payload is None:
        return None, None, None
    if str(alias_payload.get("method")) != "NONE":
        return None, None, None
    if not _alias_scenario_matches(alias_payload, args):
        return None, None, None

    checkpoint_path = _resolve_alias_checkpoint_path(alias_payload)
    if checkpoint_path is None:
        return None, None, None

    bundle = torch.load(checkpoint_path, map_location="cpu")
    method = ((bundle.get("defense") or {}).get("method")) or "NONE"
    if method != "NONE":
        return None, None, None
    _validate_top_model_arch_compat(
        args,
        _checkpoint_top_model_arch(bundle),
        checkpoint_path,
    )

    run_dir = alias_payload.get("run_dir") or bundle.get("output_dir")
    if not run_dir:
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(checkpoint_path)))
    run_dir = os.path.abspath(run_dir)
    manifest = _load_json_if_exists(os.path.join(run_dir, "run_manifest.json")) or {}
    if manifest and manifest.get("defense") != "NONE":
        return None, None, None

    _apply_base_reference(args, run_dir, manifest, checkpoint_path)
    return run_dir, manifest, checkpoint_path

def _manifest_top_model_arch(manifest):
    return (manifest or {}).get("top_model_arch") or LEGACY_TOP_MODEL_ARCH

def _checkpoint_top_model_arch(bundle, manifest=None):
    model_payload = (bundle or {}).get("model", {}) or {}
    return model_payload.get("top_model_arch") or _manifest_top_model_arch(manifest)

def _validate_top_model_arch_compat(args, actual_arch, source):
    expected_arch = _resolve_top_model_arch(args)
    if actual_arch != expected_arch:
        raise ValueError(
            f"top_model_arch mismatch for {source}: expected {expected_arch!r}, got {actual_arch!r}. "
            "Use a matching base checkpoint/run directory or rerun the DM=NONE base."
        )

def _load_shared_base_registry(args):
    registry = _load_json_if_exists(_shared_base_registry_path(args))
    return registry if isinstance(registry, dict) else {}

def _save_shared_base_registry(args, registry):
    _save_json(_shared_base_registry_path(args), registry)

def _register_shared_base_checkpoint(args, run_dir, checkpoint_path):
    if _resolve_protocol(args) != SHARED_BASE_PROTOCOL or getattr(args, "DM", None) != "NONE":
        return
    if checkpoint_path is None:
        return

    manifest = _load_json_if_exists(os.path.join(run_dir, "run_manifest.json")) or {}
    registry = _load_shared_base_registry(args)
    registry[_shared_base_scenario_key(args)] = {
        "run_dir": os.path.abspath(run_dir),
        "run_name": manifest.get("run_name"),
        "run_suffix": manifest.get("run_suffix"),
        "checkpoint_path": checkpoint_path,
    }
    _save_shared_base_registry(args, registry)

def _lookup_registered_shared_base(args):
    registry = _load_shared_base_registry(args)
    entry = registry.get(_shared_base_scenario_key(args))
    if not isinstance(entry, dict):
        return None, None, None

    run_dir = entry.get("run_dir")
    checkpoint_path = entry.get("checkpoint_path")
    if not run_dir and checkpoint_path:
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(checkpoint_path)))
    if not run_dir:
        return None, None, None

    manifest = _load_json_if_exists(os.path.join(run_dir, "run_manifest.json")) or {}
    if manifest.get("defense") != "NONE":
        return None, None, None

    try:
        resolved_checkpoint_path = _resolve_existing_checkpoint_path(run_dir, manifest)
    except FileNotFoundError:
        if checkpoint_path and os.path.exists(checkpoint_path):
            resolved_checkpoint_path = checkpoint_path
        else:
            return None, None, None

    _apply_base_reference(args, run_dir, manifest, resolved_checkpoint_path)
    return run_dir, manifest, resolved_checkpoint_path

def _match_manifest_value(expected, actual):
    if expected is None and actual is None:
        return True
    if expected is None or actual is None:
        return False
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            return float(expected) == float(actual)
        except (TypeError, ValueError):
            return str(expected) == str(actual)
    return expected == actual

def _with_scenario_default_for_missing(key, value):
    if value is not None:
        return value
    defaults = {
        "class_weight_mode": "none",
        "class_weight_power": 1.0,
        "class_weight_max": 0.0,
        "party_dropout_p": 0.0,
        "party_dropout_mode": "independent",
        "train_augment": "none",
        "train_time_shapley_repair": False,
        "train_time_shapley_action": "mask_zero",
        "train_time_shapley_start_epoch": -1,
        "train_time_shapley_update_interval": 5,
        "train_time_shapley_calibration_batches": 4,
        "train_time_shapley_calibration_max_samples_per_batch": 0,
        "train_time_shapley_top_k": 1,
        "train_time_shapley_lambda": 0.5,
        "train_time_shapley_consistency_lambda": 0.0,
        "tecb_implementation_version": TECB_IMPLEMENTATION_VERSION,
        "tecb_known_target_count": 4,
        "tecb_known_target_ratio": 0.001,
        "tecb_cbp_start_epoch": 0,
        "tecb_cbp_epochs": 50,
        "tecb_enable_tga": False,
        "tecb_tga_start_epoch": -1,
        "tecb_tga_epochs": 20,
        "tecb_lambda_tga": 10.0,
        "tecb_tga_poison_multiplier": 1.0,
        "tecb_tga_loss_mode": "target_ce",
        "tecb_eps": 1.0,
        "tecb_alpha": 0.05,
        "tecb_delta_init": "zero",
        "tecb_eval_scope": "non_target",
    }
    return defaults.get(key, value)

def _manifest_matches_shared_base_scenario(manifest, args):
    if not manifest:
        return False
    if manifest.get("defense") != "NONE":
        return False

    optional_keys = {
        "image_bottom_arch",
        "badvfl_rn",
        "badvfl_selection",
        "badvfl_label_source",
        "badvfl_probe_top_k",
        "badvfl_forced_source_classes",
        "badvfl_forced_target_class",
        "badvfl_min_target_pool",
        "badvfl_target_pool_fallback",
        "badvfl_aux_per_class",
        "badvfl_window_size",
        "badvfl_trigger_strength",
        "badvfl_trigger_objective",
        "badvfl_trigger_steps",
        "badvfl_trigger_lr",
        "badvfl_target_loss_weight",
        "badvfl_eval_scope",
        "badvfl_surrogate_epochs",
        "badvfl_surrogate_hidden",
        "badvfl_tabular_trigger_fraction",
        "badvfl_tabular_trigger_std_mult",
        "badvfl_class_pair_max_samples",
        "badvfl_poison_count",
        "badvfl_budget_min_target_ratio",
        "badvfl_budget_min_source_ratio",
        "badvfl_budget_min_poison_count",
    }
    for key, expected in _scenario_identity_dict(args).items():
        if key not in manifest and key in optional_keys:
            continue
        actual = _manifest_top_model_arch(manifest) if key == "top_model_arch" else manifest.get(key)
        expected = _with_scenario_default_for_missing(key, expected)
        actual = _with_scenario_default_for_missing(key, actual)
        if not _match_manifest_value(expected, actual):
            return False
    return True

def _apply_base_reference(args, run_dir, manifest, checkpoint_path):
    args.base_run_dir = os.path.abspath(run_dir)
    args.base_run_name = manifest.get("run_name")
    args.base_run_suffix = manifest.get("run_suffix")
    args.base_checkpoint_path = checkpoint_path

def _find_existing_shared_base_run(args):
    if getattr(args, "base_checkpoint_path", None):
        checkpoint_path = os.path.abspath(args.base_checkpoint_path)
        bundle = torch.load(checkpoint_path, map_location="cpu")
        method = ((bundle.get("defense") or {}).get("method")) or "NONE"
        if method != "NONE":
            raise ValueError("shared_base requires a base checkpoint produced with DM=NONE.")
        run_dir = bundle.get("output_dir") or os.path.dirname(os.path.dirname(checkpoint_path))
        manifest = _load_json_if_exists(os.path.join(run_dir, "run_manifest.json")) or {}
        _validate_top_model_arch_compat(
            args,
            _checkpoint_top_model_arch(bundle, manifest),
            checkpoint_path,
        )
        _apply_base_reference(args, run_dir, manifest, checkpoint_path)
        return run_dir, manifest, checkpoint_path

    if getattr(args, "base_run_dir", None):
        run_dir = os.path.abspath(args.base_run_dir)
        manifest = _load_json_if_exists(os.path.join(run_dir, "run_manifest.json")) or {}
        if manifest.get("defense") != "NONE":
            raise ValueError("shared_base requires base_run_dir to point to a DM=NONE run.")
        _validate_top_model_arch_compat(args, _manifest_top_model_arch(manifest), run_dir)
        checkpoint_path = _resolve_existing_checkpoint_path(run_dir, manifest)
        _apply_base_reference(args, run_dir, manifest, checkpoint_path)
        return run_dir, manifest, checkpoint_path

    run_dir, manifest, checkpoint_path = _lookup_newest_shared_base_checkpoint(args)
    if checkpoint_path is not None:
        return run_dir, manifest, checkpoint_path

    run_dir, manifest, checkpoint_path = _lookup_registered_shared_base(args)
    if checkpoint_path is not None:
        return run_dir, manifest, checkpoint_path

    output_root = _resolve_output_root(getattr(args, "output_root", None))
    candidates = []
    for root, _, files in os.walk(output_root):
        if "run_manifest.json" not in files:
            continue
        manifest_path = os.path.join(root, "run_manifest.json")
        manifest = _load_json_if_exists(manifest_path)
        if not _manifest_matches_shared_base_scenario(manifest, args):
            continue
        checkpoint_path = _resolve_existing_checkpoint_path(root, manifest)
        timestamp = manifest.get("run_timestamp") or ""
        candidates.append((timestamp, root, manifest, checkpoint_path))

    if not candidates:
        return None, None, None

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, run_dir, manifest, checkpoint_path = candidates[0]
    _apply_base_reference(args, run_dir, manifest, checkpoint_path)
    return run_dir, manifest, checkpoint_path

def _load_training_data_bundle(args):
    attacker_list, active_party, _ = _attach_party_roles(args)
    data.set_party_num(args.P)
    data.set_bm_alloc(args.bm_alloc)
    data.set_bm_party_roles(attacker_list, active_party)
    (
        trainloader,
        testloader,
        input_size,
        num_class,
        trn_x,
        trn_y,
        dl_train_set,
        poisoned_trainloader,
        val_x,
        val_y,
        dl_val_set,
        poisoned_testloader,
    ) = data.get_data(args.D, args.batch_size)
    args.num_class = num_class
    _save_dataset_audit_if_available(args)
    _attach_supervised_class_weights(args, trn_y)
    return {
        "trainloader": trainloader,
        "testloader": testloader,
        "input_size": input_size,
        "num_class": num_class,
        "trn_x": trn_x,
        "trn_y": trn_y,
        "dl_train_set": dl_train_set,
        "poisoned_trainloader": poisoned_trainloader,
        "val_x": val_x,
        "val_y": val_y,
        "dl_val_set": dl_val_set,
        "poisoned_testloader": poisoned_testloader,
    }

def _build_model_for_args(args):
    if args.D in ["CIFAR10", "CINIC10", "Imagenette"]:
        return tms.Model(args)
    if args.D in ["BM", "NUSWIDE"]:
        return tms.Model(args, feature_slices=data.FEATURE_SLICES)
    raise ValueError(f"Unsupported dataset {args.D!r}")


_DUAL_VALUE_KEYS = ("predicted_probability", "logit_margin")


def _empty_shapley_reference_dict(args, device=None):
    target_device = device or args.device
    return {
        class_idx: {
            participant: torch.empty(0, device=target_device)
            for participant in range(args.P)
        }
        for class_idx in range(args.num_class)
    }


def _dual_value_union_enabled(args):
    return (
        args.DM == "XDM_DU"
        and Defense._resolve_dual_value_union(args)
    )


def _reference_cleaning_enabled(args):
    return getattr(args, "reference_cleaning", "none") in {
        "ashman_margin", "mc_relative", "single_target_top_d", *FUSED_MODES,
        "purity_gated_top_d"
    }


def _needs_dual_shapley_collection(args):
    return _dual_value_union_enabled(args) or _reference_cleaning_enabled(args)


def _append_shapley_references(destination, source, args):
    for class_idx in range(args.num_class):
        for participant in range(args.P):
            destination[class_idx][participant] = torch.cat(
                (
                    destination[class_idx][participant],
                    source[class_idx][participant],
                ),
                dim=0,
            )


def _apply_reference_cleaning(state, args):
                                                                                   
    cleaning = getattr(args, "reference_cleaning", "none")
    calibration = getattr(args, "reference_calibration", "kept")
    if (cleaning == "purity_gated_top_d") != (calibration == "purity_excluded"):
        raise ValueError("purity_gated_top_d and purity_excluded must be used together")
    if (getattr(args, "reference_calibration", "kept") == "certified_excluded"
            and getattr(args, "reference_cleaning", "none") not in FUSED_MODES):
        raise ValueError("certified_excluded requires a fused cleaning mode")
    if not _reference_cleaning_enabled(args):
        if getattr(args, "reference_calibration", "kept") == "all_received":
            diagnostics = {
                "method": getattr(args, "reference_cleaning", "none"),
                "reference_calibration": "all_received",
                "rule_uses_oracle": False,
                "cells": [],
                "rows_removed_per_class": {},
            }
            diagnostics_path = os.path.join(args.output_dir, "reference_cleaning.json")
            _save_json(diagnostics_path, diagnostics)
            args.reference_cleaning_diagnostics_path = diagnostics_path
            state["reference_cleaning_diagnostics"] = diagnostics
            return diagnostics
        return None

    dual_references = state.get("dual_shapley_references")
    if dual_references is not None and "logit_margin" in dual_references:
        margin_references = dual_references["logit_margin"]
    elif Defense._resolve_shapley_value_function(args) == "logit_margin":
        margin_references = state.get("all_shapley_outer_dict")
    else:
        raise ValueError(
            "ashman_margin cleaning requires logit-margin Shapley references; "
            "enable --dual_value_union or set --shapley_value_function logit_margin."
        )
    if not margin_references:
        raise ValueError("ashman_margin cleaning found no collected references")

    cleaning_method = getattr(args, "reference_cleaning", "ashman_margin")
    if cleaning_method == "ashman_margin":
        removal_masks, cells, rows_removed = ashman_removal_masks(
            margin_references,
            d_min=float(getattr(args, "reference_cleaning_d_min", 3.5)),
            max_fraction=float(getattr(args, "reference_cleaning_max_fraction", 0.5)),
        )
    elif cleaning_method == "single_target_top_d":
        removal_masks, cells, rows_removed = single_target_top_d_removal_masks(
            margin_references,
            max_fraction=float(getattr(args, "reference_cleaning_max_fraction", 0.5)),
        )
    elif cleaning_method == "purity_gated_top_d":
        embeddings = {c: {p: torch.cat(chunks).numpy() for p, chunks in refs.items()}
                      for c, refs in state["fused_reference_embeddings"].items()}
        removal_masks, cells, rows_removed, purity_audit = purity_gated_removal_masks(
            embeddings, margin_references,
            max_fraction=float(getattr(args, "reference_cleaning_max_fraction", 0.5)),
        )
        fused_audit = purity_audit["fused_audit"]
        if purity_audit["branch"] in {"B2", "B3_fail"}:
            diagnostics = {
                "method": cleaning_method, "reference_calibration": calibration,
                "rule_uses_oracle": False, "cells": cells,
                "rows_removed_per_class": {str(c): int(n) for c, n in rows_removed.items()},
                "branch": purity_audit["branch"], "g3": purity_audit["g3"],
                "k_U": purity_audit["k_U"], "n_U": purity_audit["n_U"],
                "purity_passed": purity_audit["purity_passed"],
                "selected_cell": purity_audit["selected_cell"],
                "frozen_rows_removed": purity_audit["frozen_rows_removed"],
            }
            diagnostics_path = os.path.join(args.output_dir, "reference_cleaning.json")
            _save_json(diagnostics_path, diagnostics)
            args.reference_cleaning_diagnostics_path = diagnostics_path
            state["reference_cleaning_diagnostics"] = diagnostics
            return diagnostics
    elif cleaning_method in FUSED_MODES:
        embeddings = {c: {p: torch.cat(chunks).numpy() for p, chunks in refs.items()}
                      for c, refs in state["fused_reference_embeddings"].items()}
        removal_masks, cells, rows_removed, fused_audit = fused_removal_masks(
            embeddings, margin_references, cleaning_method,
            max_fraction=float(getattr(args, "reference_cleaning_max_fraction", 0.5)),
        )
    elif cleaning_method == "mc_relative":
        class_ids = sorted(margin_references, key=int)
        party_ids = sorted(next(iter(margin_references.values())), key=int)
        label_chunks = []
        margin_chunks = []
        for class_id in class_ids:
            party_refs = margin_references[class_id]
            counts = {int(party): int(party_refs[party].numel()) for party in party_refs}
            if len(set(counts.values())) != 1:
                raise ValueError(f"reference lengths do not align for class {class_id}")
            label_chunks.append(np.full(counts[party_ids[0]], int(class_id), dtype=np.int64))
            margin_chunks.append(np.column_stack([
                party_refs[party].detach().cpu().numpy().reshape(-1)
                for party in party_ids
            ]))
        labels_numpy = np.concatenate(label_chunks) if label_chunks else np.empty(0, dtype=np.int64)
        margins_numpy = np.concatenate(margin_chunks, axis=0) if margin_chunks else np.empty((0, len(party_ids)))
        cache_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "experiments", "mine", "results", "reference_cleaning_threshold_study",
            "mc_critical_values.csv",
        )
        if not os.path.isfile(cache_path):
            raise FileNotFoundError(
                "mc_relative requires the preregistered Monte-Carlo cache at "
                f"{cache_path}; run tools/study_reference_thresholds.py --stage dev first"
            )
        removal_vector, cells = calibrated_relative_rule(
            margins_numpy,
            labels_numpy,
            load_critical_table(cache_path),
            alpha_fwer=0.05,
            k=4.0,
            max_fraction=float(getattr(args, "reference_cleaning_max_fraction", 0.5)),
        )
        removal_masks = {
            int(class_id): removal_vector[labels_numpy == int(class_id)]
            for class_id in class_ids
        }
        rows_removed = {
            int(class_id): int(removal_masks[int(class_id)].sum())
            for class_id in class_ids
        }
    else:
        raise ValueError(f"unknown reference-cleaning mode {cleaning_method!r}")
    removal_masks = {
        int(class_idx): torch.as_tensor(mask, dtype=torch.bool)
        for class_idx, mask in removal_masks.items()
    }

    torch_keep_masks = {
        class_idx: torch.as_tensor(~mask, dtype=torch.bool)
        for class_idx, mask in removal_masks.items()
    }
    seen_reference_dicts = set()
    reference_dicts = []
    if state.get("all_shapley_outer_dict") is not None:
        reference_dicts.append(state["all_shapley_outer_dict"])
    for branch_references in (dual_references or {}).values():
        reference_dicts.append(branch_references)
    for references in reference_dicts:
        if id(references) in seen_reference_dicts:
            continue
        seen_reference_dicts.add(id(references))
        for class_idx, party_references in references.items():
            keep = torch_keep_masks[int(class_idx)]
            for party, values in party_references.items():
                if int(values.numel()) != int(keep.numel()):
                    raise ValueError(
                        "reference cleaning alignment mismatch at "
                        f"class={class_idx}, party={party}: "
                        f"{values.numel()} values vs {keep.numel()} mask rows"
                    )
                party_references[party] = values[keep.to(device=values.device)]

    if state.get("dual_reference_folds") is not None:
        for class_idx, folds in state["dual_reference_folds"].items():
            keep = torch_keep_masks[int(class_idx)]
            if int(folds.numel()) != int(keep.numel()):
                raise ValueError(
                    f"DVU fold alignment mismatch for class {class_idx}"
                )
            state["dual_reference_folds"][class_idx] = folds[
                keep.to(device=folds.device)
            ]

    calibration_mode = getattr(args, "reference_calibration", "kept")
    calibration_removal_masks = removal_masks
    if calibration_mode == "certified_excluded":
        calibration_removal_masks = {
            c: torch.as_tensor(m, dtype=torch.bool)
            for c, m in certified_exclusion_masks(
                fused_audit, {c: m.numel() for c, m in removal_masks.items()}).items()
        }
    elif calibration_mode == "purity_excluded":
        calibration_removal_masks = {
            c: torch.as_tensor(m, dtype=torch.bool)
            for c, m in purity_calibration_exclusion_masks(
                purity_audit, {c: m.numel() for c, m in removal_masks.items()}
            ).items()
        }
    calibration_records = state.get("dual_calibration_records", [])
    if calibration_records and (calibration_mode == "kept" or
                               (calibration_mode == "certified_excluded" and fused_audit["gate_passed"]) or
                               calibration_mode == "purity_excluded"):
        offsets = {class_idx: 0 for class_idx in removal_masks}
        filtered_records = []
        for record in calibration_records:
            labels = record.get("labels")
            if labels is None:
                raise ValueError(
                    "DVU calibration rows lack labels needed to preserve reference alignment"
                )
            labels = labels.detach().cpu().to(dtype=torch.long)
            row_keep = torch.ones(labels.numel(), dtype=torch.bool)
            for class_idx, class_remove in calibration_removal_masks.items():
                positions = torch.nonzero(labels.eq(class_idx), as_tuple=False).flatten()
                start = offsets[class_idx]
                stop = start + int(positions.numel())
                if stop > int(class_remove.numel()):
                    raise ValueError(
                        f"DVU calibration rows exceed class {class_idx} references"
                    )
                class_keep = torch.as_tensor(
                    ~class_remove[start:stop], dtype=torch.bool
                )
                row_keep[positions] = class_keep
                offsets[class_idx] = stop

            record["labels"] = labels[row_keep]
            record["fold"] = record["fold"][row_keep]
            record["predicted_class"] = record["predicted_class"][row_keep]
            for branch_values in record["predicted"].values():
                for participant, values in branch_values.items():
                    branch_values[participant] = values[row_keep]
            if row_keep.any():
                filtered_records.append(record)
        for class_idx, class_remove in calibration_removal_masks.items():
            if offsets[class_idx] != int(class_remove.numel()):
                raise ValueError(
                    "DVU calibration rows do not align with class references: "
                    f"class={class_idx}, rows={offsets[class_idx]}, "
                    f"references={class_remove.numel()}"
                )
        state["dual_calibration_records"] = filtered_records
    elif calibration_mode not in {"kept", "all_received", "certified_excluded", "purity_excluded"}:
        raise ValueError(f"unknown reference calibration mode {calibration_mode!r}")

                                                                               
                                                                               
    target_label = int(_resolve_posthoc_condition_target_label(args))
    target_keep = torch_keep_masks.get(target_label)
    if target_keep is not None and state.get("id_in_class"):
        original_ids = list(state["id_in_class"])
        if len(original_ids) == int(target_keep.numel()):
            keep_list = target_keep.tolist()
            state["id_in_class"] = [value for value, keep in zip(original_ids, keep_list) if keep]
            stolen_ids = set(state.get("steal_id_in_class", []))
            state["steal_id_in_class"] = [
                value for value, keep in zip(original_ids, keep_list)
                if keep and value in stolen_ids
            ]

    oracle_masks = state.get("reference_poison_masks", {})
    poisoned = torch.as_tensor(
        oracle_masks.get(target_label, []), dtype=torch.bool
    ).reshape(-1)
    target_removed = torch.as_tensor(
        removal_masks.get(target_label, []), dtype=torch.bool
    ).reshape(-1)
    if poisoned.numel() and poisoned.numel() != target_removed.numel():
        raise ValueError("oracle diagnostic mask is not aligned with target references")
    poisoned_total = int(poisoned.sum().item())
    removed = int(target_removed.sum().item())
    removed_poisoned = int((target_removed & poisoned).sum().item()) if poisoned.numel() else 0
    diagnostics = {
        "method": cleaning_method,
        "reference_calibration": calibration_mode,
        "d_min": (float(getattr(args, "reference_cleaning_d_min", 3.5))
                  if cleaning_method == "ashman_margin" else None),
        "max_fraction": float(getattr(args, "reference_cleaning_max_fraction", 0.5)),
        "alpha_fwer": 0.05 if cleaning_method == "mc_relative" else None,
        "relative_k": 4.0 if cleaning_method == "mc_relative" else None,
        "rule_uses_oracle": False,
        "cells": cells,
        **({"branch": purity_audit["branch"], "g3": purity_audit["g3"],
            "k_U": purity_audit["k_U"], "n_U": purity_audit["n_U"],
            "purity_passed": purity_audit["purity_passed"]}
           if cleaning_method == "purity_gated_top_d" else {}),
        "rows_removed_per_class": {
            str(class_idx): count for class_idx, count in rows_removed.items()
        },
        "oracle_target_class": {
            "target_label": target_label,
            "removed": removed,
            "removed_poisoned": removed_poisoned,
            "poisoned_total": poisoned_total,
            "precision": removed_poisoned / removed if removed else None,
            "recall": removed_poisoned / poisoned_total if poisoned_total else None,
        },
    }
    if cleaning_method in FUSED_MODES or cleaning_method == "purity_gated_top_d":
        if calibration_mode in {"certified_excluded", "purity_excluded"}:
            diagnostics["calibration_exclusion"] = {
                "gate_passed": fused_audit["gate_passed"],
                "gate_mass": fused_audit["gate_mass"],
                "m_min": fused_audit["m_min"],
                "row_index_space": "original_class_relative",
                "excluded_rows": {str(c): torch.nonzero(m, as_tuple=False).flatten().tolist()
                                  for c, m in calibration_removal_masks.items()},
                "excluded_count": sum(int(m.sum()) for m in calibration_removal_masks.values()),
            }
        diagnostics["fused"] = fused_audit
        diagnostics["fused"]["oracle_evaluation_only"] = fused_oracle_diagnostics(
            fused_audit, {c: v.cpu().numpy() for c, v in oracle_masks.items()}
        )
        parts = [diagnostics["fused"]["oracle_evaluation_only"][k]
                 for k in ("step_a_rows", "ashman_rows")]
        total_removed = sum(part["removed"] for part in parts)
        total_tp = sum(part["removed_poisoned"] for part in parts)
        total_poison = sum(int(v.sum()) for v in oracle_masks.values())
        diagnostics["oracle_all_classes"] = {
            "removed": total_removed, "removed_poisoned": total_tp,
            "precision": total_tp / total_removed if total_removed else None,
            "recall": total_tp / total_poison if total_poison else None,
        }
    diagnostics_path = os.path.join(args.output_dir, "reference_cleaning.json")
    _save_json(diagnostics_path, diagnostics)
    args.reference_cleaning_diagnostics_path = diagnostics_path
    state["reference_cleaning_diagnostics"] = diagnostics
    print(
        "[ReferenceCleaning] "
        f"method={cleaning_method} removed={sum(rows_removed.values())} "
        f"target_precision={diagnostics['oracle_target_class']['precision']} "
        f"target_recall={diagnostics['oracle_target_class']['recall']}"
    )
    return diagnostics


def _dual_reference_without_fold(state, value_function, excluded_fold, args):
    filtered = _empty_shapley_reference_dict(args)
    source = state["dual_shapley_references"][value_function]
    for class_idx in range(args.num_class):
        folds = state["dual_reference_folds"][class_idx]
        keep = folds.ne(int(excluded_fold))
        if not torch.any(keep):
            raise ValueError(
                "Dual-value cross-fitting left an empty class reference: "
                f"class={class_idx}, fold={excluded_fold}. "
                "Reduce --dual_union_calibration_folds."
            )
        for participant in range(args.P):
            values = source[class_idx][participant]
            filtered[class_idx][participant] = values[
                keep.to(device=values.device)
            ]
    return filtered


def _build_dual_branch_context(references, args, value_function):
    branch_args = copy.copy(args)
    branch_args.shapley_value_function = value_function
    static_class_dict = Defense.calculateAndDraw_distribution_of_shapley_value(
        references,
        branch_args,
        draw=False,
    )
    detector_context, runtime, _ = _build_dual_detector_context(
        references,
        static_class_dict,
        args,
        value_function,
    )
    return {
        "value_function": value_function,
        "static_class_dict": static_class_dict,
        "detector_context": detector_context,
        "runtime_selection": runtime,
    }


def _build_dual_detector_context(
    references,
    static_class_dict,
    args,
    value_function,
    runtime_override=None,
):
    branch_args = copy.copy(args)
    branch_args.shapley_value_function = value_function
    if runtime_override is not None:
        branch_args.detector_mode = runtime_override[
            "effective_detector_mode"
        ]
        branch_args.passive_multiplicity = runtime_override[
            "effective_passive_multiplicity"
        ]
    detector_context = Defense.build_mc_pvalue_detector_context(
        references,
        static_class_dict,
        branch_args,
    )
    runtime = Defense.resolve_detector_runtime(
        branch_args, detector_context
    )
    return detector_context, runtime, branch_args


def _fit_dual_value_union(
    state,
    args,
    probability_static_class_dict,
    probability_detector_context,
):
    reference_calibration = getattr(args, "reference_calibration", "kept")
    if reference_calibration not in {"kept", "all_received", "certified_excluded", "purity_excluded"}:
        raise ValueError(f"unknown reference calibration mode {reference_calibration!r}")
    requested_folds = max(
        int(getattr(args, "dual_union_calibration_folds", 5)), 2
    )
    target_fpr = float(getattr(args, "dual_union_target_fpr", 0.03))
    max_samples = max(
        int(getattr(args, "dual_union_calibration_max_samples", 0)), 0
    )
    class_counts = {
        class_idx: int(state["dual_reference_folds"][class_idx].numel())
        for class_idx in range(args.num_class)
    }
    if min(class_counts.values(), default=0) < 2:
        raise ValueError(
            "Dual-value union requires at least two training references per class; "
            f"counts={class_counts}"
        )

    probability_branch = {
        "value_function": "predicted_probability",
        "static_class_dict": probability_static_class_dict,
        "detector_context": probability_detector_context,
        "runtime_selection": Defense.resolve_detector_runtime(
            args, probability_detector_context
        ),
    }
    logit_branch = _build_dual_branch_context(
        state["dual_shapley_references"]["logit_margin"],
        args,
        "logit_margin",
    )
    full_branches = {
        "predicted_probability": probability_branch,
        "logit_margin": logit_branch,
    }
    selected_value_functions = list(
        Defense._selected_dual_value_functions(args)
    )
    calibration_risks_by_mode = {
        "union": [],
        "probability_only": [],
        "margin_only": [],
    }
    calibration_risks = calibration_risks_by_mode[
        Defense._resolve_dual_value_mode(args)
    ]
    route_counts = {
        "predicted_probability": 0,
        "logit_margin": 0,
        "tie": 0,
    }
    fold_rows = []
    for fold in range(requested_folds):
        fold_records = []
        fold_sample_count = 0
        for record in state["dual_calibration_records"]:
            selected = record["fold"].eq(fold)
            if not torch.any(selected):
                continue
            fold_records.append((record, selected))
            fold_sample_count += int(selected.sum().item())
        if fold_sample_count == 0:
            continue

        fold_branches = {}
        for value_function in _DUAL_VALUE_KEYS:
            fold_references = _dual_reference_without_fold(
                state, value_function, fold, args
            )
            (
                fold_context,
                fold_runtime,
                fold_evidence_args,
            ) = _build_dual_detector_context(
                fold_references,
                full_branches[value_function]["static_class_dict"],
                args,
                value_function,
                runtime_override=full_branches[value_function][
                    "runtime_selection"
                ],
            )
            fold_branches[value_function] = {
                "detector_context": fold_context,
                "runtime_selection": fold_runtime,
                "evidence_args": fold_evidence_args,
            }

        fold_risks = []
        for record, selected in fold_records:
            if max_samples and len(calibration_risks) >= max_samples:
                break
            selected_indices = torch.nonzero(
                selected, as_tuple=False
            ).flatten()
            if max_samples:
                remaining = max_samples - len(calibration_risks)
                selected_indices = selected_indices[:remaining]
            if selected_indices.numel() == 0:
                continue
            pred_c = record["predicted_class"][selected_indices]
            branch_evidence = {}
            for value_function in _DUAL_VALUE_KEYS:
                predicted_shapley = {
                    participant: record["predicted"][value_function][
                        participant
                    ][selected_indices]
                    for participant in range(args.P)
                }
                branch_evidence[value_function] = (
                    Defense.compute_mc_pvalue_sample_evidence(
                        predicted_shapley,
                        pred_c,
                        fold_branches[value_function]["evidence_args"],
                        fold_branches[value_function]["detector_context"],
                    )
                )
            mode_results = {}
            for mode in calibration_risks_by_mode:
                mode_results[mode] = Defense.dual_value_union_decisions(
                    branch_evidence["predicted_probability"],
                    branch_evidence["logit_margin"],
                    float("inf"),
                    selected_value_functions=(
                        Defense._selected_dual_value_functions(mode=mode)
                    ),
                )
                calibration_risks_by_mode[mode].extend(
                    mode_results[mode][0]
                )
            risks, _, routes = mode_results[
                Defense._resolve_dual_value_mode(args)
            ]
            fold_risks.extend(risks)
            for route in routes:
                route_counts[route] += 1
        fold_rows.append({
            "fold": int(fold),
            "samples": int(len(fold_risks)),
            "risk_min": (
                float(min(fold_risks)) if fold_risks else None
            ),
            "risk_max": (
                float(max(fold_risks)) if fold_risks else None
            ),
        })
        if max_samples and len(calibration_risks) >= max_samples:
            break

    risk_thresholds = {
        mode: Defense.calibrated_risk_threshold(risks, target_fpr)
        for mode, risks in calibration_risks_by_mode.items()
    }
    active_mode = Defense._resolve_dual_value_mode(args)
    risk_threshold = risk_thresholds[active_mode]
    flagged = sum(
        float(risk) >= risk_threshold for risk in calibration_risks
    )
    payload = {
        "format_version": 1,
        "enabled": True,
        "policy": active_mode,
        "selected_value_functions": selected_value_functions,
        "risk_thresholds": risk_thresholds,
        "calibration_source": (
            "training_reference_kfold_all_received"
            if reference_calibration == "all_received"
            else "training_reference_kfold_certified_excluded"
            if reference_calibration == "certified_excluded"
            else "training_reference_kfold_purity_excluded"
            if reference_calibration == "purity_excluded"
            else "training_reference_kfold_empirical_tail_crossfit"
        ),
        "reference_calibration": reference_calibration,
        "calibration_scale_source": "full_training_reference_robust_scale",
        "target_fpr": target_fpr,
        "risk_threshold": float(risk_threshold),
        "implied_alpha": float(10.0 ** (-risk_threshold)),
        "calibration_folds_requested": int(requested_folds),
        "calibration_folds_used": int(len(fold_rows)),
        "calibration_samples": int(len(calibration_risks)),
        "calibration_max_samples": int(max_samples),
        "calibration_flagged": int(flagged),
        "calibration_empirical_fpr": (
            float(flagged / len(calibration_risks))
            if calibration_risks else None
        ),
        "class_reference_counts": class_counts,
        "reference_conditioning": Defense._resolve_reference_conditioning(args),
        "active_party_evidence": Defense._resolve_active_party_evidence(args),
        "route_counts": route_counts,
        "folds": fold_rows,
        "branches": {
            "predicted_probability": probability_branch,
            "logit_margin": logit_branch,
        },
    }
    calibration_path = os.path.join(
        args.threshold_dir, "dual_value_union_calibration.json"
    )
    _save_json(
        calibration_path,
        {
            key: value
            for key, value in payload.items()
            if key != "branches"
        },
    )
    payload["calibration_path"] = calibration_path
    print(
        "[DualUnion] "
        f"crossfit_samples={len(calibration_risks)} | "
        f"target_fpr={target_fpr:.4f} | "
        f"empirical_fpr={payload['calibration_empirical_fpr']:.4f} | "
        f"risk_threshold={risk_threshold:.6g}"
    )
    print(f"[Output] dual-value calibration saved to {calibration_path}")
    return payload


def _make_posthoc_collection_state(args, active_party):
    state = {
        "defense_model": None,
        "static_class_dict": None,
        "threshold_variants": None,
        "detector_context": None,
        "all_shapley_outer_dict": None,
        "last_epoch_embeddings": [],
        "last_epoch_labels": [],
        "last_epoch_preds": [],
        "last_epoch_clean_masks": [],
        "H_clean_list": [],
        "vec_dict_last_epoch": None,
        "y_in_last_epoch": [],
        "id_in_class": [],
        "steal_id_in_class": [],
        "into_shapley_count": 0,
        "oracle_attack_delta_sum": None,
        "oracle_attack_delta_abs_sum": None,
        "oracle_attack_delta_count": 0,
        "oracle_attack_delta_batches": 0,
        "oracle_attack_delta_artifact_path": None,
        "dual_shapley_references": None,
        "dual_reference_folds": None,
        "dual_reference_class_offsets": None,
        "dual_calibration_records": [],
        "reference_poison_masks": {},
        "target_reference_count": 0,
        "poisoned_target_reference_count": 0,
        "offline_reference_rows": {},
    }

    if args.DM == "VFLIP":
        state["defense_model"] = dms.MAE(args, active_party)
    elif args.DM == "XDM_DU":
        state["defense_model"] = dms.XDMDU(args, active_party)
    elif args.DM == "XDM_DU_D":
        state["defense_model"] = XDMDU_D(args, active_party)
    elif args.DM == "NEURAL_CLEANSE":
        state["defense_model"] = None
    elif args.DM == "CoPur":
        state["defense_model"] = None
    elif args.DM == "UBD":
        state["defense_model"] = None
    elif args.DM in ["BTI_DBF", "BTI_DBF_P"]:
        state["defense_model"] = None
    elif args.DM == "NTL_LMAE":
        state["defense_model"] = NTLLMAEDefense(args, active_party=active_party)
    else:
        raise ValueError(f"shared_base is not implemented for defense {args.DM!r}")

    if args.DM in ["XDM_DU", "XDM_DU_D"]:
        state["all_shapley_outer_dict"] = _empty_shapley_reference_dict(args)
        state["vec_dict_last_epoch"] = {
            p: torch.empty(0, device=args.device) for p in range(args.P)
        }
        if _needs_dual_shapley_collection(args):
            state["dual_shapley_references"] = {
                "predicted_probability": (
                    state["all_shapley_outer_dict"]
                    if _dual_value_union_enabled(args)
                    else _empty_shapley_reference_dict(args)
                ),
                "logit_margin": _empty_shapley_reference_dict(args),
            }
        if _dual_value_union_enabled(args):
            state["dual_reference_folds"] = {
                class_idx: torch.empty(0, dtype=torch.long)
                for class_idx in range(args.num_class)
            }
            state["dual_reference_class_offsets"] = {
                class_idx: 0 for class_idx in range(args.num_class)
            }
        if _reference_cleaning_enabled(args):
            state["reference_poison_masks"] = {
                class_idx: torch.empty(0, dtype=torch.bool)
                for class_idx in range(args.num_class)
            }
        if getattr(args, "reference_offline_artifact_path", None):
            state["offline_reference_rows"] = {
                class_idx: {"row_ids": [], "labels": [], "poisoned": []}
                for class_idx in range(args.num_class)
            }

    return state

def _regenerate_legacy_steal_id(args, trn_x, trn_y):
    _set_global_seed(args.seed)
    if args.AM == "TIFS":
        _, steal_id = Attack.TIFS_attack(args).steal_samples(trn_x, trn_y, args)
        return _to_cpu_long_tensor(steal_id)
    if args.AM == "VILLIAN":
        _, steal_id = Attack.VILLIAN_attack(args).steal_samples(trn_x, trn_y, args)
        return _to_cpu_long_tensor(steal_id)
    if args.AM == "TECB":
        _, steal_id = Attack.TECB_attack(args).steal_samples(trn_x, trn_y, args)
        return _to_cpu_long_tensor(steal_id)
    return torch.empty(0, dtype=torch.long)

def _resolve_replay_steal_id(args, bundle, trn_x, trn_y):
    attack_context = (bundle or {}).get("attack_context", {})
    steal_id = attack_context.get("steal_id")
    if steal_id is not None:
        return _to_cpu_long_tensor(steal_id)

    if args.AM == "BadVFL":
        payload = attack_context.get("attacker_target_vec_dict") or {}
        poison_ids = payload.get("poison_ids")
        if poison_ids is not None:
            return _to_cpu_long_tensor(poison_ids)
    if args.AM == "TECB":
        payload = attack_context.get("attacker_target_vec_dict") or {}
        known_target_ids = payload.get("known_target_ids")
        if known_target_ids is not None:
            return _to_cpu_long_tensor(known_target_ids)

    print("[Warn] base checkpoint is missing steal_id; replay will regenerate poison ids from the current seed.")
    return _regenerate_legacy_steal_id(args, trn_x, trn_y)

def _collect_shared_base_posthoc_artifacts(model, poisoned_trainloader, args, attacker_list, attacker_target_vec_dict, steal_id_cpu, runtime_train, state):
    model.eval()
    collect_oracle_delta = _needs_oracle_attack_delta_collection(args)
    if args.AM in {"BadVFL", "TECB"}:
        attacker_target_device_dict = {}
    else:
        attacker_target_device_dict = _prepare_attacker_target_device_dict(attacker_target_vec_dict, args.device)
    attack_component = None
    if args.AM == "BadVFL":
        attack_component = Attack.BadVFL_attack(args)
        attack_component.load_payload(attacker_target_vec_dict)
        _attach_badvfl_payload_to_args(args, attacker_target_vec_dict)
    elif args.AM == "TECB":
        attack_component = Attack.TECB_attack(args)
        attack_component.load_payload(attacker_target_vec_dict)
        _attach_tecb_payload_to_args(args, attacker_target_vec_dict)

    with torch.no_grad():
        for x_in, y_in, id_in in poisoned_trainloader:
            B = x_in.size(0)
            if _should_skip_bn_batch(B, f"{args.D}/{args.DM}_shared_base_collect"):
                continue
            batch_t0 = _now()
            x_in = x_in.to(args.device)
            x_list_clean = Attack._split_for_parties(x_in, args.P, args.D)

            clean_vec = None
            clean_vec_dict = None
            need_clean_input_shap = (
                _need_train_shap_collection(args)
                and getattr(args, "shap_reference_source", "clean_snapshot") == "clean_input"
            )
            if collect_oracle_delta or need_clean_input_shap:
                clean_vec_dict = {
                    p: model.bottommodels[p](x_list_clean[p]) for p in range(args.P)
                }
                if collect_oracle_delta:
                    clean_vec = torch.cat([clean_vec_dict[p] for p in range(args.P)], dim=1).detach()

            if args.AM == "BadVFL":
                x_list = [part.clone() for part in x_list_clean]
                x_list = attack_component.apply_batch_poison(x_list, id_in, attacker_list)
                vec_dict = {}
                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list[p])
            elif args.AM == "TECB":
                x_list, _tecb_condition_idx = attack_component.apply_cbp_trigger(
                    [part.clone() for part in x_list_clean],
                    id_in,
                    attacker_list,
                    args,
                    selected_ids=steal_id_cpu,
                    update_delta=False,
                )
                vec_dict = {}
                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list[p])
            elif clean_vec_dict is not None:
                vec_dict = {
                    p: clean_vec_dict[p].clone() for p in range(args.P)
                }
            else:
                vec_dict = {}
                for p in range(args.P):
                    vec_dict[p] = model.bottommodels[p](x_list_clean[p])

            vec_shap_clean = None
            vec_shap_input = None
            if _need_train_shap_collection(args):
                vec_shap_clean, vec_shap_input = _snapshot_shared_base_reference_embeddings(
                    vec_dict, clean_vec_dict, args.P
                )
                if vec_shap_input is None and args.AM not in {"BadVFL", "TECB"}:
                                                                               
                                                                               
                    vec_shap_input = vec_shap_clean

            condition_idx, label_condition_idx, poison_mask = _compute_batch_condition_indices(
                id_in,
                y_in,
                steal_id_cpu,
                _resolve_posthoc_condition_target_label(args),
            )
            if _need_train_shap_collection(args):
                target_reference_mask = y_in.detach().cpu().to(dtype=torch.long).eq(
                    int(_resolve_posthoc_condition_target_label(args))
                )
                state["target_reference_count"] += int(target_reference_mask.sum())
                state["poisoned_target_reference_count"] += int(
                    (poison_mask.detach().cpu() & target_reference_mask).sum()
                )
                if _reference_cleaning_enabled(args):
                    labels_for_cleaning = y_in.detach().cpu().to(dtype=torch.long)
                    poison_for_diagnostics = poison_mask.detach().cpu().to(dtype=torch.bool)
                    for class_idx in range(args.num_class):
                        class_rows = labels_for_cleaning.eq(class_idx)
                        state["reference_poison_masks"][class_idx] = torch.cat((
                            state["reference_poison_masks"][class_idx],
                            poison_for_diagnostics[class_rows],
                        ))
                if state.get("offline_reference_rows"):
                    labels_for_artifact = y_in.detach().cpu().to(dtype=torch.long)
                    ids_for_artifact = _to_cpu_long_tensor(id_in)
                    poison_for_artifact = poison_mask.detach().cpu().to(dtype=torch.bool)
                    for class_idx in range(args.num_class):
                        class_rows = labels_for_artifact.eq(class_idx)
                        storage = state["offline_reference_rows"][class_idx]
                        storage["row_ids"].append(ids_for_artifact[class_rows].clone())
                        storage["labels"].append(labels_for_artifact[class_rows].clone())
                        storage["poisoned"].append(poison_for_artifact[class_rows].clone())

            if args.AM == "TIFS" and condition_idx.numel() > 0:
                condition_idx_device = condition_idx.to(device=args.device)
                for attacker in attacker_list:
                    attacker_key = int(attacker)
                    vec_dict[attacker_key][condition_idx_device] = _target_for_indexed_assignment(
                        attacker_target_device_dict[attacker_key],
                        condition_idx_device.numel(),
                    )
            elif args.AM == "VILLIAN" and condition_idx.numel() > 0:
                condition_idx_device = condition_idx.to(device=args.device)
                for attacker in attacker_list:
                    attacker_key = int(attacker)
                    vec_dict[attacker_key][condition_idx_device] = (
                        vec_dict[attacker_key][condition_idx_device] +
                        attacker_target_device_dict[attacker_key]
                    )

            vec = torch.cat([vec_dict[p] for p in range(args.P)], dim=1)
            vec_shap_reference = None
            if _need_train_shap_collection(args):
                vec_shap_reference = _select_shapley_reference_embedding(
                    vec_shap_clean, vec, args, clean_input_embedding=vec_shap_input
                )
            if (getattr(args, "reference_cleaning", "none") in FUSED_MODES
                    or getattr(args, "reference_cleaning", "none") == "purity_gated_top_d"):
                storage = state.setdefault("fused_reference_embeddings", {
                    c: {p: [] for p in range(args.P)} for c in range(args.num_class)
                })
                labels_cpu = y_in.detach().cpu()
                received = vec_shap_reference.detach().cpu().reshape(B, args.P, -1)
                for c in range(args.num_class):
                    for p in range(args.P):
                        storage[c][p].append(received[labels_cpu.eq(c), p].clone())
            if collect_oracle_delta:
                _record_oracle_attack_delta(state, clean_vec, vec, poison_mask)

            if getattr(args, "reference_embeddings_only", False):
                state.setdefault("embedding_replay_chunks", []).append({
                    "embeddings": vec_shap_reference.detach().cpu().reshape(B, args.P, -1).clone(),
                    "row_ids": _to_cpu_long_tensor(id_in).clone(),
                    "labels": y_in.detach().cpu().clone(),
                    "poisoned": poison_mask.detach().cpu().clone(),
                })
                continue

            if args.DM == "VFLIP":
                state["last_epoch_embeddings"].append(vec.detach().cpu())
            elif args.DM == "NTL_LMAE":
                state["last_epoch_embeddings"].append(vec.detach().cpu())
            elif args.DM == "NEURAL_CLEANSE":
                _append_neural_cleanse_clean_reference(
                    state["last_epoch_embeddings"],
                    state["last_epoch_labels"],
                    vec,
                    y_in,
                    poison_mask,
                )
            elif args.DM in ["UBD", "BTI_DBF", "BTI_DBF_P"]:
                logits = model.top(vec)
                state["last_epoch_embeddings"].append(vec.detach().cpu())
                state["last_epoch_labels"].extend(y_in.detach().cpu().tolist())
                state["last_epoch_preds"].extend(logits.argmax(dim=1).detach().cpu().tolist())
                state["last_epoch_clean_masks"].append((~poison_mask).detach().cpu())
            elif args.DM in ["XDM_DU", "XDM_DU_D"]:
                state["last_epoch_embeddings"].append(vec.detach().cpu())
                state["steal_id_in_class"].extend(
                    _offset_local_indices(condition_idx, state["into_shapley_count"], args.batch_size)
                )
                state["id_in_class"].extend(
                    _offset_local_indices(label_condition_idx, state["into_shapley_count"], args.batch_size)
                )
                for p in range(args.P):
                    state["vec_dict_last_epoch"][p] = torch.cat(
                        (state["vec_dict_last_epoch"][p], vec_dict[p]), dim=0
                    )
                state["y_in_last_epoch"].extend(y_in.detach().cpu().tolist())

                if _dual_value_union_enabled(args):
                    with torch.no_grad():
                        dual_result = Defense.do_dual_value_shapley(
                            model, vec_shap_reference, y_in, args
                        )
                    for value_function in _DUAL_VALUE_KEYS:
                        _append_shapley_references(
                            state["dual_shapley_references"][value_function],
                            dual_result["references"][value_function],
                            args,
                        )

                    fold_count = max(
                        int(
                            getattr(
                                args,
                                "dual_union_calibration_folds",
                                5,
                            )
                        ),
                        2,
                    )
                    labels_cpu = y_in.detach().cpu().to(dtype=torch.long)
                    batch_folds = torch.empty(
                        labels_cpu.numel(), dtype=torch.long
                    )
                    for class_idx in range(args.num_class):
                        class_positions = torch.nonzero(
                            labels_cpu.eq(class_idx), as_tuple=False
                        ).flatten()
                        if class_positions.numel() == 0:
                            continue
                        start = state["dual_reference_class_offsets"][
                            class_idx
                        ]
                        class_folds = (
                            torch.arange(
                                start,
                                start + class_positions.numel(),
                                dtype=torch.long,
                            )
                            % fold_count
                        )
                        batch_folds[class_positions] = class_folds
                        state["dual_reference_class_offsets"][
                            class_idx
                        ] += int(class_positions.numel())
                        state["dual_reference_folds"][class_idx] = torch.cat(
                            (
                                state["dual_reference_folds"][class_idx],
                                class_folds,
                            ),
                            dim=0,
                        )
                    calibration_record = {
                        "fold": batch_folds,
                        **({"labels": labels_cpu} if _reference_cleaning_enabled(args) else {}),
                        "predicted_class": (
                            dual_result["predicted_class"]
                            .detach()
                            .cpu()
                            .to(dtype=torch.long)
                        ),
                        "predicted": {
                            value_function: {
                                participant: (
                                    dual_result["predicted"][value_function][
                                        participant
                                    ]
                                    .detach()
                                    .cpu()
                                    .to(dtype=torch.float32)
                                )
                                for participant in range(args.P)
                            }
                            for value_function in _DUAL_VALUE_KEYS
                        },
                    }
                    state["dual_calibration_records"].append(calibration_record)
                elif _reference_cleaning_enabled(args):
                    with torch.no_grad():
                        dual_result = Defense.do_dual_value_shapley(
                            model, vec_shap_reference, y_in, args
                        )
                    for value_function in _DUAL_VALUE_KEYS:
                        _append_shapley_references(
                            state["dual_shapley_references"][value_function],
                            dual_result["references"][value_function],
                            args,
                        )
                    selected_function = Defense._resolve_shapley_value_function(args)
                    _append_shapley_references(
                        state["all_shapley_outer_dict"],
                        dual_result["references"][selected_function],
                        args,
                    )
                else:
                    with torch.no_grad():
                        returned_shapley_outer_dict = Defense.do_shapley(
                            model, vec_shap_reference, y_in, args
                        )
                    _append_shapley_references(
                        state["all_shapley_outer_dict"],
                        returned_shapley_outer_dict,
                        args,
                    )

                state["into_shapley_count"] += 1
                print(
                    (
                        "\r[Shapley][shared-base]"
                        f"{'[dual-union]' if _dual_value_union_enabled(args) else ''} "
                        f"batch={state['into_shapley_count']}/"
                        f"{max(len(poisoned_trainloader), 1)}"
                    ),
                    " " * 12,
                    end="",
                )
            elif args.DM == "CoPur":
                logits = model.top(vec)
                state["last_epoch_embeddings"].append(vec.detach().cpu())
                state["last_epoch_labels"].extend(y_in.detach().cpu().tolist())
                state["last_epoch_preds"].extend(logits.argmax(dim=1).detach().cpu().tolist())
                state["last_epoch_clean_masks"].append((~poison_mask).detach().cpu())
                clean_mask = (~poison_mask).to(device=vec.device)
                if clean_mask.any():
                    state["H_clean_list"].append(vec[clean_mask].detach().cpu())

            runtime_train["samples"] += B
            _runtime_add(runtime_train, "batch_compute_s", _now() - batch_t0)

    if state["into_shapley_count"] > 0:
        print()
    return state

def _fit_shared_base_posthoc_defense(model, args, attacker_list, active_party, runtime_train, state,
                                     attacker_target_vec_dict=None):
    defense_model = state["defense_model"]
    static_class_dict = None
    threshold_variants = None
    detector_context = None
    dual_value_union = None

    offline_path = getattr(args, "reference_offline_artifact_path", None)
    if offline_path and getattr(args, "shap_reference_source", "clean_snapshot") == "received":
        margin_refs = state.get("dual_shapley_references", {}).get("logit_margin")
        row_store = state.get("offline_reference_rows", {})
        if not margin_refs or not row_store:
            raise ValueError("offline reference artifact requested but row-level margins were not collected")
        row_ids, labels, oracle_flags, margins = [], [], [], []
        for class_idx in sorted(margin_refs, key=int):
            storage = row_store[int(class_idx)]
            class_ids = torch.cat(storage["row_ids"]).numpy() if storage["row_ids"] else np.empty(0, dtype=np.int64)
            class_labels = torch.cat(storage["labels"]).numpy() if storage["labels"] else np.empty(0, dtype=np.int64)
            class_flags = torch.cat(storage["poisoned"]).numpy() if storage["poisoned"] else np.empty(0, dtype=np.bool_)
            party_values = [margin_refs[int(class_idx)][int(p)].detach().cpu().numpy().reshape(-1) for p in sorted(margin_refs[int(class_idx)], key=int)]
            if party_values:
                class_margins = np.stack(party_values, axis=1)
            else:
                class_margins = np.empty((0, int(args.P)), dtype=np.float64)
            if not (len(class_ids) == len(class_labels) == len(class_flags) == len(class_margins)):
                raise ValueError(f"offline artifact row alignment failed for class {class_idx}")
            row_ids.append(class_ids); labels.append(class_labels); oracle_flags.append(class_flags); margins.append(class_margins)
        np.savez_compressed(
            offline_path,
            reference_row_ids=np.concatenate(row_ids).astype(np.int64, copy=False),
            reference_labels=np.concatenate(labels).astype(np.int64, copy=False),
            party_ids=np.asarray(sorted(next(iter(margin_refs.values())).keys()), dtype=np.int64),
            margin_values=np.concatenate(margins, axis=0).astype(np.float64, copy=False),
            oracle_poisoned_flags_evaluation_only=np.concatenate(oracle_flags).astype(np.bool_, copy=False),
            metadata_json=np.asarray(json.dumps({
                "schema": "xdm_du_reference_cleaning_offline_v1",
                "dataset": args.D, "attack": args.AM, "parties": int(args.P), "seed": int(args.seed),
                "reference_source": "received", "oracle_flags_use": "evaluation_only",
                "cleaning_method": getattr(args, "reference_cleaning", "none"), "d_min": float(getattr(args, "reference_cleaning_d_min", 3.5)),
                "reference_calibration": getattr(args, "reference_calibration", "kept"),
                "max_fraction": float(getattr(args, "reference_cleaning_max_fraction", 0.5)),
            }, sort_keys=True)),
        )

    _apply_reference_cleaning(state, args)

    if args.DM in ["XDM_DU", "XDM_DU_D"]:
        print("shapley ..."       )
        threshold_t0 = _now()
        static_class_dict = Defense.calculateAndDraw_distribution_of_shapley_value(
            state["all_shapley_outer_dict"],
            args,
            draw=False,
            id_in_class=state["id_in_class"],
            steal_id_in_class=state["steal_id_in_class"],
        )
        _runtime_add(runtime_train, "threshold_compute_s", _now() - threshold_t0)

        artifact_t0 = _now()
        _ = Defense.calculateAndDraw_distribution_of_shapley_value(
            state["all_shapley_outer_dict"],
            args,
            draw=not bool(
                getattr(args, "skip_shapley_distribution_plots", False)
            ),
            id_in_class=state["id_in_class"],
            steal_id_in_class=state["steal_id_in_class"],
        )
        threshold_json_path = Defense.save_static_class_dict_json(static_class_dict, args)
        print(f"[Output] threshold summary saved to {threshold_json_path}")
        _print_threshold_preview(static_class_dict, args, attacker_list, active_party)
        if Defense._uses_mc_pvalue_detector(args):
            detector_context = Defense.build_mc_pvalue_detector_context(
                state["all_shapley_outer_dict"],
                static_class_dict,
                args,
            )
        threshold_variants = _build_threshold_variants(
            state["all_shapley_outer_dict"],
            args,
            static_class_dict,
            main_detector_context=detector_context,
        )
        if threshold_variants is not None and "current" in threshold_variants:
            threshold_variants["current"]["threshold_json"] = threshold_json_path
        threshold_manifest_path = _summarize_threshold_variants(threshold_variants, args)
        print(f"[Output] threshold variant manifest saved to {threshold_manifest_path}")
        threshold_plot_path = _save_threshold_variant_train_visuals(threshold_variants, args)
        if threshold_plot_path is not None:
            print(f"[Output] threshold variant overview plot saved to {threshold_plot_path}")
        _runtime_add(runtime_train, "artifact_post_s", _now() - artifact_t0)

        if _dual_value_union_enabled(args):
            calibration_t0 = _now()
            dual_value_union = _fit_dual_value_union(
                state,
                args,
                static_class_dict,
                detector_context,
            )
            _runtime_add(
                runtime_train,
                "dual_union_calibration_s",
                _now() - calibration_t0,
            )

        if args.DM == "XDM_DU_D":
            med_mat = torch.zeros(args.num_class, args.P, device=args.device)
            mad_mat = torch.ones(args.num_class, args.P, device=args.device)
            for c in range(args.num_class):
                for p in range(args.P):
                    med_mat[c, p] = static_class_dict[c][p]["median"]
                    mad_mat[c, p] = static_class_dict[c][p]["mad"]
            defense_model.shap_med.copy_(med_mat)
            defense_model.shap_mad.copy_(mad_mat)

    if args.DM == "VFLIP":
        if len(state["last_epoch_embeddings"]) == 0:
            raise ValueError("shared_base VFLIP replay did not collect any embeddings.")
        Htrain = torch.cat(state["last_epoch_embeddings"], dim=0)
        tm0 = _now()
        defense_model = train_MAE_offline(defense_model, Htrain, args)
        collect_thresholds_into_mae(
            defense_model=defense_model,
            Htrain_tensor=Htrain,
            args=args,
            save_path=os.path.join(args.artifact_dir, f"vflip_thr_{Defense.get_run_suffix(args)}.pt"),
        )
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)
    elif args.DM == "NTL_LMAE":
        if len(state["last_epoch_embeddings"]) == 0:
            raise ValueError("shared_base NTL_LMAE replay did not collect any embeddings.")
        Htrain = torch.cat(state["last_epoch_embeddings"], dim=0)
        tm0 = _now()
        defense_model = defense_model or NTLLMAEDefense(args, active_party=active_party)
        defense_model.fit(Htrain, args=args)
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)
    elif args.DM == "XDM_DU":
        if len(state["last_epoch_embeddings"]) == 0:
            raise ValueError("shared_base XDM_DU replay did not collect any embeddings.")
        Htrain = torch.cat(state["last_epoch_embeddings"], dim=0)
        tm0 = _now()
        defense_model = train_XDM_DU_offline(defense_model, Htrain, args)
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)
    elif args.DM == "XDM_DU_D":
        if len(state["last_epoch_embeddings"]) == 0:
            raise ValueError("shared_base XDM_DU_D replay did not collect any embeddings.")
        H_train = torch.cat(state["last_epoch_embeddings"], dim=0).to(args.device)
        Y_train = torch.as_tensor(state["y_in_last_epoch"], device=args.device, dtype=torch.long)
        tm0 = _now()
        defense_model = train_XDM_DU_D_offline(defense_model, H_train, Y_train, args)
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)

        shap_up_tbl = torch.zeros(args.num_class, args.P, device=args.device)
        shap_down_tbl = torch.zeros_like(shap_up_tbl)
        for c in range(args.num_class):
            for p in range(args.P):
                shap_up_tbl[c, p] = static_class_dict[c][p]["up_threshold"]
                shap_down_tbl[c, p] = static_class_dict[c][p]["down_threshold"]
        defense_model.shap_up_tbl = shap_up_tbl
        defense_model.shap_down_tbl = shap_down_tbl
    elif args.DM == "NEURAL_CLEANSE":
        if len(state["last_epoch_embeddings"]) == 0:
            raise ValueError("shared_base NEURAL_CLEANSE replay did not collect any embeddings.")
        H_train_tensor = torch.cat(state["last_epoch_embeddings"], dim=0).to(args.device)
        Y_train_tensor = torch.as_tensor(state["last_epoch_labels"], device=args.device, dtype=torch.long)
        defense_model = NeuralCleanseDefense(args, model.top, args.device)
        tm0 = _now()
        defense_model.fit(H_train_tensor, Y_train_tensor)
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)
        state["all_shapley_outer_dict"] = None
    elif args.DM == "UBD":
        if len(state["last_epoch_embeddings"]) == 0:
            raise ValueError("shared_base UBD replay did not collect any embeddings.")
        H_train_tensor = torch.cat(state["last_epoch_embeddings"], dim=0)
        Y_train_tensor = torch.as_tensor(state["last_epoch_labels"], dtype=torch.long)
        pred_train_tensor = torch.as_tensor(state["last_epoch_preds"], dtype=torch.long)
        clean_mask_tensor = torch.cat(state["last_epoch_clean_masks"], dim=0)
        defense_model = UBDDefense(args, model.top, args.device)
        oracle_trigger = _build_ubd_oracle_trigger(
            args,
            H_train_tensor.size(1),
            attacker_target_vec_dict,
            attacker_list,
            state,
        )
        tm0 = _now()
        defense_model.fit(
            H_train_tensor,
            Y_train_tensor,
            pred_train_tensor,
            clean_mask_tensor,
            oracle_trigger=oracle_trigger,
            attacker_list=attacker_list,
            active_party=active_party,
        )
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)
        state["all_shapley_outer_dict"] = None
    elif args.DM == "BTI_DBF":
        if len(state["last_epoch_embeddings"]) == 0:
            raise ValueError("shared_base BTI_DBF replay did not collect any embeddings.")
        H_train_tensor = torch.cat(state["last_epoch_embeddings"], dim=0)
        Y_train_tensor = torch.as_tensor(state["last_epoch_labels"], dtype=torch.long)
        pred_train_tensor = torch.as_tensor(state["last_epoch_preds"], dtype=torch.long)
        clean_mask_tensor = torch.cat(state["last_epoch_clean_masks"], dim=0)
        defense_model = BTIDBFUEmbeddingDefense(args, model.top, args.device, active_party=active_party)
        oracle_trigger = _build_bti_oracle_trigger(
            args,
            H_train_tensor.size(1),
            attacker_target_vec_dict,
            attacker_list,
            state,
        )
        tm0 = _now()
        defense_model.fit(
            H_train_tensor,
            Y_train_tensor,
            pred_train_tensor,
            clean_mask_tensor,
            oracle_trigger=oracle_trigger,
        )
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)
        state["all_shapley_outer_dict"] = None
    elif args.DM == "BTI_DBF_P":
        if len(state["last_epoch_embeddings"]) == 0:
            raise ValueError("shared_base BTI_DBF_P replay did not collect any embeddings.")
        H_train_tensor = torch.cat(state["last_epoch_embeddings"], dim=0)
        Y_train_tensor = torch.as_tensor(state["last_epoch_labels"], dtype=torch.long)
        pred_train_tensor = torch.as_tensor(state["last_epoch_preds"], dtype=torch.long)
        clean_mask_tensor = torch.cat(state["last_epoch_clean_masks"], dim=0)
        defense_model = BTIDBFPEmbeddingDefense(args, model.top, args.device, active_party=active_party)
        oracle_trigger = _build_bti_oracle_trigger(
            args,
            H_train_tensor.size(1),
            attacker_target_vec_dict,
            attacker_list,
            state,
        )
        tm0 = _now()
        defense_model.fit(
            H_train_tensor,
            Y_train_tensor,
            pred_train_tensor,
            clean_mask_tensor,
            oracle_trigger=oracle_trigger,
        )
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)
        state["all_shapley_outer_dict"] = None
    elif args.DM == "CoPur":
        H_all_tensor = torch.cat(state["last_epoch_embeddings"], dim=0) if state["last_epoch_embeddings"] else None
        Y_all_tensor = (
            torch.as_tensor(state["last_epoch_labels"], dtype=torch.long)
            if state["last_epoch_labels"] else None
        )
        clean_mask_tensor = (
            torch.cat(state["last_epoch_clean_masks"], dim=0)
            if state["last_epoch_clean_masks"] else None
        )
        pred_all_tensor = (
            torch.as_tensor(state["last_epoch_preds"], dtype=torch.long)
            if state["last_epoch_preds"] else None
        )
        H_oracle_tensor = torch.cat(state["H_clean_list"], dim=0) if state["H_clean_list"] else None
        H_clean_tensor, copur_meta = _build_copur_train_tensor(
            H_all_tensor,
            Y_all_tensor,
            clean_mask_tensor,
            H_oracle_tensor,
            args,
            preds_all=pred_all_tensor,
            context="shared_base",
        )
        defense_model = CoPurDefense(args=args)
        tm0 = _now()
        defense_model.train_autoencoder(H_clean_tensor)
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)
        state["copur_train_metadata"] = copur_meta
        state["all_shapley_outer_dict"] = None

    if args.DM in ["NEURAL_CLEANSE", "UBD", "BTI_DBF", "BTI_DBF_P", "NTL_LMAE"] and defense_model is not None:
        diag_path = _save_posthoc_defense_diagnostics(args, defense_model)
        args.posthoc_defense_diagnostics_path = diag_path
        if diag_path is not None:
            print(f"[Output] post-hoc defense diagnostics saved to {diag_path}")

    defense_output = {
        "defense_model": defense_model if args.DM in ["VFLIP", "XDM_DU", "XDM_DU_D", "NEURAL_CLEANSE", "CoPur", "UBD", "BTI_DBF", "BTI_DBF_P", "NTL_LMAE"] else None,
        "defense_models": None,
        "static_class_dict": static_class_dict if args.DM in ["XDM_DU", "XDM_DU_D"] else None,
        "vec_dict_last_epoch": state["vec_dict_last_epoch"] if args.DM in ["XDM_DU", "XDM_DU_D"] else None,
        "y_in_last_epoch": state["y_in_last_epoch"] if args.DM in ["XDM_DU", "XDM_DU_D"] else None,
        "threshold_variants": threshold_variants if args.DM in ["XDM_DU", "XDM_DU_D"] else None,
        "detector_context": detector_context if args.DM in ["XDM_DU", "XDM_DU_D"] else None,
        "dual_value_union": dual_value_union if args.DM == "XDM_DU" else None,
        "copur_train_metadata": state.get("copur_train_metadata") if args.DM == "CoPur" else None,
    }
    return defense_output

def _serialize_generic_defense_model(defense_model):
    if defense_model is None:
        return None
    payload = {
        "class_name": type(defense_model).__name__,
        "state_dict": _state_dict_to_cpu(defense_model),
        "attrs": {
            "train_mode": getattr(defense_model, "train_mode", None),
            "normalize": getattr(defense_model, "normalize", None),
            "unit": getattr(defense_model, "unit", None),
            "mu": _serialize_checkpoint_value(getattr(defense_model, "mu", None)),
            "std": _serialize_checkpoint_value(getattr(defense_model, "std", None)),
            "adaptive_thresholds": _serialize_checkpoint_value(getattr(defense_model, "adaptive_thresholds", None)),
            "shap_up_tbl": _serialize_checkpoint_value(getattr(defense_model, "shap_up_tbl", None)),
            "shap_down_tbl": _serialize_checkpoint_value(getattr(defense_model, "shap_down_tbl", None)),
        },
    }
    return payload

def _restore_generic_defense_attrs(defense_model, attrs, device):
    if defense_model is None or not attrs:
        return defense_model
    for key in ["train_mode", "normalize", "unit", "adaptive_thresholds"]:
        if key in attrs and attrs[key] is not None:
            setattr(defense_model, key, attrs[key])
    for key in ["mu", "std", "shap_up_tbl", "shap_down_tbl"]:
        if key in attrs and attrs[key] is not None:
            setattr(defense_model, key, _move_checkpoint_value_to_device(attrs[key], device))
    return defense_model

def _serialize_defense_output(args, defense_output):
    if defense_output is None:
        return {"method": args.DM}

    payload = {
        "method": args.DM,
        "static_class_dict": _serialize_checkpoint_value(defense_output.get("static_class_dict")),
        "threshold_variants": _serialize_checkpoint_value(defense_output.get("threshold_variants")),
        "detector_context": _serialize_checkpoint_value(defense_output.get("detector_context")),
        "dual_value_union": _serialize_checkpoint_value(defense_output.get("dual_value_union")),
        "copur_train_metadata": _serialize_checkpoint_value(defense_output.get("copur_train_metadata")),
    }

    defense_model = defense_output.get("defense_model")
    if args.DM in ["VFLIP", "XDM_DU", "XDM_DU_D", "XDM_DU_excluded"]:
        payload["defense_model"] = _serialize_generic_defense_model(defense_model)
    elif args.DM == "NEURAL_CLEANSE":
        payload["defense_model"] = (
            defense_model.state_dict_payload()
            if defense_model is not None
            else None
        )
    elif args.DM == "CoPur":
        payload["defense_model"] = {
            "class_name": type(defense_model).__name__ if defense_model is not None else None,
            "enc_state_dict": _state_dict_to_cpu(defense_model.enc),
            "dec_state_dict": _state_dict_to_cpu(defense_model.dec),
            "mu": _serialize_checkpoint_value(defense_model.mu),
            "std": _serialize_checkpoint_value(defense_model.std),
            "delta": _serialize_checkpoint_value(defense_model.delta),
        }
    elif args.DM == "UBD":
        payload["defense_model"] = defense_model.state_dict_payload() if defense_model is not None else None
    elif args.DM in ["BTI_DBF", "BTI_DBF_P"]:
        payload["defense_model"] = defense_model.state_dict_payload() if defense_model is not None else None
    elif args.DM == "NTL_LMAE":
        payload["defense_model"] = defense_model.state_dict_payload() if defense_model is not None else None
    elif args.DM == "VFLMonitor":
        payload["defense_model"] = {
            "bank_relpath": os.path.join("artifacts", "VFLMonitor", "vflmonitor_bank.pt"),
        }
    else:
        payload["defense_model"] = None

    return payload

def _restore_defense_output(args, model, defense_payload, active_party):
    method = (defense_payload or {}).get("method", args.DM)
    defense_model = None

    if method == "VFLIP":
        defense_model = dms.MAE(args, active_party)
        bundle = defense_payload.get("defense_model") or {}
        defense_model.load_state_dict(bundle.get("state_dict", {}))
        _restore_generic_defense_attrs(defense_model, bundle.get("attrs"), args.device)
    elif method == "XDM_DU":
        defense_model = dms.XDMDU(args, active_party)
        bundle = defense_payload.get("defense_model") or {}
        defense_model.load_state_dict(bundle.get("state_dict", {}))
        _restore_generic_defense_attrs(defense_model, bundle.get("attrs"), args.device)
    elif method == "XDM_DU_D":
        defense_model = XDMDU_D(args, active_party)
        bundle = defense_payload.get("defense_model") or {}
        defense_model.load_state_dict(bundle.get("state_dict", {}))
        _restore_generic_defense_attrs(defense_model, bundle.get("attrs"), args.device)
    elif method == "XDM_DU_excluded":
        defense_model = dms.XDMDU_excluded(args, active_party)
        bundle = defense_payload.get("defense_model") or {}
        defense_model.load_state_dict(bundle.get("state_dict", {}))
        _restore_generic_defense_attrs(defense_model, bundle.get("attrs"), args.device)
    elif method == "NEURAL_CLEANSE":
        defense_model = NeuralCleanseDefense(args, model.top, args.device)
        bundle = defense_payload.get("defense_model") or {}
        defense_model.load_state_dict_payload(bundle)
    elif method == "CoPur":
        defense_model = CoPurDefense(args=args)
        bundle = defense_payload.get("defense_model") or {}
        defense_model.enc.load_state_dict(bundle.get("enc_state_dict", {}))
        defense_model.dec.load_state_dict(bundle.get("dec_state_dict", {}))
        defense_model.mu = _move_checkpoint_value_to_device(bundle.get("mu"), args.device)
        defense_model.std = _move_checkpoint_value_to_device(bundle.get("std"), args.device)
        defense_model.delta = bundle.get("delta")
    elif method == "UBD":
        defense_model = UBDDefense(args, model.top, args.device)
        defense_model.load_state_dict_payload(defense_payload.get("defense_model") or {})
    elif method == "BTI_DBF":
        defense_model = BTIDBFUEmbeddingDefense(args, model.top, args.device, active_party=active_party)
        defense_model.load_state_dict_payload(defense_payload.get("defense_model") or {})
    elif method == "BTI_DBF_P":
        defense_model = BTIDBFPEmbeddingDefense(args, model.top, args.device, active_party=active_party)
        defense_model.load_state_dict_payload(defense_payload.get("defense_model") or {})
    elif method == "NTL_LMAE":
        defense_model = NTLLMAEDefense(args, active_party=active_party).to(args.device)
        defense_model.load_state_dict_payload(defense_payload.get("defense_model") or {})
        defense_model.to(args.device)
        defense_model.eval()

    return {
        "defense_model": defense_model,
        "defense_models": None,
        "static_class_dict": defense_payload.get("static_class_dict"),
        "vec_dict_last_epoch": None,
        "y_in_last_epoch": None,
        "threshold_variants": defense_payload.get("threshold_variants"),
        "detector_context": defense_payload.get("detector_context"),
        "dual_value_union": defense_payload.get("dual_value_union"),
        "copur_train_metadata": defense_payload.get("copur_train_metadata"),
    }

def _checkpoint_path_for_run(args):
    return os.path.join(args.checkpoint_dir, f"run_bundle_{Defense.get_run_suffix(args)}.pt")

def _save_run_checkpoint(args, model, attacker_list, attacker_target_vec_dict, active_party, passive_party, defense_output, steal_id=None):
    if not _should_save_run_checkpoint(args):
        args.checkpoint_path = None
        args.checkpoint_alias_path = None
        return None

    checkpoint_path = _checkpoint_path_for_run(args)
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    payload = {
        "format_version": 2,
        "run_name": getattr(args, "run_name", None),
        "run_suffix": Defense.get_run_suffix(args),
        "output_dir": getattr(args, "output_dir", None),
        "protocol": _resolve_protocol(args),
        "model": {
            "top_model_arch": _resolve_top_model_arch(args),
        },
        "args": {
            "party_dropout_p": float(getattr(args, "party_dropout_p", 0.0)),
            "party_dropout_mode": getattr(args, "party_dropout_mode", "independent"),
        },
        "model_state_dict": _state_dict_to_cpu(model),
        "attack_context": {
            "attacker_list": [int(x) for x in list(attacker_list)],
            "active_party": int(active_party),
            "passive_party": [int(x) for x in list(passive_party)],
            "attacker_target_vec_dict": _serialize_checkpoint_value(attacker_target_vec_dict),
            "badvfl_payload_summary": _summarize_badvfl_payload(attacker_target_vec_dict),
            "tecb_payload_summary": _summarize_tecb_payload(attacker_target_vec_dict),
            "steal_id": _serialize_checkpoint_value(steal_id),
        },
        "defense": _serialize_defense_output(args, defense_output),
    }
    torch.save(payload, checkpoint_path)
    args.checkpoint_path = checkpoint_path
    args.checkpoint_alias_path = _write_checkpoint_alias(args, checkpoint_path)
    return checkpoint_path

def load_run_checkpoint(checkpoint_path, args, model):
    bundle = torch.load(checkpoint_path, map_location="cpu")
    _validate_top_model_arch_compat(
        args,
        _checkpoint_top_model_arch(bundle),
        checkpoint_path,
    )
    model.load_state_dict(bundle["model_state_dict"])
    model.to(args.device)
    attack_context = bundle.get("attack_context", {})
    attacker_list = [int(x) for x in attack_context.get("attacker_list", [])]
    active_party = int(attack_context.get("active_party"))
    passive_party = [int(x) for x in attack_context.get("passive_party", [])]
    attacker_target_vec_dict = _move_checkpoint_value_to_device(
        attack_context.get("attacker_target_vec_dict"),
        args.device,
    )
    _attach_attack_payload_to_args(args, attacker_target_vec_dict)
    defense_output = _restore_defense_output(args, model, bundle.get("defense", {}), active_party)
    args.checkpoint_path = checkpoint_path
    return attacker_list, attacker_target_vec_dict, active_party, passive_party, defense_output, bundle


                                                           
                           
                                                           
class PleaseSetCorrectParameter(Exception):
    pass

class PleaseCheckPoisonRatio(Exception):
    pass

def check_poison_ratio(args):
       
                              
                                                                     
                                                                
       
    if args.AM == "BadVFL":
        return
    pr = getattr(args, "poison_ratio", None)
    if args.D in ["CIFAR10","CINIC10","Imagenette"]:
        if (pr is not None) and pr > 0.1:
            raise PleaseCheckPoisonRatio("CIFAR10, CINIC10, and Imagenette have 10 classes; use poison_ratio <= 0.1")
    elif args.D == "BM":
        if (pr is not None) and pr > 0.45:
            raise PleaseCheckPoisonRatio("BM has 2 class, the minor one is near 47 percent, and over 45 percent poison ratio will turn into error")
    elif args.D == "NUSWIDE":
        if (pr is not None) and pr > 0.2:
            raise PleaseCheckPoisonRatio("NUSWIDE has 5 selected classes; use poison_ratio <= 0.2")

def return_batch_size(args):
       
                                  
                                    
                     
       
    if getattr(args, "batch_size", None) is not None:
        return args.batch_size
    if args.D in ["CIFAR10","CINIC10"]:
        return 500
    elif args.D == "Imagenette":
        return 64
    elif args.D == "BM":
        return 128
    elif args.D == "NUSWIDE":
        return 256
    return 128


                                                           
                                      
                                                           
def poisoning_train(dl_train_set, poisoned_trainloader, trn_x, trn_y, aux_x, aux_y, args):
       
                   
                                                               
                                                               
                                                                
                                                                 
       

                               
                     
                               
    num_class = args.num_class
    epochs = args.epochs
    start_poison_epoch = args.start_poison_epoch
    attack_method = args.AM
    num_attacker = args.AN
    num_party = args.P

                                                            
                                              
                     
                     
               
             
                                                            
    attacker_list, active_party, passive_party = _attach_party_roles(args)

    print("attackers:", attacker_list)
    not_attacker_list = list(set(range(num_party)) - set(attacker_list))

                                                            
                               
                                                            
                                                 
                                           
                                                        
                                                         
                                                        
    print("active party:", active_party)

    print("passive party:", passive_party)

                                                            
                    
                            
                                             
                                                                   
                                                            
    attack_component = _make_attack_component(attack_method, args, aux_x, aux_y)
    attacker_target_vec_dict = {}

                                       
    steal_set, steal_id = _select_attack_samples(
        attack_component, trn_x, trn_y, args
    )
    poison_id_set = set(steal_id)                                          
    steal_id_cpu = _to_cpu_long_tensor(steal_id)
    attacker_target_device_dict = {}

    _print_run_configuration(
        args=args,
        attacker_list=attacker_list,
        active_party=active_party,
        passive_party=passive_party,
        steal_count=len(steal_id),
        num_train_samples=len(trn_y),
        num_train_batches=len(poisoned_trainloader),
    )

                                                            
                              
                                         
                                               
                                                            
    if args.D in ["CIFAR10", "CINIC10"]:
        model = tms.Model(args)
    elif args.D == "Imagenette":
        model = tms.Model(args)
    elif args.D == "BM":
        feature_slices = data.FEATURE_SLICES
        model = tms.Model(args, feature_slices=feature_slices)

        print("\n[]"    )
        for pid, roots in enumerate(data.PARTY_ROOTS):
            print(f"Party-{pid}: {roots}")
        print("feature_slices =", feature_slices, "\n")

    elif args.D == "NUSWIDE":
        feature_slices = data.FEATURE_SLICES
        model = tms.Model(args, feature_slices=feature_slices)

        print("\n[]"    )
        for pid, roots in enumerate(data.PARTY_ROOTS):
            print(f"Party-{pid}: {roots}")
        print("feature_slices =", feature_slices, "\n")
    else:
        raise ValueError("Unsupported dataset")

    defense_model = None
    static_class_dict = None

                                                            
                                       
                                                            
    if args.DM == "VFLIP":
                                                 
        defense_model = dms.MAE(args, active_party)

        static_class_dict = 0                                       
        all_shapley_outer_dict = {outer_key: {} for outer_key in range(num_class)}
        for k in range(num_class):
            all_shapley_inner_key = list(range(args.P))
            all_shapley_outer_dict[k] = {key: torch.empty(0, device=args.device) for key in all_shapley_inner_key}

    elif args.DM == "XDM_DU":
                                                                   
        defense_model = dms.XDMDU(args, active_party)
        static_class_dict = None

                                          
                
                   
                                                     
        all_shapley_outer_dict = {outer_key: {} for outer_key in range(num_class)}
        for k in range(num_class):
            all_shapley_inner_key = list(range(args.P))
            all_shapley_outer_dict[k] = {key: torch.empty(0, device=args.device) for key in all_shapley_inner_key}

        into_shapley_count = 0                          
        id_in_class = []                      
        steal_id_in_class = []                           

                                                                                         
        vec_dict_last_epoch = {p: torch.empty(0, device=args.device) for p in range(num_party)}
        y_in_last_epoch = []

    elif args.DM == 'ABL':
                                                                               
                                                                               
        abl_isolation_epoch = _resolve_abl_isolation_epoch(args)
        abl_mgr = ABLLossManager(
            gamma=args.abl_gamma,
            lowest_percent=args.abl_percent,
            start_epoch=start_poison_epoch,
            isolation_epoch=abl_isolation_epoch,
            lga_granularity=args.abl_lga_granularity,
            unlearn_weight=args.abl_unlearn_weight,
        )

    elif args.DM == "CoPur":
                                                                 
        H_clean_list = []

    elif args.DM == "NTL_LMAE":
        defense_model = NTLLMAEDefense(args, active_party=active_party)
        static_class_dict = None
        all_shapley_outer_dict = None

    elif args.DM == "VFLMonitor":
                                                                 
        if args.center_loss_weight > 0:
            center_opt = torch.optim.SGD(model.center_loss.parameters(), lr=0.5)
        else:
            print("center_loss_weight setting")
            raise PleaseSetCorrectParameter("Please set center_loss_weight")

        fb_builder = FeatureBankBuilder(num_parties=args.P,
                                        num_classes=args.num_class)
    else:
        defense_model = None
        static_class_dict = None


                                                            
                           
                                                      
                                                            
    base_lr = float(getattr(args, "lr_main", 2e-3))
    if attack_method == "VILLIAN":
        lr_multiplier = 1.2 if args.D == "Imagenette" else 2
        optimizer_clf = optim.Adam([
            {'params': model.top.parameters(), 'lr': base_lr, 'weight_decay': 1e-5, 'eps': 1e-4},
            {'params': [param for idx in not_attacker_list for param in model.bottommodels[idx].parameters()],
             'lr': base_lr, 'weight_decay': 1e-5, 'eps': 1e-4},
            {'params': [param for idx in attacker_list for param in model.bottommodels[idx].parameters()],
             'lr': base_lr * lr_multiplier, 'weight_decay': 1e-5, 'eps': 1e-4}
        ])
    else:
        optimizer_clf = optim.Adam([
            {'params': model.top.parameters(), 'lr': base_lr, 'weight_decay': 1e-5, 'eps': 1e-4},
            {'params': model.bottommodels.parameters(), 'lr': base_lr, 'weight_decay': 1e-5, 'eps': 1e-4}
        ])

    ntl_optimizer = None
    if args.DM == "NTL_LMAE" and getattr(args, "ntl_parallel_train", False):
        ntl_optimizer = optim.AdamW(
            defense_model.parameters(),
            lr=float(getattr(args, "ntl_lr", 1e-3)),
            weight_decay=float(getattr(args, "ntl_weight_decay", 1e-4)),
        )
        print(
            "[NTL-LMAE] parallel training enabled | "
            f"lr={float(getattr(args, 'ntl_lr', 1e-3)):.2e} | "
            f"wd={float(getattr(args, 'ntl_weight_decay', 1e-4)):.2e}"
        )

                                                            
                                    
                                                            
    last_epoch_embeddings = []                
    last_epoch_shapleys = []                 
    last_epoch_vec_dicts = []                
    last_epoch_labels = []                                 
    last_epoch_preds = []                                                      
    last_epoch_clean_masks = []                                      
    train_time_shapley_policy = None
    threshold_variants = None
    detector_context = None

                                                             
    runtime_train = _runtime_tracker()


                                                            
                     
                                                            
    for epoch in range(epochs):
        epoch_start_time = _now()
        cum_ntl_lmae_loss = 0.0
        ntl_lmae_count = 0
        abl_isolation_pass = (
            args.DM == "ABL" and abl_mgr.stage(epoch) == "isolation"
        )
                                                                        
                                                                         
                                
        if abl_isolation_pass:
            model.eval()
        else:
            model.train()

                                                            
                                                             
                                                            
                       
                                           
                                                               
                                                                         
         
                                                                       
                                   
        if epoch < start_poison_epoch:
                                               
            cum_loss = 0.0                                                       
            cum_center_loss = 0.0                                         
            cum_acc = 0.0                                          
            tot = 0.0                                                

                                                                               
                                                      
                                    
                                 
                                                                 
            for i, (x_in, y_in, _) in enumerate(poisoned_trainloader):
                                              
                B = x_in.size(0)
                if _should_skip_bn_batch(B, f"{args.D}/clean_train"):
                    continue
                batch_t0 = _now()

                                                 
                                                                      
                x_in = x_in.to(args.device)
                x_in = augment_training_batch(
                    x_in, getattr(args, "train_augment", "none"), dataset=args.D, P=args.P
                )

                                                                      
                                      
                                                  
                                                             
                                                        
                                             
                 
                                                                       
                                                           
                main_pred = model(x_in)

                                
                                                                         
                     
                                                      
                                     
                                                  
                                                              
                classification_loss = _supervised_ce_loss(main_pred, y_in, args)

                                                                 
                                     
                                                             
                                                                     
                 
                                                                 
                                           
                                                                
                if args.DM == "VFLMonitor":
                    center_loss = compute_center_loss(
                        model._cached_embed,                                             
                        y_in,                                                 
                        model.center_loss,                                               
                        args.P,                        
                        args.bottomModel_output_dim                           
                    )
                                                       
                    total_loss = classification_loss + args.center_loss_weight * center_loss
                else:
                                     
                                                       
                    center_loss = torch.tensor(0.0, device=classification_loss.device)
                    total_loss  = classification_loss

                                 
                                                                       
                optimizer_clf.zero_grad()

                                
                                                              
                if args.DM == "VFLMonitor":
                    center_opt.zero_grad()

                                 
                                                                  
                                                      
                total_loss.backward()

                         
                optimizer_clf.step()

                                                    
                if args.DM == "VFLMonitor":
                    center_opt.step()

                ntl_loss_value = _maybe_train_ntl_lmae_parallel(
                    args, defense_model, ntl_optimizer, model._cached_embed, runtime_train
                )
                if ntl_loss_value is not None:
                    cum_ntl_lmae_loss += ntl_loss_value * B
                    ntl_lmae_count += B

                                      
                                                       
                                                          
                cum_loss += classification_loss.item() * B

                                               
                if args.DM == "VFLMonitor":
                    cum_center_loss += center_loss.item() * B

                                                                      
                                                                 
                pred = main_pred.max(1)[1].cpu()

                                                                  
                                                            
                cum_acc += (pred.eq(y_in)).sum().item()

                           
                tot += B

                runtime_train["samples"] += B

                                                                                 
                                             
                                                              
                                                          
                 
                                         
                                   
                                     
                                                   
                                                           
                if args.DM =="VFLMonitor":
                    with torch.no_grad():
                                       
                                                  
                        B_, PD = model._cached_embed.shape

                                                  
                        d = args.bottomModel_output_dim

                                                          
                                             
                        party_embeds = [
                            model._cached_embed[:, i*d:(i+1)*d].detach().cpu()
                            for i in range(args.P)
                        ]

                                                          
                        labels_cpu  = y_in.detach().cpu()

                                                                      
                        fb_builder.update(party_embeds, labels_cpu)
                _runtime_add(runtime_train, "batch_compute_s", _now() - batch_t0)

                   
                                      
                                  
                                                                 
                                    
            clean_extra = {
                "attack": "off",
                "poison_start_epoch": args.start_poison_epoch,
            }
            if args.DM == "VFLMonitor":
                clean_extra["center_loss"] = f"{cum_center_loss/max(tot, 1.0):.4f}"
            _add_ntl_lmae_epoch_fields(clean_extra, args, cum_ntl_lmae_loss, ntl_lmae_count)
            _print_epoch_summary(
                epoch=epoch,
                total_epochs=epochs,
                phase="clean",
                cum_loss=cum_loss,
                cum_acc=cum_acc,
                tot=tot,
                epoch_start_time=epoch_start_time,
                extra_fields=clean_extra,
            )

            if attack_method == "BadVFL" and (epoch + 1) == start_poison_epoch:
                attack_setup_t0 = _now()
                attacker_target_vec_dict, steal_id = attack_component.prepare_attack(
                    model, args, trn_x, trn_y, attacker_list
                )
                _attach_badvfl_payload_to_args(args, attacker_target_vec_dict)
                steal_id_cpu = _to_cpu_long_tensor(steal_id)
                poison_id_set = set(int(v) for v in steal_id_cpu.tolist())
                _runtime_add(runtime_train, "attack_setup_s", _now() - attack_setup_t0)
                print(
                    "[BadVFL] attack phase ready | "
                    f"start_epoch={start_poison_epoch} | poisoned_targets={len(steal_id_cpu)}"
                )

                                                            
                                                                  
                                                            
        else:
                                       
                                                                            
                                                
                                 
                            
            cum_loss = 0.0
            cum_center_loss = 0.0
            cum_train_time_aug_loss = 0.0
            cum_acc = 0.0
            tot = 0.0

                                  
                                                
            is_last_epoch = (epoch == args.epochs - 1)

                                                                
                                
                                                                
            if attack_method == "BadVFL":
                if _should_update_train_time_shapley_policy(
                    epoch, args, start_poison_epoch, train_time_shapley_policy
                ):
                    train_time_shapley_policy = _build_train_time_shapley_policy(
                        model,
                        poisoned_trainloader,
                        args,
                        attack_method,
                        attack_component,
                        attacker_list,
                        attacker_target_device_dict,
                        steal_id_cpu,
                        epoch,
                        runtime_train,
                    )
                    model.train()

                for i, (x_in, y_in, id_in) in enumerate(poisoned_trainloader):
                    B = x_in.size(0)
                    if _should_skip_bn_batch(B, f"{args.D}/poison_train"):
                        continue
                    batch_t0 = _now()
                    x_in = x_in.to(args.device)
                    num_party = args.P

                    x_list_clean = Attack._split_for_parties(x_in, args.P, args.D)
                    x_list = attack_component.apply_batch_poison(
                        [part.clone() for part in x_list_clean], id_in, attacker_list
                    )

                    vec_dict = {}
                    for p in range(num_party):
                        vec_dict[p] = model.bottommodels[p](x_list[p])

                    vec_shap_clean = None
                    vec_shap_input = None
                    if epoch == epochs - 1 and _need_train_shap_collection(args):
                        vec_shap_clean = _snapshot_clean_concat_embedding(vec_dict, num_party)
                        if getattr(args, "shap_reference_source", "clean_snapshot") == "clean_input":
                            clean_dict = {
                                p: model.bottommodels[p](x_list_clean[p])
                                for p in range(num_party)
                            }
                            vec_shap_input = _snapshot_clean_concat_embedding(clean_dict, num_party)

                    condition_idx, label_condition_idx, poison_mask = _compute_batch_condition_indices(
                        id_in, y_in, steal_id_cpu, getattr(args, "badvfl_target_class", args.label)
                    )

                    vec = torch.cat([vec_dict[p] for p in range(num_party)], dim=1)

                    if epoch == epochs - 1:
                        if args.DM == "VFLIP":
                            last_epoch_embeddings.append(vec.cpu())

                        elif args.DM == "NTL_LMAE":
                            last_epoch_embeddings.append(vec.detach().cpu())

                        elif args.DM == "NEURAL_CLEANSE":
                            _append_neural_cleanse_clean_reference(
                                last_epoch_embeddings,
                                last_epoch_labels,
                                vec,
                                y_in,
                                poison_mask,
                            )

                        elif args.DM == "XDM_DU":
                            ts0 = _now()
                            last_epoch_embeddings.append(vec.cpu())

                            steal_id_in_class.extend(
                                _offset_local_indices(condition_idx, into_shapley_count, args.batch_size)
                            )
                            id_in_class.extend(
                                _offset_local_indices(label_condition_idx, into_shapley_count, args.batch_size)
                            )

                            for p in range(num_party):
                                vec_dict_last_epoch[p] = torch.cat((vec_dict_last_epoch[p], vec_dict[p]), dim=0)
                            y_in_last_epoch.extend(y_in)

                            if vec_shap_clean is None:
                                raise RuntimeError("clean Shapley embedding snapshot is missing")
                            vec_shap_reference = _select_shapley_reference_embedding(
                                vec_shap_clean, vec, args, clean_input_embedding=vec_shap_input
                            )
                            with torch.no_grad():
                                returned_shapley_outer_dict = Defense.do_shapley(
                                    model, vec_shap_reference, y_in, args
                                )
                            del vec_shap_clean

                            for k in range(num_class):
                                for p in range(num_party):
                                    all_shapley_outer_dict[k][p] = torch.cat(
                                        (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0
                                    )

                            total_shap_batches = max(len(poisoned_trainloader), 1)
                            progress = ((into_shapley_count + 1) / total_shap_batches) * 100
                            print(
                                f"\r[Shapley][train] batch={into_shapley_count + 1}/{total_shap_batches} | "
                                f"progress={progress:.1f}%",
                                " " * 20,
                                end=""
                            )
                            into_shapley_count += 1
                            _runtime_add(runtime_train, "shapley_s", _now() - ts0)

                        elif args.DM == "CoPur":
                            with torch.no_grad():
                                copur_logits = model.top(vec)
                            last_epoch_embeddings.append(vec.detach().cpu())
                            last_epoch_labels.extend(y_in.detach().cpu().tolist())
                            last_epoch_preds.extend(copur_logits.argmax(dim=1).detach().cpu().tolist())
                            last_epoch_clean_masks.append((~poison_mask).detach().cpu())
                            clean_mask = (~poison_mask).to(device=vec.device)
                            if clean_mask.any():
                                H_clean_list.append(vec[clean_mask].detach().cpu())

                    main_pred = model.top(_top_model_training_input(model, vec, args))
                    y_in = y_in.to(main_pred.device)
                    loss_vec = _supervised_ce_loss(main_pred, y_in, args, reduction='none')

                    if args.DM == 'ABL':
                        abl_mgr.collect(id_in, loss_vec.detach(), epoch)
                        total_loss = abl_mgr.total_loss(loss_vec, id_in, epoch)
                        display_loss = loss_vec.mean().item()
                    else:
                        total_loss = _supervised_ce_loss(main_pred, y_in, args)
                        display_loss = total_loss.item()

                        if args.DM == "VFLMonitor":
                            center_loss = compute_center_loss(vec, y_in, model.center_loss,
                                                            args.P, args.bottomModel_output_dim)
                            total_loss = total_loss + args.center_loss_weight * center_loss
                        else:
                            center_loss = torch.tensor(0.0, device=total_loss.device)

                    train_time_aug_loss, train_time_aug_info = _train_time_shapley_augmentation_loss(
                        model, vec, y_in, main_pred, train_time_shapley_policy, args
                    )
                    if train_time_aug_loss is not None:
                        total_loss = total_loss + train_time_aug_loss
                        cum_train_time_aug_loss += train_time_aug_info.get("weighted_loss", 0.0) * B

                    optimizer_clf.zero_grad()
                    if args.DM == "VFLMonitor":
                        center_opt.zero_grad()

                    if not abl_isolation_pass:
                        total_loss.backward()
                        optimizer_clf.step()
                        if args.DM == "VFLMonitor":
                            center_opt.step()

                    ntl_loss_value = _maybe_train_ntl_lmae_parallel(
                        args, defense_model, ntl_optimizer, vec, runtime_train
                    )
                    if ntl_loss_value is not None:
                        cum_ntl_lmae_loss += ntl_loss_value * B
                        ntl_lmae_count += B

                    cum_loss += display_loss * B
                    if args.DM == "VFLMonitor":
                        cum_center_loss += center_loss.item() * B
                    pred = main_pred.argmax(1)
                    cum_acc += (pred == y_in).sum().item()
                    tot += B
                    runtime_train["samples"] += B
                    _runtime_add(runtime_train, "batch_compute_s", _now() - batch_t0)

                if args.DM == 'ABL':
                    abl_mgr.finalize_LGA(epoch)

                poison_extra = {
                    "attack": "on",
                    "steal_samples": len(steal_id),
                    "target_label": getattr(args, "badvfl_target_class", args.label),
                }
                if args.DM == "VFLMonitor":
                    poison_extra["center_loss"] = f"{cum_center_loss/max(tot, 1.0):.4f}"
                _add_ntl_lmae_epoch_fields(poison_extra, args, cum_ntl_lmae_loss, ntl_lmae_count)
                _add_train_time_shapley_epoch_fields(
                    poison_extra, train_time_shapley_policy, cum_train_time_aug_loss, tot, args
                )
                _print_epoch_summary(
                    epoch=epoch,
                    total_epochs=epochs,
                    phase="poisoning",
                    cum_loss=cum_loss,
                    cum_acc=cum_acc,
                    tot=tot,
                    epoch_start_time=epoch_start_time,
                    extra_fields=poison_extra,
                )

            elif attack_method == "TIFS":

                                              
                                                          
                                       
                                                                                                
                if (epoch - start_poison_epoch) % 10 == 0:
                    attack_setup_t0 = _now()
                    attacker_target_vec_dict = attack_component.get_design_vec(model, args, steal_set, attacker_list)
                    attacker_target_device_dict = _prepare_attacker_target_device_dict(attacker_target_vec_dict, args.device)
                    _runtime_add(runtime_train, "attack_setup_s", _now() - attack_setup_t0)
                    model.train()

                                                             
                                          
                                        
                                                                                  
                if _should_update_train_time_shapley_policy(
                    epoch, args, start_poison_epoch, train_time_shapley_policy
                ):
                    train_time_shapley_policy = _build_train_time_shapley_policy(
                        model,
                        poisoned_trainloader,
                        args,
                        attack_method,
                        attack_component,
                        attacker_list,
                        attacker_target_device_dict,
                        steal_id_cpu,
                        epoch,
                        runtime_train,
                    )
                    model.train()

                for i, (x_in, y_in, id_in) in enumerate(poisoned_trainloader):
                    B = x_in.size(0)
                    if _should_skip_bn_batch(B, f"{args.D}/poison_train"):
                        continue
                    batch_t0 = _now()
                    x_in = x_in.to(args.device)
                    x_in = augment_training_batch(
                        x_in, getattr(args, "train_augment", "none"), dataset=args.D, P=args.P
                    )
                    num_party = args.P

                                                                                   
                                   
                                              
                                                           
                                                             
                    x_list = Attack._split_for_parties(x_in, args.P, args.D)

                                                         
                                                                              
                                                               
                    vec_dict = {}
                    for p in range(num_party):
                        vec_dict[p] = model.bottommodels[p](x_list[p])

                    vec_shap_clean = None
                    if epoch == epochs - 1 and _need_train_shap_collection(args):
                        vec_shap_clean = _snapshot_clean_concat_embedding(vec_dict, num_party)

                                                    
                                                           
                                                                                
                     
                                                                               
                                                                             
                    condition_idx, label_condition_idx, poison_mask = _compute_batch_condition_indices(
                        id_in, y_in, steal_id_cpu, args.label
                    )

                                                                                  
                                                  
                                   
                                    
                                                                 
                     
                                                                               
                    if condition_idx.numel() > 0:
                        condition_idx_device = condition_idx.to(device=args.device)
                        for attacker in attacker_list:
                            attacker_key = int(attacker)
                            vec_dict[attacker_key][condition_idx_device] = _target_for_indexed_assignment(
                                attacker_target_device_dict[attacker_key],
                                condition_idx_device.numel(),
                            )

                                               
                                           
                    vec = torch.cat([vec_dict[p] for p in range(num_party)], dim=1)

                                                   
                                                   
                                                             
                                                               
                    if epoch == epochs - 1:
                        if args.DM == "VFLIP":
                                                                             
                                                                              
                            last_epoch_embeddings.append(vec.cpu())

                        elif args.DM == "NTL_LMAE":
                            last_epoch_embeddings.append(vec.detach().cpu())

                        elif args.DM == "NEURAL_CLEANSE":
                                                                                          
                            _append_neural_cleanse_clean_reference(
                                last_epoch_embeddings,
                                last_epoch_labels,
                                vec,
                                y_in,
                                poison_mask,
                            )

                        elif args.DM == "XDM_DU":
                                                        
                            ts0 = _now()

                                                                       
                            last_epoch_embeddings.append(vec.cpu())

                                                                        
                                                                
                                                                                             
                             
                                                 
                                                         
                                                       
                                                   
                                                                  
                            steal_id_in_class.extend(
                                _offset_local_indices(condition_idx, into_shapley_count, args.batch_size)
                            )
                            id_in_class.extend(
                                _offset_local_indices(label_condition_idx, into_shapley_count, args.batch_size)
                            )

                                                                         
                                                                       
                            for p in range(num_party):
                                vec_dict_last_epoch[p] = torch.cat((vec_dict_last_epoch[p], vec_dict[p]), dim=0)
                                                                                 
                            y_in_last_epoch.extend(y_in)

                                                       
                                                                     
                                                                                    
                                                                
                                         
                                         
                                                                                   
                            if vec_shap_clean is None:
                                raise RuntimeError("clean Shapley embedding snapshot is missing")
                            vec_shap_reference = _select_shapley_reference_embedding(
                                vec_shap_clean, vec, args
                            )
                            with torch.no_grad():
                                returned_shapley_outer_dict = Defense.do_shapley(
                                    model, vec_shap_reference, y_in, args
                                )
                            del vec_shap_clean

                                                              
                                                                                         
                            for k in range(num_class):
                                for p in range(num_party):
                                    all_shapley_outer_dict[k][p] = torch.cat(
                                        (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0)

                                                         
                                                                         
                            total_shap_batches = max(len(poisoned_trainloader), 1)
                            progress = ((into_shapley_count + 1) / total_shap_batches) * 100
                            print(
                                f"\r[Shapley][train] batch={into_shapley_count + 1}/{total_shap_batches} | "
                                f"progress={progress:.1f}%",
                                " " * 20,
                                end=""
                            )
                            into_shapley_count += 1

                            ts1 = _now()
                            _runtime_add(runtime_train, "shapley_s", ts1 - ts0)

                        elif args.DM == "CoPur":
                                                                              
                                                                       
                                                             
                            clean_mask = (~poison_mask).to(device=vec.device)
                                                                    
                            last_epoch_embeddings.append(vec.detach().cpu())
                            last_epoch_labels.extend(y_in.detach().cpu().tolist())
                            with torch.no_grad():
                                copur_logits = model.top(vec)
                            last_epoch_preds.extend(copur_logits.argmax(dim=1).detach().cpu().tolist())
                            last_epoch_clean_masks.append((~poison_mask).detach().cpu())
                            if clean_mask.any():
                                H_clean_list.append(vec[clean_mask].detach().cpu())

                                                
                                                
                                                
                                                          
                                                      
                    main_pred = model.top(_top_model_training_input(model, vec, args))

                                                                                 
                    y_in = y_in.to(main_pred.device)

                                                    
                                                                
                    loss_vec = _supervised_ce_loss(main_pred, y_in, args, reduction='none')

                                                                
                                                               
                    if args.DM == 'ABL':
                        abl_mgr.collect(id_in, loss_vec.detach(), epoch)
                        total_loss = abl_mgr.total_loss(loss_vec, id_in, epoch)
                                                            
                        display_loss = loss_vec.mean().item()
                    else:
                                                      
                        total_loss = _supervised_ce_loss(main_pred, y_in, args)
                        display_loss = total_loss.item()

                                                                             
                                                                                 
                                                                                     
                        if args.DM == "VFLMonitor":
                            center_loss = compute_center_loss(vec, y_in, model.center_loss,
                                                            args.P, args.bottomModel_output_dim)
                            total_loss = total_loss + args.center_loss_weight * center_loss
                        else:
                            center_loss = torch.tensor(0.0, device=total_loss.device)

                    train_time_aug_loss, train_time_aug_info = _train_time_shapley_augmentation_loss(
                        model, vec, y_in, main_pred, train_time_shapley_policy, args
                    )
                    if train_time_aug_loss is not None:
                        total_loss = total_loss + train_time_aug_loss
                        cum_train_time_aug_loss += train_time_aug_info.get("weighted_loss", 0.0) * B

                                
                    optimizer_clf.zero_grad()
                    if args.DM == "VFLMonitor":
                        center_opt.zero_grad()

                    if not abl_isolation_pass:
                        total_loss.backward()
                        optimizer_clf.step()
                        if args.DM == "VFLMonitor":
                            center_opt.step()

                    ntl_loss_value = _maybe_train_ntl_lmae_parallel(
                        args, defense_model, ntl_optimizer, vec, runtime_train
                    )
                    if ntl_loss_value is not None:
                        cum_ntl_lmae_loss += ntl_loss_value * B
                        ntl_lmae_count += B

                              
                    cum_loss += display_loss * B
                    if args.DM == "VFLMonitor":
                        cum_center_loss += center_loss.item() * B
                    pred = main_pred.argmax(1)
                    cum_acc += (pred == y_in).sum().item()
                    tot += B

                                                   
                    runtime_train["samples"] += B
                    _runtime_add(runtime_train, "batch_compute_s", _now() - batch_t0)

                                        
                                                             
                if args.DM == 'ABL':
                    abl_mgr.finalize_LGA(epoch)

                       
                poison_extra = {
                    "attack": "on",
                    "steal_samples": len(steal_id),
                    "target_label": args.label,
                }
                if args.DM == "VFLMonitor":
                    poison_extra["center_loss"] = f"{cum_center_loss/max(tot, 1.0):.4f}"
                _add_ntl_lmae_epoch_fields(poison_extra, args, cum_ntl_lmae_loss, ntl_lmae_count)
                _add_train_time_shapley_epoch_fields(
                    poison_extra, train_time_shapley_policy, cum_train_time_aug_loss, tot, args
                )
                _print_epoch_summary(
                    epoch=epoch,
                    total_epochs=epochs,
                    phase="poisoning",
                    cum_loss=cum_loss,
                    cum_acc=cum_acc,
                    tot=tot,
                    epoch_start_time=epoch_start_time,
                    extra_fields=poison_extra,
                )


                                                                
                                    
                                                                  
                                                     
                                                                             
                                                                
            elif attack_method == "TECB":
                tecb_cbp_epochs = int(getattr(args, "tecb_cbp_epochs", 50) or 0)
                in_cbp_phase = (epoch - start_poison_epoch) < tecb_cbp_epochs
                tecb_tga_start_epoch = int(getattr(args, "tecb_tga_start_epoch", -1) or -1)
                if tecb_tga_start_epoch < 0:
                    tecb_tga_start_epoch = start_poison_epoch + max(tecb_cbp_epochs, 0)
                tecb_tga_epochs = int(getattr(args, "tecb_tga_epochs", 20) or 0)
                tecb_tga_loss_mode = getattr(args, "tecb_tga_loss_mode", "target_ce") or "target_ce"
                if tecb_tga_loss_mode != "target_ce":
                    raise ValueError(
                        "Unsupported TECB TGA loss mode "
                        f"{tecb_tga_loss_mode!r}; expected 'target_ce'."
                    )
                in_tga_phase = (
                    bool(getattr(args, "tecb_enable_tga", False))
                    and epoch >= tecb_tga_start_epoch
                    and (
                        tecb_tga_epochs <= 0
                        or epoch < tecb_tga_start_epoch + tecb_tga_epochs
                    )
                )
                tecb_tga_batches = 0
                tecb_tga_target_samples = 0
                tecb_tga_poison_samples = 0
                tecb_tga_loss_samples = 0
                cum_tecb_tga_loss = 0.0
                cum_tecb_tga_weighted_loss = 0.0

                for i, (x_in, y_in, id_in) in enumerate(poisoned_trainloader):
                    B = x_in.size(0)
                    if _should_skip_bn_batch(B, f"{args.D}/tecb_train"):
                        continue
                    batch_t0 = _now()
                    x_in = x_in.to(args.device)

                    x_list_clean = Attack._split_for_parties(x_in, args.P, args.D)

                    condition_idx, label_condition_idx, poison_mask = _compute_batch_condition_indices(
                        id_in, y_in, steal_id_cpu, args.label
                    )

                    vec_shap_clean = None
                    if epoch == epochs - 1 and _need_train_shap_collection(args):
                        with torch.no_grad():
                            clean_vec_dict = {
                                p: model.bottommodels[p](x_list_clean[p])
                                for p in range(num_party)
                            }
                            vec_shap_clean = _snapshot_clean_concat_embedding(clean_vec_dict, num_party)
                            del clean_vec_dict

                    if in_cbp_phase:
                        x_list, cbp_condition_idx = attack_component.apply_cbp_trigger(
                            x_list_clean,
                            id_in,
                            attacker_list,
                            args,
                        )
                        condition_idx = cbp_condition_idx.detach().cpu()
                    else:
                        x_list = x_list_clean
                        condition_idx = torch.empty(0, dtype=torch.long)

                    tga_pairs = None
                    if in_tga_phase:
                        tga_pairs = attack_component.build_tga_pairs(id_in, y_in, args)
                        if tga_pairs is not None:
                            x_list = attack_component.apply_tga_trigger(
                                x_list,
                                tga_pairs,
                                attacker_list,
                                args,
                            )
                            tga_condition_idx = tga_pairs["poison_idx"].detach().cpu().to(dtype=torch.long)
                            poison_mask[tga_condition_idx] = True
                            condition_idx = (
                                torch.unique(torch.cat((condition_idx, tga_condition_idx), dim=0))
                                if condition_idx.numel() > 0
                                else tga_condition_idx
                            )
                            tecb_tga_batches += 1
                            tecb_tga_target_samples += int(tga_pairs.get("target_count", 0))
                            tecb_tga_poison_samples += int(tga_pairs.get("poison_count", 0))

                    vec_dict = {}
                    for p in range(num_party):
                        vec_dict[p] = model.bottommodels[p](x_list[p])

                    vec = torch.cat([vec_dict[p] for p in range(num_party)], dim=1)

                    if epoch == epochs - 1:
                        if args.DM == "VFLIP":
                            last_epoch_embeddings.append(vec.detach().cpu())

                        elif args.DM == "NTL_LMAE":
                            last_epoch_embeddings.append(vec.detach().cpu())

                        elif args.DM == "XDM_DU":
                            ts0 = _now()
                            last_epoch_embeddings.append(vec.detach().cpu())

                            steal_id_in_class.extend(
                                _offset_local_indices(condition_idx, into_shapley_count, args.batch_size)
                            )
                            id_in_class.extend(
                                _offset_local_indices(label_condition_idx, into_shapley_count, args.batch_size)
                            )

                            for p in range(num_party):
                                vec_dict_last_epoch[p] = torch.cat((vec_dict_last_epoch[p], vec_dict[p]), dim=0)
                            y_in_last_epoch.extend(y_in)

                            if vec_shap_clean is None:
                                raise RuntimeError("clean Shapley embedding snapshot is missing for TECB")
                            vec_shap_reference = _select_shapley_reference_embedding(
                                vec_shap_clean, vec, args
                            )
                            with torch.no_grad():
                                returned_shapley_outer_dict = Defense.do_shapley(
                                    model, vec_shap_reference, y_in, args
                                )
                            del vec_shap_clean

                            for k in range(num_class):
                                for p in range(num_party):
                                    all_shapley_outer_dict[k][p] = torch.cat(
                                        (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0)

                            total_shap_batches = max(len(poisoned_trainloader), 1)
                            progress = ((into_shapley_count + 1) / total_shap_batches) * 100
                            print(
                                f"\r[Shapley][train][TECB] batch={into_shapley_count + 1}/{total_shap_batches} | "
                                f"progress={progress:.1f}%",
                                " " * 20,
                                end=""
                            )
                            into_shapley_count += 1
                            _runtime_add(runtime_train, "shapley_s", _now() - ts0)

                        elif args.DM == "NEURAL_CLEANSE":
                            _append_neural_cleanse_clean_reference(
                                last_epoch_embeddings,
                                last_epoch_labels,
                                vec,
                                y_in,
                                poison_mask,
                            )

                        elif args.DM == "CoPur":
                            last_epoch_embeddings.append(vec.detach().cpu())
                            last_epoch_labels.extend(y_in.detach().cpu().tolist())
                            with torch.no_grad():
                                copur_logits = model.top(vec)
                            last_epoch_preds.extend(copur_logits.argmax(dim=1).detach().cpu().tolist())
                            last_epoch_clean_masks.append((~poison_mask).detach().cpu())
                            clean_mask = (~poison_mask).to(device=vec.device)
                            if clean_mask.any():
                                H_clean_list.append(vec[clean_mask].detach().cpu())

                    main_pred = model.top(_top_model_training_input(model, vec, args))
                    y_in = y_in.to(main_pred.device)
                    loss_vec = _supervised_ce_loss(main_pred, y_in, args, reduction='none')

                    if args.DM == 'ABL':
                        abl_mgr.collect(id_in, loss_vec.detach(), epoch)
                        total_loss = abl_mgr.total_loss(loss_vec, id_in, epoch)
                        display_loss = loss_vec.mean().item()
                    else:
                        total_loss = _supervised_ce_loss(main_pred, y_in, args)
                        display_loss = total_loss.item()

                        if args.DM == "VFLMonitor":
                            center_loss = compute_center_loss(vec, y_in, model.center_loss,
                                                            args.P, args.bottomModel_output_dim)
                            total_loss = total_loss + args.center_loss_weight * center_loss
                        else:
                            center_loss = torch.tensor(0.0, device=total_loss.device)

                    train_time_aug_loss, train_time_aug_info = _train_time_shapley_augmentation_loss(
                        model, vec, y_in, main_pred, train_time_shapley_policy, args
                    )
                    if train_time_aug_loss is not None:
                        total_loss = total_loss + train_time_aug_loss
                        cum_train_time_aug_loss += train_time_aug_info.get("weighted_loss", 0.0) * B

                    if in_tga_phase and tga_pairs is not None and int(tga_pairs.get("poison_count", 0)) > 0:
                        poison_idx_device = tga_pairs["poison_idx"].to(
                            device=main_pred.device,
                            dtype=torch.long,
                        )
                        if poison_idx_device.numel() > 0:
                            target_labels = torch.full(
                                (int(poison_idx_device.numel()),),
                                int(args.label),
                                device=main_pred.device,
                                dtype=torch.long,
                            )
                            tecb_tga_target_loss = _supervised_ce_loss(
                                main_pred.index_select(0, poison_idx_device),
                                target_labels,
                                args,
                            )
                            tecb_tga_weight = float(getattr(args, "tecb_lambda_tga", 10.0))
                            total_loss = total_loss + tecb_tga_weight * tecb_tga_target_loss
                            poison_count = int(poison_idx_device.numel())
                            loss_value = float(tecb_tga_target_loss.detach().item())
                            cum_tecb_tga_loss += loss_value * poison_count
                            cum_tecb_tga_weighted_loss += (
                                tecb_tga_weight * loss_value * poison_count
                            )
                            tecb_tga_loss_samples += poison_count

                    optimizer_clf.zero_grad()
                    if args.DM == "VFLMonitor":
                        center_opt.zero_grad()

                    if not abl_isolation_pass:
                        total_loss.backward()
                        if in_cbp_phase and condition_idx.numel() > 0:
                            attack_component.update_delta_pgd(args)
                        optimizer_clf.step()
                        if args.DM == "VFLMonitor":
                            center_opt.step()

                    ntl_loss_value = _maybe_train_ntl_lmae_parallel(
                        args, defense_model, ntl_optimizer, vec, runtime_train
                    )
                    if ntl_loss_value is not None:
                        cum_ntl_lmae_loss += ntl_loss_value * B
                        ntl_lmae_count += B

                    cum_loss += display_loss * B
                    if args.DM == "VFLMonitor":
                        cum_center_loss += center_loss.item() * B
                    pred = main_pred.argmax(1)
                    cum_acc += (pred == y_in).sum().item()
                    tot += B
                    runtime_train["samples"] += B
                    _runtime_add(runtime_train, "batch_compute_s", _now() - batch_t0)

                if args.DM == 'ABL':
                    abl_mgr.finalize_LGA(epoch)

                attacker_target_vec_dict = attack_component.export_payload()
                _attach_tecb_payload_to_args(args, attacker_target_vec_dict)
                tecb_phase_parts = []
                if in_cbp_phase:
                    tecb_phase_parts.append("CBP")
                if in_tga_phase:
                    tecb_phase_parts.append("TGA-loss")
                tecb_phase_label = "+".join(tecb_phase_parts) if tecb_phase_parts else "clean_after_CBP"
                poison_extra = {
                    "attack": "on",
                    "tecb_phase": tecb_phase_label,
                    "steal_samples": len(steal_id),
                    "target_label": args.label,
                    "tecb_eps": getattr(args, "tecb_eps", None),
                    "tecb_alpha": getattr(args, "tecb_alpha", None),
                    "tecb_tga_batches": tecb_tga_batches,
                    "tecb_tga_targets": tecb_tga_target_samples,
                    "tecb_tga_poisoned": tecb_tga_poison_samples,
                    "tecb_tga_loss_samples": tecb_tga_loss_samples,
                    "tecb_lambda_tga": getattr(args, "tecb_lambda_tga", None),
                    "tecb_tga_loss_mode": tecb_tga_loss_mode,
                    "tecb_tga_loss": (
                        f"{cum_tecb_tga_loss / max(float(tecb_tga_loss_samples), 1.0):.6f}"
                        if tecb_tga_loss_samples > 0 else "0.000000"
                    ),
                    "tecb_tga_weighted_loss": (
                        f"{cum_tecb_tga_weighted_loss / max(float(tecb_tga_loss_samples), 1.0):.6f}"
                        if tecb_tga_loss_samples > 0 else "0.000000"
                    ),
                }
                if args.DM == "VFLMonitor":
                    poison_extra["center_loss"] = f"{cum_center_loss/max(tot, 1.0):.4f}"
                _add_ntl_lmae_epoch_fields(poison_extra, args, cum_ntl_lmae_loss, ntl_lmae_count)
                _add_train_time_shapley_epoch_fields(
                    poison_extra, train_time_shapley_policy, cum_train_time_aug_loss, tot, args
                )
                _print_epoch_summary(
                    epoch=epoch,
                    total_epochs=epochs,
                    phase="poisoning",
                    cum_loss=cum_loss,
                    cum_acc=cum_acc,
                    tot=tot,
                    epoch_start_time=epoch_start_time,
                    extra_fields=poison_extra,
                )
                _append_jsonl(
                    os.path.join(
                        args.metric_dir,
                        f"tecb_epoch_stats_{Defense.get_run_suffix(args)}.jsonl",
                    ),
                    {
                        "epoch": int(epoch),
                        "epoch_1based": int(epoch + 1),
                        "epochs": int(epochs),
                        "phase": tecb_phase_label,
                        "in_cbp_phase": bool(in_cbp_phase),
                        "in_tga_phase": bool(in_tga_phase),
                        "tecb_cbp_start_epoch": int(start_poison_epoch),
                        "tecb_cbp_epochs": int(tecb_cbp_epochs),
                        "tecb_tga_start_epoch_effective": int(tecb_tga_start_epoch),
                        "tecb_tga_epochs": int(tecb_tga_epochs),
                        "tecb_tga_batches": int(tecb_tga_batches),
                        "tecb_tga_targets": int(tecb_tga_target_samples),
                        "tecb_tga_poisoned": int(tecb_tga_poison_samples),
                        "tecb_tga_loss_samples": int(tecb_tga_loss_samples),
                        "tecb_lambda_tga": float(getattr(args, "tecb_lambda_tga", 10.0)),
                        "tecb_tga_loss_mode": tecb_tga_loss_mode,
                        "tecb_tga_loss_avg": (
                            float(cum_tecb_tga_loss / max(float(tecb_tga_loss_samples), 1.0))
                            if tecb_tga_loss_samples > 0 else 0.0
                        ),
                        "tecb_tga_weighted_loss_avg": (
                            float(cum_tecb_tga_weighted_loss / max(float(tecb_tga_loss_samples), 1.0))
                            if tecb_tga_loss_samples > 0 else 0.0
                        ),
                        "samples": int(tot),
                        "train_acc": float(cum_acc / max(float(tot), 1.0)),
                        "train_ce": float(cum_loss / max(float(tot), 1.0)),
                    },
                )


                                                                
                                                           
                                                                
            elif attack_method == "VILLIAN":
                                                        
                                                               
                attack_setup_t0 = _now()
                attacker_target_vec_dict = attack_component.get_design_vec(
                    model, args, poisoned_trainloader, attacker_list, epoch
                )
                attacker_target_device_dict = _prepare_attacker_target_device_dict(attacker_target_vec_dict, args.device)
                _runtime_add(runtime_train, "attack_setup_s", _now() - attack_setup_t0)
                model.train()

                if _should_update_train_time_shapley_policy(
                    epoch, args, start_poison_epoch, train_time_shapley_policy
                ):
                    train_time_shapley_policy = _build_train_time_shapley_policy(
                        model,
                        poisoned_trainloader,
                        args,
                        attack_method,
                        attack_component,
                        attacker_list,
                        attacker_target_device_dict,
                        steal_id_cpu,
                        epoch,
                        runtime_train,
                    )
                    model.train()

                for i, (x_in, y_in, id_in) in enumerate(poisoned_trainloader):
                    B = x_in.size()[0]
                    if _should_skip_bn_batch(B, f"{args.D}/poison_train"):
                        continue
                    batch_t0 = _now()
                    x_in = x_in.to(args.device)
                    x_in = augment_training_batch(
                        x_in, getattr(args, "train_augment", "none"), dataset=args.D, P=args.P
                    )

                    x_list = Attack._split_for_parties(x_in, args.P, args.D)

                    vec_dict = {}
                    for p in range(num_party):
                        vec_dict[p] = model.bottommodels[p](x_list[p])

                    vec_shap_clean = None
                    if epoch == epochs - 1 and _need_train_shap_collection(args):
                        vec_shap_clean = _snapshot_clean_concat_embedding(vec_dict, num_party)

                    condition_idx, label_condition_idx, poison_mask = _compute_batch_condition_indices(
                        id_in, y_in, steal_id_cpu, args.label
                    )

                                                                      
                                                        
                                                          
                                                        
                    if condition_idx.numel() > 0:
                        condition_idx_device = condition_idx.to(device=args.device)
                        for attacker in attacker_list:
                            vec_dict[attacker][condition_idx_device] = (
                                vec_dict[attacker][condition_idx_device] +
                                attacker_target_device_dict[attacker]
                            )

                    vec = torch.cat([vec_dict[p] for p in range(num_party)], dim=1)

                                                                      
                    if epoch == epochs - 1:
                        if args.DM == "VFLIP":
                            last_epoch_embeddings.append(vec.cpu())

                        elif args.DM == "NTL_LMAE":
                            last_epoch_embeddings.append(vec.detach().cpu())

                        elif args.DM == "XDM_DU":
                            ts0 = _now()
                            last_epoch_embeddings.append(vec.cpu())

                            steal_id_in_class.extend(
                                _offset_local_indices(condition_idx, into_shapley_count, args.batch_size)
                            )
                            id_in_class.extend(
                                _offset_local_indices(label_condition_idx, into_shapley_count, args.batch_size)
                            )

                            for p in range(num_party):
                                vec_dict_last_epoch[p] = torch.cat((vec_dict_last_epoch[p], vec_dict[p]), dim=0)
                            y_in_last_epoch.extend(y_in)

                            if vec_shap_clean is None:
                                raise RuntimeError("clean Shapley embedding snapshot is missing")
                            vec_shap_reference = _select_shapley_reference_embedding(
                                vec_shap_clean, vec, args
                            )
                            with torch.no_grad():
                                returned_shapley_outer_dict = Defense.do_shapley(
                                    model, vec_shap_reference, y_in, args
                                )
                            del vec_shap_clean

                            for k in range(num_class):
                                for p in range(num_party):
                                    all_shapley_outer_dict[k][p] = torch.cat(
                                        (all_shapley_outer_dict[k][p], returned_shapley_outer_dict[k][p]), dim=0)

                            total_shap_batches = max(len(poisoned_trainloader), 1)
                            progress = ((into_shapley_count + 1) / total_shap_batches) * 100
                            print(
                                f"\r[Shapley][train] batch={into_shapley_count + 1}/{total_shap_batches} | "
                                f"progress={progress:.1f}%",
                                " " * 20,
                                end=""
                            )
                            into_shapley_count += 1
                            ts1 = _now()
                            _runtime_add(runtime_train, "shapley_s", ts1 - ts0)

                        elif args.DM =="NEURAL_CLEANSE":
                            _append_neural_cleanse_clean_reference(
                                last_epoch_embeddings,
                                last_epoch_labels,
                                vec,
                                y_in,
                                poison_mask,
                            )

                        elif args.DM == "CoPur":
                            last_epoch_embeddings.append(vec.detach().cpu())
                            last_epoch_labels.extend(y_in.detach().cpu().tolist())
                            with torch.no_grad():
                                copur_logits = model.top(vec)
                            last_epoch_preds.extend(copur_logits.argmax(dim=1).detach().cpu().tolist())
                            last_epoch_clean_masks.append((~poison_mask).detach().cpu())
                            clean_mask = (~poison_mask).to(device=vec.device)
                            if clean_mask.any():
                                H_clean_list.append(vec[clean_mask].detach().cpu())

                                                               
                    main_pred = model.top(_top_model_training_input(model, vec, args))
                    y_in = y_in.to(main_pred.device)
                    loss_vec = _supervised_ce_loss(main_pred, y_in, args, reduction='none')

                    if args.DM == 'ABL':
                        abl_mgr.collect(id_in, loss_vec.detach(), epoch)
                        total_loss = abl_mgr.total_loss(loss_vec, id_in, epoch)
                        display_loss = loss_vec.mean().item()
                    else:
                        total_loss   = _supervised_ce_loss(main_pred, y_in, args)
                        display_loss = total_loss.item()

                        if args.DM == "VFLMonitor":
                            center_loss = compute_center_loss(vec, y_in, model.center_loss,
                                                            args.P, args.bottomModel_output_dim)
                            total_loss = total_loss + args.center_loss_weight * center_loss
                        else:
                            center_loss = torch.tensor(0.0, device=total_loss.device)

                    train_time_aug_loss, train_time_aug_info = _train_time_shapley_augmentation_loss(
                        model, vec, y_in, main_pred, train_time_shapley_policy, args
                    )
                    if train_time_aug_loss is not None:
                        total_loss = total_loss + train_time_aug_loss
                        cum_train_time_aug_loss += train_time_aug_info.get("weighted_loss", 0.0) * B

                    optimizer_clf.zero_grad()
                    if args.DM == "VFLMonitor":
                        center_opt.zero_grad()

                    if not abl_isolation_pass:
                        total_loss.backward()
                        optimizer_clf.step()
                        if args.DM == "VFLMonitor":
                            center_opt.step()

                    ntl_loss_value = _maybe_train_ntl_lmae_parallel(
                        args, defense_model, ntl_optimizer, vec, runtime_train
                    )
                    if ntl_loss_value is not None:
                        cum_ntl_lmae_loss += ntl_loss_value * B
                        ntl_lmae_count += B

                    cum_loss += display_loss * B
                    if args.DM == "VFLMonitor":
                        cum_center_loss += center_loss.item() * B
                    pred = main_pred.argmax(1)
                    cum_acc += (pred == y_in).sum().item()
                    tot += B
                    runtime_train["samples"] += B
                    _runtime_add(runtime_train, "batch_compute_s", _now() - batch_t0)

                if args.DM == 'ABL':
                    abl_mgr.finalize_LGA(epoch)

                poison_extra = {
                    "attack": "on",
                    "steal_samples": len(steal_id),
                    "target_label": args.label,
                }
                if args.DM == "VFLMonitor":
                    poison_extra["center_loss"] = f"{cum_center_loss/max(tot, 1.0):.4f}"
                _add_ntl_lmae_epoch_fields(poison_extra, args, cum_ntl_lmae_loss, ntl_lmae_count)
                _add_train_time_shapley_epoch_fields(
                    poison_extra, train_time_shapley_policy, cum_train_time_aug_loss, tot, args
                )
                _print_epoch_summary(
                    epoch=epoch,
                    total_epochs=epochs,
                    phase="poisoning",
                    cum_loss=cum_loss,
                    cum_acc=cum_acc,
                    tot=tot,
                    epoch_start_time=epoch_start_time,
                    extra_fields=poison_extra,
                )



        if args.DM == "NTL_LMAE" and getattr(args, "ntl_parallel_train", False) and ntl_lmae_count > 0:
            defense_model.training_history.append(cum_ntl_lmae_loss / max(float(ntl_lmae_count), 1.0))

                                                                
                                                 
                                                                
        if (args.DM in ["SHAP","XDM_DU","XDM_DU_excluded","XDM_DU_D"]) and (epoch == epochs-1):
            print("Computing Shapley values..."        )
            threshold_t0 = _now()
            static_class_dict = Defense.calculateAndDraw_distribution_of_shapley_value(
                all_shapley_outer_dict, args, draw=False,
                id_in_class=id_in_class, steal_id_in_class=steal_id_in_class
            )
            _runtime_add(runtime_train, "threshold_compute_s", _now() - threshold_t0)

            artifact_t0 = _now()
            _ = Defense.calculateAndDraw_distribution_of_shapley_value(
                all_shapley_outer_dict,
                args,
                draw=not bool(
                    getattr(args, "skip_shapley_distribution_plots", False)
                ),
                id_in_class=id_in_class, steal_id_in_class=steal_id_in_class
            )
            threshold_json_path = Defense.save_static_class_dict_json(static_class_dict, args)
            print(f"[Output] threshold summary saved to {threshold_json_path}")
            _print_threshold_preview(static_class_dict, args, attacker_list, active_party)
            if Defense._uses_mc_pvalue_detector(args):
                detector_context = Defense.build_mc_pvalue_detector_context(
                    all_shapley_outer_dict,
                    static_class_dict,
                    args,
                )
            threshold_variants = _build_threshold_variants(
                all_shapley_outer_dict,
                args,
                static_class_dict,
                main_detector_context=detector_context,
            )
            if threshold_variants is not None and "current" in threshold_variants:
                threshold_variants["current"]["threshold_json"] = threshold_json_path
            threshold_manifest_path = _summarize_threshold_variants(threshold_variants, args)
            print(f"[Output] threshold variant manifest saved to {threshold_manifest_path}")
            threshold_plot_path = _save_threshold_variant_train_visuals(threshold_variants, args)
            if threshold_plot_path is not None:
                print(f"[Output] threshold variant overview plot saved to {threshold_plot_path}")
            if threshold_variants is not None and "fixed_reference" in threshold_variants:
                ref_alpha = threshold_variants["fixed_reference"]["alpha_base"]
                print(f"[Threshold] fixed reference enabled | alpha={ref_alpha:.4f}")
            _runtime_add(runtime_train, "artifact_post_s", _now() - artifact_t0)

                                                                      
            if args.DM == "XDM_DU_D":
                C, P = args.num_class, args.P
                med_mat = torch.zeros(C, P, device=args.device)
                mad_mat = torch.ones (C, P, device=args.device)

                for c in range(C):
                    for p in range(P):
                        med_mat[c, p] = static_class_dict[c][p]["median"]
                        mad_mat[c, p] = static_class_dict[c][p]["mad"]

                defense_model.shap_med.copy_(med_mat)
                defense_model.shap_mad.copy_(mad_mat)


    print("Defense calibration complete.")


    if args.DM == "ABL":
        abl_diag_path = os.path.join(
            args.metric_dir,
            f"abl_diagnostics_{Defense.get_run_suffix(args)}.json",
        )
        abl_payload = abl_mgr.diagnostics()
        abl_payload.update(
            {
                "method": "ABL",
                "dataset": args.D,
                "attack": args.AM,
                "parties": int(args.P),
                "seed": int(getattr(args, "seed", 0)),
            }
        )
        _save_json(abl_diag_path, abl_payload)
        args.abl_diagnostics_path = abl_diag_path
        print(f"[Output] ABL diagnostics saved to {abl_diag_path}")

                                                            
                                         
                                                            
                                                     
                                                                    
                                                                        
     
                                                                     
                                                                                  
                                                                     
                                                                     
                                                           
                                                               
     
                                                              


                                          
    if args.DM == "VFLIP":
                                                         
                                                            
        if len(last_epoch_embeddings) == 0:
            raise ValueError("No embeddings were collected for poisoned training.")

                                              
                                                                          
        Htrain = torch.cat(last_epoch_embeddings, dim=0)
        print("training embedding rows:", Htrain.shape[0])

        print(" MAE ..."      )
        tm0 = _now()                  

                                
                                                           
                                                                             
                                                                
        defense_model = train_MAE_offline(defense_model, Htrain, args)

                                          
                                                         
                                                                                            
                                                                          
                                                                 
        collect_thresholds_into_mae(
            defense_model = defense_model,
            Htrain_tensor = Htrain,
            args          = args,
            save_path     = os.path.join(args.artifact_dir, f"vflip_thr_{Defense.get_run_suffix(args)}.pt")
        )

                                                    
                                                                    
        print("adaptive_thresholds:", len(defense_model.adaptive_thresholds))
        print("first five thresholds:", list(defense_model.adaptive_thresholds.items())[:5])
        print("threshold range:",
            max(defense_model.adaptive_thresholds.values()),
            min(defense_model.adaptive_thresholds.values()))

        print("MAE training complete.")
        tm1 = _now()                  
        _runtime_add(runtime_train, "offline_defense_s", tm1 - tm0)


                                                                       
    elif args.DM == "NTL_LMAE":
        if len(last_epoch_embeddings) == 0:
            raise ValueError("NTL_LMAE legacy_full training did not collect any embeddings.")
        Htrain = torch.cat(last_epoch_embeddings, dim=0)
        tm0 = _now()
        defense_model = defense_model or NTLLMAEDefense(args, active_party=active_party).to(args.device)
        if getattr(args, "ntl_parallel_train", False):
            defense_model.calibrate_threshold(Htrain, args=args)
            defense_model.eval()
        else:
            defense_model.fit(Htrain, args=args)
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)
        all_shapley_outer_dict = None

                                                 
    elif args.DM == "XDM_DU":
                                                      
        if len(last_epoch_embeddings) == 0:
            raise ValueError("No embeddings were collected for poisoned training.")

                                                                                  
        Htrain = torch.cat(last_epoch_embeddings, dim=0)
        print("training embedding rows:", Htrain.shape[0])

        print(" XDM_DU ..."      )
        tm0 = _now()                      

                                 
                                       
                                                         
                                                                           
        defense_model = train_XDM_DU_offline(defense_model, Htrain, args)

        print("XDM_DU training complete.")
        tm1 = _now()                      
        _runtime_add(runtime_train, "offline_defense_s", tm1 - tm0)


                                                                 
    elif args.DM == "XDM_DU_D":
                                                                        
                          
        H_train = torch.cat(last_epoch_embeddings, dim=0).to(args.device)

                                                               
                                                          
        Y_train = torch.tensor(y_in_last_epoch, device=args.device)

                                   
                                                                             
                                                                                           
                                                          
        tm0 = _now()
        defense_model = train_XDM_DU_D_offline(defense_model, H_train, Y_train, args)
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)

                                                          
                                
                                                                                      
                                                         
        P = args.P
        num_cls = args.num_class
        device = args.device

                                      
                                
                                                           
        shap_up_tbl   = torch.zeros(num_cls, P, device=device)
        shap_down_tbl = torch.zeros_like(shap_up_tbl)

                              
        for c in range(num_cls):
            for p in range(P):
                shap_up_tbl[c, p]   = static_class_dict[c][p]["up_threshold"]
                shap_down_tbl[c, p] = static_class_dict[c][p]["down_threshold"]

                           
                                                                          
        defense_model.shap_up_tbl   = shap_up_tbl
        defense_model.shap_down_tbl = shap_down_tbl


                                                         
    elif args.DM == "NEURAL_CLEANSE":
                                                       
                                                          
                                          
        H_train_tensor = torch.cat(last_epoch_embeddings, dim=0).to(args.device)

                                                                     
                      
        Y_train_tensor = torch.tensor(last_epoch_labels, device=args.device)

        print("Starting NEURAL_CLEANSE training...")

                                                        
                                      
                                                       
                                                     
        nc_def = NeuralCleanseDefense(args, model.top, args.device)
        tm0 = _now()
        nc_def.fit(H_train_tensor, Y_train_tensor)
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)

        diag_path = _save_posthoc_defense_diagnostics(args, nc_def)
        args.posthoc_defense_diagnostics_path = diag_path
        if diag_path is not None:
            print(f"[Output] Neural Cleanse diagnostics saved to {diag_path}")

                                                       
        defense_model = nc_def
        print("NEURAL_CLEANSE training complete.")

                                                      
        all_shapley_outer_dict = None


                                                     
    elif args.DM == "CoPur":
                                                     
                                                                   
                                                     
        H_all_tensor = torch.cat(last_epoch_embeddings, dim=0) if last_epoch_embeddings else None
        Y_all_tensor = (
            torch.as_tensor(last_epoch_labels, dtype=torch.long)
            if last_epoch_labels else None
        )
        clean_mask_tensor = (
            torch.cat(last_epoch_clean_masks, dim=0)
            if last_epoch_clean_masks else None
        )
        pred_all_tensor = (
            torch.as_tensor(last_epoch_preds, dtype=torch.long)
            if last_epoch_preds else None
        )
        H_oracle_tensor = torch.cat(H_clean_list, dim=0) if H_clean_list else None
        H_clean_tensor, copur_meta = _build_copur_train_tensor(
            H_all_tensor,
            Y_all_tensor,
            clean_mask_tensor,
            H_oracle_tensor,
            args,
            preds_all=pred_all_tensor,
            context="legacy_full",
        )

                       
                           
                                                                   
                                                                     
        copur = CoPurDefense(args=args)
        tm0 = _now()
        copur.train_autoencoder(H_clean_tensor)
        _runtime_add(runtime_train, "offline_defense_s", _now() - tm0)

                                               
        defense_model = copur
        copur_train_metadata = copur_meta
        all_shapley_outer_dict = None


                                                      
    elif args.DM == "VFLMonitor":
                                                                                                 
                                   
        from pathlib import Path
        out_dir = Path(args.artifact_dir) / "VFLMonitor"
        out_dir.mkdir(exist_ok=True)
        bank_path = os.path.join(out_dir, 'vflmonitor_bank.pt')

                          
                                           
                              
        artifact_t0 = _now()
        fb_builder.save(bank_path)
        print(f"[VFLMonitor] Feature bank saved to {bank_path}")

                                                                   
        bank = torch.load(bank_path)
        print(bank[0][0].shape)
        _runtime_add(runtime_train, "artifact_post_s", _now() - artifact_t0)

        all_shapley_outer_dict = None


    else:
                            
                                                      
        all_shapley_outer_dict = None

                                                              
        copur = None

    if attack_method == "TECB":
        attacker_target_vec_dict = attack_component.export_payload()
        _attach_tecb_payload_to_args(args, attacker_target_vec_dict)

                                                            
                                              
                                                            
    defense_output = {
        "defense_model": defense_model if args.DM in ["VFLIP","XDM_DU","XDM_DU_D","XDM_DU_excluded","NEURAL_CLEANSE","CoPur","NTL_LMAE"] else None,
        "defense_models": None,
        "static_class_dict": static_class_dict if args.DM in ["XDM_DU","XDM_DU_D","XDM_DU_excluded"] else None,
        "vec_dict_last_epoch": vec_dict_last_epoch if args.DM in ["XDM_DU","XDM_DU_D","XDM_DU_excluded"] else None,
        "y_in_last_epoch": y_in_last_epoch if args.DM in ["XDM_DU","XDM_DU_D","XDM_DU_excluded"] else None,
        "threshold_variants": threshold_variants if args.DM in ["XDM_DU","XDM_DU_D","XDM_DU_excluded"] else None,
        "detector_context": detector_context if args.DM in ["XDM_DU","XDM_DU_D","XDM_DU_excluded"] else None,
        "copur_train_metadata": copur_train_metadata if args.DM == "CoPur" else None,
    }

    checkpoint_t0 = _now()
    checkpoint_path = _save_run_checkpoint(
        args,
        model,
        attacker_list,
        attacker_target_vec_dict,
        active_party,
        passive_party,
        defense_output,
        steal_id=steal_id_cpu,
    )
    _runtime_add(runtime_train, "checkpoint_io_s", _now() - checkpoint_t0)
    if checkpoint_path is None:
        print(f"[Output] checkpoint skipped by policy={_resolve_checkpoint_save_policy(args)}")
    else:
        print(f"[Output] checkpoint saved to {checkpoint_path}")

                           
    run_suffix = Defense.get_run_suffix(args)
    timing_payload = _runtime_payload(runtime_train, phase="train")
    timing_payload["protocol"] = _resolve_protocol(args)
    _save_json(
        os.path.join(args.timing_dir, f"train_overall_{run_suffix}.json"),
        timing_payload,
    )

    return model, attacker_list, attacker_target_vec_dict, active_party, passive_party, defense_output, all_shapley_outer_dict


                                                           
                                                        
                                                           
def train_MAE_offline(defense_model, Htrain_tensor, args, epochs_MAE=None, batch_size_MAE=500):
       
                            
                                                        

                
                                 
                                          
                       
       
    device = args.device
    defense_model.to(device)
    defense_model.train_mode = True

    batch_size_MAE = args.batch_size

                                                   
    mu  = Htrain_tensor.mean(dim=0, keepdim=True)
    std = Htrain_tensor.std(dim=0, keepdim=True) + 1e-5
    defense_model.set_Normalization(mu, std)

    if epochs_MAE is None:
        epochs_MAE = getattr(args, "mae_epochs", None)
    if epochs_MAE is None:
        epochs_MAE = 50 if args.D == "Imagenette" else 20

    optimizer = optim.Adam(defense_model.parameters(), lr=0.1, weight_decay=1e-4, eps=1e-4)

    dataset_MAE = torch.utils.data.TensorDataset(Htrain_tensor)
    dataloader_MAE = torch.utils.data.DataLoader(dataset_MAE, batch_size=batch_size_MAE, shuffle=True)

    for e in range(epochs_MAE):
        epoch_loss = 0.0
        processed_batches = 0
        for batch in dataloader_MAE:
            batch_x = batch[0].to(device).detach()
            if _should_skip_bn_batch(batch_x.size(0), f"{args.D}/{args.DM}_offline_mae"):
                continue
            mae_input = batch_x.clone()

            MAE_output = defense_model(mae_input)
            MAE_loss = defense_model.loss(MAE_output)

            optimizer.zero_grad()
            MAE_loss.backward()
            optimizer.step()
            epoch_loss += MAE_loss.item()
            processed_batches += 1

        if processed_batches == 0:
            raise ValueError(f"No valid offline MAE batches were processed for {args.D} with batch_size={batch_size_MAE}")

        print("[MAE Offline] Epoch {}/{}: loss = {:.4f}".format(e+1, epochs_MAE, epoch_loss/processed_batches))

    defense_model.train_mode = False
    return defense_model


@torch.no_grad()
def collect_thresholds_into_mae(
        defense_model: dms.MAE,
        Htrain_tensor: torch.Tensor,
        args,
        save_path: str | None = None,
        subsample_ratio: float = 0.7,
        rho: float = 2.0,
        batch_size: int = 256):
       
                                                          
                                        
                                    
                         
       
    device, P, D_perP = args.device, args.P, args.bottomModel_output_dim
    defense_model.eval()

                     
    K_all = Htrain_tensor.size(0)
    if subsample_ratio < 1.0:
        idx = torch.randperm(K_all, device=Htrain_tensor.device)[: int(K_all*subsample_ratio)]
        H_use = Htrain_tensor[idx]
    else:
        H_use = Htrain_tensor

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(H_use),
        batch_size=batch_size, shuffle=False
    )

    scores = [ [] for _ in range(P) ]
    eyeP   = torch.eye(P, device=device)
    mu, std = defense_model.mu, defense_model.std
    norm_en = defense_model.normalize

    for (xb,) in loader:
        xb = xb.to(device)
        x_in = (xb - mu)/std if norm_en else xb
        x_in = x_in.view(x_in.size(0), -1)

        for j in range(P):
                                                           
            mj = eyeP[j:j+1].repeat(x_in.size(0),1).repeat_interleave(D_perP, dim=1)
            recon = defense_model.decoder(defense_model.encoder(x_in * mj))

            for i in range(P):
                if i == j: 
                    continue
                st, ed = i*D_perP, (i+1)*D_perP
                diff = recon[:,st:ed] - x_in[:,st:ed]
                scores[i].append(diff.norm(2, dim=1).cpu())

    adaptive = {}

                             
    if P == 2:
        rho = 2.0
    elif P == 4:
        rho = 1.2
    else:
        rho = 1.0

    for i in range(P):
        s = torch.cat(scores[i])
        mu_i, sigma_i = s.mean().item(), s.std(unbiased=False).item()
        adaptive[i]   = mu_i + rho * sigma_i

    defense_model.adaptive_thresholds = adaptive
    print("[VFLIP] thresholds stored inside MAE.adaptive_thresholds")

    if save_path is not None:
        torch.save(adaptive, save_path)
        print(f"           ... and serialized to {save_path}")

    return adaptive


def train_XDM_DU_offline(defense_model, Htrain_tensor, args, epochs_MAE=None, batch_size_MAE=500):
       
                                                                  
       
    device = args.device
    defense_model.to(device)
    defense_model.train_mode = True
    batch_size_MAE = args.batch_size

    mu  = Htrain_tensor.mean(dim=0, keepdim=True)
    std = Htrain_tensor.std(dim=0, keepdim=True) + 1e-5
    defense_model.set_Normalization(mu, std)

    if epochs_MAE is None:
        epochs_MAE = getattr(args, "mae_epochs", None)
    if epochs_MAE is None:
        epochs_MAE = 50 if args.D == "Imagenette" else 20

    optimizer = optim.Adam(defense_model.parameters(), lr=0.05, weight_decay=1e-4, eps=1e-4)

    dataset_MAE = torch.utils.data.TensorDataset(Htrain_tensor)
    dataloader_MAE = torch.utils.data.DataLoader(dataset_MAE, batch_size=batch_size_MAE, shuffle=True)

    for e in range(epochs_MAE):
        epoch_loss = 0.0
        processed_batches = 0
        for batch in dataloader_MAE:
            batch_x = batch[0].to(device).detach()
            if _should_skip_bn_batch(batch_x.size(0), f"{args.D}/{args.DM}_offline_repair"):
                continue
            mae_input = batch_x.clone()

            MAE_output = defense_model(mae_input)
            MAE_loss = defense_model.loss(MAE_output)

            optimizer.zero_grad()
            MAE_loss.backward()
            optimizer.step()
            epoch_loss += MAE_loss.item()
            processed_batches += 1

        if processed_batches == 0:
            raise ValueError(f"No valid offline XDM_DU batches were processed for {args.D} with batch_size={batch_size_MAE}")

        print("[XDM_DU Offline] Epoch {}/{}: loss = {:.4f}".format(e+1, epochs_MAE, epoch_loss/processed_batches))

    defense_model.train_mode = False
    return defense_model


def train_XDM_DU_D_offline(defense_model, concat_embeddings, labels, args):
       
                                                                   
       
    assert concat_embeddings.size(0) == labels.size(0), \
        f"N_emb={concat_embeddings.size(0)}  N_lab={labels.size(0)}     "

    labels = labels.to(torch.long)

    defense_model = train_XDM_DU_offline(defense_model, concat_embeddings, args)

                                     
    compute_cos_robust_stats(defense_model,
                             concat_embeddings,
                             labels.to(concat_embeddings.device))
    return defense_model


def compute_center_loss(embed, labels, center_layer, parts, d):
       
                                              
                     
                  
                                                 
       
    loss_sum = torch.zeros([], device=embed.device)
    for p in range(parts):
        feats_p = embed[:, p*d:(p+1)*d]
        loss_sum = loss_sum + center_layer(feats_p, labels)
    return loss_sum / parts

def _run_legacy_pipeline(args):
    data_bundle = _load_training_data_bundle(args)
    model, attacker_list, attacker_target_vec_dict, active_party, passive_party, defense_output, _ = poisoning_train(
        data_bundle["dl_train_set"],
        data_bundle["poisoned_trainloader"],
        data_bundle["trn_x"],
        data_bundle["trn_y"],
        data_bundle["val_x"],
        data_bundle["val_y"],
        args,
    )
    _save_run_manifest(args)
    _register_shared_base_checkpoint(args, args.output_dir, getattr(args, "checkpoint_path", None))

    import eval

    args.attacker_list = attacker_list
    args.active_party = active_party
    args.passive_party = passive_party
    eval.eval_clean_train(model, data_bundle["testloader"], args, defense_output)

    if args.AM != "None":
        eval.eval_poisoned_train(
            model,
            data_bundle["dl_val_set"],
            data_bundle["poisoned_testloader"],
            attacker_target_vec_dict,
            attacker_list,
            args,
            defense_output,
        )
        if getattr(args, "mixed_detection_eval", False):
            eval.eval_mixed_detection(
                model,
                data_bundle["testloader"],
                data_bundle["dl_val_set"],
                data_bundle["poisoned_testloader"],
                attacker_target_vec_dict,
                attacker_list,
                args,
                defense_output,
            )
        if getattr(args, "detection_signal_benchmark", False):
            eval.eval_detection_signal_benchmark(
                model,
                data_bundle["testloader"],
                data_bundle["dl_val_set"],
                data_bundle["poisoned_testloader"],
                attacker_target_vec_dict,
                attacker_list,
                args,
                defense_output,
            )

    run_report_path = _save_run_report(args)
    print(f"[Output] consolidated run report saved to {run_report_path}")
    return {
        "model": model,
        "attacker_list": attacker_list,
        "attacker_target_vec_dict": attacker_target_vec_dict,
        "active_party": active_party,
        "passive_party": passive_party,
        "defense_output": defense_output,
        "data_bundle": data_bundle,
    }

def _train_base_run_for_shared_protocol(args):
    base_args = copy.copy(args)
    base_args.DM = "NONE"
    base_args.base_run_dir = None
    base_args.base_run_name = None
    base_args.base_run_suffix = None
    base_args.base_checkpoint_path = None
    base_args.checkpoint_path = None
    _prepare_output_dirs(base_args)
    _save_run_manifest(base_args)
    _set_global_seed(base_args.seed)
    _run_legacy_pipeline(base_args)

    manifest = _load_json_if_exists(os.path.join(base_args.output_dir, "run_manifest.json")) or {}
    checkpoint_path = base_args.checkpoint_path or _resolve_existing_checkpoint_path(base_args.output_dir, manifest)
    _apply_base_reference(args, base_args.output_dir, manifest, checkpoint_path)
    return checkpoint_path

def _ensure_shared_base_checkpoint(args):
    _, _, checkpoint_path = _find_existing_shared_base_run(args)
    if checkpoint_path is not None:
        print(f"[Protocol] shared_base reuse | base_checkpoint={checkpoint_path}")
        return checkpoint_path

    if bool(getattr(args, "shared_base_strict", False)):
        raise FileNotFoundError(
            "shared_base strict mode could not find a matching DM=NONE base checkpoint. "
            "Use a matching checkpoint_root/base_checkpoint_path, rebuild newest aliases, "
            "or rerun without --shared_base_strict if training a fallback NONE base is intentional."
        )

    print("[Protocol] shared_base could not find a matching DM=NONE base run; training one now.")
    return _train_base_run_for_shared_protocol(args)

def _run_shared_base_pipeline(args):
    base_checkpoint_path = _ensure_shared_base_checkpoint(args)
    _save_run_manifest(args)

    _set_global_seed(args.seed)
    data_bundle = _load_training_data_bundle(args)
    model = _build_model_for_args(args)
    attacker_list, attacker_target_vec_dict, active_party, passive_party, _, bundle = load_run_checkpoint(
        base_checkpoint_path,
        args,
        model,
    )

    steal_id_cpu = _resolve_replay_steal_id(args, bundle, data_bundle["trn_x"], data_bundle["trn_y"])
    runtime_train = _runtime_tracker()
    state = _make_posthoc_collection_state(args, active_party)
    state = _collect_shared_base_posthoc_artifacts(
        model,
        data_bundle["poisoned_trainloader"],
        args,
        attacker_list,
        attacker_target_vec_dict,
        steal_id_cpu,
        runtime_train,
        state,
    )
    if getattr(args, "reference_embeddings_only", False):
        return state
    if _need_train_shap_collection(args):
        target_reference_count = int(state.get("target_reference_count", 0))
        poisoned_target_reference_count = int(
            state.get("poisoned_target_reference_count", 0)
        )
        args.reference_contamination = {
            "target_label": int(_resolve_posthoc_condition_target_label(args)),
            "target_class_reference_rows": target_reference_count,
            "poisoned_target_class_reference_rows": poisoned_target_reference_count,
            "poisoned_fraction": (
                poisoned_target_reference_count / target_reference_count
                if target_reference_count
                else None
            ),
            "attacker_parties": [int(party) for party in attacker_list],
            "shap_reference_source": getattr(
                args, "shap_reference_source", "clean_snapshot"
            ),
        }
        _save_json(
            os.path.join(args.output_dir, "reference_contamination.json"),
            args.reference_contamination,
        )
    defense_output = _fit_shared_base_posthoc_defense(
        model,
        args,
        attacker_list,
        active_party,
        runtime_train,
        state,
        attacker_target_vec_dict=attacker_target_vec_dict,
    )

    checkpoint_t0 = _now()
    checkpoint_path = _save_run_checkpoint(
        args,
        model,
        attacker_list,
        attacker_target_vec_dict,
        active_party,
        passive_party,
        defense_output,
        steal_id=steal_id_cpu,
    )
    _runtime_add(runtime_train, "checkpoint_io_s", _now() - checkpoint_t0)
    if checkpoint_path is None:
        print(f"[Output] checkpoint skipped by policy={_resolve_checkpoint_save_policy(args)}")
    else:
        print(f"[Output] checkpoint saved to {checkpoint_path}")

    timing_payload = _runtime_payload(runtime_train, phase="train")
    timing_payload["protocol"] = _resolve_protocol(args)
    timing_payload["base_checkpoint_path"] = base_checkpoint_path
    _save_json(
        os.path.join(args.timing_dir, f"train_overall_{Defense.get_run_suffix(args)}.json"),
        timing_payload,
    )
    _save_run_manifest(args)

    import eval

    args.attacker_list = attacker_list
    args.active_party = active_party
    args.passive_party = passive_party
    eval.eval_clean_train(model, data_bundle["testloader"], args, defense_output)

    if args.AM != "None":
        eval.eval_poisoned_train(
            model,
            data_bundle["dl_val_set"],
            data_bundle["poisoned_testloader"],
            attacker_target_vec_dict,
            attacker_list,
            args,
            defense_output,
        )
        if getattr(args, "mixed_detection_eval", False):
            eval.eval_mixed_detection(
                model,
                data_bundle["testloader"],
                data_bundle["dl_val_set"],
                data_bundle["poisoned_testloader"],
                attacker_target_vec_dict,
                attacker_list,
                args,
                defense_output,
            )
        if getattr(args, "detection_signal_benchmark", False):
            eval.eval_detection_signal_benchmark(
                model,
                data_bundle["testloader"],
                data_bundle["dl_val_set"],
                data_bundle["poisoned_testloader"],
                attacker_target_vec_dict,
                attacker_list,
                args,
                defense_output,
            )

    run_report_path = _save_run_report(args)
    print(f"[Output] consolidated run report saved to {run_report_path}")
    return {
        "model": model,
        "attacker_list": attacker_list,
        "attacker_target_vec_dict": attacker_target_vec_dict,
        "active_party": active_party,
        "passive_party": passive_party,
        "defense_output": defense_output,
        "data_bundle": data_bundle,
    }


                                                           
                                                         
                                                           
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()

                                  
    parser.add_argument('--D', type=str, required=True, choices=["CIFAR10","CINIC10","BM","Imagenette"],
                        help='Dataset name')
    parser.add_argument('--data-root', type=str, default=None,
                        help='Dataset root directory')
    parser.add_argument('--P', type=int, default=2, help='Number of participants')
    parser.add_argument('--epochs', type=int, default=80, help='Training epochs for VFL')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override dataset default batch size')
    parser.add_argument('--seed', type=int, default=42,
                        help='Global random seed for reproducible repeated runs')
    parser.add_argument('--lr_main', type=float, default=2e-3,
                        help='Learning rate for the main VFL optimizer')
    parser.add_argument('--class_weight_mode', type=str, default='none',
                        choices=list(CLASS_WEIGHT_MODE_CHOICES),
                        help='Supervised CE class weighting for imbalanced datasets.')
    parser.add_argument('--class_weight_power', type=float, default=1.0,
                        help='Exponent applied to balanced class weights; 1.0 is inverse-frequency weighting.')
    parser.add_argument('--class_weight_max', type=float, default=0.0,
                        help='Optional maximum class weight before mean normalization; <=0 disables clipping.')

                                
    parser.add_argument('--AM', type=str, default="VILLIAN", choices=['VILLIAN','TIFS','BadVFL','TECB','None'], help='Attack method')
    parser.add_argument('--AN', type=int, default=1, help='Number of attackers')
    parser.add_argument('--AL', type=str, default="C", help='Attacker location setting')

                                
    parser.add_argument('--DM', type=str, default="XDM_DU",
                        choices=['NONE','VFLIP','XDM_DU','NTL_LMAE'],
                        help='Defense path: NONE, XDM-DU, NTL, or VFLIP')
    parser.add_argument('--shap_reference_source', type=str, default='clean_snapshot',
                        choices=['clean_snapshot', 'clean_input', 'received'],
                        help='Embedding source for Shapley references and DVU calibration folds')
    parser.add_argument('--reference_cleaning', '--reference-cleaning', dest='reference_cleaning',
                        type=str, default='none', choices=['none'],
                        help='Optional label-free cleaning of received Shapley references')
    parser.add_argument('--reference_calibration', '--reference-calibration', dest='reference_calibration',
                        type=str, default='kept', choices=['kept'],
                        help='Cross-fit risk thresholds on kept rows (default) or all received rows')
    parser.add_argument('--reference_cleaning_d_min', '--reference-cleaning-d-min',
                        dest='reference_cleaning_d_min', type=float, default=3.5,
                        help='Minimum Ashman D required to remove the upper reference group')
    parser.add_argument('--reference_cleaning_max_fraction', '--reference-cleaning-max-fraction',
                        dest='reference_cleaning_max_fraction', type=float, default=0.5,
                        help='Maximum upper-group share eligible for Ashman cleaning')

    parser.add_argument('--act', action=argparse.BooleanOptionalAction, default=True,
                        help='Active party (--act / --no-act)'   )

    parser.add_argument('--bottomModel_output_dim', type=int, default=50, help='Bottom model output dimension')
    parser.add_argument('--image_bottom_arch', type=str, default='auto',
                        choices=['auto', 'minigooglenet', 'resnet18', 'vgg16', 'vgg19'],
                        help='Bottom-model backbone for image datasets. auto keeps MiniGoogLeNet for CIFAR10/CINIC10 <=8 parties, switches to ResNet18 for Imagenette and high-party image tests.')
    parser.add_argument('--train_augment', type=str, default='none',
                        choices=['none', 'flip', 'flipcrop', 'flip_partycrop'],
                        help='Training-only per-sample CIFAR-10 augmentation before vertical splitting; currently VILLAIN only. Evaluation and post-hoc data remain unaugmented.')
    parser.add_argument('--top_model_arch', type=str, default=LEGACY_TOP_MODEL_ARCH,
                        choices=list(TOP_MODEL_ARCH_CHOICES),
                        help='Top model architecture. legacy keeps the original MLP; ubd_bn adds BatchNorm layers for UBD-compatible experiments.')
    parser.add_argument('--party_dropout_p', type=float, default=0.0,
                        help='Per-sample passive-party embedding drop probability during VFL model training (0 disables it)')
    parser.add_argument('--party_dropout_mode', type=str, default='independent',
                        choices=['independent', 'single'],
                        help='Drop passive parties independently or at most one per sample')
    parser.add_argument('--label', type=int, default=0, help='the attack target class')

                          
    parser.add_argument('--shap_alpha', type=float, default=None,
                        help='alpha used in Shapley-threshold calculation')
    parser.add_argument('--threshold_mode', type=str, default='fixed_alpha',
                        choices=['fixed_alpha', 'adaptive_qs', 'adaptive_mc', 'adaptive_mc_pure'],
                        help='Threshold rule for Shapley distribution fences')
    parser.add_argument('--alpha0', type=float, default=None,
                        help='Base alpha for threshold building; falls back to shap_alpha/legacy defaults')
    parser.add_argument('--reference_alpha', type=float, default=None,
                        help='Reference alpha used for in-run fixed-alpha detector comparison; defaults to shap_alpha')
    parser.add_argument('--mc_alpha_base', type=float, default=None,
                        help='Override alpha base for adaptive_mc_pure; lower values usually relax thresholds and may raise ACC')
    parser.add_argument('--detector_mode', type=str, default='joint_fisher',
                        choices=[
                            'joint_threshold', 'joint_pvalue', 'joint_fisher',
                            'passive_threshold', 'passive_pvalue',
                            'passive_maxT', 'joint_maxT',
                        ],
                        help='Decision layer on top of the Shapley reference model; passive_* modes ignore the active-party gate')
    parser.add_argument(
        '--shapley_value_function',
        type=str,
        default='predicted_probability',
        choices=['predicted_probability', 'logit_margin'],
        help='Coalition value used for Shapley reference collection and online detection',
    )
    parser.add_argument(
        '--dual_value_union',
        action='store_true',
        help=(
            'Opt-in XDM_DU detector that computes predicted-probability and '
            'logit-margin Shapley values from one coalition pass and unions '
            'their calibrated detections'
        ),
    )
    parser.add_argument(
        '--dual_value_mode',
        type=str,
        default='union',
        choices=['union', 'probability_only', 'margin_only'],
        help=(
            'Value branches used by the calibrated DU decision. All modes use '
            'the same training-reference cross-fitting procedure.'
        ),
    )
    parser.add_argument(
        '--reference_conditioning',
        type=str,
        default='class',
        choices=['class', 'pooled'],
        help=(
            'Use one Shapley reference per class and party, or pool training '
            'references across classes for the no-class-conditioning ablation.'
        ),
    )
    parser.add_argument(
        '--active_party_evidence',
        type=str,
        default='enabled',
        choices=['enabled', 'disabled'],
        help=(
            'Disable active-party evidence while retaining passive-party '
            'evidence and recalibrating the final operating point.'
        ),
    )
    parser.add_argument(
        '--dual_union_target_fpr',
        type=float,
        default=0.03,
        help='Target training-reference cross-fit flag rate for dual-value union',
    )
    parser.add_argument(
        '--dual_union_calibration_folds',
        type=int,
        default=5,
        help='Number of class-stratified cross-fitting folds for dual-value calibration',
    )
    parser.add_argument(
        '--dual_union_calibration_max_samples',
        type=int,
        default=0,
        help='Maximum training-reference samples used for dual calibration; 0 uses all',
    )
    parser.add_argument(
        '--repair_mode',
        type=str,
        default='selective_mae',
        choices=['none', 'mask_only', 'selective_mae', 'all_mae'],
        help='Mitigation applied after XDM_DU localizes suspicious passive parties',
    )
    parser.add_argument(
        '--drop_baseline',
        type=str,
        default='zero',
        choices=['zero', 'training_mean'],
        help='Replacement baseline used when --repair_mode mask_only',
    )
    parser.add_argument('--passive_multiplicity', type=str, default='by',
                        choices=['none', 'holm', 'by', 'auto'],
                        help='Passive correction; auto selects BY, then Holm, then maxT using clean-reference feasibility')
    parser.add_argument('--alpha_active', type=float, default=0.05,
                        help='Active-party lower-tail gate level used by MC p-value detectors')
    parser.add_argument('--alpha_family', type=float, default=0.05,
                        help='Family-level significance threshold used after passive-party multiplicity correction / Fisher joint gate')
    parser.add_argument('--detector_debug', action='store_true',
                        help='Save MC detector p-value gate summaries during clean/poisoned eval')
    parser.add_argument('--detector_debug_max_records', type=int, default=0,
                        help='Maximum per-sample MC detector debug records to store; 0 stores summaries only')
    parser.add_argument(
        '--skip_shapley_distribution_plots',
        action='store_true',
        help='Skip per-class/per-party Shapley PNGs for dense campaigns',
    )
    parser.add_argument(
        '--skip_threshold_reference_variant',
        action='store_true',
        help=(
            'Build only the requested threshold mode and skip the extra '
            'fixed-threshold comparison artifact. This does not change the '
            'requested detector.'
        ),
    )

                                       
    parser.add_argument('--ntl_parallel_train', action='store_true',
                        help='Train NTL-LMAE online from the first epoch using each main-training batch; final epoch embeddings are only used for threshold calibration')
    parser.add_argument('--ntl_epochs', type=int, default=None,
                        help='Offline NTL-LMAE training epochs; ignored when --ntl_parallel_train is enabled')
    parser.add_argument('--ntl_lr', type=float, default=1e-3,
                        help='NTL-LMAE AdamW learning rate')
    parser.add_argument('--ntl_weight_decay', type=float, default=1e-4,
                        help='NTL-LMAE AdamW weight decay')
    parser.add_argument('--ntl_batch_size', type=int, default=None,
                        help='NTL-LMAE offline/calibration batch size; defaults to the main training batch size')
    parser.add_argument('--ntl_hidden_dim', type=int, default=0,
                        help='NTL-LMAE Transformer hidden dimension; 0 uses max(64, bottomModel_output_dim)')
    parser.add_argument('--ntl_transformer_layers', type=int, default=2,
                        help='Number of Transformer encoder layers in NTL-LMAE')
    parser.add_argument('--ntl_heads', type=int, default=4,
                        help='Requested attention heads in NTL-LMAE; adjusted down if hidden_dim is not divisible')
    parser.add_argument('--ntl_dropout', type=float, default=0.1,
                        help='Dropout used in NTL-LMAE Transformer layers')
    parser.add_argument('--ntl_threshold_quantile', type=float, default=0.95,
                        help='Empirical quantile of clean reconstruction errors used as the NTL-LMAE anomaly threshold')
    parser.add_argument('--ntl_inference_score', type=str, default='re',
                        choices=['re', 'nre'],
                        help='NTL-LMAE inference anomaly score. Paper setting is re: unnormalized squared reconstruction error.')
    parser.add_argument('--ntl_threshold_fit', type=str, default='gamma',
                        choices=['gamma', 'empirical'],
                        help='NTL-LMAE threshold fit. Paper setting is gamma with the selected CDF quantile; empirical is a fallback.')
    parser.add_argument('--party_ratio_gamma', type=float, default=1.0,
                        help='Deprecated and ignored: adaptive_mc_pure has been reverted to the pre-gamma behavior')
    parser.add_argument('--conflict_agg_mode', type=str, default='legacy_any',
                        choices=['legacy_any', 'severity_gate'],
                        help='Deprecated and ignored: adaptive_mc_pure now always uses legacy_any aggregation')
    parser.add_argument('--conflict_score_threshold', type=float, default=1.0,
                        help='Deprecated and ignored: kept only for backward-compatible CLI parsing')
    parser.add_argument('--lambda_skew', type=float, default=1.0,
                        help='Deprecated: adaptive modes now auto-compute lambda from skew; this argument is ignored')
    parser.add_argument('--n0', type=float, default=30.0,
                        help='Deprecated: shrinkage is disabled; this argument is ignored')
    parser.add_argument('--mc_max_pairs', type=int, default=200000,
                        help='Maximum pair budget for medcouple; larger groups use deterministic sampling')

                                  

                                             

                                    

                                               

                                                             
    parser.add_argument('--train_time_shapley_action', type=str, default='mask_zero',
                        choices=['mask_zero'],
                        help='Train-time action applied to selected high-risk party embeddings')
    parser.add_argument('--train_time_shapley_start_epoch', type=int, default=-1,
                        help='Epoch index to start train-time Shapley repair; -1 means start at poisoning epoch')
    parser.add_argument('--train_time_shapley_update_interval', type=int, default=5,
                        help='Epoch interval for recomputing the Shapley risk policy')
    parser.add_argument('--train_time_shapley_calibration_batches', type=int, default=4,
                        help='Number of poisoned-train batches used to build each train-time Shapley policy')
    parser.add_argument('--train_time_shapley_calibration_max_samples_per_batch', type=int, default=0,
                        help='Cap samples per calibration batch for train-time Shapley policy; 0 means auto, currently 64 for P>=16 and full batch otherwise')
    parser.add_argument('--train_time_shapley_top_k', type=int, default=1,
                        help='Number of highest-risk passive parties masked by train-time augmentation')
    parser.add_argument('--train_time_shapley_lambda', type=float, default=0.5,
                        help='Weight for the masked-party augmentation CE loss')
    parser.add_argument('--train_time_shapley_consistency_lambda', type=float, default=0.0,
                        help='Optional KL consistency weight between original and masked predictions')

                                  

                                                           

                                         
    parser.add_argument('--mae_dim', type=int, default=256, help='XDMDU_D hidden dim')
    parser.add_argument('--mae_epochs', type=int, default=None,
                        help='Offline MAE/XDM_DU training epochs; defaults to 50 for Imagenette and 20 otherwise')
    parser.add_argument('--k_cos', type=float, default=0.01, help='the weight of cosine_mad')

                                 
    parser.add_argument('--swd_proj', type=int, default=128)
    parser.add_argument('--vflmonitor_fast_eval', action='store_true',
                        help='Use cached batched SWD for VFLMonitor evaluation. Faster, but not bit-identical to the original stochastic detector.')
    parser.add_argument('--vflmonitor_fast_batch_size', type=int, default=64,
                        help='Batch chunk size for --vflmonitor_fast_eval distance computation')
    parser.add_argument('--tie_rand_seed', type=int, default=-1,
                        help='Tie-break seed for stochastic threshold/VFLMonitor steps; <0 means use --seed')

                  
    parser.add_argument('--poison_ratio', type=float, default=None,
                        help='Poison ratio (0-1); determines selected poisoned sample IDs'                  )

    parser.add_argument('--tecb_known_target_count', type=int, default=4,
                        help='TECB-CBP known target-class samples; <=0 uses --tecb_known_target_ratio')
    parser.add_argument('--tecb_known_target_ratio', type=float, default=0.001,
                        help='TECB-CBP fallback known target sample ratio when count <= 0')
    parser.add_argument('--tecb_cbp_start_epoch', type=int, default=0,
                        help='TECB-CBP start epoch; 0 means apply from the first epoch')
    parser.add_argument('--tecb_cbp_epochs', type=int, default=50,
                        help='Number of TECB-CBP epochs after start')
    parser.add_argument('--tecb_enable_tga', action='store_true',
                        help='Enable TECB target-gradient-alignment loss phase after/alongside CBP')
    parser.add_argument('--tecb_tga_start_epoch', type=int, default=-1,
                        help='Absolute epoch index for TECB TGA loss phase; -1 starts after CBP phase')
    parser.add_argument('--tecb_tga_epochs', type=int, default=20,
                        help='Number of TECB TGA loss epochs; <=0 runs until training ends')
    parser.add_argument('--tecb_lambda_tga', type=float, default=10.0,
                        help='Weight for the TECB TGA auxiliary target loss')
    parser.add_argument('--tecb_tga_poison_multiplier', type=float, default=1.0,
                        help='Poisoned non-target samples per known target anchor in TECB TGA loss phase')
    parser.add_argument('--tecb_tga_loss_mode', type=str, default='target_ce',
                        choices=['target_ce'],
                        help='TECB TGA objective; target_ce adds CE(poisoned_non_target, target_label)')
    parser.add_argument('--tecb_eps', type=float, default=1.0,
                        help='TECB local-trigger L-infinity bound in normalized input space')
    parser.add_argument('--tecb_alpha', type=float, default=0.05,
                        help='TECB local-trigger PGD step size')
    parser.add_argument('--tecb_delta_init', type=str, default='zero',
                        choices=['zero', 'uniform'],
                        help='TECB delta initialization')
    parser.add_argument('--tecb_eval_scope', type=str, default='non_target',
                        choices=['non_target', 'all'],
                        help='TECB poisoned eval trigger scope')

    parser.add_argument('--badvfl_rn', type=int, default=None,
                        help='BadVFL label-inference rounds/epoch boundary; defaults to a dataset-aware ratio of total epochs')
    parser.add_argument('--badvfl_selection', type=str, default='optimal',
                        choices=['random', 'optimal', 'budgeted_optimal', 'target_aware_budgeted_optimal',
                                 'fixed_target_random', 'fixed_target_optimal', 'fixed_target_probe',
                                 'fixed_target_probe_topk', 'fixed_source_target'],
                        help='BadVFL class-pair selection strategy; probe modes use the top model to estimate target-class pull')
    parser.add_argument('--badvfl_label_source', type=str, default='surrogate',
                        choices=['surrogate', 'oracle'],
                        help='Label source used by BadVFL to build source/target pools; oracle is a stronger upper-bound attack setting')
    parser.add_argument('--badvfl_probe_top_k', type=int, default=1,
                        help='Number of probe-ranked BadVFL source classes used by fixed_target_probe_topk')
    parser.add_argument('--badvfl_forced_source_classes', type=str, default=None,
                        help='Comma-separated BadVFL source classes. Used directly by fixed_source_target and can override selected sources in other modes.')
    parser.add_argument('--badvfl_forced_target_class', type=int, default=None,
                        help='Optional BadVFL target class override; defaults to --label')
    parser.add_argument('--badvfl_min_target_pool', type=int, default=0,
                        help='Minimum BadVFL target-id pool size. If inferred target ids are fewer, supplement by surrogate target score.')
    parser.add_argument('--badvfl_target_pool_fallback', type=str, default='top_score',
                        choices=['top_score', 'none'],
                        help='How BadVFL resolves small target pools; top_score supplements from surrogate target scores.')
    parser.add_argument('--badvfl_aux_per_class', type=int, default=None,
                        help='Auxiliary labeled samples per class used to train the BadVFL surrogate')
    parser.add_argument('--badvfl_window_size', type=int, default=5,
                        help='Image trigger window size for BadVFL saliency insertion')
    parser.add_argument('--badvfl_trigger_strength', type=float, default=1.0,
                        help='Additive trigger strength for BadVFL image attacks')
    parser.add_argument('--badvfl_trigger_objective', type=str, default='targeted_embedding',
                        choices=['saliency_add', 'targeted_fgsm', 'targeted_embedding', 'targeted_toplogit'],
                        help='BadVFL trigger generation objective; saliency_add preserves the legacy additive patch')
    parser.add_argument('--badvfl_trigger_steps', type=int, default=3,
                        help='Projected gradient steps for BadVFL targeted_embedding image triggers')
    parser.add_argument('--badvfl_trigger_lr', type=float, default=0.5,
                        help='Step size for BadVFL targeted trigger optimization')
    parser.add_argument('--badvfl_target_loss_weight', type=float, default=0.25,
                        help='Surrogate target-class CE weight used with BadVFL targeted_embedding trigger optimization')
    parser.add_argument('--badvfl_eval_scope', type=str, default='source',
                        choices=['source', 'all'],
                        help='BadVFL poisoned-test scope: trigger only inferred source-class samples or all samples')
    parser.add_argument('--badvfl_eval_trigger_mode', type=str, default='legacy',
                        choices=['batched', 'legacy'],
                        help='BadVFL poisoned-eval trigger generation; legacy is the formal reproducible path, batched is experimental')
    parser.add_argument('--badvfl_eval_trigger_batch_size', type=int, default=64,
                        help='Image count per BadVFL poisoned-eval trigger batch')
    parser.add_argument('--badvfl_eval_trigger_verify_samples', type=int, default=0,
                        help='Compare this many batched trigger outputs against legacy generation and fail on mismatch')
    parser.add_argument('--badvfl_eval_trigger_verify_atol', type=float, default=1e-5,
                        help='Absolute tolerance for batched-vs-legacy trigger verification')
    parser.add_argument('--badvfl_disable_eval_cache', action='store_true',
                        help='Do not serialize BadVFL poisoned eval dataloader caches under artifacts/badvfl_poison_cache')
    parser.add_argument('--badvfl_eval_cache_root', type=str, default=None,
                        help='Optional isolated directory for reusable BadVFL poisoned eval caches')
    parser.add_argument('--badvfl_surrogate_epochs', type=int, default=40,
                        help='Epochs used to train the BadVFL surrogate classifier')
    parser.add_argument('--badvfl_surrogate_hidden', type=int, default=128,
                        help='Hidden dimension of the BadVFL surrogate classifier')
    parser.add_argument('--badvfl_tabular_trigger_fraction', type=float, default=0.5,
                        help='Fraction of attacker-owned tabular features modified by BadVFL')
    parser.add_argument('--badvfl_tabular_trigger_std_mult', type=float, default=3.0,
                        help='Out-of-range multiplier for BadVFL tabular triggers')
    parser.add_argument('--badvfl_class_pair_max_samples', type=int, default=256,
                        help='Maximum sampled points per class when BadVFL chooses the optimal source class')
    parser.add_argument('--badvfl_poison_count', type=int, default=0,
                        help='Optional fixed number of target samples to poison for BadVFL; 0 keeps poison_ratio-based count')
    parser.add_argument('--badvfl_budget_min_target_ratio', type=float, default=0.8,
                        help='For BadVFL budgeted_optimal, minimum inferred target-class pool as a fraction of balanced class size')
    parser.add_argument('--badvfl_budget_min_source_ratio', type=float, default=0.0,
                        help='For BadVFL budgeted_optimal, minimum inferred source-class pool as a fraction of balanced class size')
    parser.add_argument('--badvfl_budget_min_poison_count', type=int, default=0,
                        help='For BadVFL budgeted_optimal, minimum desired poison count under poison_ratio; 0 disables this extra constraint')

                           
    parser.add_argument('--bm_alloc', type=str, default='active_gets_dur',
                        choices=['equal','dur_to_att','active_gets_dur','active_gets_dur_v2'],
                        help='BM '      )
    parser.add_argument('--protocol', type=str, default=SHARED_BASE_PROTOCOL,
                        choices=[LEGACY_FULL_PROTOCOL, SHARED_BASE_PROTOCOL],
                        help='legacy_full keeps the original train-every-defense flow; shared_base reuses a DM=NONE attacked base checkpoint for post-hoc defenses')
    parser.add_argument('--shared_base_strict', action='store_true',
                        help='Fail instead of training a fallback DM=NONE run when shared_base cannot find a matching base checkpoint')
    parser.add_argument('--base_run_dir', type=str, default=None,
                        help='Optional DM=NONE run directory used as the shared-base source')
    parser.add_argument('--base_checkpoint_path', type=str, default=None,
                        help='Optional DM=NONE checkpoint bundle used as the shared-base source')
    parser.add_argument('--output_root', type=str, default=None,
                        help='Root directory for all artifacts of this run; defaults to experiments/results/outputs under the repo root')
    parser.add_argument('--checkpoint_root', type=str, default=None,
                        help='Root directory for checkpoint bundles; defaults to experiments/checkpoint under the repo root')
    parser.add_argument('--checkpoint_save_policy', type=str, default=DEFAULT_CHECKPOINT_SAVE_POLICY,
                        choices=CHECKPOINT_SAVE_POLICY_CHOICES,
                        help='all saves every run checkpoint; base_and_training_coupled saves only DM=NONE, ABL, and VFLMonitor checkpoints')

    args = parser.parse_args()
    if args.data_root is not None:
        os.environ['VFL_DATA_ROOT'] = os.path.abspath(args.data_root)
    if ((args.reference_cleaning == "purity_gated_top_d") !=
            (args.reference_calibration == "purity_excluded")):
        parser.error("purity_gated_top_d and purity_excluded must be selected together")
    if args.reference_cleaning == "purity_gated_top_d" and args.reference_cleaning_max_fraction != 0.5:
        parser.error("purity_gated_top_d freezes max_fraction=0.5")
    if args.reference_calibration == "purity_excluded" and args.reference_cleaning != "purity_gated_top_d":
        parser.error("purity_excluded requires purity_gated_top_d")
    if args.reference_cleaning in FUSED_MODES:
        if args.reference_calibration == "certified_excluded":
            if args.reference_cleaning_max_fraction != 0.5:
                parser.error("certified_excluded freezes max_fraction=0.5 for fused rules")
        elif args.reference_calibration != "all_received" or args.reference_cleaning_max_fraction != 0.5:
            parser.error("fused rules freeze reference_calibration=all_received and max_fraction=0.5")
    if args.reference_calibration == "certified_excluded" and args.reference_cleaning not in FUSED_MODES:
        parser.error("certified_excluded requires a fused cleaning mode")
    if args.reference_calibration not in {"kept", "all_received", "certified_excluded", "purity_excluded"}:
        parser.error("--reference_calibration must be kept, all_received, certified_excluded or purity_excluded")
    if args.reference_calibration == "all_received" and not _dual_value_union_enabled(args):
        parser.error("--reference_calibration all_received requires --dual_value_union")
    if args.reference_calibration == "certified_excluded" and not _dual_value_union_enabled(args):
        parser.error("--reference_calibration certified_excluded requires --dual_value_union")
    if args.reference_calibration == "purity_excluded" and not _dual_value_union_enabled(args):
        parser.error("--reference_calibration purity_excluded requires --dual_value_union")
    if args.reference_cleaning != "none":
        if args.shap_reference_source != "received":
            parser.error("--reference_cleaning requires --shap_reference_source received")
        if args.DM not in {"XDM_DU", "XDM_DU_D"}:
            parser.error("--reference_cleaning currently requires --DM XDM_DU or XDM_DU_D")
        if _resolve_protocol(args) != SHARED_BASE_PROTOCOL:
            parser.error("--reference_cleaning currently requires --protocol shared_base")
        if float(args.reference_cleaning_d_min) <= 0:
            parser.error("--reference_cleaning_d_min must be positive")
        if not 0.0 < float(args.reference_cleaning_max_fraction) <= 0.5:
            parser.error("--reference_cleaning_max_fraction must be in (0, 0.5]")
    if not 0.0 <= args.party_dropout_p <= 1.0:
        parser.error('--party_dropout_p must be between 0 and 1')
    try:
        validate_train_augmentation(args.train_augment, args.AM, args.D)
    except ValueError as exc:
        parser.error(str(exc))
    if args.tie_rand_seed < 0:
        args.tie_rand_seed = args.seed
    _set_global_seed(args.seed)

                                    
    args.batch_size = return_batch_size(args)
    print(f"batch_size: {args.batch_size}")

                                        
    if args.AM == "None" and args.poison_ratio not in (None, 0, 0.0):
        parser.error("--AM None requires --poison_ratio 0 (or the unset default)")
    args.start_poison_epoch = Attack.get_start_poison_epoch(args)

                            
    check_poison_ratio(args)

              
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device

    _prepare_output_dirs(args)
    _save_run_manifest(args)

    if _resolve_protocol(args) == LEGACY_FULL_PROTOCOL and args.DM in {"UBD", "BTI_DBF", "BTI_DBF_P"}:
        raise ValueError(f"{args.DM} is implemented as a post-hoc shared_base defense. Use --protocol shared_base.")
    if bool(getattr(args, "train_time_shapley_repair", False)) and args.DM not in {"XDM_DU", "XDM_DU_D"}:
        raise ValueError("--train_time_shapley_repair currently requires --DM XDM_DU or --DM XDM_DU_D.")
    if Defense._resolve_dual_value_union(args):
        if args.DM != "XDM_DU":
            raise ValueError("--dual_value_union currently requires --DM XDM_DU.")
        if _resolve_protocol(args) != SHARED_BASE_PROTOCOL:
            raise ValueError("--dual_value_union currently requires --protocol shared_base.")
        if Defense._resolve_shapley_value_function(args) != "predicted_probability":
            raise ValueError(
                "--dual_value_union already computes both value functions; "
                "keep --shapley_value_function predicted_probability."
            )
        if not Defense._uses_mc_pvalue_detector(args):
            raise ValueError(
                "--dual_value_union requires an MC p-value detector "
                "(joint_pvalue, joint_fisher, passive_pvalue, passive_maxT, or joint_maxT)."
            )
        if not 0.0 < float(args.dual_union_target_fpr) < 0.5:
            raise ValueError("--dual_union_target_fpr must be between 0 and 0.5.")
        if int(args.dual_union_calibration_folds) < 2:
            raise ValueError("--dual_union_calibration_folds must be at least 2.")
        if int(args.dual_union_calibration_max_samples) < 0:
            raise ValueError("--dual_union_calibration_max_samples must be >= 0.")
    elif Defense._resolve_dual_value_mode(args) != "union":
        raise ValueError(
            "--dual_value_mode probability_only/margin_only requires "
            "--dual_value_union so the branch is calibrated at the matched FPR."
        )
    print(f"[Protocol] mode={_resolve_protocol(args)}")
    if _should_run_legacy_full_pipeline(args):
        if _resolve_protocol(args) == SHARED_BASE_PROTOCOL and args.DM not in {"NONE"} and not _is_training_coupled_defense(args.DM):
            print(f"[Protocol] shared_base fallback -> legacy_full for defense={args.DM}")
        _run_legacy_pipeline(args)
    else:
        _run_shared_base_pipeline(args)
    raise SystemExit(0)

    print(f" active party:       {args.act}")
    print(f"dataset={args.D}")

                                
    data.set_party_num(args.P)
    data.set_bm_alloc(args.bm_alloc)

                 
    (trainloader, testloader, input_size, num_class, trn_x, trn_y,
     dl_train_set, poisoned_trainloader, val_x, val_y, dl_val_set, poisoned_testloader) = data.get_data(args.D, args.batch_size)
    args.num_class = num_class

                
    model, attacker_list, attacker_target_vec_dict, active_party, passive_party, defense_output, train_shap_dict = poisoning_train(
        dl_train_set, poisoned_trainloader, trn_x, trn_y, val_x, val_y, args
    )
    _save_run_manifest(args)

            
    import eval
    args.attacker_list = attacker_list
    args.active_party = active_party
    args.passive_party = passive_party

    clean_test_shap_dict = eval.eval_clean_train(model, testloader, args, defense_output)

                                                         
    if (args.AM != "None"):
        poisoned_test_shap_dict = eval.eval_poisoned_train(
            model, dl_val_set, poisoned_testloader,
            attacker_target_vec_dict, attacker_list, args, defense_output
        )

    run_report_path = _save_run_report(args)
    print(f"[Output] consolidated run report saved to {run_report_path}")
