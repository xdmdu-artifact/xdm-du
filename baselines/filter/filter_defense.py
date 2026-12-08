"""Core, framework independent pieces of the FILTER defense.

The official implementation is batch local: the embedding filter changes labels
before the shadow server update, while the ordinary server is trained on the
selected high-loss rows.  This module keeps those decisions testable separately
from the VFL data pipeline.
"""
from __future__ import annotations

import math
import random
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch


def epoch_schedule(epochs: int, schedule: str = "tail16", shadow_epoch=None,
                   warmup_epoch=None, unlearn_epochs=None) -> tuple[int, int, int]:
    e = int(epochs)
    if schedule not in {"tail16", "proportional"}:
        raise ValueError("schedule must be tail16 or proportional")
    start = (e - 16 if schedule == "tail16" else round(.84 * e)) if shadow_epoch is None else int(shadow_epoch)
    warm = start + 1 if warmup_epoch is None else int(warmup_epoch)
    unlearn = 2 if unlearn_epochs is None else int(unlearn_epochs)
    return start, warm, e - unlearn


def reject_spent_seeds(seeds, allow_spent_validation_seeds=False):
    seeds = tuple(int(s) for s in seeds)
    if any(10 <= s <= 14 for s in seeds):
        raise ValueError("seeds 10-14 are prohibited")
    if any(s >= 5 for s in seeds) and not allow_spent_validation_seeds:
        raise ValueError("seeds 5-9 require --allow-spent-validation-seeds")
    if any(s < 0 for s in seeds):
        raise ValueError("seeds must be nonnegative")
    return seeds


def next_p(p: float, p_init=.15, p_max=.9) -> float:
    return min(float(p_max), float(p) + (1.0 - float(p)) * float(p_init))


def filter_score(loss_s: torch.Tensor, loss_cl: torch.Tensor, eps=1e-12):
    """Official div score: L(shadow) / |L(server)-L(shadow)|."""
    return loss_s / (torch.abs(loss_s - loss_cl) + eps)


def select_top(scores: torch.Tensor, fraction: float):
    k = max(0, min(scores.numel(), round(float(fraction) * scores.numel())))
    return torch.topk(scores, k=k, largest=True, sorted=True).indices


def select_bottom(scores: torch.Tensor, fraction: float):
    k = max(0, min(scores.numel(), round(float(fraction) * scores.numel())))
    return torch.topk(scores, k=k, largest=False, sorted=True).indices


def per_sample_cross_entropy(logits, labels):
    """Official loss vector used for ranking; does not reduce across a batch."""
    return torch.nn.functional.cross_entropy(logits, labels, reduction="none")


def stage_for_epoch(epoch, warmup_epochs, start_epoch, stage2_epoch, stage3_epoch):
    """Return the FILTER stage active for a zero-based epoch."""
    if epoch < warmup_epochs:
        return "warmup"
    if epoch < start_epoch:
        return "shadow_only"
    if epoch < stage2_epoch:
        return "server_warmup"
    if epoch < stage3_epoch:
        return "partition"
    return "unlearning"


def shuffle_labels(labels: torch.Tensor, num_classes: int, generator=None):
    """Replace each label with a uniformly chosen different label."""
    if num_classes < 2:
        raise ValueError("at least two classes are required")
    # The isolated FILTER generator may live on another device than the labels
    # (e.g. CUDA generator, CPU labels); draw on the generator's device.
    draw_device = generator.device if generator is not None else labels.device
    offsets = torch.randint(1, num_classes, labels.shape, device=draw_device, generator=generator)
    offsets = offsets.to(labels.device)
    return (labels + offsets) % num_classes


def embedding_filter(embeddings, labels, sample_ids, num_clients, num_classes,
                     tau=.001, generator=None, return_details=False):
    """Approximate official incremental radius clustering (< tau).

    For each client and label, rows join the first representative within tau.
    The largest cluster per client is selected; selected rows are label-shuffled
    when the cluster contains more than one member, matching official code.
    Returns modified labels and original sample ids selected by each client.
    """
    if embeddings.ndim != 2 or labels.ndim != 1 or sample_ids.ndim != 1:
        raise ValueError("expected embeddings [N,D], labels [N], sample_ids [N]")
    if not (len(embeddings) == len(labels) == len(sample_ids)):
        raise ValueError("batch dimensions do not match")
    out = labels.clone()
    selected = {}
    details = {"candidate_ids": {}, "actionable_ids": {}}
    original = labels.detach().cpu().clone()
    # Embeddings may live on the training device while labels / ids are on CPU.
    # Distances are computed on the embedding device; grouping runs on CPU.
    labels_cpu = labels.detach().cpu()
    sample_ids = sample_ids.detach().cpu()
    widths = torch.tensor_split(torch.arange(embeddings.size(1), device=embeddings.device), int(num_clients))
    for client, cols in enumerate(widths):
        clusters = []
        for label in torch.unique(labels_cpu, sorted=True):
            local = torch.nonzero(labels_cpu == label, as_tuple=False).flatten()
            x = embeddings.index_select(0, local.to(embeddings.device))[:, cols]
            # Compute the complete pairwise matrix once. The incremental center
            # rule still processes rows in batch order and chooses nearest prior center.
            # Official code uses torch.norm(center - row): an exact difference. The default
            # cdist mode (|a|^2+|b|^2-2ab) gives identical large-norm rows a spurious
            # distance >= tau, so force the direct-difference mode.
            dist = torch.cdist(x.float(), x.float(),
                               compute_mode="donot_use_mm_for_euclid_dist").cpu()
            reps, groups = [], []
            for i in range(len(local)):
                if reps:
                    d = dist[i, torch.tensor(reps, device=dist.device)]
                    nearest = int(torch.argmin(d).item())
                    if float(d[nearest]) < tau:
                        groups[nearest].append(int(local[i]))
                        continue
                reps.append(i); groups.append([int(local[i])])
            clusters.extend((len(g), int(label), g) for g in groups)
        if clusters:
            _, _, rows = max(clusters, key=lambda x: x[0])
            selected[client] = sample_ids[rows].detach().cpu().tolist()
            details["candidate_ids"][client] = list(selected[client])
            if len(rows) > 1:
                details["actionable_ids"][client] = sample_ids[rows].detach().cpu().tolist()
                idx = torch.as_tensor(rows, dtype=torch.long, device=labels.device)
                out[idx] = shuffle_labels(out[idx], num_classes, generator)
            else:
                details["actionable_ids"][client] = []
        else:
            selected[client] = []
            details["candidate_ids"][client] = []
            details["actionable_ids"][client] = []
    details["final_changed_ids"] = sample_ids[(out.detach().cpu() != original)].tolist()
    if return_details:
        return out, selected, details
    return out, selected


@dataclass
class FilterConfig:
    tau: float = .001
    p_init: float = .15
    p_max: float = .9
    warmup_epochs: int = 10
    start_epoch: int = 43
    stage2_epoch: int = 44
    stage3_epoch: int = 48
    learning_rate: float = .001
    weight_decay: float = .0001
    optimizer: str = "Adam"


def precision_recall(selected, oracle):
    selected, oracle = set(map(int, selected)), set(map(int, oracle))
    tp = len(selected & oracle)
    return {"precision": tp / len(selected) if selected else None,
            "recall": tp / len(oracle) if oracle else None,
            "selected": len(selected), "oracle": len(oracle), "true_positive": tp}


def embedding_filter_statistics(details, oracle):
    """Summarize candidate, executed replacement, and final-change row sets."""
    candidate = {int(row) for rows in details.get("candidate_ids", {}).values() for row in rows}
    executed = {int(row) for rows in details.get("actionable_ids", {}).values() for row in rows}
    final_changed = {int(row) for row in details.get("final_changed_ids", [])}
    return {
        "candidate_max_group": {**precision_recall(candidate, oracle), "sample_ids": sorted(candidate)},
        "executed_replacements": {**precision_recall(executed, oracle), "sample_ids": sorted(executed)},
        "final_label_changes": {**precision_recall(final_changed, oracle), "sample_ids": sorted(final_changed)},
    }


def _state_dict_cpu(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def state_dict_sha256(state_dict):
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8") + b"\0")
        digest.update(str(tensor.dtype).encode("ascii") + b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode("ascii") + b"\0")
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    return value


def make_filter_bundle(bottom, theta_s_top, theta_cl_top, attack_payload,
                      manifest_summary, filter_metadata, training_args=None,
                      attack_context=None):
    """Build a CPU-only, self-describing bundle; state_dicts include BN buffers."""
    weights = {
        "bottom": _state_dict_cpu(bottom),
        "theta_s_top": _state_dict_cpu(theta_s_top),
        "theta_cl_top": _state_dict_cpu(theta_cl_top),
    }
    return {
        "format": "filter_models_v1",
        "weights": weights,
        "weights_sha256": {name: state_dict_sha256(state) for name, state in weights.items()},
        "attack_payload": _cpu_tree(attack_payload),
        "attack_context": _cpu_tree(attack_context or {}),
        "manifest_summary": _cpu_tree(manifest_summary or {}),
        "filter_metadata": _cpu_tree(filter_metadata or {}),
        "training_args": _cpu_tree(training_args or {}),
    }


def save_filter_bundle(path, bundle):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(bundle, temporary)
    temporary.replace(path)
    return path


def load_filter_bundle(path, bottom, theta_s_top, theta_cl_top, map_location="cpu"):
    bundle = torch.load(path, map_location=map_location, weights_only=False)
    if bundle.get("format") != "filter_models_v1":
        raise ValueError(f"unsupported FILTER bundle format in {path}")
    for name, module in (("bottom", bottom), ("theta_s_top", theta_s_top),
                         ("theta_cl_top", theta_cl_top)):
        state = bundle["weights"][name]
        expected = bundle["weights_sha256"][name]
        actual = state_dict_sha256(state)
        if actual != expected:
            raise ValueError(f"FILTER bundle SHA-256 mismatch for {name}")
        module.load_state_dict(state, strict=True)
    return bundle


def official_branch_profile(attack, dataset):
    """Resolved values from the checked-in official per-branch CIFAR configs."""
    normalized = str(attack or "").upper()
    if normalized in {"VILLIAN", "VILLAIN"}:
        branch = "VILLAIN"
        tau, p_init, p_max = .001, .15, .90
        embedding_epochs = {"CIFAR10": 14, "CINIC10": 8, "MNIST": 14}
        label_shift_rule = "p_below_max_and_remaining_epochs_at_least_3"
        yaml_name = "VILLAIN_Mask_CIFAR10.yaml"
    elif normalized == "BADVFL":
        branch = "BadVFL"
        tau, p_init, p_max = .001, .15, .90
        embedding_epochs = {"CIFAR10": 90, "CINIC10": 8, "IMAGENETTE": 10,
                            "BM": 6, "MNIST": 14, "GM": 40}
        label_shift_rule = "remaining_epochs_below_3"
        yaml_name = "CIFAR10_BadVFL.yaml"
    elif normalized in {"TIFS", "OPTIMAL_TRIGGER", "OPTIMAL-TRIGGER"}:
        branch = "optimal_trigger"
        tau, p_init, p_max = .01, .30, .95
        embedding_epochs = {"CIFAR10": 90, "CIFAR100": 20, "CINIC10": 8,
                            "IMAGENETTE": 10, "BM": 6, "MNIST": 14, "GM": 40}
        label_shift_rule = "p_below_max_and_remaining_epochs_at_least_3"
        yaml_name = "optimal_trigger.yaml"
    else:
        raise ValueError(f"official_branch profile has no FILTER branch for attack={attack!r}")
    dataset_key = str(dataset or "").upper()
    attack_trigger_epochs = {
        "VILLAIN": {"CIFAR10": 14, "MNIST": 14, "CINIC10": 8},
        "BadVFL": {"CIFAR10": 90, "MNIST": 14, "IMAGENETTE": 10,
                   "CINIC10": 8, "BM": 6, "GM": 40},
        "optimal_trigger": {"CIFAR10": 90, "CIFAR100": 20, "MNIST": 14,
                            "IMAGENETTE": 10, "CINIC10": 8, "BM": 6, "GM": 40},
    }[branch]
    return {
        "branch": branch, "yaml": yaml_name, "tau": tau, "p_init": p_init,
        "p_max": p_max,
        # Official FILTER clustering/relabeling runs in the shadow-server stage.
        # begin_embeding_swap is the attack trigger start and is recorded separately.
        "embedding_start_epoch": 84,
        "attack_trigger_start_epoch": attack_trigger_epochs.get(dataset_key),
        "yaml_begin_embedding_swap": embedding_epochs.get(dataset_key),
        "shadow_server_epoch": 84, "distill_epoch": 85,
        "label_shift_epoch": 3, "label_shift_rule": label_shift_rule,
        "p_update": "min(p_max, p + (1-p)*p_init), once per epoch after distill_epoch",
        "shadow_optimizer": {"name": "Adam", "lr": .001, "weight_decay": .0001,
                             "eps": 1e-8, "recreated_each_epoch": True},
        "student_optimizer": {"name": "Adam", "lr": .001, "weight_decay": .0001,
                              "eps": 1e-8, "recreated_each_epoch": False},
    }
