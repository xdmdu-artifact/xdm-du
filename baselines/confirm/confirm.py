"""Pure, data-source-independent implementation of CONFIRM (Algorithms 2-5)."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import KMeans


def load_fixed_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else Path(__file__).with_name("confirm_config.json")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data.get("method"), dict) or not isinstance(data.get("auxiliary"), dict):
        raise ValueError("CONFIRM config must contain method and auxiliary objects")
    return data


@dataclass(frozen=True)
class ConfirmConfig:
    alpha: float = 0.2
    samples_per_class: int = 200
    kmeans_k: int = 2
    kmeans_n_init: int = 10
    batch_size: int = 64
    perturb_lr: float = 3e-4
    momentum: float = 0.6
    max_epochs: int = 100
    stop_confidence: float = 0.4
    delta_c_max: float = 0.05
    delta_c_min: float = 0.005
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    lr_decay: float = 0.5
    lr_increase: float = 1.5
    drop_min: float = 0.1
    beta: float = 0.1
    seed: int = 0
    score_batch_size: int = 512


@dataclass
class CleanSet:
    target_class: int
    indices: torch.Tensor
    embeddings: torch.Tensor
    labels: torch.Tensor
    class_distances: dict[int, float]
    correct_counts: dict[int, int]


@dataclass
class Perturbation:
    layer_name: str
    model: nn.Module
    epochs: int
    initial_confidence: float
    final_confidence: float
    average_drop: float
    lr_history: list[float] = field(default_factory=list)
    delta_history: list[float] = field(default_factory=list)


@dataclass
class ThresholdResult:
    threshold: float | None
    retained: list[Perturbation]
    candidate_thresholds: dict[str, float]
    dropped: dict[str, float]


def _as_device_tensor(value: Any, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device)
    return tensor.to(dtype=dtype) if dtype is not None else tensor


@torch.inference_mode()
def _probabilities(model: nn.Module, embeddings: torch.Tensor, batch_size: int = 2048) -> torch.Tensor:
    model.eval()
    rows: list[torch.Tensor] = []
    for start in range(0, len(embeddings), max(1, int(batch_size))):
        logits = model(embeddings[start : start + batch_size])
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        rows.append(torch.softmax(logits, dim=-1))
    if not rows:
        return torch.empty((0, 0), device=embeddings.device)
    return torch.cat(rows, dim=0)


def _selected_confidence(probabilities: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return c(x): each row's softmax probability for its true label."""
    if probabilities.ndim != 2 or labels.ndim != 1 or len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must align as [N,C] and [N]")
    if len(labels) == 0:
        raise ValueError("confidence is undefined for an empty dataset")
    return probabilities.gather(1, labels.long().view(-1, 1)).squeeze(1)


@torch.inference_mode()
def build_clean_set(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    top_model: nn.Module,
    *,
    alpha: float = 0.2,
    samples_per_class: int = 200,
    seed: int = 0,
    kmeans_k: int = 2,
    batch_size: int = 2048,
    kmeans_n_init: int = 10,
) -> CleanSet:
    """Select the target class by inter-cluster distance and construct D_c."""
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if samples_per_class < 1 or kmeans_k != 2 or kmeans_n_init < 1:
        raise ValueError("CONFIRM requires a positive class quota and k=2")
    if embeddings.ndim != 2 or labels.ndim != 1 or len(embeddings) != len(labels):
        raise ValueError("embeddings and labels must align as [N,D] and [N]")
    if len(labels) < 2:
        raise ValueError("at least two labeled embeddings are required")

    device = next(top_model.parameters(), torch.empty(0)).device
    h = _as_device_tensor(embeddings, device)
    y = _as_device_tensor(labels, device, torch.long).reshape(-1)
    probabilities = _probabilities(top_model, h, batch_size=batch_size)
    predictions = probabilities.argmax(dim=1)
    confidence = _selected_confidence(probabilities, y)
    classes = sorted(int(v) for v in torch.unique(y).detach().cpu().tolist())

    distances: dict[int, float] = {}
    correct_counts: dict[int, int] = {}
    for class_id in classes:
        correct = torch.nonzero((y == class_id) & (predictions == class_id), as_tuple=False).reshape(-1)
        correct_counts[class_id] = int(correct.numel())
        if correct.numel() < kmeans_k:
            distances[class_id] = float("-inf")
            continue
        k = max(1, int(math.floor(alpha * int(correct.numel()))))
        order = torch.argsort(confidence[correct], descending=True, stable=True)
        top_ids = correct[order[:k]]
        cluster_input = h[top_ids].detach().cpu().numpy().astype(np.float64, copy=False)
        if len(cluster_input) < kmeans_k:
            distances[class_id] = float("-inf")
            continue
        clustered = KMeans(n_clusters=kmeans_k, random_state=int(seed), n_init=int(kmeans_n_init)).fit(cluster_input)
        centers = clustered.cluster_centers_
        distances[class_id] = float(np.linalg.norm(centers[0] - centers[1]))

    candidates = [c for c in classes if math.isfinite(distances[c])]
    if not candidates:
        raise ValueError("no class has enough correctly classified rows for two-cluster KMeans")
    target_class = max(candidates, key=lambda c: (distances[c], -c))

    clean_indices: list[torch.Tensor] = []
    for class_id in classes:
        if class_id == target_class:
            continue
        correct = torch.nonzero((y == class_id) & (predictions == class_id), as_tuple=False).reshape(-1)
        if correct.numel() == 0:
            continue
        order = torch.argsort(confidence[correct], descending=True, stable=True)
        clean_indices.append(correct[order[: min(int(samples_per_class), int(correct.numel()))]])
    if not clean_indices:
        raise ValueError("target-class exclusion left no correctly classified clean samples")
    selected = torch.cat(clean_indices).sort().values
    return CleanSet(
        target_class=target_class,
        indices=selected.detach().cpu(),
        embeddings=h[selected].detach(),
        labels=y[selected].detach(),
        class_distances=distances,
        correct_counts=correct_counts,
    )


def adjust_learning_rate(
    learning_rate: float,
    delta_c: float,
    *,
    delta_c_max: float = 0.05,
    delta_c_min: float = 0.005,
    lr_min: float = 1e-5,
    lr_max: float = 1e-2,
    decay: float = 0.5,
    increase: float = 1.5,
) -> float:
    """Apply the prescribed confidence-drop controller and clamp its result."""
    if delta_c_max < delta_c_min or not 0 < lr_min <= lr_max:
        raise ValueError("invalid adaptive learning-rate bounds")
    updated = float(learning_rate)
    if delta_c > delta_c_max:
        updated *= decay
    elif delta_c < delta_c_min:
        updated *= increase
    return min(float(lr_max), max(float(lr_min), updated))


def _wrong_label_permutation(labels: torch.Tensor, num_classes: int, seed: int) -> torch.Tensor:
    """Give each sample its own wrong label, uniform over the other classes (design v2, Alg. 2).

    Each sample receives a wrong label from a fixed seeded draw, reused every epoch.
    """
    if num_classes < 2:
        raise ValueError("label shuffling requires at least two classes")
    rng = np.random.default_rng(int(seed))
    y = labels.detach().cpu().long().numpy()
    offsets = rng.integers(1, int(num_classes), size=y.shape[0])
    wrong = (y + offsets) % int(num_classes)
    shuffled = torch.as_tensor(wrong, device=labels.device, dtype=torch.long)
    if torch.any(shuffled == labels.long()):
        raise RuntimeError("per-sample wrong-label draw failed to change a label")
    return shuffled


def train_one_layer(
    top_model: nn.Module,
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    layer_name: str,
    *,
    num_classes: int,
    config: ConfirmConfig | None = None,
    seed: int | None = None,
) -> Perturbation:
    """Fine-tune exactly one Linear layer on a fixed, wrong-label mapping."""
    cfg = config or ConfirmConfig()
    run_seed = cfg.seed if seed is None else int(seed)
    device = next(top_model.parameters(), torch.empty(0)).device
    x = _as_device_tensor(embeddings, device)
    y = _as_device_tensor(labels, device, torch.long).reshape(-1)
    if len(x) != len(y) or len(y) == 0:
        raise ValueError("layer fine-tuning requires aligned non-empty inputs")

    modules = dict(top_model.named_modules())
    if layer_name not in modules or not isinstance(modules[layer_name], nn.Linear):
        raise ValueError(f"selected layer {layer_name!r} is not a Linear module")
    perturbed = deepcopy(top_model).to(device)
    perturbed.eval()
    for parameter in perturbed.parameters():
        parameter.requires_grad_(False)
    selected_layer = dict(perturbed.named_modules())[layer_name]
    trainable = list(selected_layer.parameters())
    if not trainable:
        raise ValueError(f"selected layer {layer_name!r} has no parameters")
    for parameter in trainable:
        parameter.requires_grad_(True)

    original_probabilities = _probabilities(top_model, x, batch_size=cfg.score_batch_size)
    initial_confidence = float(_selected_confidence(original_probabilities, y).mean().item())
    wrong_y = _wrong_label_permutation(y, num_classes, run_seed)
    optimizer = torch.optim.SGD(trainable, lr=cfg.perturb_lr, momentum=cfg.momentum)
    generator = torch.Generator(device="cpu").manual_seed(run_seed)
    previous_confidence = initial_confidence
    current_confidence = initial_confidence
    lr_history: list[float] = []
    delta_history: list[float] = []
    epochs = 0

    for epoch in range(int(cfg.max_epochs)):
        order = torch.randperm(len(y), generator=generator)
        perturbed.eval()  # BN buffers and dropout remain fixed; only the selected Linear learns.
        for start in range(0, len(order), int(cfg.batch_size)):
            ids = order[start : start + int(cfg.batch_size)].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = perturbed(x[ids])
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            loss = F.cross_entropy(logits, wrong_y[ids])
            loss.backward()
            optimizer.step()

        with torch.inference_mode():
            current_probabilities = _probabilities(perturbed, x, batch_size=cfg.score_batch_size)
            current_confidence = float(_selected_confidence(current_probabilities, y).mean().item())
        delta_c = previous_confidence - current_confidence
        lr = adjust_learning_rate(
            optimizer.param_groups[0]["lr"], delta_c,
            delta_c_max=cfg.delta_c_max, delta_c_min=cfg.delta_c_min,
            lr_min=cfg.lr_min, lr_max=cfg.lr_max,
            decay=cfg.lr_decay, increase=cfg.lr_increase,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        lr_history.append(lr)
        delta_history.append(float(delta_c))
        epochs = epoch + 1
        previous_confidence = current_confidence
        if current_confidence < cfg.stop_confidence:
            break

    return Perturbation(
        layer_name=layer_name,
        model=perturbed,
        epochs=epochs,
        initial_confidence=initial_confidence,
        final_confidence=current_confidence,
        average_drop=initial_confidence - current_confidence,
        lr_history=lr_history,
        delta_history=delta_history,
    )


def train_perturbations(
    top_model: nn.Module,
    clean_embeddings: torch.Tensor,
    clean_labels: torch.Tensor,
    *,
    config: ConfirmConfig | None = None,
) -> list[Perturbation]:
    cfg = config or ConfirmConfig()
    device = next(top_model.parameters(), torch.empty(0)).device
    h = _as_device_tensor(clean_embeddings, device)
    y = _as_device_tensor(clean_labels, device, torch.long).reshape(-1)
    with torch.inference_mode():
        output = top_model(h[:1])
    if isinstance(output, (tuple, list)):
        output = output[0]
    classes = int(output.shape[-1])
    layer_names = [
        name for name, module in top_model.named_modules()
        if name and isinstance(module, nn.Linear) and any(True for _ in module.parameters())
    ]
    if not layer_names:
        raise ValueError("top model has no parameterized Linear layers to perturb")
    return [
        train_one_layer(
            top_model, h, y, name, num_classes=classes, config=cfg,
            seed=int(cfg.seed) + layer_index,
        )
        for layer_index, name in enumerate(layer_names)
    ]


@torch.inference_mode()
def generate_threshold(
    top_model: nn.Module,
    perturbed_models: Iterable[Perturbation],
    clean_embeddings: torch.Tensor,
    clean_labels: torch.Tensor,
    *,
    beta: float = 0.1,
    drop_min: float = 0.1,
    batch_size: int = 2048,
) -> ThresholdResult:
    """Implement Algorithm 4, including removal of weakly perturbed models."""
    if not 0 < beta <= 1:
        raise ValueError("beta must be in (0, 1]")
    device = next(top_model.parameters(), torch.empty(0)).device
    x = _as_device_tensor(clean_embeddings, device)
    y = _as_device_tensor(clean_labels, device, torch.long).reshape(-1)
    original = _selected_confidence(_probabilities(top_model, x, batch_size), y)
    original_mean = float(original.mean().item())
    retained: list[Perturbation] = []
    candidates: dict[str, float] = {}
    dropped: dict[str, float] = {}
    for perturbation in perturbed_models:
        confidence = _selected_confidence(
            _probabilities(perturbation.model, x, batch_size), y
        )
        average_drop = original_mean - float(confidence.mean().item())
        if average_drop < drop_min:
            dropped[perturbation.layer_name] = average_drop
            continue
        count = max(1, int(math.ceil(beta * len(confidence))))
        top_values = torch.topk(confidence, k=count, largest=True, sorted=True).values
        candidates[perturbation.layer_name] = float(top_values.mean().item())
        retained.append(perturbation)
    threshold = max(candidates.values()) if candidates else None
    return ThresholdResult(threshold, retained, candidates, dropped)


@torch.inference_mode()
def confidence_consistency_scores(
    perturbed_models: Iterable[Perturbation],
    embeddings: torch.Tensor,
    original_predictions: torch.Tensor,
    *,
    batch_size: int = 512,
) -> torch.Tensor:
    """Return c_hat: max perturbed-model probability for the original prediction."""
    models = list(perturbed_models)
    yhat = _as_device_tensor(original_predictions, embeddings.device, torch.long).reshape(-1)
    if len(yhat) != len(embeddings):
        raise ValueError("original predictions and query embeddings do not align")
    if not models:
        return torch.zeros(len(embeddings), dtype=torch.float32, device=embeddings.device)
    scores = torch.zeros(len(embeddings), dtype=torch.float32, device=embeddings.device)
    for perturbation in models:
        perturbation.model.eval()
        for start in range(0, len(embeddings), max(1, int(batch_size))):
            stop = min(start + int(batch_size), len(embeddings))
            logits = perturbation.model(embeddings[start:stop])
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            confidence = torch.softmax(logits, dim=-1).gather(
                1, yhat[start:stop].view(-1, 1)
            ).squeeze(1)
            scores[start:stop] = torch.maximum(scores[start:stop], confidence.float())
    return scores


def detect_poisoned(scores: torch.Tensor, threshold: float | None) -> torch.Tensor:
    """CONFIRM uses the strict decision rule c_hat > T."""
    if threshold is None:
        return torch.zeros_like(scores, dtype=torch.bool)
    return scores > float(threshold)


def replace_flagged_predictions(
    original_predictions: torch.Tensor,
    auxiliary_predictions: torch.Tensor,
    detected: torch.Tensor,
) -> torch.Tensor:
    """Use the active-party model only for queries marked as poisoned."""
    if not (len(original_predictions) == len(auxiliary_predictions) == len(detected)):
        raise ValueError("prediction and detection vectors must have equal lengths")
    return torch.where(detected.bool(), auxiliary_predictions, original_predictions)


def run_confirm(
    top_model: nn.Module,
    reference_embeddings: torch.Tensor,
    reference_labels: torch.Tensor,
    query_embeddings: torch.Tensor,
    *,
    original_predictions: torch.Tensor,
    auxiliary_predictions: torch.Tensor,
    config: ConfirmConfig | None = None,
) -> dict[str, Any]:
    """Fit CONFIRM and return query scores and final predictions."""
    cfg = config or ConfirmConfig()
    clean_set = build_clean_set(
        reference_embeddings, reference_labels, top_model,
        alpha=cfg.alpha, samples_per_class=cfg.samples_per_class,
        seed=cfg.seed, kmeans_k=cfg.kmeans_k,
        batch_size=cfg.score_batch_size, kmeans_n_init=cfg.kmeans_n_init,
    )
    perturbations = train_perturbations(
        top_model, clean_set.embeddings, clean_set.labels, config=cfg
    )
    threshold = generate_threshold(
        top_model, perturbations, clean_set.embeddings, clean_set.labels,
        beta=cfg.beta, drop_min=cfg.drop_min, batch_size=cfg.score_batch_size,
    )
    scores = confidence_consistency_scores(
        threshold.retained, query_embeddings, original_predictions,
        batch_size=cfg.score_batch_size,
    )
    detected = detect_poisoned(scores, threshold.threshold)
    final = replace_flagged_predictions(
        torch.as_tensor(original_predictions, device=query_embeddings.device),
        torch.as_tensor(auxiliary_predictions, device=query_embeddings.device),
        detected,
    )
    return {
        "clean_set": clean_set,
        "perturbations": perturbations,
        "threshold": threshold,
        "scores": scores,
        "detected": detected,
        "final_predictions": final,
        "config": asdict(cfg),
    }

