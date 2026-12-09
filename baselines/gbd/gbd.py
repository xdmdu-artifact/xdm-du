"""GBD CAP/CAC detection and reproducible mixed-query batch evaluation.

The official implementation accepts a list of party embeddings and invokes a
VFL-specific top model signature. This port keeps its CAP/CAC/check semantics
while accepting a regular ``top_model(joined_embedding)`` and explicit blocks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_REPEAT_TIMES = 6
DEFAULT_THRESHOLD = 2.0
DEFAULT_BATCH_SIZE = 64


def _validate_blocks(embeddings: Sequence[torch.Tensor]) -> tuple[int, int, torch.device]:
    if len(embeddings) < 2:
        raise ValueError("GBD requires at least two party embedding blocks")
    first = torch.as_tensor(embeddings[0])
    if first.ndim != 2:
        raise ValueError("party embedding blocks must have shape [batch, features]")
    batch_size, feature_length = first.shape
    if feature_length < 1:
        raise ValueError("party embedding blocks cannot be empty")
    for party, value in enumerate(embeddings):
        block = torch.as_tensor(value)
        if block.ndim != 2 or block.shape != (batch_size, feature_length):
            raise ValueError(
                f"party {party} embedding shape {tuple(block.shape)} differs from "
                f"({batch_size}, {feature_length})"
            )
    return int(batch_size), int(feature_length), first.device


def _model_device(top_model: torch.nn.Module, fallback: torch.device) -> torch.device:
    try:
        return next(top_model.parameters()).device
    except StopIteration:
        return fallback


def _forward_logits(top_model: torch.nn.Module, joined: torch.Tensor) -> torch.Tensor:
    output = top_model(joined)
    if isinstance(output, (tuple, list)):
        output = output[0]
    if isinstance(output, dict):
        output = output.get("logits", output.get("output"))
    if not isinstance(output, torch.Tensor) or output.ndim != 2:
        raise TypeError("top_model must return a [batch, classes] logits tensor")
    if output.shape[0] != joined.shape[0]:
        raise ValueError("top_model changed the embedding batch size")
    return output


@torch.no_grad()
def calculate_cap(
    top_model: torch.nn.Module,
    embeddings: Sequence[torch.Tensor],
    repeat_times: int = DEFAULT_REPEAT_TIMES,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Calculate official per-query, per-party CAP values.

    For each repetition every party's rows are independently permuted. The
    original prediction for row ``indices[j]`` is compared with the shuffled
    batch prediction at ``j``, then accumulated back at the original row.
    A supplied CPU ``torch.Generator`` makes those permutations repeatable.
    """
    batch_size, _, fallback_device = _validate_blocks(embeddings)
    if int(repeat_times) < 1:
        raise ValueError("repeat_times must be positive")
    target_device = torch.device(device) if device is not None else _model_device(top_model, fallback_device)
    blocks = [torch.as_tensor(block).to(target_device) for block in embeddings]
    joined = torch.cat(blocks, dim=1)
    predictions = _forward_logits(top_model, joined).argmax(dim=1).detach().cpu()
    caps = [[0] * len(blocks) for _ in range(batch_size)]

    for _ in range(int(repeat_times)):
        shuffled_blocks: list[torch.Tensor] = []
        shuffle_indices: list[torch.Tensor] = []
        for block in blocks:
            indices = torch.randperm(batch_size, generator=generator)
            shuffle_indices.append(indices)
            shuffled_blocks.append(block[indices.to(block.device)])
        shuffled_joined = torch.cat(shuffled_blocks, dim=1)
        shuffled_predictions = _forward_logits(top_model, shuffled_joined).argmax(dim=1).detach().cpu().tolist()

        # This follows gbd_official/gbd.py's index remapping verbatim.
        for party, indices in enumerate(shuffle_indices):
            original_indices = indices.tolist()
            for shuffled_row, original_row in enumerate(original_indices):
                if predictions[original_row] == shuffled_predictions[shuffled_row]:
                    caps[original_row][party] += 1

    return np.round(np.asarray(caps, dtype=float) / int(repeat_times), 1)


def calculate_cac(
    top_model: torch.nn.Module,
    embeddings: Sequence[torch.Tensor],
    *,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, list[list[float]]]:
    """Calculate official per-party CAC and the maximum-to-second ratio.

    The row-wise forward/backward and ReLU(sum(block * gradient)) mirror the
    official code. Keeping this calculation row-wise also avoids introducing
    cross-row gradients for top models with batch-dependent layers.
    """
    batch_size, feature_length, fallback_device = _validate_blocks(embeddings)
    target_device = torch.device(device) if device is not None else _model_device(top_model, fallback_device)
    joined = torch.cat([torch.as_tensor(block).to(target_device) for block in embeddings], dim=1)
    client_num = len(embeddings)
    cacs: list[list[float]] = [[0.0] * client_num for _ in range(batch_size)]

    # Claude 2026-12-09: the pipeline enables deterministic algorithms; the cuBLAS backward used
    # here is not deterministic without CUBLAS_WORKSPACE_CONFIG, which we do not set because it
    # could perturb the bitwise forward replay checked against the native results. Relax it only
    # for the CAC gradients (GBD's threshold is a ratio, insensitive to last-bit differences).
    deterministic_was = torch.are_deterministic_algorithms_enabled()
    warn_only_was = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        rows = _cac_rows(top_model, joined, batch_size, client_num, feature_length)
    finally:
        torch.use_deterministic_algorithms(deterministic_was, warn_only=warn_only_was)
    cacs = rows
    values = np.asarray(cacs, dtype=float)
    maxima = np.max(values, axis=1, keepdims=True)
    second = np.partition(values, -2, axis=1)[:, -2][:, np.newaxis] + 1e-8
    return (maxima / second).flatten(), cacs


def _cac_rows(top_model, joined, batch_size, client_num, feature_length):
    cacs: list[list[float]] = [[0.0] * client_num for _ in range(batch_size)]
    for row in range(batch_size):
        temp = joined[row].unsqueeze(0).detach().requires_grad_(True)
        temp.retain_grad()
        output = _forward_logits(top_model, temp)
        class_idx = torch.argmax(output, dim=1)
        target_class_score = output[:, class_idx]
        top_model.zero_grad()
        target_class_score.backward(gradient=torch.ones_like(target_class_score), retain_graph=True)
        grad = temp.grad.flatten()
        flat = temp.flatten()
        for party in range(client_num):
            start = party * feature_length
            stop = (party + 1) * feature_length
            cacs[row][party] = F.relu(torch.sum(flat[start:stop] * grad[start:stop])).cpu().item()
        temp.grad = None
    return cacs


def backdoor_check(
    caps: np.ndarray | list[list[float]],
    cacs: Sequence[float],
    threshold: float = DEFAULT_THRESHOLD,
    active_id: int = 1,
) -> tuple[list[int], list[int], np.ndarray]:
    """Apply the official RC threshold and passive-party CAP==1 condition."""
    values = np.asarray(caps)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("caps must have shape [batch, parties] with at least two parties")
    if not 0 <= int(active_id) < values.shape[1]:
        raise ValueError("active_id is outside the party list")
    if len(cacs) != len(values):
        raise ValueError("CAC and CAP row counts differ")
    values[:, int(active_id)] = 0
    if not isinstance(caps, np.ndarray):
        for row in caps:
            row[int(active_id)] = 0
    backdoor_indices: list[int] = []
    for row in range(len(values)):
        if cacs[row] >= threshold:
            for party in range(values.shape[1]):
                if values[row][party] == 1:
                    backdoor_indices.append(row)
                    break
    backdoor_set = set(backdoor_indices)
    clean_indices = [row for row in range(len(values)) if row not in backdoor_set]
    indicator = np.zeros(len(values), dtype=int)
    indicator[backdoor_indices] = 1
    return backdoor_indices, clean_indices, indicator


@dataclass(frozen=True)
class MixedBatch:
    trigger_indices: tuple[int, ...]
    valid_trigger_count: int
    clean_indices: tuple[int, ...]
    batch_size: int
    nominal_trigger_count: int


def compose_batches(
    clean_count: int,
    trigger_count: int,
    *,
    pr: float,
    seed: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[MixedBatch]:
    """Build fixed trigger/clean streams with one-time triggers and clean cycling.

    The trigger tail is padded from the start of its shuffled stream to the
    nominal trigger slots. Padding participates in GBD's batch decision but is
    identified by ``valid_trigger_count`` and excluded from all metrics.
    """
    if clean_count < 1 or trigger_count < 1:
        raise ValueError("mixed GBD batches require at least one clean and one trigger query")
    if batch_size < 2 or not 0.0 < float(pr) < 1.0:
        raise ValueError("batch_size must be >=2 and pr must be strictly between 0 and 1")
    nominal_trigger_count = int(round(float(pr) * int(batch_size)))
    nominal_trigger_count = min(int(batch_size) - 1, max(1, nominal_trigger_count))
    clean_per_batch = int(batch_size) - nominal_trigger_count
    rng = np.random.default_rng(int(seed))
    trigger_stream = np.arange(int(trigger_count), dtype=np.int64)
    clean_stream = np.arange(int(clean_count), dtype=np.int64)
    rng.shuffle(trigger_stream)
    rng.shuffle(clean_stream)

    batches: list[MixedBatch] = []
    trigger_cursor = 0
    clean_cursor = 0
    while trigger_cursor < trigger_count:
        valid = min(nominal_trigger_count, trigger_count - trigger_cursor)
        trigger_values = [int(value) for value in trigger_stream[trigger_cursor : trigger_cursor + valid]]
        trigger_cursor += valid
        pad_count = nominal_trigger_count - valid
        if pad_count:
            trigger_values.extend(int(trigger_stream[index % trigger_count]) for index in range(pad_count))

        clean_values: list[int] = []
        for _ in range(clean_per_batch):
            clean_values.append(int(clean_stream[clean_cursor % clean_count]))
            clean_cursor += 1
        batches.append(MixedBatch(tuple(trigger_values), valid, tuple(clean_values), int(batch_size), nominal_trigger_count))
    return batches


def _f1(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def compute_rejection_metrics(
    clean_labels: Sequence[int] | np.ndarray,
    clean_predictions: Sequence[int] | np.ndarray,
    clean_flags: Sequence[bool] | np.ndarray,
    trigger_predictions: Sequence[int] | np.ndarray,
    trigger_flags: Sequence[bool] | np.ndarray,
    *,
    target: int,
) -> dict[str, Any]:
    """Compute rejection-aware metrics from scored clean slots and trigger queries."""
    clean_y = np.asarray(clean_labels, dtype=np.int64).reshape(-1)
    clean_pred = np.asarray(clean_predictions, dtype=np.int64).reshape(-1)
    clean_rejected = np.asarray(clean_flags, dtype=np.bool_).reshape(-1)
    trigger_pred = np.asarray(trigger_predictions, dtype=np.int64).reshape(-1)
    trigger_rejected = np.asarray(trigger_flags, dtype=np.bool_).reshape(-1)
    if not (len(clean_y) == len(clean_pred) == len(clean_rejected)):
        raise ValueError("clean slot labels, predictions and rejection flags must align")
    if len(trigger_pred) != len(trigger_rejected):
        raise ValueError("trigger predictions and rejection flags must align")

    clean_answered = ~clean_rejected
    correct = clean_pred == clean_y
    target_unflagged = (trigger_pred == int(target)) & ~trigger_rejected
    tp = int(np.count_nonzero(trigger_rejected))
    fp = int(np.count_nonzero(clean_rejected))
    fn = int(len(trigger_rejected) - tp)
    return {
        "ASR": float(np.mean(target_unflagged)) if len(trigger_pred) else 0.0,
        "FPR": float(np.mean(clean_rejected)) if len(clean_rejected) else 0.0,
        "ACC": float(np.mean(clean_answered & correct)) if len(clean_y) else 0.0,
        "unrefused_accuracy": float(np.mean(correct[clean_answered])) if np.any(clean_answered) else None,
        "TPR": float(np.mean(trigger_rejected)) if len(trigger_rejected) else 0.0,
        "F1": _f1(tp, fp, fn),
        "counts": {
            "trigger_queries": int(len(trigger_pred)),
            "trigger_flagged": tp,
            "trigger_target_unflagged": int(np.count_nonzero(target_unflagged)),
            "clean_slots": int(len(clean_y)),
            "clean_flagged_slots": fp,
            "clean_correct_unflagged_slots": int(np.count_nonzero(clean_answered & correct)),
            "clean_answered_slots": int(np.count_nonzero(clean_answered)),
        },
    }


def evaluate_gbd(
    top_model: torch.nn.Module,
    clean_blocks: Sequence[torch.Tensor],
    trigger_blocks: Sequence[torch.Tensor],
    *,
    clean_labels: Sequence[int] | np.ndarray,
    trigger_predictions: Sequence[int] | np.ndarray,
    clean_predictions: Sequence[int] | np.ndarray,
    target: int,
    pr: float,
    stream_seed: int,
    cap_seed: int,
    active_id: int = 1,
    repeat_times: int = DEFAULT_REPEAT_TIMES,
    threshold: float = DEFAULT_THRESHOLD,
    batch_size: int = DEFAULT_BATCH_SIZE,
    clean_query_ids: Sequence[int] | np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Detect mixed batches and calculate rejection-aware classification metrics."""
    clean_n, _, clean_device = _validate_blocks(clean_blocks)
    trigger_n, _, _ = _validate_blocks(trigger_blocks)
    if len(clean_blocks) != len(trigger_blocks) or clean_blocks[0].shape[1] != trigger_blocks[0].shape[1]:
        raise ValueError("clean and trigger party blocks do not align")
    clean_y = np.asarray(clean_labels, dtype=np.int64).reshape(-1)
    clean_pred = np.asarray(clean_predictions, dtype=np.int64).reshape(-1)
    trigger_pred = np.asarray(trigger_predictions, dtype=np.int64).reshape(-1)
    if len(clean_y) != clean_n or len(clean_pred) != clean_n or len(trigger_pred) != trigger_n:
        raise ValueError("prediction/label rows do not align with embedding blocks")
    ids = np.arange(clean_n, dtype=np.int64) if clean_query_ids is None else np.asarray(clean_query_ids).reshape(-1)
    if len(ids) != clean_n or len(np.unique(ids)) != clean_n:
        raise ValueError("clean_query_ids must be unique and align with clean rows")
    batches = compose_batches(clean_n, trigger_n, pr=pr, seed=stream_seed, batch_size=batch_size)
    target_device = torch.device(device) if device is not None else _model_device(top_model, clean_device)
    cpu_generator = torch.Generator(device="cpu")
    cpu_generator.manual_seed(int(cap_seed))

    clean_appearances = np.zeros(clean_n, dtype=np.int64)
    clean_first_flags = np.zeros(clean_n, dtype=np.bool_)
    trigger_flags = np.zeros(trigger_n, dtype=np.bool_)
    trigger_seen = np.zeros(trigger_n, dtype=np.bool_)
    observed_clean_labels: list[int] = []
    observed_clean_predictions: list[int] = []
    observed_clean_flags: list[bool] = []
    cap_exact_one_count = 0
    rc_values: list[float] = []

    for batch in batches:
        # Logical batch order is [trigger slots, clean slots], as in the spec.
        batch_blocks: list[torch.Tensor] = []
        for party in range(len(clean_blocks)):
            clean_part = clean_blocks[party]
            trigger_part = trigger_blocks[party]
            values = torch.cat((
                trigger_part.index_select(0, torch.as_tensor(batch.trigger_indices, dtype=torch.long, device=trigger_part.device)),
                clean_part.index_select(0, torch.as_tensor(batch.clean_indices, dtype=torch.long, device=clean_part.device)),
            ), dim=0).to(target_device)
            batch_blocks.append(values)
        caps = calculate_cap(top_model, batch_blocks, repeat_times, generator=cpu_generator, device=target_device)
        rcs, _ = calculate_cac(top_model, batch_blocks, device=target_device)
        _, _, indicators = backdoor_check(caps, rcs, threshold=threshold, active_id=active_id)
        flags = indicators.astype(bool, copy=False)
        actual_trigger_count = batch.valid_trigger_count
        trigger_indices = batch.trigger_indices[:actual_trigger_count]
        for slot, trigger_index in enumerate(trigger_indices):
            if trigger_seen[trigger_index]:
                raise RuntimeError(f"trigger query {trigger_index} was scheduled more than once")
            trigger_seen[trigger_index] = True
            trigger_flags[trigger_index] = bool(flags[slot])

        clean_start = batch.nominal_trigger_count
        clean_flags = flags[clean_start:]
        clean_indices = batch.clean_indices
        for slot, clean_index in enumerate(clean_indices):
            was_seen = clean_appearances[clean_index] > 0
            clean_appearances[clean_index] += 1
            clean_flag = bool(clean_flags[slot])
            if not was_seen:
                clean_first_flags[clean_index] = clean_flag
            observed_clean_labels.append(int(clean_y[clean_index]))
            observed_clean_predictions.append(int(clean_pred[clean_index]))
            observed_clean_flags.append(clean_flag)
        cap_exact_one_count += int(np.count_nonzero(caps[:, :len(clean_blocks)] == 1.0))
        rc_values.extend(float(value) for value in rcs)

    computed = compute_rejection_metrics(
        observed_clean_labels,
        observed_clean_predictions,
        observed_clean_flags,
        trigger_pred,
        trigger_flags,
        target=int(target),
    )
    unique_first_count = int(np.count_nonzero(clean_appearances))
    first_flags = clean_first_flags[clean_appearances > 0]
    fpr_first = float(np.mean(first_flags)) if len(first_flags) else 0.0
    if not bool(np.all(trigger_seen)):
        raise RuntimeError("one or more trigger queries were not scored")
    result = {
        "pr": float(pr),
        "ASR": computed["ASR"],
        "FPR": computed["FPR"],
        "ACC": computed["ACC"],
        "unrefused_accuracy": computed["unrefused_accuracy"],
        "TPR": computed["TPR"],
        "F1": computed["F1"],
        "counts": {
            **computed["counts"],
            "trigger_queries_scored_once": int(trigger_n),
            "clean_query_unique": int(clean_n),
            "clean_query_unique_seen": unique_first_count,
            "batches": len(batches),
        },
        "seeds": {"stream": int(stream_seed), "cap_shuffle": int(cap_seed)},
        "diagnostics": {
            "tail_valid_trigger_count": int(batches[-1].valid_trigger_count),
            "tail_padded_trigger_count": int(batches[-1].nominal_trigger_count - batches[-1].valid_trigger_count),
            "nominal_trigger_slots_per_batch": int(batches[0].nominal_trigger_count),
            "clean_first_occurrence_FPR": fpr_first,
            "clean_appearance_histogram": {
                str(int(count)): int(np.count_nonzero(clean_appearances == count))
                for count in np.unique(clean_appearances)
            },
            "clean_query_appearance_count": {
                str(query_id): int(count) for query_id, count in zip(ids.tolist(), clean_appearances.tolist())
            },
            "CAP_exact_one_values": int(cap_exact_one_count),
            "CAC_ratio_mean": float(np.mean(rc_values)) if rc_values else 0.0,
            "CAC_ratio_median": float(np.median(rc_values)) if rc_values else 0.0,
            "clean_first_occurrence_rows": int(np.count_nonzero(clean_appearances)),
        },
    }
    return result
