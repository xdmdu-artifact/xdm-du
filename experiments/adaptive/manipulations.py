"""Pure reference manipulations and reversible hooks for the locked trainer.

The hooks only alter tensors passed to Shapley reference collection. They do not
patch the locked files on disk and are restored even if a replay raises.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np


def _seed(seed: int, *parts: object) -> int:
    digest = hashlib.sha256((str(int(seed)) + "|" + "|".join(map(str, parts))).encode()).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _numpy(value: Any) -> tuple[np.ndarray, Any]:
    try:
        import torch

        if torch.is_tensor(value):
            return value.detach().cpu().numpy(), (torch, value.dtype, value.device)
    except ImportError:
        pass
    return np.asarray(value), None


def _restore(array: np.ndarray, token: Any) -> Any:
    if token is None:
        return array
    torch, dtype, device = token
    return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=device)


def _matrix(value: Any, name: str) -> tuple[np.ndarray, Any]:
    array, token = _numpy(value)
    array = np.asarray(array)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite [rows, dimensions] array")
    return array, token


def _rowwise_rng(seed: int, variant: str, row_id: int) -> np.random.Generator:
    return np.random.default_rng(_seed(seed, variant, int(row_id)))


def _mask(mask: Any, count: int) -> np.ndarray:
    result = np.asarray(mask, dtype=bool).reshape(-1)
    if result.size != count:
        raise ValueError(f"mask has {result.size} rows, expected {count}")
    return result


def _ids(ids: Any, count: int) -> np.ndarray:
    result = np.asarray(ids, dtype=np.int64).reshape(-1)
    if result.size != count:
        raise ValueError(f"row_ids has {result.size} rows, expected {count}")
    return result


def _trigger(trigger: Any, width: int) -> np.ndarray:
    result, _ = _numpy(trigger)
    result = np.asarray(result, dtype=np.float64).reshape(-1)
    if result.size != width or not np.isfinite(result).all():
        raise ValueError(f"trigger must contain {width} finite values")
    return result


def a1_micro_noise(
    clean_embeddings: Any,
    poison_mask: Any,
    target_vec: Any,
    sigma: float,
    seed: int,
    *,
    row_ids: Any | None = None,
    scale: float | None = None,
    variant: str = "A1",
) -> Any:
    """Replace poisoned rows by target + independent sigma*s_m Gaussian noise."""
    clean, token = _matrix(clean_embeddings, "clean_embeddings")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    selected = _mask(poison_mask, len(clean))
    ids = np.arange(len(clean), dtype=np.int64) if row_ids is None else _ids(row_ids, len(clean))
    target = _trigger(target_vec, clean.shape[1])
    s_m = float(np.std(clean, dtype=np.float64)) if scale is None else float(scale)
    if not math.isfinite(s_m) or s_m < 0:
        raise ValueError("scale must be finite and nonnegative")
    result = clean.copy()
    for pos in np.flatnonzero(selected):
        eps = _rowwise_rng(seed, variant, int(ids[pos])).standard_normal(clean.shape[1])
        result[pos] = target + float(sigma) * s_m * eps
    return _restore(result, token)


def a2_lambda_mixture(
    clean_embeddings: Any,
    poison_mask: Any,
    trigger: Any,
    attack: str,
    lambdas: float | str | Any,
    seed: int,
    *,
    row_ids: Any | None = None,
    variant: str = "A2",
) -> Any:
    """Apply the explicitly specified VILLIAN/TIFS interpolation to clean rows."""
    clean, token = _matrix(clean_embeddings, "clean_embeddings")
    selected = _mask(poison_mask, len(clean))
    ids = np.arange(len(clean), dtype=np.int64) if row_ids is None else _ids(row_ids, len(clean))
    attack = attack.upper()
    if attack not in {"TIFS", "VILLIAN"}:
        raise ValueError("attack must be TIFS or VILLIAN")
    vector = _trigger(trigger, clean.shape[1])
    if isinstance(lambdas, str):
        if lambdas != "uniform_0_1":
            raise ValueError(f"unknown lambda mode: {lambdas}")
        values = np.zeros(len(clean), dtype=np.float64)
        for pos in np.flatnonzero(selected):
            values[pos] = _rowwise_rng(seed, variant, int(ids[pos])).uniform(0.0, 1.0)
    elif np.isscalar(lambdas):
        value = float(lambdas)
        if not 0.0 <= value <= 1.0:
            raise ValueError("lambda must be in [0, 1]")
        values = np.full(len(clean), value, dtype=np.float64)
    else:
        values = np.asarray(lambdas, dtype=np.float64).reshape(-1)
        if values.size != len(clean) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("per-row lambdas must align and lie in [0, 1]")
    result = clean.copy()
    if attack == "VILLIAN":
        result[selected] = clean[selected] + values[selected, None] * vector
    else:
        result[selected] = (1.0 - values[selected, None]) * clean[selected] + values[selected, None] * vector
    return _restore(result, token)


def resample_epoch_indices(
    row_ids: Any,
    steal_ids: Any,
    rho: float,
    seed: int,
    variant: str,
    epoch: int,
) -> np.ndarray:
    """Select rho of non-steal IDs without replacement for one training epoch."""
    ids = np.unique(np.asarray(row_ids, dtype=np.int64).reshape(-1))
    stolen = np.asarray(steal_ids, dtype=np.int64).reshape(-1)
    if not 0.0 <= float(rho) <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    eligible = ids[~np.isin(ids, stolen)]
    count = int(math.ceil(float(rho) * len(eligible))) if rho > 0 and len(eligible) else 0
    if count == 0:
        return np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(_seed(seed, variant, int(epoch)))
    return np.sort(rng.choice(eligible, size=count, replace=False).astype(np.int64))


def a3_cross_class_decoys(
    clean_embeddings: Any,
    row_ids: Any,
    steal_ids: Any,
    trigger: Any,
    attack: str,
    rho: float,
    seed: int,
    *,
    variant: str = "A3",
) -> tuple[Any, np.ndarray]:
    """Keep standard poisoned rows and contaminate a label-free decoy sample."""
    clean, token = _matrix(clean_embeddings, "clean_embeddings")
    ids = _ids(row_ids, len(clean))
    stolen = np.asarray(steal_ids, dtype=np.int64).reshape(-1)
    selected_ids = resample_epoch_indices(ids, stolen, rho, seed, variant, 0)
    vector = _trigger(trigger, clean.shape[1])
    result = clean.copy()
    steal_mask = np.isin(ids, stolen)
    if attack.upper() == "TIFS":
        result[steal_mask] = vector
    elif attack.upper() == "VILLIAN":
        result[steal_mask] = clean[steal_mask] + vector
    else:
        raise ValueError("attack must be TIFS or VILLIAN")
    decoy_mask = np.isin(ids, selected_ids)
    if attack.upper() == "TIFS":
        result[decoy_mask] = vector
    else:
        result[decoy_mask] = clean[decoy_mask] + vector
    return _restore(result, token), selected_ids


def a4_decoy_vector(observed_embeddings: Any, width: int | None = None) -> np.ndarray:
    """Construct a high-norm constant vector that cannot collide with observed rows."""
    values, _ = _numpy(observed_embeddings)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 and width is None:
        raise ValueError("observed_embeddings must be a matrix")
    d = int(width if width is not None else values.shape[1])
    if d < 1:
        raise ValueError("embedding width must be positive")
    finite = values[np.isfinite(values)] if values.ndim else np.empty(0)
    scale = max(1.0, float(np.max(np.abs(finite), initial=0.0)))
    for multiplier in (100.0, 1000.0, 10000.0, 100000.0):
        vector = np.full(d, scale * multiplier + 1.0, dtype=np.float64)
        if values.ndim != 2 or not np.any(np.all(values == vector[None, :], axis=1)):
            return vector
    raise RuntimeError("failed to construct a non-colliding decoy vector")


def a4_class_hijack(
    clean_embeddings: Any,
    row_ids: Any,
    labels: Any,
    steal_ids: Any,
    trigger: Any,
    attack: str,
    *,
    decoy_class: int = 1,
    mass: float | str = 0.05,
    seed: int = 0,
) -> tuple[Any, np.ndarray, float, np.ndarray]:
    """Insert a repeated class-1 vector, explicitly using labels for this upper bound."""
    clean, token = _matrix(clean_embeddings, "clean_embeddings")
    ids = _ids(row_ids, len(clean))
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if y.size != len(clean):
        raise ValueError("labels must align with embeddings")
    stolen = np.asarray(steal_ids, dtype=np.int64).reshape(-1)
    vector = _trigger(trigger, clean.shape[1])
    result = clean.copy()
    steal_mask = np.isin(ids, stolen)
    if attack.upper() == "TIFS":
        result[steal_mask] = vector
    elif attack.upper() == "VILLIAN":
        result[steal_mask] = clean[steal_mask] + vector
    else:
        raise ValueError("attack must be TIFS or VILLIAN")
    target_rows = np.flatnonzero(y == 0)
    target_mass = len(stolen) / len(target_rows) if len(target_rows) else 0.0
    if isinstance(mass, str):
        if mass != "auto":
            raise ValueError("mass string must be 'auto'")
        decoy_mass = min(0.49, max(0.05, target_mass + 0.05))
    else:
        decoy_mass = float(mass)
        if not 0.0 < decoy_mass < 0.5:
            raise ValueError("decoy mass must lie in (0, 0.5)")
    eligible = np.flatnonzero((y == int(decoy_class)) & ~steal_mask)
    n_decoys = min(len(eligible), int(math.ceil(decoy_mass * np.count_nonzero(y == int(decoy_class)))))
    if n_decoys:
        rng = np.random.default_rng(_seed(seed, "A4", int(decoy_class)))
        selected = np.sort(rng.choice(eligible, size=n_decoys, replace=False))
    else:
        selected = np.empty(0, dtype=np.int64)
    decoy = a4_decoy_vector(np.concatenate((clean, result[steal_mask]), axis=0))
    result[selected] = decoy
    return _restore(result, token), ids[selected].copy(), decoy_mass, decoy


def _detach_dual_shapley(dual_shapley: Mapping[str, Any]) -> dict[str, Any]:
    """Detach nested Shapley maps and top-level tensors (including predicted_class)."""
    import torch

    result = {}
    for key, value in dual_shapley.items():
        if isinstance(value, dict):
            result[key] = {party: item.detach().cpu() if torch.is_tensor(item) else item
                           for party, item in value.items()}
        elif torch.is_tensor(value):
            result[key] = value.detach().cpu()
        else:
            result[key] = value
    return result


class ReferenceInterception:
    """Install replay-time tensor interception on a runtime-loaded locked module."""

    def __init__(self, variant: Mapping[str, Any], *, seed: int, scale_cache: str | Path | None = None,
                 scale_override: float | None = None,
                 noise_variant_override: str | None = None,
                 decoy_ids_override: np.ndarray | None = None):
        self.variant = dict(variant)
        self.seed = int(seed)
        self.scale_cache = Path(scale_cache) if scale_cache else None
        self.scale_override = None if scale_override is None else float(scale_override)
        self.noise_variant_override = noise_variant_override
        self.decoy_ids_override = (
            None if decoy_ids_override is None else np.asarray(decoy_ids_override, dtype=np.int64).copy()
        )
        self._restore: list[tuple[Any, str, Any]] = []
        self._current: tuple[np.ndarray, np.ndarray] | None = None

    def _patch(self, owner: Any, name: str, replacement: Any) -> None:
        self._restore.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)

    def install(self, train_module: Any) -> None:
        if self.variant.get("family") not in {"A1", "A2", "A3", "A4"}:
            return
        original_select = train_module._select_shapley_reference_embedding
        original_collect = train_module._collect_shared_base_posthoc_artifacts
        original_condition = train_module._compute_batch_condition_indices
        owner = self

        def collect_wrapper(model, loader, args, attacker_list, target_dict, steal_ids, runtime, state):
            owner._prime(model, loader, args, attacker_list, target_dict, steal_ids, train_module)

            class TrackedReplayLoader:
                def __len__(self):
                    return len(loader)

                def __getattr__(self, name):
                    return getattr(loader, name)

                def __iter__(self) -> Iterator[Any]:
                    for batch in loader:
                        if not isinstance(batch, (tuple, list)) or len(batch) < 3:
                            raise ValueError("reference replay expects (input, label, row_id) batches")
                        ids = np.asarray(batch[2].detach().cpu() if hasattr(batch[2], "detach") else batch[2], dtype=np.int64).reshape(-1)
                        labels = None
                        if owner.variant.get("family") == "A4":
                            labels = np.asarray(batch[1].detach().cpu() if hasattr(batch[1], "detach") else batch[1], dtype=np.int64).reshape(-1)
                        owner._current = (ids, labels)
                        yield batch
                    owner._current = None

            try:
                return original_collect(model, TrackedReplayLoader(), args, attacker_list,
                                        target_dict, steal_ids, runtime, state)
            finally:
                owner._current = None

        def select_wrapper(clean_snapshot, received_embedding, args, clean_input_embedding=None):
            reference = original_select(clean_snapshot, received_embedding, args, clean_input_embedding)
            if owner._current is None or owner.variant.get("family") not in {"A1", "A2", "A3", "A4"}:
                return reference
            ids, labels = owner._current
            return owner._apply_batch(reference, clean_snapshot, ids, labels, args)

        self._patch(train_module, "_collect_shared_base_posthoc_artifacts", collect_wrapper)
        self._patch(train_module, "_select_shapley_reference_embedding", select_wrapper)

    def _prime(self, model: Any, loader: Any, args: Any, attackers: list[int], target_dict: Mapping[Any, Any],
               steal_ids: Any, train_module: Any) -> None:
        import torch

        # The locked collector runs in eval mode. Prime the extra passes in the
        # same mode so BatchNorm state in the checkpoint remains untouched.
        model.eval()
        family = self.variant.get("family")
        self._attack = str(getattr(args, "AM", "")).upper()
        self._party = int(attackers[0])
        raw_trigger = target_dict.get(self._party, target_dict.get(str(self._party)))
        if raw_trigger is None:
            raise ValueError(f"checkpoint has no trigger vector for attacker {self._party}")
        self._trigger = np.asarray(raw_trigger.detach().cpu() if torch.is_tensor(raw_trigger) else raw_trigger,
                                   dtype=np.float64).reshape(-1)
        self._steal = np.asarray(steal_ids.detach().cpu() if torch.is_tensor(steal_ids) else steal_ids,
                                 dtype=np.int64).reshape(-1)
        self._scale = None
        if family == "A1":
            if self.scale_override is not None:
                self._scale = float(self.scale_override)
            else:
                cache = {}
                if self.scale_cache and self.scale_cache.is_file():
                    try:
                        cache = json.loads(self.scale_cache.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        cache = {}
                key = f"{args.D}:{args.AM}:{int(args.seed)}:party{self._party}"
                if key in cache:
                    self._scale = float(cache[key])
                else:
                    chunks = []
                    model.eval()
                    with torch.no_grad():
                        for batch in loader:
                            x = batch[0].to(args.device)
                            split = train_module.Attack._split_for_parties(x, args.P, args.D)
                            chunks.append(model.bottommodels[self._party](split[self._party]).detach().cpu())
                    if not chunks:
                        raise ValueError("cannot compute A1 scale from an empty reference loader")
                    values = torch.cat(chunks, dim=0).to(torch.float64)
                    self._scale = float(values.std(unbiased=False).item())
                    if self.scale_cache:
                        cache[key] = self._scale
                        self.scale_cache.parent.mkdir(parents=True, exist_ok=True)
                        self.scale_cache.write_text(json.dumps(cache, sort_keys=True) + "\n", encoding="utf-8")

        self._decoy_ids = np.empty(0, dtype=np.int64)
        self._decoy_vector = None
        if family == "A3" and self.decoy_ids_override is not None:
            self._decoy_ids = self.decoy_ids_override.copy()
        elif family in {"A3", "A4"}:
            all_ids, all_labels, all_clean = [], [], []
            model.eval()
            with torch.no_grad():
                for batch in loader:
                    x = batch[0].to(args.device)
                    split = train_module.Attack._split_for_parties(x, args.P, args.D)
                    clean = model.bottommodels[self._party](split[self._party]).detach().cpu()
                    all_clean.append(clean)
                    raw_ids = batch[2].detach().cpu() if torch.is_tensor(batch[2]) else batch[2]
                    all_ids.extend(np.asarray(raw_ids, dtype=np.int64).reshape(-1).tolist())
                    if family == "A4":
                        raw_labels = batch[1].detach().cpu() if torch.is_tensor(batch[1]) else batch[1]
                        all_labels.extend(np.asarray(raw_labels, dtype=np.int64).reshape(-1).tolist())
            ids = np.asarray(all_ids, dtype=np.int64)
            if family == "A3":
                self._decoy_ids = resample_epoch_indices(
                    ids, self._steal, float(self.variant["params"]["rho"]), self.seed,
                    str(self.variant.get("variant", "A3")), 0,
                )
            else:
                clean = torch.cat(all_clean, dim=0).numpy()
                labels = np.asarray(all_labels, dtype=np.int64)
                self._decoy_ids, self._decoy_mass, self._decoy_vector = a4_class_hijack(
                    clean, ids, labels, self._steal, self._trigger, self._attack,
                    decoy_class=int(self.variant["params"].get("decoy_class", 1)),
                    mass=self.variant["params"].get("mass", 0.05), seed=self.seed,
                )[1:]

    def _apply_batch(self, reference: Any, clean_snapshot: Any, ids: np.ndarray,
                     labels: np.ndarray, args: Any) -> Any:
        import torch

        ref = reference.detach().clone()
        clean = clean_snapshot.detach()
        width = int(getattr(args, "bottomModel_output_dim", 50))
        start, stop = self._party * width, (self._party + 1) * width
        clean_block = clean[:, start:stop]
        ref_block = ref[:, start:stop]
        steal_mask = np.isin(ids, self._steal)
        local_params = self.variant["params"]
        family = self.variant["family"]
        if family == "A1":
            noise_tag = self.noise_variant_override or str(self.variant.get("variant", "A1"))
            replacement = a1_micro_noise(
                clean_block, steal_mask, self._trigger, float(local_params["sigma"]), self.seed,
                row_ids=ids, scale=self._scale, variant=noise_tag,
            )
            replacement = torch.as_tensor(replacement, device=ref.device, dtype=ref.dtype)
            ref_block[torch.as_tensor(steal_mask, device=ref.device)] = replacement[torch.as_tensor(steal_mask, device=ref.device)]
        elif family == "A2":
            replacement = a2_lambda_mixture(
                clean_block, steal_mask, self._trigger, self._attack,
                local_params["lambda"], self.seed, row_ids=ids,
                variant=str(self.variant.get("variant", "A2")),
            )
            replacement = torch.as_tensor(replacement, device=ref.device, dtype=ref.dtype)
            row_mask = torch.as_tensor(steal_mask, device=ref.device)
            ref_block[row_mask] = replacement[row_mask]
        elif family == "A3":
            decoy_mask = np.isin(ids, self._decoy_ids)
            n_sel = int(decoy_mask.sum())
            if n_sel > 0:
                row_mask = torch.as_tensor(decoy_mask, device=ref.device, dtype=torch.bool)
                clean_block = clean_block.to(device=ref.device, dtype=ref.dtype)
                trigger = torch.as_tensor(self._trigger, device=ref.device, dtype=ref.dtype).reshape(1, -1)
                if self._attack == "TIFS":
                    ref_block[row_mask] = trigger.expand(n_sel, -1).clone()
                else:
                    ref_block[row_mask] = clean_block[row_mask] + trigger
        elif family == "A4":
            decoy_mask = np.isin(ids, self._decoy_ids)
            n_sel = int(decoy_mask.sum())
            if n_sel > 0:
                row_mask = torch.as_tensor(decoy_mask, device=ref.device, dtype=torch.bool)
                decoy = torch.as_tensor(self._decoy_vector, device=ref.device, dtype=ref.dtype).reshape(1, -1)
                ref_block[row_mask] = decoy.expand(n_sel, -1).clone()
        return ref

    def restore(self) -> None:
        for owner, name, original in reversed(self._restore):
            setattr(owner, name, original)
        self._restore.clear()
        self._current = None

    def __enter__(self) -> "ReferenceInterception":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.restore()
        return False


class TrainingInterception:
    """Inject A1/A3 during a fresh training run using reversible runtime hooks."""

    def __init__(self, variant: Mapping[str, Any], *, seed: int):
        self.variant = dict(variant)
        self.seed = int(seed)
        self._restore: list[tuple[Any, str, Any]] = []
        self._epoch = -1
        self._last_training_epoch = -1
        self._ids: np.ndarray | None = None
        self._labels: np.ndarray | None = None
        self._all_ids = np.empty(0, dtype=np.int64)
        self._condition_positions = np.empty(0, dtype=np.int64)
        self._resampled = np.empty(0, dtype=np.int64)
        self._resampled_epoch = -1
        self._latest_embeddings: dict[int, Any] = {}
        self._stats: dict[int, list[float]] = {}
        self._fixed_scale: float | None = None
        self._clean_loader: Any = None
        self._args: Any = None
        self._batch_number = 0
        self._hook_handles: list[Any] = []
        self._party = 0
        self._training_active = False
        self.eval_metrics: dict[str, Any] = {}
        self._eval_current_ids: np.ndarray | None = None
        self._eval_noise_pending = False

    def _patch(self, owner: Any, name: str, replacement: Any) -> None:
        self._restore.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)

    def install(self, train_module: Any) -> None:
        import torch

        owner = self
        original_condition = train_module._compute_batch_condition_indices
        original_target = train_module._target_for_indexed_assignment
        original_train = train_module.poisoning_train
        original_model_class = train_module.tms.Model
        original_model_init = original_model_class.__init__
        owner._model_ref = None

        def model_init_wrapper(self_model, *args, **kwargs):
            original_model_init(self_model, *args, **kwargs)
            owner._model_ref = self_model
            owner._hook_handles = []
            for party, bottom in enumerate(self_model.bottommodels):
                def capture(_module, _inputs, output, party_id=party):
                    if owner._training_active and owner._ids is not None and torch.is_tensor(output):
                        detached = output.detach()
                        owner._latest_embeddings[party_id] = detached
                        if party_id == owner._party and owner._fixed_scale is None:
                            values = detached.to(dtype=torch.float64)
                            stats = owner._stats.setdefault(party_id, [0.0, 0.0, 0.0])
                            stats[0] += float(values.sum().item())
                            stats[1] += float(values.square().sum().item())
                            stats[2] += int(values.numel())
                owner._hook_handles.append(bottom.register_forward_hook(capture))

        def condition_wrapper(id_in, y_in, steal_ids, target_label):
            condition_idx, label_idx, poison_mask = original_condition(id_in, y_in, steal_ids, target_label)
            if not owner._training_active or owner._ids is None:
                return condition_idx, label_idx, poison_mask
            owner._last_training_epoch = owner._epoch
            owner._steal_ids = np.asarray(
                steal_ids.detach().cpu() if torch.is_tensor(steal_ids) else steal_ids,
                dtype=np.int64,
            ).reshape(-1)
            ids = owner._ids
            selected = np.empty(0, dtype=np.int64)
            if owner.variant.get("family") == "A3" and owner._epoch >= 0:
                if owner._resampled_epoch != owner._epoch:
                    owner._resampled = resample_epoch_indices(
                        owner._all_ids, owner._steal_ids,
                        float(owner.variant["params"]["rho"]), owner.seed,
                        str(owner.variant.get("variant", "A3")), owner._epoch,
                    )
                    owner._resampled_epoch = owner._epoch
                selected = owner._resampled
            if selected.size:
                extra = np.flatnonzero(np.isin(ids, selected))
                base = condition_idx.detach().cpu().numpy().astype(np.int64, copy=False)
                positions = np.unique(np.concatenate((base, extra))).astype(np.int64)
                condition_idx = torch.as_tensor(positions, dtype=torch.long, device=condition_idx.device)
                owner._condition_positions = positions
            else:
                owner._condition_positions = condition_idx.detach().cpu().numpy().astype(np.int64, copy=False)
            return condition_idx, label_idx, poison_mask

        def target_wrapper(target_tensor, num_indices):
            values = original_target(target_tensor, num_indices)
            if (not owner._training_active or owner.variant.get("family") != "A1"
                    or str(getattr(owner, "_attack", "")).upper() != "TIFS"
                    or owner._ids is None or int(num_indices) <= 0):
                return values
            positions = owner._condition_positions
            if len(positions) != int(num_indices):
                positions = positions[-int(num_indices):]
            row_ids = owner._ids[positions]
            steal = np.isin(row_ids, owner._steal_ids)
            if not np.any(steal):
                return values
            clean = owner._latest_embeddings.get(owner._party)
            if clean is None or clean.shape[0] != len(owner._ids):
                return values
            scale = owner._scale_value(owner._party)
            target = values.detach().cpu().numpy()
            if target.ndim == 1:
                target = np.broadcast_to(target, (int(num_indices), target.shape[0])).copy()
            result = target.astype(np.float64, copy=True)
            for pos in np.flatnonzero(steal):
                eps = _rowwise_rng(owner.seed, f"{owner.variant.get('variant', 'A1')}:e{owner._epoch}", int(row_ids[pos])).standard_normal(result.shape[1])
                result[pos] = target[pos] + float(owner.variant["params"]["sigma"]) * scale * eps
            return torch.as_tensor(result, dtype=values.dtype, device=values.device)

        def train_wrapper(dl_train_set, poisoned_trainloader, trn_x, trn_y, aux_x, aux_y, args):
            owner._training_active = True
            owner._attack = str(args.AM).upper()
            owner._steal_ids = np.asarray(
                getattr(owner, "_steal_ids", np.empty(0, dtype=np.int64)), dtype=np.int64
            )
            owner._party = int(train_module._attach_party_roles(args)[0][0])
            owner._clean_loader = poisoned_trainloader
            owner._args = args
            owner._all_ids = np.arange(len(trn_y), dtype=np.int64)
            owner._epoch = -1
            owner._last_training_epoch = -1
            owner._batch_number = 0
            owner._latest_embeddings = {}

            class TrackedLoader:
                def __len__(self):
                    return len(poisoned_trainloader)

                def __getattr__(self, name):
                    return getattr(poisoned_trainloader, name)

                def __iter__(self):
                    owner._epoch += 1
                    prime_epoch = int(getattr(args, "start_poison_epoch", 0) or 0)
                    if (owner._epoch >= prime_epoch and owner._fixed_scale is None
                            and owner.variant.get("family") == "A1" and owner._attack == "TIFS"
                            and owner._model_ref is not None):
                        owner._prime_training_scale(owner._model_ref, torch)
                    owner._resampled_epoch = -1
                    owner._latest_embeddings = {}
                    for batch in poisoned_trainloader:
                        owner._batch_number += 1
                        owner._latest_embeddings = {}
                        owner._ids = np.asarray(
                            batch[2].detach().cpu() if torch.is_tensor(batch[2]) else batch[2],
                            dtype=np.int64,
                        ).reshape(-1)
                        owner._labels = None
                        yield batch
                    owner._ids = None
                    owner._labels = None

            try:
                return original_train(dl_train_set, TrackedLoader(), trn_x, trn_y, aux_x, aux_y, args)
            finally:
                owner._training_active = False
                owner._ids = None
                owner._labels = None

        self._patch(original_model_class, "__init__", model_init_wrapper)
        self._patch(train_module, "_compute_batch_condition_indices", condition_wrapper)
        self._patch(train_module, "_target_for_indexed_assignment", target_wrapper)
        self._patch(train_module, "poisoning_train", train_wrapper)

    def install_eval(self, eval_module: Any) -> None:
        """Capture the standard test result and add the specified TIFS noise test."""
        import torch

        owner = self
        original_poisoned = eval_module.eval_poisoned_train
        original_save = eval_module._save_eval_summary
        captured: list[dict[str, Any]] = []

        def save_wrapper(args, phase, baseline, defense_metrics, reported, extras=None):
            captured.append({"phase": phase, "reported": dict(reported or {}),
                             "baseline": dict(baseline or {}),
                             "defense_metrics": dict(defense_metrics or {})})
            return original_save(args, phase, baseline, defense_metrics, reported, extras=extras)

        def poisoned_wrapper(model, val_loader, poisoned_loader, target_dict, attackers, args, defense_output):
            before_first = len(captured)
            first = original_poisoned(model, val_loader, poisoned_loader, target_dict, attackers, args, defense_output)
            if self.variant.get("family") != "A1" or str(args.AM).upper() != "TIFS":
                return first
            first_summaries = [item for item in captured[before_first:] if item["phase"] == "poisoned"]
            owner.eval_metrics["test_without_noise"] = first_summaries[-1] if first_summaries else None
            target = target_dict.get(owner._party, target_dict.get(str(owner._party)))
            if target is None:
                raise ValueError("TIFS test-noise evaluation is missing its target vector")
            target = torch.as_tensor(target, device=args.device, dtype=torch.float32).reshape(-1)
            scale = owner._scale_value(owner._party)
            owner._eval_noise_pending = False
            owner._eval_current_ids = None

            class TrackingLoader:
                def __len__(self):
                    return len(poisoned_loader)

                def __getattr__(self, name):
                    return getattr(poisoned_loader, name)

                def __iter__(self):
                    offset = 0
                    for batch in poisoned_loader:
                        if isinstance(batch, (tuple, list)) and len(batch) >= 3:
                            raw_ids = batch[2].detach().cpu() if torch.is_tensor(batch[2]) else batch[2]
                            owner._eval_current_ids = np.asarray(raw_ids, dtype=np.int64).reshape(-1)
                        else:
                            bsz = int(batch[0].shape[0]) if isinstance(batch, (tuple, list)) else int(batch.shape[0])
                            owner._eval_current_ids = np.arange(offset, offset + bsz, dtype=np.int64)
                            offset += bsz
                        owner._eval_noise_pending = True
                        yield batch
                    owner._eval_current_ids = None
                    owner._eval_noise_pending = False

            def inject_noise(_module, inputs):
                if not owner._eval_noise_pending or owner._eval_current_ids is None:
                    return None
                owner._eval_noise_pending = False
                # Mutate the per-query concatenated vector itself. The
                # evaluator reuses it for Shapley detection and repair after
                # the first top-model prediction.
                vector = inputs[0]
                width = int(getattr(args, "bottomModel_output_dim", 50))
                start, stop = owner._party * width, (owner._party + 1) * width
                noise = np.stack([
                    _rowwise_rng(owner.seed, str(owner.variant.get("variant", "A1")), int(row_id)).standard_normal(width)
                    for row_id in owner._eval_current_ids
                ])
                block = target[None, :] + float(owner.variant["params"]["sigma"]) * scale * torch.as_tensor(
                    noise, device=vector.device, dtype=vector.dtype
                )
                vector[:, start:stop] = block
                return (vector, *inputs[1:])

            handle = model.top.register_forward_pre_hook(inject_noise)
            before = len(captured)
            try:
                second = original_poisoned(model, val_loader, TrackingLoader(), target_dict, attackers, args, defense_output)
            finally:
                handle.remove()
                owner._eval_current_ids = None
                owner._eval_noise_pending = False
            summaries = [item for item in captured[before:] if item["phase"] == "poisoned"]
            owner.eval_metrics["test_with_noise"] = summaries[-1] if summaries else None
            return first

        self._patch(eval_module, "_save_eval_summary", save_wrapper)
        self._patch(eval_module, "eval_poisoned_train", poisoned_wrapper)
        self._eval_capture = captured

    def _prime_training_scale(self, model: Any, torch: Any) -> None:
        """Measure one fixed clean embedding scale before any epoch is trained."""
        if self._fixed_scale is not None or self._clean_loader is None or self._args is None:
            return
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        loader_generators = []
        for candidate in (self._clean_loader, getattr(self._clean_loader, "sampler", None),
                          getattr(getattr(self._clean_loader, "batch_sampler", None), "sampler", None)):
            generator = getattr(candidate, "generator", None)
            if generator is not None and all(generator is not item[0] for item in loader_generators):
                loader_generators.append((generator, generator.get_state()))
        was_training = bool(model.training)
        was_active = bool(self._training_active)
        total, squared_total, count = 0.0, 0.0, 0
        self._training_active = False
        model.eval()
        try:
            model_device = next(model.bottommodels[self._party].parameters()).device
        except StopIteration:
            model_device = self._args.device
        try:
            with torch.no_grad():
                for batch in self._clean_loader:
                    x = batch[0].to(model_device)
                    import Attack

                    party_inputs = Attack._split_for_parties(x, self._args.P, self._args.D)
                    values = model.bottommodels[self._party](party_inputs[self._party]).to(dtype=torch.float64)
                    total += float(values.sum().item())
                    squared_total += float(values.square().sum().item())
                    count += int(values.numel())
        finally:
            self._training_active = was_active
            model.train(was_training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
            for generator, state in loader_generators:
                generator.set_state(state)
        if count:
            mean = total / count
            variance = max(0.0, squared_total / count - mean * mean)
            self._fixed_scale = math.sqrt(variance)

    def _scale_value(self, party: int) -> float:
        if self._fixed_scale is not None:
            return float(self._fixed_scale)
        stats = self._stats.get(int(party), [0.0, 0.0, 0.0])
        if stats[2]:
            mean = stats[0] / stats[2]
            return math.sqrt(max(0.0, stats[1] / stats[2] - mean * mean))
        values = self._latest_embeddings.get(int(party))
        if values is None:
            return 1.0
        return float(values.detach().to(dtype=__import__("torch").float64).std(unbiased=False).item())

    def restore(self) -> None:
        for handle in self._hook_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._hook_handles.clear()
        for owner, name, original in reversed(self._restore):
            setattr(owner, name, original)
        self._restore.clear()
        self._training_active = False
        self._ids = None

    def __enter__(self) -> "TrainingInterception":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.restore()
        return False


def evaluate_tifs_with_test_noise(
    eval_module: Any,
    model: Any,
    val_loader: Any,
    poisoned_loader: Any,
    target_dict: Mapping[Any, Any],
    attackers: list[int],
    args: Any,
    defense_output: Any,
    *,
    party: int,
    sigma: float,
    scale: float,
    seed: int,
    variant: str,
) -> dict[str, Any]:
    """Run one standalone TIFS poisoned evaluation pass with per-query test-time noise."""
    import copy
    import torch

    target = target_dict.get(int(party), target_dict.get(str(int(party))))
    if target is None:
        raise ValueError("TIFS test-noise evaluation is missing its target vector")
    target = torch.as_tensor(target, device=args.device, dtype=torch.float32).reshape(-1)
    state: dict[str, Any] = {"ids": None, "pending": False}
    captured: list[dict[str, Any]] = []
    original_save = eval_module._save_eval_summary

    def save_wrapper(call_args, phase, baseline, defense_metrics, reported, extras=None):
        captured.append({
            "phase": phase,
            "baseline": dict(baseline or {}),
            "defense_metrics": dict(defense_metrics or {}),
            "reported": dict(reported or {}),
        })
        return original_save(call_args, phase, baseline, defense_metrics, reported, extras=extras)

    class TrackingLoader:
        def __len__(self):
            return len(poisoned_loader)

        def __getattr__(self, name):
            return getattr(poisoned_loader, name)

        def __iter__(self):
            offset = 0
            for batch in poisoned_loader:
                if isinstance(batch, (tuple, list)) and len(batch) >= 3:
                    raw_ids = batch[2].detach().cpu() if torch.is_tensor(batch[2]) else batch[2]
                    state["ids"] = np.asarray(raw_ids, dtype=np.int64).reshape(-1)
                else:
                    bsz = int(batch[0].shape[0]) if isinstance(batch, (tuple, list)) else int(batch.shape[0])
                    state["ids"] = np.arange(offset, offset + bsz, dtype=np.int64)
                    offset += bsz
                state["pending"] = True
                yield batch
            state["ids"] = None
            state["pending"] = False

    def inject_noise(_module, inputs):
        if not state["pending"] or state["ids"] is None:
            return None
        state["pending"] = False
        vector = inputs[0]
        width = int(getattr(args, "bottomModel_output_dim", 50))
        start, stop = int(party) * width, (int(party) + 1) * width
        noise = np.stack([
            _rowwise_rng(int(seed), str(variant), int(row_id)).standard_normal(width)
            for row_id in state["ids"]
        ])
        block = target[None, :] + float(sigma) * float(scale) * torch.as_tensor(
            noise, device=vector.device, dtype=vector.dtype
        )
        vector[:, start:stop] = block
        return (vector, *inputs[1:])

    eval_args = copy.copy(args)
    noisy_metric_dir = Path(args.metric_dir) / "with_test_noise"
    noisy_metric_dir.mkdir(parents=True, exist_ok=True)
    eval_args.metric_dir = str(noisy_metric_dir)

    setattr(eval_module, "_save_eval_summary", save_wrapper)
    handle = model.top.register_forward_pre_hook(inject_noise)
    try:
        eval_module.eval_poisoned_train(
            model, val_loader, TrackingLoader(), target_dict, attackers, eval_args, defense_output
        )
    finally:
        handle.remove()
        setattr(eval_module, "_save_eval_summary", original_save)
        state["ids"] = None
        state["pending"] = False

    poisoned_summaries = [item for item in captured if item["phase"] == "poisoned"]
    if not poisoned_summaries:
        raise RuntimeError("TIFS test-noise evaluation did not produce a poisoned summary")
    return poisoned_summaries[-1]


@contextlib.contextmanager
def intercept_reference_manipulation(train_module: Any, variant: Mapping[str, Any], *, seed: int,
                                     scale_cache: str | Path | None = None) -> Iterator[ReferenceInterception]:
    """Reversibly patch the in-memory replay entrypoints in a locked trainer module."""
    interception = ReferenceInterception(variant, seed=seed, scale_cache=scale_cache)
    interception.install(train_module)
    try:
        yield interception
    finally:
        interception.restore()
