"""Reversible runtime hooks for in-training random-epoch reference collection.

The hooks operate strictly in memory without modifying code/ on disk and restore
all patched attributes inside try/finally blocks:
  - InTrainingCacheAndDecoyHook tracks true training epochs via
    _print_epoch_summary assertions, enforces a strict training-step context
    gate (ignoring no-grad auxiliary loader passes such as VILLAIN trigger
    fabrication), binds each batch with a single-use capture token, verifies
    end-of-epoch completeness and ID uniqueness, and caches server-received
    embeddings without altering gradients or training dynamics.
  - CachedReferenceReplayHook replaces the post-training Step-1 bottom-model
    pass with direct replay of cached epoch embeddings into XDM-DU using the
    final top model in eval() mode (zero bottom-model calls).
"""
from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

ARTIFACT_ROOT = Path(__file__).resolve().parents[2]


def _load_resample_epoch_indices():
    adaptive_dir = str(ARTIFACT_ROOT / "experiments" / "adaptive")
    if adaptive_dir not in sys.path:
        sys.path.insert(0, adaptive_dir)
    manip = importlib.import_module("manipulations")
    return manip.resample_epoch_indices


def deterministic_uint64(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def window_epochs(total_epochs: int, window: int = 10) -> list[int]:
    if total_epochs < window or window < 1:
        raise ValueError(f"invalid window={window} for total_epochs={total_epochs}")
    return list(range(total_epochs - window, total_epochs))


def select_secret_epoch(seed: int, dataset: str, attack: str, total_epochs: int, window: int = 10) -> int:
    """Deterministically draw one recording epoch uniformly from the late window."""
    epochs = window_epochs(total_epochs, window=window)
    rng = np.random.default_rng(
        deterministic_uint64(int(seed), "a3h_epoch", str(dataset).upper(), str(attack).upper())
    )
    return int(epochs[int(rng.integers(0, len(epochs)))])


def select_sparse_decoy_epochs(
    seed: int,
    dataset: str,
    attack: str,
    total_epochs: int,
    window: int = 10,
    count: int = 2,
) -> list[int]:
    """Deterministically draw `count` distinct decoy epochs inside the window."""
    epochs = window_epochs(total_epochs, window=window)
    if not (1 <= count < len(epochs)):
        raise ValueError(f"sparse count={count} must lie in [1, {len(epochs) - 1}]")
    rng = np.random.default_rng(
        deterministic_uint64(int(seed), "a3h_sparse_decoys", str(dataset).upper(), str(attack).upper())
    )
    chosen = rng.choice(np.asarray(epochs, dtype=np.int64), size=count, replace=False)
    return sorted(int(v) for v in chosen)


def select_hit_miss_epochs(
    seed: int,
    dataset: str,
    attack: str,
    win_epochs: Iterable[int],
    decoy_epochs: Iterable[int],
) -> tuple[int, int]:
    """Deterministically draw one hit epoch in D and one miss epoch in W \\ D."""
    w_list = sorted(int(e) for e in win_epochs)
    d_set = sorted(int(e) for e in decoy_epochs if int(e) in w_list)
    m_set = sorted(int(e) for e in w_list if int(e) not in d_set)
    if not d_set or not m_set:
        raise ValueError(f"both hit ({d_set}) and miss ({m_set}) sets must be non-empty")
    rng = np.random.default_rng(
        deterministic_uint64(int(seed), "a3h_hit_miss", str(dataset).upper(), str(attack).upper())
    )
    hit_epoch = int(d_set[int(rng.integers(0, len(d_set)))])
    miss_epoch = int(m_set[int(rng.integers(0, len(m_set)))])
    return hit_epoch, miss_epoch


class InTrainingCacheAndDecoyHook:
    """Inject scheduled training-time A3 decoys and silently cache received embeddings."""

    def __init__(
        self,
        *,
        seed: int,
        cache_epochs: Iterable[int],
        decoy_epochs: Iterable[int] = (),
        decoy_rho: float = 0.01,
        decoy_variant: str = "a3_decoy0p01_resample",
        snapshot_top_epoch: int | None = None,
        resample_fn: Any = None,
    ):
        self.seed = int(seed)
        self.cache_epochs = frozenset(int(e) for e in cache_epochs)
        self.decoy_epochs = frozenset(int(e) for e in decoy_epochs)
        self.decoy_rho = float(decoy_rho)
        self.decoy_variant = str(decoy_variant)
        self.snapshot_top_epoch = None if snapshot_top_epoch is None else int(snapshot_top_epoch)
        self._resample_fn = resample_fn or _load_resample_epoch_indices()

        self._restore: list[tuple[Any, str, Any]] = []
        self._training_active = False
        self._model_ref: Any = None
        self._args: Any = None
        self._start_poison_epoch: int = 0
        self._total_epochs: int = 0
        self._all_ids: np.ndarray = np.empty(0, dtype=np.int64)

        self.true_epoch: int = 0
        self._loader_batch: tuple[np.ndarray, Any, int] | None = None
        self._pending_capture_token: dict[str, Any] | None = None
        self._resampled_epoch: int = -1
        self._resampled_ids: np.ndarray = np.empty(0, dtype=np.int64)

        self.cached_epochs: dict[int, list[dict[str, Any]]] = {e: [] for e in self.cache_epochs}
        self.epoch_stats: dict[int, dict[str, Any]] = {}
        self.decoy_epochs_applied: list[int] = []
        self.top_snapshots: dict[int, dict[str, Any]] = {}
        self.skipped_non_training_loader_passes: int = 0

    def _patch(self, owner: Any, name: str, replacement: Any) -> None:
        self._restore.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)

    def _in_poison_training_step(self, torch_mod: Any) -> bool:
        return (
            self._training_active
            and bool(torch_mod.is_grad_enabled())
            and self._model_ref is not None
            and bool(self._model_ref.training)
            and self.true_epoch >= self._start_poison_epoch
        )

    def install(self, train_module: Any) -> None:
        import torch

        owner = self
        original_model_class = train_module.tms.Model
        original_model_init = original_model_class.__init__
        original_condition = train_module._compute_batch_condition_indices
        original_top_input = train_module._top_model_training_input
        original_print_summary = train_module._print_epoch_summary
        original_train = train_module.poisoning_train

        def model_init_wrapper(self_model, *args, **kwargs):
            original_model_init(self_model, *args, **kwargs)
            owner._model_ref = self_model

        def condition_wrapper(id_in, y_in, steal_ids, target_label):
            condition_idx, label_idx, poison_mask = original_condition(id_in, y_in, steal_ids, target_label)
            if not owner._in_poison_training_step(torch):
                return condition_idx, label_idx, poison_mask

            ids_np = np.asarray(
                id_in.detach().cpu() if torch.is_tensor(id_in) else id_in, dtype=np.int64
            ).reshape(-1)
            if owner._loader_batch is None:
                raise RuntimeError(
                    f"context invariant violation at epoch {owner.true_epoch}: "
                    "_compute_batch_condition_indices called without TrackedLoader batch"
                )
            loader_ids, _loader_y, loader_bsz = owner._loader_batch
            if loader_bsz != len(ids_np) or not np.array_equal(ids_np, loader_ids):
                raise RuntimeError(
                    f"batch alignment mismatch at epoch {owner.true_epoch}: "
                    f"loader_bsz={loader_bsz}, ids_len={len(ids_np)}"
                )

            steal_np = np.asarray(
                steal_ids.detach().cpu() if torch.is_tensor(steal_ids) else steal_ids,
                dtype=np.int64,
            ).reshape(-1)

            decoy_mask_np = np.zeros(len(ids_np), dtype=bool)
            if owner.true_epoch in owner.decoy_epochs and owner.decoy_rho > 0.0:
                if owner._resampled_epoch != owner.true_epoch:
                    owner._resampled_ids = owner._resample_fn(
                        owner._all_ids,
                        steal_np,
                        owner.decoy_rho,
                        owner.seed,
                        owner.decoy_variant,
                        owner.true_epoch,
                    )
                    owner._resampled_epoch = owner.true_epoch
                    if owner.true_epoch not in owner.decoy_epochs_applied:
                        owner.decoy_epochs_applied.append(owner.true_epoch)
                if owner._resampled_ids.size:
                    decoy_mask_np = np.isin(ids_np, owner._resampled_ids)
                    extra = np.flatnonzero(decoy_mask_np)
                    if extra.size:
                        base = condition_idx.detach().cpu().numpy().astype(np.int64, copy=False)
                        positions = np.unique(np.concatenate((base, extra))).astype(np.int64)
                        condition_idx = torch.as_tensor(positions, dtype=torch.long, device=condition_idx.device)

            if owner.true_epoch in owner.cache_epochs:
                if owner._pending_capture_token is not None:
                    raise RuntimeError(f"unconsumed capture token detected at epoch {owner.true_epoch}")
                y_cpu = (
                    y_in.detach().cpu().to(dtype=torch.long).clone()
                    if torch.is_tensor(y_in)
                    else torch.as_tensor(y_in, dtype=torch.long)
                )
                owner._pending_capture_token = {
                    "epoch": int(owner.true_epoch),
                    "ids": ids_np.copy(),
                    "y": y_cpu,
                    "poison_mask": poison_mask.detach().cpu().to(dtype=torch.bool).clone(),
                    "decoy_mask": torch.as_tensor(decoy_mask_np, dtype=torch.bool),
                    "batch_size": int(len(ids_np)),
                }

            return condition_idx, label_idx, poison_mask

        def top_input_wrapper(model, embeddings, args):
            out = original_top_input(model, embeddings, args)
            if owner._pending_capture_token is not None and owner._in_poison_training_step(torch):
                token = owner._pending_capture_token
                owner._pending_capture_token = None
                if token["epoch"] != owner.true_epoch:
                    raise RuntimeError(
                        f"token epoch mismatch: token={token['epoch']} vs true_epoch={owner.true_epoch}"
                    )
                expected_width = int(args.P) * int(args.bottomModel_output_dim)
                if (
                    embeddings.ndim != 2
                    or int(embeddings.shape[0]) != token["batch_size"]
                    or int(embeddings.shape[1]) != expected_width
                ):
                    raise RuntimeError(
                        f"embedding shape mismatch at epoch {owner.true_epoch}: "
                        f"got {tuple(embeddings.shape)}, expected ({token['batch_size']}, {expected_width})"
                    )
                vec_cpu = embeddings.detach().cpu().clone()
                if not bool(torch.isfinite(vec_cpu).all().item()):
                    raise RuntimeError(f"non-finite cached embedding detected at epoch {owner.true_epoch}")
                owner.cached_epochs[owner.true_epoch].append({
                    "vec": vec_cpu,
                    "y": token["y"],
                    "ids": torch.as_tensor(token["ids"], dtype=torch.long),
                    "poison_mask": token["poison_mask"],
                    "decoy_mask": token["decoy_mask"],
                })
            return out

        def print_summary_wrapper(
            epoch, total_epochs, phase, cum_loss, cum_acc, tot, epoch_start_time, extra_fields=None
        ):
            if owner._training_active:
                if int(epoch) != owner.true_epoch:
                    raise RuntimeError(
                        f"true_epoch desync: _print_epoch_summary got epoch={epoch}, expected {owner.true_epoch}"
                    )
                if owner._pending_capture_token is not None:
                    raise RuntimeError(f"unconsumed capture token at end of epoch {epoch}")
                if int(epoch) in owner.cache_epochs:
                    batches = owner.cached_epochs[int(epoch)]
                    n_samples = sum(int(b["vec"].shape[0]) for b in batches)
                    expected_tot = int(round(float(tot)))
                    if n_samples != expected_tot:
                        raise RuntimeError(
                            f"cached epoch {epoch} sample count mismatch: cached={n_samples} vs tot={expected_tot}"
                        )
                    all_ids = (
                        np.concatenate([b["ids"].numpy() for b in batches])
                        if batches
                        else np.empty(0, dtype=np.int64)
                    )
                    if len(np.unique(all_ids)) != n_samples:
                        raise RuntimeError(
                            f"cached epoch {epoch} has duplicate sample IDs: "
                            f"unique={len(np.unique(all_ids))} vs total={n_samples}"
                        )
                    n_poison = sum(int(b["poison_mask"].sum().item()) for b in batches)
                    n_decoy = sum(int(b["decoy_mask"].sum().item()) for b in batches)
                    emb_dim = int(batches[0]["vec"].shape[1]) if batches else 0
                    owner.epoch_stats[int(epoch)] = {
                        "epoch": int(epoch),
                        "n_samples": int(n_samples),
                        "n_batches": int(len(batches)),
                        "n_poison": int(n_poison),
                        "n_decoy": int(n_decoy),
                        "embedding_dim": int(emb_dim),
                    }
                if owner.snapshot_top_epoch is not None and int(epoch) == owner.snapshot_top_epoch:
                    if owner._model_ref is None:
                        raise RuntimeError("model reference missing when taking top snapshot")
                    owner.top_snapshots[int(epoch)] = {
                        k: v.detach().cpu().clone()
                        for k, v in owner._model_ref.top.state_dict().items()
                    }
                owner.true_epoch = int(epoch) + 1
            return original_print_summary(
                epoch, total_epochs, phase, cum_loss, cum_acc, tot, epoch_start_time, extra_fields=extra_fields
            )

        def train_wrapper(dl_train_set, poisoned_trainloader, trn_x, trn_y, aux_x, aux_y, args):
            owner._training_active = True
            owner._args = args
            owner._start_poison_epoch = int(getattr(args, "start_poison_epoch", 0) or 0)
            owner._total_epochs = int(args.epochs)
            owner._all_ids = np.arange(len(trn_y), dtype=np.int64)
            owner.true_epoch = 0
            owner._loader_batch = None
            owner._pending_capture_token = None
            owner._resampled_epoch = -1
            owner._resampled_ids = np.empty(0, dtype=np.int64)

            class TrackedLoader:
                def __len__(self):
                    return len(poisoned_trainloader)

                def __getattr__(self, name):
                    return getattr(poisoned_trainloader, name)

                def __iter__(self):
                    if not owner._in_poison_training_step(torch):
                        owner.skipped_non_training_loader_passes += 1
                    for batch in poisoned_trainloader:
                        if owner._in_poison_training_step(torch):
                            raw_ids = batch[2].detach().cpu() if torch.is_tensor(batch[2]) else batch[2]
                            ids_arr = np.asarray(raw_ids, dtype=np.int64).reshape(-1)
                            owner._loader_batch = (ids_arr, batch[1], int(len(ids_arr)))
                        else:
                            owner._loader_batch = None
                        yield batch
                    owner._loader_batch = None

            try:
                result = original_train(dl_train_set, TrackedLoader(), trn_x, trn_y, aux_x, aux_y, args)
                if owner.true_epoch != owner._total_epochs:
                    raise RuntimeError(
                        f"training ended at true_epoch={owner.true_epoch}, expected {owner._total_epochs}"
                    )
                return result
            finally:
                owner._training_active = False
                owner._loader_batch = None
                owner._pending_capture_token = None

        self._patch(original_model_class, "__init__", model_init_wrapper)
        self._patch(train_module, "_compute_batch_condition_indices", condition_wrapper)
        self._patch(train_module, "_top_model_training_input", top_input_wrapper)
        self._patch(train_module, "_print_epoch_summary", print_summary_wrapper)
        self._patch(train_module, "poisoning_train", train_wrapper)

    def restore(self) -> None:
        for obj, name, original in reversed(self._restore):
            setattr(obj, name, original)
        self._restore.clear()
        self._training_active = False
        self._loader_batch = None
        self._pending_capture_token = None

    def __enter__(self) -> "InTrainingCacheAndDecoyHook":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.restore()
        return False


class CachedReferenceReplayHook:
    """Replace Stage-2 post-training bottom-model collection with cached epoch replay."""

    def __init__(
        self,
        cached_batches: list[dict[str, Any]],
        *,
        top_state_dict_override: Mapping[str, Any] | None = None,
    ):
        if not cached_batches:
            raise ValueError("cached_batches must be non-empty")
        self.cached_batches = cached_batches
        self.top_state_dict_override = top_state_dict_override
        self._restore: list[tuple[Any, str, Any]] = []
        self.replayed_samples: int = 0
        self.replayed_batches: int = 0
        self.replayed_decoys: int = 0

    def install(self, train_module: Any) -> None:
        import torch

        owner = self
        original_collect = train_module._collect_shared_base_posthoc_artifacts

        def cached_collect(
            model,
            poisoned_trainloader,
            args,
            attacker_list,
            attacker_target_vec_dict,
            steal_id_cpu,
            runtime_train,
            state,
        ):
            if args.DM not in {"XDM_DU", "XDM_DU_D"}:
                raise ValueError(f"CachedReferenceReplayHook only supports XDM_DU/XDM_DU_D, got {args.DM}")
            if getattr(args, "shap_reference_source", "clean_snapshot") != "received":
                raise ValueError(
                    "CachedReferenceReplayHook requires shap_reference_source='received', "
                    f"got {getattr(args, 'shap_reference_source', None)!r}"
                )

            model.eval()
            saved_top_state = None
            if owner.top_state_dict_override is not None:
                saved_top_state = {k: v.detach().cpu().clone() for k, v in model.top.state_dict().items()}
                model.top.load_state_dict(
                    {k: v.to(args.device) for k, v in owner.top_state_dict_override.items()}
                )
                model.eval()

            fused_modes = getattr(train_module, "FUSED_MODES", set())
            cleaning_mode = getattr(args, "reference_cleaning", "none")
            needs_fused_store = (cleaning_mode in fused_modes) or (cleaning_mode == "purity_gated_top_d")
            target_label = int(train_module._resolve_posthoc_condition_target_label(args))
            dual_keys = getattr(train_module, "_DUAL_VALUE_KEYS", ("predicted_probability", "logit_margin"))
            width = int(getattr(args, "bottomModel_output_dim", 50))

            owner.replayed_samples = 0
            owner.replayed_batches = 0
            owner.replayed_decoys = 0

            try:
                with torch.no_grad():
                    for batch in owner.cached_batches:
                        batch_t0 = train_module._now()
                        vec_cpu = batch["vec"]
                        y_in = batch["y"]
                        id_in = batch["ids"]
                        batch_size = int(vec_cpu.shape[0])
                        vec = vec_cpu.to(device=args.device, dtype=torch.float32)

                        condition_idx, label_condition_idx, poison_mask = (
                            train_module._compute_batch_condition_indices(
                                id_in, y_in, steal_id_cpu, target_label
                            )
                        )
                        labels_cpu = y_in.detach().cpu().to(dtype=torch.long)
                        poison_cpu = poison_mask.detach().cpu().to(dtype=torch.bool)
                        ids_cpu = train_module._to_cpu_long_tensor(id_in)

                        if train_module._need_train_shap_collection(args):
                            target_reference_mask = labels_cpu.eq(target_label)
                            state["target_reference_count"] += int(target_reference_mask.sum())
                            state["poisoned_target_reference_count"] += int(
                                (poison_cpu & target_reference_mask).sum()
                            )
                            if train_module._reference_cleaning_enabled(args):
                                for class_idx in range(args.num_class):
                                    class_rows = labels_cpu.eq(class_idx)
                                    state["reference_poison_masks"][class_idx] = torch.cat((
                                        state["reference_poison_masks"][class_idx],
                                        poison_cpu[class_rows],
                                    ))
                            if state.get("offline_reference_rows"):
                                for class_idx in range(args.num_class):
                                    class_rows = labels_cpu.eq(class_idx)
                                    storage = state["offline_reference_rows"][class_idx]
                                    storage["row_ids"].append(ids_cpu[class_rows].clone())
                                    storage["labels"].append(labels_cpu[class_rows].clone())
                                    storage["poisoned"].append(poison_cpu[class_rows].clone())

                        vec_shap_reference = vec
                        if needs_fused_store:
                            storage = state.setdefault(
                                "fused_reference_embeddings",
                                {c: {p: [] for p in range(args.P)} for c in range(args.num_class)},
                            )
                            received = vec_cpu.reshape(batch_size, args.P, -1)
                            for c in range(args.num_class):
                                c_mask = labels_cpu.eq(c)
                                for p in range(args.P):
                                    storage[c][p].append(received[c_mask, p].clone())

                        state["last_epoch_embeddings"].append(vec_cpu.clone())
                        state["steal_id_in_class"].extend(
                            train_module._offset_local_indices(
                                condition_idx, state["into_shapley_count"], args.batch_size
                            )
                        )
                        state["id_in_class"].extend(
                            train_module._offset_local_indices(
                                label_condition_idx, state["into_shapley_count"], args.batch_size
                            )
                        )
                        for p in range(args.P):
                            part_vec = vec[:, p * width:(p + 1) * width]
                            state["vec_dict_last_epoch"][p] = torch.cat(
                                (state["vec_dict_last_epoch"][p], part_vec), dim=0
                            )
                        state["y_in_last_epoch"].extend(labels_cpu.tolist())

                        if train_module._dual_value_union_enabled(args):
                            dual_result = train_module.Defense.do_dual_value_shapley(
                                model, vec_shap_reference, y_in, args
                            )
                            for value_function in dual_keys:
                                train_module._append_shapley_references(
                                    state["dual_shapley_references"][value_function],
                                    dual_result["references"][value_function],
                                    args,
                                )
                            fold_count = max(int(getattr(args, "dual_union_calibration_folds", 5)), 2)
                            batch_folds = torch.empty(labels_cpu.numel(), dtype=torch.long)
                            for class_idx in range(args.num_class):
                                class_positions = torch.nonzero(
                                    labels_cpu.eq(class_idx), as_tuple=False
                                ).flatten()
                                if class_positions.numel() == 0:
                                    continue
                                start = state["dual_reference_class_offsets"][class_idx]
                                class_folds = (
                                    torch.arange(start, start + class_positions.numel(), dtype=torch.long)
                                    % fold_count
                                )
                                batch_folds[class_positions] = class_folds
                                state["dual_reference_class_offsets"][class_idx] += int(
                                    class_positions.numel()
                                )
                                state["dual_reference_folds"][class_idx] = torch.cat(
                                    (state["dual_reference_folds"][class_idx], class_folds), dim=0
                                )
                            calibration_record = {
                                "fold": batch_folds,
                                **(
                                    {"labels": labels_cpu}
                                    if train_module._reference_cleaning_enabled(args)
                                    else {}
                                ),
                                "predicted_class": (
                                    dual_result["predicted_class"].detach().cpu().to(dtype=torch.long)
                                ),
                                "predicted": {
                                    value_function: {
                                        participant: (
                                            dual_result["predicted"][value_function][participant]
                                            .detach()
                                            .cpu()
                                            .to(dtype=torch.float32)
                                        )
                                        for participant in range(args.P)
                                    }
                                    for value_function in dual_keys
                                },
                            }
                            state["dual_calibration_records"].append(calibration_record)
                        elif train_module._reference_cleaning_enabled(args):
                            dual_result = train_module.Defense.do_dual_value_shapley(
                                model, vec_shap_reference, y_in, args
                            )
                            for value_function in dual_keys:
                                train_module._append_shapley_references(
                                    state["dual_shapley_references"][value_function],
                                    dual_result["references"][value_function],
                                    args,
                                )
                            selected_function = train_module.Defense._resolve_shapley_value_function(args)
                            train_module._append_shapley_references(
                                state["all_shapley_outer_dict"],
                                dual_result["references"][selected_function],
                                args,
                            )
                        else:
                            returned = train_module.Defense.do_shapley(model, vec_shap_reference, y_in, args)
                            train_module._append_shapley_references(
                                state["all_shapley_outer_dict"], returned, args
                            )

                        state["into_shapley_count"] += 1
                        runtime_train["samples"] += batch_size
                        train_module._runtime_add(runtime_train, "batch_compute_s", train_module._now() - batch_t0)
                        owner.replayed_samples += batch_size
                        owner.replayed_batches += 1
                        if "decoy_mask" in batch:
                            owner.replayed_decoys += int(batch["decoy_mask"].sum().item())
            finally:
                if saved_top_state is not None:
                    model.top.load_state_dict({k: v.to(args.device) for k, v in saved_top_state.items()})
                    model.eval()

            return state

        self._restore.append((train_module, "_collect_shared_base_posthoc_artifacts", original_collect))
        setattr(train_module, "_collect_shared_base_posthoc_artifacts", cached_collect)

    def restore(self) -> None:
        for obj, name, original in reversed(self._restore):
            setattr(obj, name, original)
        self._restore.clear()

    def __enter__(self) -> "CachedReferenceReplayHook":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.restore()
        return False
