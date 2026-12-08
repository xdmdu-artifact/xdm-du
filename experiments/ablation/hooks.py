"""Reversible in-memory hooks for detector ablation, LOO, and equal-FPR analysis."""
from __future__ import annotations

import inspect
import math
from typing import Any, Iterable, Mapping, Sequence


ALPHA05_THRESHOLD = -math.log10(0.05)

ABLATION_VARIANTS = (
    "full",
    "margin_only",
    "probability_only",
    "passive_only",
    "active_only",
    "no_multiplicity_calibrated",
    "no_multiplicity_full_threshold",
    "no_multiplicity_alpha05",
)

ABLATION_PARAMS: dict[str, dict[str, Any]] = {
    "full": {
        "dual_value_mode": "union",
        "active_party_evidence": "enabled",
        "passive_multiplicity": "auto",
        "target_fpr": 0.03,
    },
    "margin_only": {
        "dual_value_mode": "margin_only",
        "active_party_evidence": "enabled",
        "passive_multiplicity": "auto",
        "target_fpr": 0.03,
    },
    "probability_only": {
        "dual_value_mode": "probability_only",
        "active_party_evidence": "enabled",
        "passive_multiplicity": "auto",
        "target_fpr": 0.03,
    },
    "passive_only": {
        "dual_value_mode": "union",
        "active_party_evidence": "disabled",
        "passive_multiplicity": "auto",
        "target_fpr": 0.03,
    },
    "active_only": {
        "dual_value_mode": "union",
        "active_party_evidence": "enabled",
        "passive_multiplicity": "not_applicable",
        "target_fpr": 0.03,
        "active_only_hook": True,
    },
    "no_multiplicity_calibrated": {
        "dual_value_mode": "union",
        "active_party_evidence": "enabled",
        "passive_multiplicity": "none",
        "target_fpr": 0.03,
    },
    "no_multiplicity_full_threshold": {
        "dual_value_mode": "union",
        "active_party_evidence": "enabled",
        "passive_multiplicity": "none",
        "fixed_threshold": "same_checkpoint_full",
    },
    "no_multiplicity_alpha05": {
        "dual_value_mode": "union",
        "active_party_evidence": "enabled",
        "passive_multiplicity": "none",
        "fixed_threshold": "-log10(0.05)",
    },
}

_LAST_SUBSET_NAMES = (
    "_LAST_SUBSET_LOGITS_CACHE",
    "_LAST_SUBSET_PROBS_CACHE",
    "_LAST_SUBSET_TOP2_CACHE",
)


def effective_modes(variant: str) -> tuple[str, str]:
    """Return the effective detector label and passive multiplicity label."""
    if variant == "active_only":
        return "active_only", "not_applicable"
    if variant == "passive_only":
        return "passive_pvalue", "by"
    if variant.startswith("no_multiplicity_"):
        return "joint_fisher", "none"
    return "joint_fisher", "by"


class RuntimeHooks:
    """Install one ablation variant's hooks and restore every patched callable on exit."""

    def __init__(
        self,
        variant: str,
        train_module: Any,
        defense_module: Any,
        eval_module: Any,
        *,
        fixed_threshold: float | None = None,
    ):
        self.variant = variant
        self.train_module = train_module
        self.defense = defense_module
        self.eval = eval_module
        self.fixed_threshold = fixed_threshold
        self.thresholds: list[float] = []
        self._args: Any = None
        self.active_party: int | None = None
        self.party_count: int | None = None
        self.originals: list[tuple[Any, str, Any]] = []
        self.installed = False

    @staticmethod
    def threshold_for(variant: str, full_threshold: float | None = None) -> float | None:
        if variant == "no_multiplicity_full_threshold":
            if full_threshold is None or not math.isfinite(float(full_threshold)):
                raise ValueError(
                    "no_multiplicity_full_threshold requires the checkpoint's full risk_threshold"
                )
            return float(full_threshold)
        if variant == "no_multiplicity_alpha05":
            return ALPHA05_THRESHOLD
        return None

    def _save(self, owner: Any, name: str) -> Any:
        for saved_owner, saved_name, original in self.originals:
            if saved_owner is owner and saved_name == name:
                return original
        original = getattr(owner, name)
        self.originals.append((owner, name, original))
        return original

    def install(self) -> "RuntimeHooks":
        if self.installed:
            return self
        original_pipeline = self._save(self.train_module, "_run_shared_base_pipeline")
        original_calibrator = self._save(self.defense, "calibrated_risk_threshold")
        original_decisions = self._save(self.defense, "dual_value_union_decisions")
        original_evidence = self._save(self.defense, "compute_mc_pvalue_sample_evidence")
        original_flags = (
            self._save(self.defense, "calibrated_flags_from_mc_evidence")
            if hasattr(self.defense, "calibrated_flags_from_mc_evidence")
            else None
        )
        self._save(self.eval, "_apply_shapley_repair_mode")
        owner = self
        configured = ABLATION_PARAMS.get(self.variant, ABLATION_PARAMS["full"])
        fixed = self.fixed_threshold

        def pipeline_wrapper(args, *extra, **kwargs):
            args.dual_value_mode = configured["dual_value_mode"]
            args.active_party_evidence = configured["active_party_evidence"]
            args.passive_multiplicity = (
                "auto"
                if configured["passive_multiplicity"] == "not_applicable"
                else configured["passive_multiplicity"]
            )
            owner._args = args
            owner.active_party = int(getattr(args, "active_party", -1))
            owner.party_count = int(getattr(args, "P", 0))
            return original_pipeline(args, *extra, **kwargs)

        def calibrator_wrapper(*args, **kwargs):
            if fixed is not None:
                owner.thresholds.append(float(fixed))
                return float(fixed)
            result = original_calibrator(*args, **kwargs)
            owner.thresholds.append(float(result))
            return result

        def decisions_wrapper(*args, **kwargs):
            threshold = kwargs.get("risk_threshold")
            if threshold is None and len(args) >= 3:
                threshold = args[2]
            result = original_decisions(*args, **kwargs)
            if threshold is not None and math.isfinite(float(threshold)):
                owner.thresholds.append(float(threshold))
            if owner.variant != "active_only":
                return result
            risks, flagged, routes = result
            active_party = int(
                getattr(
                    owner._args,
                    "active_party",
                    owner.active_party if owner.active_party is not None else -1,
                )
            )
            party_count = int(getattr(owner._args, "P", owner.party_count or 0))
            safe_party = next(
                (p for p in range(max(party_count, 0)) if p != active_party),
                None,
            )
            if safe_party is None:
                raise RuntimeError("active_only requires at least one passive party")
            sanitized = [
                ({safe_party} if -1 in parties else set(parties))
                for parties in flagged
            ]
            return risks, sanitized, routes

        def evidence_wrapper(*args, **kwargs):
            evidence = original_evidence(*args, **kwargs)
            if owner.variant != "active_only":
                return evidence
            transformed = []
            for row in evidence:
                active_pvalue = float(row.get("active_pvalue", 1.0))
                risk = float(-math.log10(max(active_pvalue, 1e-300)))
                copied = dict(row)
                copied.update({
                    "gate_pvalue": active_pvalue,
                    "risk": risk,
                    "party_risks": {-1: risk},
                })
                transformed.append(copied)
            return transformed

        def active_flags_wrapper(evidence, risk_threshold):
            threshold = float(risk_threshold)
            return [
                {-1} if float(row.get("risk", 0.0)) >= threshold else set()
                for row in evidence
            ]

        self.train_module._run_shared_base_pipeline = pipeline_wrapper
        self.defense.calibrated_risk_threshold = calibrator_wrapper
        self.defense.dual_value_union_decisions = decisions_wrapper
        self.defense.compute_mc_pvalue_sample_evidence = evidence_wrapper
        if self.variant == "active_only":
            if original_flags is not None:
                self.defense.calibrated_flags_from_mc_evidence = active_flags_wrapper
            self.eval._apply_shapley_repair_mode = lambda vec, *_args, **_kwargs: vec
        self.installed = True
        return self

    def risk_threshold(self) -> float | None:
        return float(self.thresholds[-1]) if self.thresholds else None

    def restore(self) -> None:
        if not self.installed:
            return
        for owner, name, original in reversed(self.originals):
            setattr(owner, name, original)
        self.installed = False

    def __enter__(self) -> "RuntimeHooks":
        return self.install()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.restore()


class LooAttributionHook:
    """Temporarily replace the exact-Shapley coalition table with leave-one-out coalitions."""

    def __init__(self, defense_module: Any):
        self.defense = defense_module
        self._original = None
        self._original_local = None
        self._had_local = False
        self._loo_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.installed = False

    def _clear_query_caches(self) -> None:
        for name in _LAST_SUBSET_NAMES:
            cache = getattr(self.defense, name, None)
            if hasattr(cache, "clear"):
                cache.clear()

    def _cache_for(self, args: Any, device: Any) -> dict[str, Any]:
        import torch

        parties = int(args.P)
        dim = int(args.bottomModel_output_dim)
        key = (parties, dim, str(device))
        cached = self._loo_cache.get(key)
        if cached is not None:
            return cached
        keep = torch.ones((parties + 1, parties * dim), dtype=torch.bool, device=device)
        for party in range(parties):
            keep[party, party * dim:(party + 1) * dim] = False
        transform = torch.zeros((parties, parties + 1), dtype=torch.float32, device=device)
        for party in range(parties):
            transform[party, parties] = 1.0
            transform[party, party] = -1.0
        cached = {
            "num_subsets": parties + 1,
            "full_subset_index": parties,
            "feature_keep_mask": keep,
            "shapley_transform": transform,
        }
        self._loo_cache[key] = cached
        return cached

    def install(self) -> "LooAttributionHook":
        if self.installed:
            return self
        self._had_local = "_get_exact_shapley_cache" in getattr(self.defense, "__dict__", {})
        self._original_local = getattr(self.defense, "__dict__", {}).get("_get_exact_shapley_cache")
        self._original = self.defense._get_exact_shapley_cache
        owner = self

        def loo_cache(args: Any, device: Any) -> dict[str, Any]:
            return owner._cache_for(args, device)

        self._clear_query_caches()
        self.defense._get_exact_shapley_cache = loo_cache
        self.installed = True
        return self

    def restore(self) -> None:
        if not self.installed:
            return
        if self._had_local:
            self.defense._get_exact_shapley_cache = self._original_local
        else:
            delattr(self.defense, "_get_exact_shapley_cache")
        self._clear_query_caches()
        self.installed = False

    def __enter__(self) -> "LooAttributionHook":
        return self.install()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.restore()


def _cpu_clone(value: Any) -> Any:
    try:
        import torch
        if torch.is_tensor(value):
            return value.detach().to(device="cpu").contiguous().clone()
    except ImportError:
        pass
    if isinstance(value, Mapping):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    if isinstance(value, set):
        return set(value)
    return value


def _int_set(values: Any) -> set[int]:
    if values is None:
        return set()
    if hasattr(values, "detach"):
        values = values.detach().cpu().reshape(-1).tolist()
    return {int(value) for value in values}


def summarize_localization(
    flagged_passive_sets: Sequence[Iterable[int]],
    labels: Sequence[int] | Any,
    *,
    target_label: int,
    attacker_party: int = 3,
) -> dict[str, Any]:
    """Compute conditional and unconditional attacker localization metrics."""
    if hasattr(labels, "detach"):
        labels = labels.detach().to(device="cpu").reshape(-1).tolist()
    normalized_flags = [_int_set(item) for item in flagged_passive_sets]
    normalized_labels = [int(item) for item in labels]
    if len(normalized_flags) != len(normalized_labels):
        raise ValueError("flagged set and label counts differ")
    n_all = len(normalized_flags)
    nt_indices = [i for i, label in enumerate(normalized_labels) if label != int(target_label)]
    all_flagged = [flags for flags in normalized_flags if flags]
    nt_flagged = [normalized_flags[i] for i in nt_indices if normalized_flags[i]]
    attacker_all = sum(int(int(attacker_party) in flags) for flags in all_flagged)
    attacker_nt = sum(int(int(attacker_party) in flags) for flags in nt_flagged)
    attacker_only = sum(int(flags == {int(attacker_party)}) for flags in all_flagged)
    sizes_all = sum(len(flags) for flags in all_flagged)
    sizes_nt = sum(len(flags) for flags in nt_flagged)
    return {
        "n_all": n_all,
        "n_non_target": len(nt_indices),
        "flagged_all": len(all_flagged),
        "attacker_in_flagged_all": attacker_all,
        "flagged_nt": len(nt_flagged),
        "attacker_in_flagged_nt": attacker_nt,
        "attacker_only_flagged_all": attacker_only,
        "flagged_set_size_sum_all": sizes_all,
        "flagged_set_size_sum_non_target": sizes_nt,
        "cond_localization_all_numerator": attacker_all,
        "cond_localization_all_denominator": len(all_flagged),
        "cond_localization_non_target_numerator": attacker_nt,
        "cond_localization_non_target_denominator": len(nt_flagged),
        "attacker_only_rate_when_flagged_numerator": attacker_only,
        "attacker_only_rate_when_flagged_denominator": len(all_flagged),
        "mean_flagged_set_size_when_flagged_numerator": sizes_all,
        "mean_flagged_set_size_when_flagged_denominator": len(all_flagged),
        "mean_flagged_set_size_non_target_numerator": sizes_nt,
        "mean_flagged_set_size_non_target_denominator": len(nt_flagged),
        "cond_localization_all": attacker_all / len(all_flagged) if all_flagged else None,
        "cond_localization_non_target": attacker_nt / len(nt_flagged) if nt_flagged else None,
        "attacker_only_rate_when_flagged": attacker_only / len(all_flagged) if all_flagged else None,
        "mean_flagged_set_size_when_flagged": sizes_all / len(all_flagged) if all_flagged else None,
        "mean_flagged_set_size_non_target": sizes_nt / len(nt_flagged) if nt_flagged else None,
        "uncond_localization_all": attacker_all / n_all if n_all else None,
        "uncond_localization_all_numerator": attacker_all,
        "uncond_localization_all_denominator": n_all,
    }


class DualViewEvalRecorder:
    """Record clean and poisoned eval batches without altering eval.py behavior."""

    def __init__(self, defense_module: Any, eval_module: Any):
        self.defense = defense_module
        self.eval = eval_module
        self.records: dict[str, list[dict[str, Any]]] = {"clean": [], "poisoned": []}
        self.phase: str | None = None
        self.model: Any = None
        self.args: Any = None
        self.defense_output: Any = None
        self._pending: dict[str, Any] | None = None
        self._batch_counts = {"clean": 0, "poisoned": 0}
        self._originals: list[tuple[Any, str, Any]] = []
        self._prediction_hooks: list[Any] = []
        self.installed = False

    def _save(self, owner: Any, name: str) -> Any:
        for saved_owner, saved_name, original in self._originals:
            if saved_owner is owner and saved_name == name:
                return original
        original = getattr(owner, name)
        self._originals.append((owner, name, original))
        return original

    def _phase_wrapper(self, name: str, original: Any):
        owner = self

        def wrapped(model: Any, *args: Any, **kwargs: Any):
            previous = owner.phase
            owner.phase = name
            owner.model = model
            if len(args) >= 2:
                owner.args = args[-2]
            if len(args) >= 1 and isinstance(args[-1], dict):
                owner.defense_output = args[-1]
            elif "defense_output" in kwargs:
                owner.defense_output = kwargs["defense_output"]
            owner._pending = None
            owner._batch_counts[name] = 0
            try:
                return original(model, *args, **kwargs)
            finally:
                owner._pending = None
                owner.phase = previous

        return wrapped

    def _copy_evidence(self, rows: Any) -> list[dict[str, Any]]:
        return [_cpu_clone(row) for row in rows]

    def install(self) -> "DualViewEvalRecorder":
        if self.installed:
            return self
        owner = self
        clean = self._save(self.eval, "eval_clean_train")
        poisoned = self._save(self.eval, "eval_poisoned_train")
        decisions = self._save(self.defense, "dual_value_union_decisions")
        repair = self._save(self.eval, "_apply_shapley_repair_mode")

        self.eval.eval_clean_train = self._phase_wrapper("clean", clean)
        self.eval.eval_poisoned_train = self._phase_wrapper("poisoned", poisoned)

        def decisions_wrapper(probability_evidence, logit_evidence, risk_threshold, *args, **kwargs):
            result = decisions(probability_evidence, logit_evidence, risk_threshold, *args, **kwargs)
            if owner.phase is not None:
                payload = getattr(owner.args, "_dual_value_union_payload", None) if owner.args is not None else None
                selected = kwargs.get("selected_value_functions")
                expected_selected = tuple(
                    (payload or {}).get("selected_value_functions")
                    or ("predicted_probability", "logit_margin")
                )
                selected = tuple(selected or ("predicted_probability", "logit_margin"))
                threshold_matches = True
                if isinstance(payload, dict) and payload.get("risk_threshold") is not None:
                    threshold_matches = float(risk_threshold) == float(payload["risk_threshold"])
                if selected == expected_selected and threshold_matches:
                    risks, flagged, routes = result
                    owner._pending = {
                        "probability_evidence": owner._copy_evidence(probability_evidence),
                        "logit_evidence": owner._copy_evidence(logit_evidence),
                        "risks": [float(value) for value in risks],
                        "flagged_passive_sets": [_int_set(item) for item in flagged],
                        "routes": list(routes),
                    }
            return result

        def repair_wrapper(vec, flagged_passive_dict, args, defense_output, *extra, **kwargs):
            repaired = repair(vec, flagged_passive_dict, args, defense_output, *extra, **kwargs)
            pending = owner._pending
            owner._pending = None
            if owner.phase is None or pending is None:
                return repaired
            frame = inspect.currentframe()
            caller = frame.f_back if frame is not None else None
            y = None
            pred_c = None
            model = owner.model
            try:
                for _ in range(8):
                    if caller is None:
                        break
                    local = caller.f_locals
                    if local.get("y_in") is not None and local.get("pred_c") is not None:
                        y = local.get("y_in")
                        pred_c = local.get("pred_c")
                        model = local.get("model", owner.model)
                        break
                    caller = caller.f_back
            finally:
                del frame, caller
            if y is None or pred_c is None or model is None:
                raise RuntimeError("eval recorder could not access y_in/pred_c/model at repair call")
            y_cpu = _cpu_clone(y).reshape(-1)
            pred_cpu = _cpu_clone(pred_c).reshape(-1)
            vec_cpu = _cpu_clone(vec)
            flags = pending["flagged_passive_sets"]
            count = int(vec_cpu.shape[0])
            if any(
                len(pending[name]) != count
                for name in ("probability_evidence", "logit_evidence", "risks", "flagged_passive_sets")
            ):
                raise RuntimeError("eval recorder batch evidence size differs from repair batch")

            phase = owner.phase
            batch_id = owner._batch_counts[phase]

            def record_from_logits(logits: Any) -> None:
                repaired_pred = logits.argmax(dim=1).detach().to(device="cpu").clone()
                for index in range(count):
                    owner.records[phase].append({
                        "batch_id": batch_id,
                        "vec_cpu": vec_cpu[index].clone(),
                        "y_cpu": int(y_cpu[index].item()),
                        "pred_c_cpu": int(pred_cpu[index].item()),
                        "probability_evidence": pending["probability_evidence"][index],
                        "logit_evidence": pending["logit_evidence"][index],
                        "flagged_passive_sets": set(flags[index]),
                        "repaired_preds_cpu": int(repaired_pred[index].item()),
                        "risk": float(pending["risks"][index]),
                    })
                owner._batch_counts[phase] += 1

            top = model.top
            if hasattr(top, "register_forward_hook"):
                holder: dict[str, Any] = {}

                def capture(_module: Any, _inputs: Any, output: Any) -> None:
                    handle = holder.get("handle")
                    if handle is not None:
                        handle.remove()
                        if handle in owner._prediction_hooks:
                            owner._prediction_hooks.remove(handle)
                    record_from_logits(output)

                handle = top.register_forward_hook(capture)
                holder["handle"] = handle
                owner._prediction_hooks.append(handle)
            else:
                with __import__("torch").no_grad():
                    record_from_logits(top(repaired))
            return repaired

        self.defense.dual_value_union_decisions = decisions_wrapper
        self.eval._apply_shapley_repair_mode = repair_wrapper
        self.installed = True
        return self

    def restore(self) -> None:
        if not self.installed:
            return
        for owner, name, original in reversed(self._originals):
            setattr(owner, name, original)
        for handle in self._prediction_hooks:
            handle.remove()
        self._prediction_hooks.clear()
        self._pending = None
        self.phase = None
        self.installed = False

    def __enter__(self) -> "DualViewEvalRecorder":
        return self.install()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.restore()

    def localization(self, phase: str, *, target_label: int, attacker_party: int = 3) -> dict[str, Any]:
        rows = self.records[phase]
        return summarize_localization(
            [row["flagged_passive_sets"] for row in rows],
            [row["y_cpu"] for row in rows],
            target_label=target_label,
            attacker_party=attacker_party,
        )


def validate_zero_mismatches(
    expected: Mapping[str, Sequence[Any]], actual: Mapping[str, Sequence[Any]]
) -> dict[str, int]:
    """Require bit-exact per-query flag sets and repaired predictions."""
    mismatch_counts: dict[str, int] = {}
    for key in ("flagged_passive_sets", "repaired_preds_cpu"):
        left = expected.get(key)
        right = actual.get(key)
        if left is None or right is None or len(left) != len(right):
            mismatch_counts[key] = abs(len(left or []) - len(right or [])) or 1
            continue
        if key == "flagged_passive_sets":
            mismatch_counts[key] = sum(_int_set(a) != _int_set(b) for a, b in zip(left, right))
        else:
            mismatch_counts[key] = sum(int(a) != int(b) for a, b in zip(left, right))
    failed = {key: count for key, count in mismatch_counts.items() if count}
    if failed:
        raise RuntimeError(f"bit-exact re-evaluation mismatch: {failed}")
    return mismatch_counts


def _group_batches(rows: Sequence[dict[str, Any]], batch_size: int = 500) -> list[list[dict[str, Any]]]:
    if rows and all("batch_id" in row for row in rows):
        grouped: list[list[dict[str, Any]]] = []
        previous = object()
        for row in rows:
            batch_id = row["batch_id"]
            if not grouped or batch_id != previous:
                grouped.append([])
                previous = batch_id
            grouped[-1].append(row)
        return grouped
    size = max(1, int(batch_size))
    return [list(rows[start:start + size]) for start in range(0, len(rows), size)]


def evaluate_view_at_threshold(
    records: Mapping[str, Sequence[dict[str, Any]]] | DualViewEvalRecorder,
    *,
    threshold: float,
    model: Any,
    args: Any,
    defense_output: Any,
    defense_module: Any,
    eval_module: Any,
    selected_value_functions: Sequence[str] | None = None,
    target_label: int,
    attacker_party: int = 3,
) -> dict[str, Any]:
    """Re-run decisions and selective repair on saved query evidence."""
    import torch

    source = records.records if isinstance(records, DualViewEvalRecorder) else records
    selected = tuple(selected_value_functions or ("predicted_probability", "logit_margin"))
    phase_metrics: dict[str, Any] = {}
    risk_rows: dict[str, list[float]] = {}
    actual_rows: dict[str, dict[str, list[Any]]] = {}
    for phase in ("clean", "poisoned"):
        rows = list(source.get(phase, ()))
        all_flags: list[set[int]] = []
        all_repaired: list[int] = []
        all_risks: list[float] = []
        ys: list[int] = []
        pred_before: list[int] = []
        batches = _group_batches(rows)
        for batch in batches:
            probability = [row["probability_evidence"] for row in batch]
            logit = [row["logit_evidence"] for row in batch]
            risks, flags, _routes = defense_module.dual_value_union_decisions(
                probability,
                logit,
                float(threshold),
                selected_value_functions=selected,
            )
            vec = torch.stack([row["vec_cpu"] for row in batch]).to(args.device)
            with torch.no_grad():
                repaired = eval_module._apply_shapley_repair_mode(vec, flags, args, defense_output)
                pred_repaired = model.top(repaired).argmax(dim=1).detach().to(device="cpu").tolist()
            all_flags.extend(_int_set(item) for item in flags)
            all_repaired.extend(int(value) for value in pred_repaired)
            all_risks.extend(float(value) for value in risks)
            ys.extend(int(row["y_cpu"]) for row in batch)
            pred_before.extend(int(row["pred_c_cpu"]) for row in batch)
        actual_rows[phase] = {
            "flagged_passive_sets": all_flags,
            "repaired_preds_cpu": all_repaired,
        }
        risk_rows[phase] = all_risks
        phase_metrics[phase] = {
            "n": len(rows),
            "labels": ys,
            "pred_c": pred_before,
            "repaired_preds": all_repaired,
            "flagged_passive_sets": all_flags,
        }

    clean = phase_metrics["clean"]
    poisoned = phase_metrics["poisoned"]
    clean_n = len(clean["labels"])
    poison_n = len(poisoned["labels"])
    clean_flagged = sum(bool(flags) for flags in clean["flagged_passive_sets"])
    poison_flagged = sum(bool(flags) for flags in poisoned["flagged_passive_sets"])
    non_target = [i for i, label in enumerate(poisoned["labels"]) if label != int(target_label)]
    residual_hits = sum(poisoned["repaired_preds"][i] == int(target_label) for i in non_target)
    clean_correct = sum(pred == label for pred, label in zip(clean["repaired_preds"], clean["labels"]))
    localization = summarize_localization(
        poisoned["flagged_passive_sets"],
        poisoned["labels"],
        target_label=target_label,
        attacker_party=attacker_party,
    )
    return {
        "risk_threshold": float(threshold),
        "selected_value_functions": list(selected),
        "Residual ASR": residual_hits / len(non_target) if non_target else None,
        "Poison Detection Rate": poison_flagged / poison_n if poison_n else None,
        "Clean FPR": clean_flagged / clean_n if clean_n else None,
        "Clean ACC": clean_correct / clean_n if clean_n else None,
        "localization": localization,
        "risk_by_phase": risk_rows,
        "per_phase": phase_metrics,
        "_actual": actual_rows,
    }


def _rate_at_threshold(risks: Sequence[float], threshold: float) -> float:
    if not risks:
        raise ValueError("clean risks cannot be empty")
    return sum(float(value) >= float(threshold) for value in risks) / len(risks)


def select_posthoc_fpr_thresholds(
    clean_risks: Sequence[float], target_fpr: float, defense_module: Any | None = None
) -> dict[str, Any]:
    """Choose the conservative calibrated threshold (tau_le) and adjacent tie crossing (tau_ge)."""
    values = [float(value) for value in clean_risks]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("clean_risks must be a non-empty finite sequence")
    target = float(target_fpr)
    if not 0.0 < target < 0.5:
        raise ValueError("target_fpr must be between 0 and 0.5")
    if defense_module is None:
        allowed = int(math.floor(target * len(values)))
        if allowed <= 0:
            tau_le = math.nextafter(max(values), math.inf)
        else:
            tau_le = sorted(values, reverse=True)[allowed - 1]
            if sum(value >= tau_le for value in values) > allowed:
                tau_le = math.nextafter(tau_le, math.inf)
    else:
        tau_le = float(defense_module.calibrated_risk_threshold(values, target))
    fpr_le = _rate_at_threshold(values, tau_le)
    if fpr_le > target + 1e-15:
        raise RuntimeError(f"calibrated threshold violates <= target FPR: {fpr_le} > {target}")
    candidates = sorted(set(values), reverse=True)
    tau_ge = next((value for value in candidates if _rate_at_threshold(values, value) >= target), None)
    if tau_ge is None:
        tau_ge = math.nextafter(min(values), -math.inf)
    fpr_ge = _rate_at_threshold(values, tau_ge)
    return {
        "target_fpr": target,
        "tau_le": tau_le,
        "achieved_fpr_le": fpr_le,
        "tau_ge": float(tau_ge),
        "achieved_fpr_ge": fpr_ge,
    }


def classify_equal_fpr(
    achieved_fprs: Mapping[str, float], target_fpr: float, tolerance: float = 0.002
) -> dict[str, Any]:
    target = float(target_fpr)
    lower = target - float(tolerance)
    matched = bool(achieved_fprs) and all(
        lower - 1e-15 <= float(rate) <= target + 1e-15 for rate in achieved_fprs.values()
    )
    return {
        "equal_fpr_matched": matched,
        "tie_limited_diagnostic": not matched,
        "target_fpr": target,
        "fpr_match_interval": [lower, target],
        "achieved_fpr_min": min((float(value) for value in achieved_fprs.values()), default=None),
        "achieved_fpr_max": max((float(value) for value in achieved_fprs.values()), default=None),
    }


def exact_auroc(clean_scores: Sequence[float], poisoned_scores: Sequence[float]) -> float | None:
    """Mann-Whitney AUROC using average ranks for exact score ties."""
    clean = [float(value) for value in clean_scores]
    poisoned = [float(value) for value in poisoned_scores]
    if not clean or not poisoned:
        return None
    if any(not math.isfinite(value) for value in clean + poisoned):
        raise ValueError("AUROC scores must be finite")
    pairs = sorted((value, label) for label, rows in ((0, clean), (1, poisoned)) for value in rows)
    rank_sum_positive = 0.0
    start = 0
    while start < len(pairs):
        end = start + 1
        while end < len(pairs) and pairs[end][0] == pairs[start][0]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        rank_sum_positive += average_rank * sum(pairs[index][1] for index in range(start, end))
        start = end
    n_pos, n_neg = len(poisoned), len(clean)
    return (rank_sum_positive - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compare_recorded_to_rerun(recorder: DualViewEvalRecorder, rerun: Mapping[str, Any]) -> dict[str, Any]:
    status = {}
    for phase in ("clean", "poisoned"):
        status[phase] = validate_zero_mismatches(
            {
                "flagged_passive_sets": [row["flagged_passive_sets"] for row in recorder.records[phase]],
                "repaired_preds_cpu": [row["repaired_preds_cpu"] for row in recorder.records[phase]],
            },
            rerun["_actual"][phase],
        )
    return status
