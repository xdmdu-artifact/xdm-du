"""Run CONFIRM on one batch-1 fixed-query or batch-2 native cell."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from contextlib import contextmanager
import csv
import hashlib
import importlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterable
from tempfile import TemporaryDirectory

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
NATIVE_TOOLS = Path(os.environ.get("FILTER_NATIVE_TOOLS", PROJECT / "baselines" / "filter"))
OLD_ROOT = str(Path(os.environ.get("FILTER_OUTPUT_ROOT", PROJECT / "outputs" / "filter")))
BATCH1_ROOT = str(Path(os.environ.get("FILTER_BATCH1_ROOT", Path(OLD_ROOT) / "batch1")))
EXECUTION_REL = Path("filter_p2_batch2_b2v3j/execution_b2v3o3g8")
NATIVE_CONFIG_REL = Path("native_configs_b2v3l_C72l")
NATIVE_EVAL_REL = Path("native_eval_b2v3o3g5_C72x")
V2_RESULT_REL = Path("v2_on_filteroff_C72l")
EXPECTED_TRAIN_NEW_SHA256 = "f41f3b2d7399f0c19922e93a39c554950cbf1c6089131fc3dbcf51d1f2fd9d8d"
_SOURCE_MODULES = (
    "data", "train_new", "train_new_v2", "eval_only", "Defense", "Attack",
    "AdaptiveAttack", "train_model_structure", "train_augmentation",
    "reference_cleaning", "reference_purity", "reference_joint_rules",
    "reference_threshold_rules", "reference_abstain_gates", "filter_defense",
)

sys.path[:0] = [str(NATIVE_TOOLS), str(PROJECT), str(PROJECT / "code")]

from aux_model import (  # noqa: E402
    evaluate_auxiliary_accuracy,
    get_or_train_cached_auxiliary,
    predict_auxiliary,
    tensor_content_sha256,
    train_auxiliary_model,
)
from confirm import ConfirmConfig, load_fixed_config, run_confirm  # noqa: E402


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(value: Any) -> str:
    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii") + b"\0")
    digest.update(json.dumps(list(tensor.shape)).encode("ascii") + b"\0")
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _tensorize_features(value: Any) -> torch.Tensor:
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], dict) and "data" in value[0]:
        rows = [row["data"] for row in value]
        if all(isinstance(row, torch.Tensor) for row in rows):
            return torch.stack(rows).detach().cpu()
        return torch.stack([torch.as_tensor(row).detach().cpu() for row in rows])
    return torch.as_tensor(value).detach().cpu()


def _tensorize_labels(value: Any) -> torch.Tensor:
    if isinstance(value, (list, tuple)) and value:
        return torch.stack([torch.as_tensor(item).detach().cpu() for item in value]).long().reshape(-1)
    return torch.as_tensor(value).detach().cpu().long().reshape(-1)


def _active_party_features(value: Any, active_party: int, parties: int = 2) -> torch.Tensor:
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], dict) and "data" in value[0]:
        full = _tensorize_features(value)
        return _split_image_inputs(full, parties)[active_party].contiguous()
    return _split_image_inputs(_tensorize_features(value), parties)[active_party].contiguous()


def _split_image_inputs(x: torch.Tensor, parties: int) -> list[torch.Tensor]:
    height = int(x.shape[2])
    piece = height // int(parties)
    parts = list(torch.split(x, piece, dim=2))
    if len(parts) > int(parties):
        parts[-2] = torch.cat((parts[-2], parts[-1]), dim=2)
        parts = parts[:-1]
    if len(parts) != int(parties):
        raise ValueError(f"image split produced {len(parts)} blocks for {parties} parties")
    return parts


def parse_root_maps(values: Iterable[str]) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"root map must be OLD=NEW: {value!r}")
        old, new = value.split("=", 1)
        if not old or not new:
            raise ValueError(f"root map must have non-empty OLD and NEW: {value!r}")
        result.append((str(Path(old).expanduser()), str(Path(new).expanduser())))
    return sorted(result, key=lambda pair: len(pair[0]), reverse=True)


def map_path(value: str | Path, root_maps: list[tuple[str, str]]) -> str:
    raw = str(value)
    for old, new in root_maps:
        if raw == old or raw.startswith(old.rstrip(os.sep) + os.sep):
            return new.rstrip(os.sep) + raw[len(old.rstrip(os.sep)) :]
    return raw


def map_tree(value: Any, root_maps: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        return map_path(value, root_maps)
    if isinstance(value, dict):
        return {key: map_tree(item, root_maps) for key, item in value.items()}
    if isinstance(value, list):
        return [map_tree(item, root_maps) for item in value]
    return value


def _validate_source_root(source_root: str | Path) -> tuple[Path, dict[str, str]]:
    root = Path(source_root).expanduser().resolve()
    required = {
        "train_new.py": root / "code/train_new.py",
        "train_new_v2.py": root / "code/train_new_v2.py",
        "fit_rq1_other_p_shared_base.py": root / "tools/fit_rq1_other_p_shared_base.py",
        "fit_shared_base_v2.py": root / "tools/fit_shared_base_v2.py",
        "data.py": root / "code/data.py",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("source root is missing V2 collector files: " + ", ".join(missing))
    hashes = {name: sha256_file(path) for name, path in required.items()}
    actual = hashes["train_new.py"]
    if actual != EXPECTED_TRAIN_NEW_SHA256:
        raise RuntimeError(
            f"source-root code/train_new.py SHA-256 mismatch: expected "
            f"{EXPECTED_TRAIN_NEW_SHA256}, got {actual} ({required['train_new.py']})"
        )
    patch = root / "reports/v2_integration_patch_20261115.diff"
    if patch.is_file():
        hashes["v2_integration_patch_20261115.diff"] = sha256_file(patch)
    return root, hashes


@contextmanager
def _source_runtime(source_root: str | Path):
    """Temporarily import V2 collectors and dependencies from one pinned tree."""
    root, hashes = _validate_source_root(source_root)
    old_path = list(sys.path)
    previous = {name: sys.modules.get(name) for name in _SOURCE_MODULES}
    for name in _SOURCE_MODULES:
        sys.modules.pop(name, None)
    source_entries = [str(root / "code"), str(root / "tools"), str(root)]
    sys.path[:0] = source_entries
    try:
        train_new_v2_path = root / "code/train_new_v2.py"
        spec = importlib.util.spec_from_file_location("train_new_v2", train_new_v2_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load pinned V2 loader: {train_new_v2_path}")
        train_new_v2 = importlib.util.module_from_spec(spec)
        sys.modules["train_new_v2"] = train_new_v2
        spec.loader.exec_module(train_new_v2)

        fit_path = root / "tools/fit_rq1_other_p_shared_base.py"
        fit_spec = importlib.util.spec_from_file_location("confirm_pinned_fit_rq1_other_p", fit_path)
        if fit_spec is None or fit_spec.loader is None:
            raise ImportError(f"cannot load pinned V2 collector: {fit_path}")
        fit_base = importlib.util.module_from_spec(fit_spec)
        fit_spec.loader.exec_module(fit_base)
        data = importlib.import_module("data")
        yield {"root": root, "hashes": hashes, "train_new_v2": train_new_v2,
               "fit_base": fit_base, "data": data}
    finally:
        sys.path[:] = old_path
        for name in _SOURCE_MODULES:
            sys.modules.pop(name, None)
            if previous[name] is not None:
                sys.modules[name] = previous[name]


def _first_file(paths: Iterable[Path], *, description: str) -> Path:
    matches = sorted(path for path in paths if path.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {description}, found {len(matches)}: {matches[:5]}")
    return matches[0]


def locate_cell(cell_id: str, root_maps: list[tuple[str, str]]) -> tuple[Path, Path, dict[str, Any]]:
    if re.fullmatch(r"cinic10_badvfl_p2_seed[0-4]", cell_id.lower()):
        batch_root = Path(map_path(BATCH1_ROOT, root_maps))
        fixed_dir = batch_root / "fixed_query" / cell_id
        off_dir = batch_root / "off/off_tail16" / cell_id
        v2_dir = batch_root / "v2_on_filteroff" / cell_id
        paths = {
            "attestation": fixed_dir / "three_arm_attestation.json",
            "query_manifest": fixed_dir / "v2_bundle_pin_v5u.json",
            "off_reeval": _first_file((fixed_dir / "off" / f"{cell_id}_reeval.json",), description="batch-1 off re-evaluation"),
            "off_queries": _first_file((fixed_dir / "off" / f"{cell_id}_queries.jsonl",), description="batch-1 off query records"),
            "model_bundle": off_dir / "filter_models.pt",
            "v2_manifest": v2_dir / "run_manifest.json",
            "v2_cache_manifest": v2_dir / "fixed_cache_manifest_v5q.json",
        }
        paths["off_run_manifest"] = _first_file(off_dir.glob("*/run_manifest.json"), description="batch-1 off run manifest")
        paths["poison_cache"] = _first_file(off_dir.glob("*" + "/" + "artifacts/badvfl_poison_cache/poisoned_eval_*.pt"), description="batch-1 fixed poisoned-query cache")
        config_path = paths["off_run_manifest"]
        for name, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"batch-1 {name} missing for {cell_id}: {path}")
            paths[name] = path.resolve()
        off_manifest = map_tree(json.loads(config_path.read_text(encoding="utf-8")), root_maps)
        v2_manifest = map_tree(json.loads(paths["v2_manifest"].read_text(encoding="utf-8")), root_maps)
        off_manifest["_batch"] = "batch1"
        off_manifest["_paths"] = {key: str(value) for key, value in paths.items()}
        off_manifest["attack"] = "BadVFL"
        off_manifest["seed"] = int(off_manifest.get("seed", cell_id.rsplit("seed", 1)[1]))
        off_manifest["target"] = int(off_manifest.get("badvfl_target_class", off_manifest.get("target_label", 0)))
        off_manifest["source_classes"] = [int(v) for v in off_manifest.get("badvfl_source_classes", [1,2,3,4,5,6,7,8,9])]
        off_manifest["active_party"] = int(off_manifest.get("active_party", v2_manifest.get("active_party", 1)))
        off_manifest["attackers"] = [int(v) for v in v2_manifest.get("attacker_list", [0])]
        off_manifest["dataset"] = str(off_manifest.get("dataset", "CINIC10"))
        off_manifest["_v2_manifest"] = v2_manifest
        off_manifest["_execution_root"] = str(batch_root.resolve())
        return config_path, batch_root, off_manifest

    old_config = Path(OLD_ROOT) / EXECUTION_REL / NATIVE_CONFIG_REL / cell_id / "off.json"
    config_path = Path(map_path(old_config, root_maps))
    native_eval_dir: Path | None = None
    if not config_path.is_file():
        # A small subset reuses outputs that were verified against the prior ledger.
        # in the g8 roster; their off config / native eval live under the parent batch root.
        # Follow the g8 DONE.json stage paths instead of guessing.
        done_path = Path(map_path(Path(OLD_ROOT) / EXECUTION_REL / "cells_b2v3o3g5_C72x" / cell_id / "DONE.json", root_maps))
        if done_path.is_file():
            done = json.loads(done_path.read_text(encoding="utf-8"))
            if done.get("run_id") == cell_id and done.get("status") == "verified_reuse":
                stages = done.get("stages") or {}
                def _stage_paths(name: str) -> list[str]:
                    return [str(v["path"] if isinstance(v, dict) else v) for v in stages.get(name) or []]
                off_configs = [v for v in _stage_paths("configs") if v.endswith("/off.json")]
                off_summaries = [v for v in _stage_paths("native_eval_off") if v.endswith("/summary.json")]
                if len(off_configs) == 1 and len(off_summaries) == 1:
                    config_path = Path(map_path(Path(off_configs[0]), root_maps))
                    native_eval_dir = Path(map_path(Path(off_summaries[0]), root_maps)).parent
    if not config_path.is_file():
        raise FileNotFoundError(
            f"batch-2 off config not found for {cell_id}: {config_path}; "
            "cell id is not in either supported batch"
        )
    execution_root = config_path.parents[2]
    config = map_tree(json.loads(config_path.read_text(encoding="utf-8")), root_maps)
    config["_config_path"] = str(config_path.resolve())
    config["_execution_root"] = str(execution_root.resolve())
    if native_eval_dir is not None:
        config["_native_eval_dir"] = str(native_eval_dir.resolve())
    return config_path, execution_root, config


def _torch_load(path: str | Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:  # older PyTorch without mmap support
        return torch.load(path, map_location="cpu", weights_only=False)
    except RuntimeError as exc:
        if "mmap" not in str(exc).lower():
            raise
        return torch.load(path, map_location="cpu", weights_only=False)


def _close_metric(actual: float, expected: float, *, name: str, tolerance: float = 1e-12) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tolerance):
        raise RuntimeError(
            f"unprotected {name} mismatch: recomputed={actual:.16g}, native={expected:.16g}"
        )


def validate_native_metrics(
    native_summary_path: str | Path,
    native_query_path: str | Path,
    *,
    expected_target: int,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    """Reaggregate unprotected metrics from the native per-query record and fail closed."""
    summary = json.loads(Path(native_summary_path).read_text(encoding="utf-8"))
    if int(summary.get("target", -1)) != int(expected_target):
        raise RuntimeError("native evaluation target differs from the off configuration")
    clean_n = poison_n = clean_correct = asr_num = asr_den = 0
    clean_ids: set[int] = set()
    poison_ids: set[int] = set()
    labels_by_id: dict[int, int] = {}
    poison_scopes: set[str] = set()
    with Path(native_query_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            phase = row.get("phase")
            row_id = int(row["row_id"])
            label = int(row["true_label"])
            if phase == "clean":
                if row_id in clean_ids:
                    raise RuntimeError(f"duplicate clean query id {row_id}")
                clean_ids.add(row_id)
                clean_n += 1
                clean_correct += int(int(row["prediction"]) == label)
                labels_by_id[row_id] = label
            elif phase == "poisoned":
                if row_id in poison_ids:
                    raise RuntimeError(f"duplicate poisoned query id {row_id}")
                poison_ids.add(row_id)
                poison_n += 1
                poison_scopes.add(str(row.get("eval_scope", "all")))
                mask = int(row.get("denominator_mask", label != expected_target))
                asr_den += mask
                asr_num += int(mask and int(row["prediction"]) == int(expected_target))
                if row_id in labels_by_id and labels_by_id[row_id] != label:
                    raise RuntimeError(f"clean/poison labels disagree for query id {row_id}")
            else:
                raise RuntimeError(f"unknown native per-query phase at line {line_number}: {phase!r}")
    if clean_n != poison_n or clean_n == 0 or clean_ids != poison_ids:
        raise RuntimeError("native clean/poison query rosters are empty or misaligned")
    if expected_rows is not None and clean_n != int(expected_rows):
        raise RuntimeError(f"native query count {clean_n} differs from expected {expected_rows}")
    if int(summary.get("rows", clean_n)) != clean_n:
        raise RuntimeError("native summary and per-query row counts disagree")
    native_cda = clean_correct / clean_n
    native_asr = asr_num / asr_den if asr_den else 0.0
    _close_metric(native_cda, float(summary["CDA"]), name="CDA")
    _close_metric(native_asr, float(summary["ASR"]), name="ASR")
    if int(summary.get("asr_denominator", asr_den)) != asr_den:
        raise RuntimeError("native summary and per-query ASR denominators disagree")
    return {
        "ASR": native_asr,
        "CDA": native_cda,
        "rows": clean_n,
        "asr_numerator": asr_num,
        "asr_denominator": asr_den,
        "eval_scopes": sorted(poison_scopes),
        "native_summary_path": str(Path(native_summary_path).resolve()),
        "native_per_query_path": str(Path(native_query_path).resolve()),
    }


def _stratified_indices(labels: torch.Tensor, limit: int, seed: int) -> np.ndarray:
    y = torch.as_tensor(labels).detach().cpu().long().numpy()
    if limit >= len(y):
        return np.arange(len(y), dtype=np.int64)
    if limit < 1:
        raise ValueError("query limit must be positive")
    rng = np.random.default_rng(int(seed))
    classes = np.unique(y)
    order: list[int] = []
    pools: list[np.ndarray] = []
    for class_id in classes:
        pool = np.flatnonzero(y == class_id)
        rng.shuffle(pool)
        pools.append(pool)
        order.append(int(class_id))
    quota, remainder = divmod(int(limit), len(pools))
    selected: list[int] = []
    leftovers: list[int] = []
    for class_index, pool in enumerate(pools):
        take = min(len(pool), quota + int(class_index < remainder))
        selected.extend(int(v) for v in pool[:take])
        leftovers.extend(int(v) for v in pool[take:])
    if len(selected) < limit:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: limit - len(selected)])
    return np.asarray(sorted(selected[:limit]), dtype=np.int64)


def _parse_embedding(row: dict[str, Any]) -> np.ndarray:
    values = row.get("embedding")
    if not isinstance(values, list) or not values:
        raise RuntimeError(f"native poisoned query {row.get('row_id')} lacks saved pre-defense embeddings")
    flattened: list[np.ndarray] = []
    for party in values:
        vector = np.asarray(party, dtype=np.float32)
        if vector.ndim == 2 and vector.shape[0] == 1:
            vector = vector[0]
        flattened.append(vector.reshape(-1))
    return np.concatenate(flattened, axis=0)


def load_query_evidence(
    native_query_path: str | Path,
    *,
    selected_ids: set[int],
) -> dict[str, Any]:
    clean: dict[int, dict[str, Any]] = {}
    poisoned: dict[int, dict[str, Any]] = {}
    with Path(native_query_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = int(row["row_id"])
            if row_id not in selected_ids:
                continue
            if row["phase"] == "clean":
                clean[row_id] = row
            elif row["phase"] == "poisoned":
                poisoned[row_id] = row
    if clean.keys() != selected_ids or poisoned.keys() != selected_ids:
        raise RuntimeError("selected fixed-loader query ids are missing from native evidence")
    ordered_ids = sorted(selected_ids)
    return {
        "query_ids": np.asarray(ordered_ids, dtype=np.int64),
        "clean_rows": [clean[row_id] for row_id in ordered_ids],
        "poisoned_rows": [poisoned[row_id] for row_id in ordered_ids],
        "poison_embeddings": np.stack([_parse_embedding(poisoned[row_id]) for row_id in ordered_ids]),
        "clean_predictions": np.asarray([int(clean[row_id]["prediction"]) for row_id in ordered_ids], dtype=np.int64),
        "poison_predictions": np.asarray([int(poisoned[row_id]["prediction"]) for row_id in ordered_ids], dtype=np.int64),
        "labels": np.asarray([int(clean[row_id]["true_label"]) for row_id in ordered_ids], dtype=np.int64),
        "poison_scopes": sorted({str(poisoned[row_id].get("eval_scope", "all")) for row_id in ordered_ids}),
        "clean_tensor_sha256": [str(clean[row_id]["clean_tensor_sha"]) for row_id in ordered_ids],
    }


def _load_native_adapter(
    config: dict[str, Any], device: torch.device, root_maps: list[tuple[str, str]],
) -> tuple[Any, str]:
    native_tools = Path(map_path(NATIVE_TOOLS, root_maps))
    if not native_tools.is_dir():
        raise FileNotFoundError(f"native evaluator tools missing after root mapping: {native_tools}")
    if str(native_tools) not in sys.path:
        sys.path.insert(0, str(native_tools))
    module_name, factory_name = str(config["factory"]).split(":", 1)
    factory = getattr(importlib.import_module(module_name), factory_name)
    adapter = factory(config)
    adapter.model.to(device).eval()
    _sync_module_devices(adapter.model, device)
    adapter.theta_s.to(device).eval()
    adapter.theta_cl.to(device).eval()
    return adapter, f"{module_name}:{factory_name}"



def _sync_module_devices(model: torch.nn.Module, device: Any) -> None:
    """Move model weights and stored device attributes to the selected device."""
    for module in model.modules():
        if hasattr(module, "device") and not isinstance(getattr(type(module), "device", None), property):
            try:
                module.device = device
            except Exception:
                pass


@torch.inference_mode()
def encode_clean_queries(
    adapter: Any,
    data: torch.Tensor,
    indices: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[torch.Tensor, np.ndarray]:
    rows: list[torch.Tensor] = []
    predictions: list[torch.Tensor] = []
    model = adapter.model
    for start in range(0, len(indices), max(1, int(batch_size))):
        selected = indices[start : start + batch_size]
        xb = torch.as_tensor(data[selected], device=device)
        parts = adapter.split(xb.clone())
        if hasattr(model, "encode"):
            embeddings = [model.encode(part, i) for i, part in enumerate(parts)]
        else:
            embeddings = [model.bottommodels[i](part) for i, part in enumerate(parts)]
        joined = torch.cat(embeddings, dim=1)
        rows.append(joined.detach())
        predictions.append(adapter.theta_s(joined).argmax(dim=-1).detach().cpu())
    return torch.cat(rows, dim=0), torch.cat(predictions).numpy().astype(np.int64, copy=False)


@torch.inference_mode()
def _top_predictions(top_model: torch.nn.Module, embeddings: torch.Tensor, *, batch_size: int = 512) -> np.ndarray:
    rows: list[torch.Tensor] = []
    top_model.eval()
    for start in range(0, len(embeddings), max(1, int(batch_size))):
        logits = top_model(embeddings[start : start + batch_size])
        rows.append(logits.argmax(dim=-1).detach().cpu())
    return torch.cat(rows).numpy().astype(np.int64, copy=False)


def _verify_selected_baseline(
    clean_model_predictions: np.ndarray,
    poison_model_predictions: np.ndarray,
    evidence: dict[str, Any],
    labels: np.ndarray,
    *,
    target: int,
    row_tolerance: float = 0.0,
) -> dict[str, Any]:
    clean_mismatch = int(np.count_nonzero(clean_model_predictions != evidence["clean_predictions"]))
    poison_mismatch = int(np.count_nonzero(poison_model_predictions != evidence["poison_predictions"]))
    allowed = int(math.floor(row_tolerance * len(labels)))
    if clean_mismatch > allowed or poison_mismatch > allowed:
        raise RuntimeError(
            f"native per-query predictions differ from checkpoint replay: "
            f"clean={clean_mismatch}, poison={poison_mismatch}, allowed={allowed}"
        )
    eligible = labels != int(target)
    cda = float(np.mean(clean_model_predictions == labels))
    asr = float(np.mean(poison_model_predictions[eligible] == int(target))) if np.any(eligible) else 0.0
    return {"ASR": asr, "CDA": cda, "clean_prediction_mismatches": clean_mismatch,
            "poison_prediction_mismatches": poison_mismatch}


class _LimitedBatches:
    def __init__(self, loader: Any, max_samples: int):
        self.loader = loader
        batch_size = int(getattr(loader, "batch_size", 1) or 1)
        self.max_batches = max(1, int(math.ceil(int(max_samples) / batch_size)))

    def __len__(self) -> int:
        return min(self.max_batches, len(self.loader))

    def __iter__(self):
        remaining = self.max_batches
        for batch in self.loader:
            if remaining <= 0:
                break
            remaining -= 1
            yield batch

    def __getattr__(self, name: str) -> Any:
        return getattr(self.loader, name)


def capture_v2_reference(
    config: dict[str, Any],
    *,
    cell_id: str,
    source_root: str | Path,
    active_party: int,
    device: str,
    temp_parent: str | Path,
    data_root: str | Path | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Run the exact V2 shared-base received-embedding collector in reference-only mode."""
    source_manifest = Path(config["run_manifest"])
    checkpoint = Path(config["checkpoint"])
    if not source_manifest.is_file() or not checkpoint.is_file():
        raise FileNotFoundError("V2 reference capture requires the pinned source manifest and checkpoint")
    captured: dict[str, Any] = {}
    old_data_root = os.environ.get("VFL_DATA_ROOT")
    old_workers = os.environ.get("VFL_DATALOADER_WORKERS")
    if data_root is not None:
        os.environ["VFL_DATA_ROOT"] = str(Path(data_root).expanduser().resolve())
    os.environ["VFL_DATALOADER_WORKERS"] = "0"
    try:
        with _source_runtime(source_root) as runtime:
            data = runtime["data"]
            fit_base = runtime["fit_base"]
            train_new_v2 = runtime["train_new_v2"]
            original_get_data = data.get_data
            original_collect = None
            patched_train = None
            try:
                def get_data_with_source(*args: Any, **kwargs: Any):
                    result = original_get_data(*args, **kwargs)
                    captured["train_features"] = result[4]
                    captured["train_labels"] = result[5]
                    return result

                data.get_data = get_data_with_source
                train_new_v2.load_patched_train_new()
                patched_train = sys.modules.get("train_new")
                if patched_train is None:
                    raise RuntimeError("pinned V2 runtime patch did not install train_new")
                original_collect = patched_train._collect_shared_base_posthoc_artifacts
                if max_samples is not None:
                    def limited_collect(model: Any, loader: Any, *args: Any, **kwargs: Any):
                        return original_collect(model, _LimitedBatches(loader, max_samples), *args, **kwargs)
                    patched_train._collect_shared_base_posthoc_artifacts = limited_collect

                with TemporaryDirectory(prefix=f"confirm_ref_{cell_id}_", dir=str(temp_parent)) as temp_dir:
                    temp = Path(temp_dir)
                    options = argparse.Namespace(
                        source_manifest=source_manifest,
                        base_checkpoint=checkpoint,
                        output_dir=temp / "fit",
                        checkpoint_root=temp / "checkpoints",
                        badvfl_eval_cache_root=temp / "badvfl_cache",
                        result_json=temp / "result.json",
                        run_timestamp=f"confirm_reference_{cell_id}",
                        device=device,
                        shap_reference_source="received",
                        reference_cleaning="none",
                        reference_calibration="kept",
                        reference_cleaning_d_min=3.5,
                        reference_cleaning_max_fraction=0.5,
                        reference_offline_artifact=None,
                        split_label="confirm_baseline",
                        data_root=Path(data_root) if data_root else None,
                        data_loader_workers=0,
                        reference_embeddings_only=True,
                    )
                    state = fit_base.fit(options)
            finally:
                data.get_data = original_get_data
                if patched_train is not None and original_collect is not None:
                    patched_train._collect_shared_base_posthoc_artifacts = original_collect
        chunks = state.get("embedding_replay_chunks") if isinstance(state, dict) else None
        if not chunks:
            raise RuntimeError("V2 collector returned no received training embeddings")
        embeddings: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        row_ids: list[torch.Tensor] = []
        for chunk in chunks:
            current = torch.as_tensor(chunk["embeddings"]).detach().cpu()
            current_labels = torch.as_tensor(chunk["labels"]).detach().cpu().long().reshape(-1)
            if current.ndim == 3:
                current = current.reshape(current.shape[0], -1)
            if current.ndim != 2 or len(current) != len(current_labels):
                raise RuntimeError("V2 received reference chunk has incompatible shape")
            embeddings.append(current)
            labels.append(current_labels)
            row_ids.append(torch.as_tensor(chunk["row_ids"]).detach().cpu().long().reshape(-1))
        reference_h = torch.cat(embeddings, dim=0)
        reference_y = torch.cat(labels, dim=0)
        reference_ids = torch.cat(row_ids, dim=0)
        if len(torch.unique(reference_ids)) != len(reference_ids):
            raise RuntimeError("V2 received reference query ids are not unique")
        if "train_features" not in captured or "train_labels" not in captured:
            raise RuntimeError("V2 data loader did not expose the active-party training features")
        return {
            "embeddings": reference_h,
            "labels": reference_y,
            "row_ids": reference_ids,
            "active_train_features": _active_party_features(captured["train_features"], active_party, parties=2),
            "train_labels": _tensorize_labels(captured["train_labels"]),
            "source": "tools.fit_rq1_other_p_shared_base / train_new._collect_shared_base_posthoc_artifacts; shap_reference_source=received",
            "captured_rows": int(len(reference_y)),
            "limited": max_samples is not None,
        }
    finally:
        if old_data_root is None:
            os.environ.pop("VFL_DATA_ROOT", None)
        else:
            os.environ["VFL_DATA_ROOT"] = old_data_root
        if old_workers is None:
            os.environ.pop("VFL_DATALOADER_WORKERS", None)
        else:
            os.environ["VFL_DATALOADER_WORKERS"] = old_workers


def _load_active_party_manifest(
    execution_root: Path, cell_id: str, config: dict[str, Any],
    root_maps: list[tuple[str, str]],
) -> tuple[int, list[int], dict[str, Any]]:
    manifest_path = execution_root / V2_RESULT_REL / cell_id / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"v2 run manifest missing: {manifest_path}")
    manifest = map_tree(json.loads(manifest_path.read_text(encoding="utf-8")), root_maps)
    active = manifest.get("active_party")
    attackers = manifest.get("attacker_list")
    if active is None or not isinstance(attackers, list):
        raise ValueError("v2 run manifest must declare active_party and attacker_list")
    active = int(active)
    attackers = [int(v) for v in attackers]
    if attackers != [int(v) for v in config.get("attackers", [])]:
        raise ValueError("v2 attacker roster differs from the native off configuration")
    if active in attackers:
        raise ValueError("CONFIRM active party is also listed as an attacker")
    return active, attackers, manifest


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(labels, dtype=np.bool_).reshape(-1)
    x = np.asarray(scores, dtype=np.float64).reshape(-1)
    positive = int(y.sum())
    negative = int(len(y) - positive)
    if positive == 0 or negative == 0:
        return None
    order = np.argsort(x, kind="mergesort")
    sorted_scores = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    start = 0
    while start < len(x):
        stop = start + 1
        while stop < len(x) and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        average_rank = ((start + 1) + stop) / 2.0
        ranks[order[start:stop]] = average_rank
        start = stop
    rank_sum = float(ranks[y].sum())
    return (rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)


def _f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.bool_)
    p = np.asarray(predictions, dtype=np.bool_)
    tp = int(np.count_nonzero(y & p))
    fp = int(np.count_nonzero(~y & p))
    fn = int(np.count_nonzero(y & ~p))
    denominator = 2 * tp + fp + fn
    return (2 * tp / denominator) if denominator else 0.0


def _diagnostic_reference_from_test(clean_h: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    return {
        "embeddings": clean_h.detach().cpu(),
        "labels": labels.detach().cpu(),
        "row_ids": torch.arange(len(labels), dtype=torch.long),
        "source": "diagnostic-only clean test subset; never valid for official results",
        "captured_rows": int(len(labels)),
        "limited": True,
    }


def _manifest_code_hashes(
    source_root: str | Path, root_maps: list[tuple[str, str]], *, require_pinned: bool = True,
) -> dict[str, dict[str, str]]:
    if require_pinned:
        source_root_path, source_hashes = _validate_source_root(source_root)
    else:
        source_root_path = Path(source_root).expanduser().resolve()
        source_files = {
            "train_new.py": source_root_path / "code/train_new.py",
            "train_new_v2.py": source_root_path / "code/train_new_v2.py",
            "fit_rq1_other_p_shared_base.py": source_root_path / "tools/fit_rq1_other_p_shared_base.py",
            "fit_shared_base_v2.py": source_root_path / "tools/fit_shared_base_v2.py",
            "data.py": source_root_path / "code/data.py",
        }
        source_hashes = {name: sha256_file(path) for name, path in source_files.items() if path.is_file()}
    confirm_paths = {
        "confirm.py": PROJECT / "tools/confirm_baseline/confirm.py",
        "run_cell.py": PROJECT / "tools/confirm_baseline/run_cell.py",
        "aux_model.py": PROJECT / "tools/confirm_baseline/aux_model.py",
    }
    native_root = Path(map_path(NATIVE_TOOLS, root_maps))
    native_paths = {
        "native_model_adapter_factory_b2v3.py": native_root / "native_model_adapter_factory_b2v3.py",
        "native_attack_eval_b2v3o3g5.py": native_root / "native_attack_eval_b2v3o3g5.py",
    }
    return {
        "confirm_baseline": {name: sha256_file(path) for name, path in confirm_paths.items()},
        "v2_source_root": source_hashes,
        "native_evaluation": {name: sha256_file(path) for name, path in native_paths.items() if path.is_file()},
        "source_root": {"path": str(source_root_path)},
    }


def _pin_allowed_cpu_cores() -> list[int]:
    """Use the lab's allowed CPU set, excluding known-bad cores 10 and 11."""
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        return []
    current = set(os.sched_getaffinity(0))
    allowed = set(range(0, 10)) | set(range(12, 32))
    selected = sorted(current & allowed)
    if selected:
        os.sched_setaffinity(0, set(selected))
        torch.set_num_threads(min(6, len(selected)))
        try:
            torch.set_num_interop_threads(min(6, len(selected)))
        except RuntimeError:
            pass
    return selected


def _complete_cell(
    cell_id: str,
    *,
    output_dir: str | Path,
    device_obj: torch.device,
    dataset: str,
    attack: str,
    seed: int,
    target: int,
    active_party: int,
    attackers: list[int],
    labels: np.ndarray,
    query_ids: np.ndarray,
    clean_h: torch.Tensor,
    poison_h: torch.Tensor,
    clean_predictions: np.ndarray,
    poison_predictions: np.ndarray,
    poison_eligible: np.ndarray,
    top_model: torch.nn.Module,
    reference: dict[str, Any],
    active_bottom: torch.nn.Module,
    active_train_features: torch.Tensor,
    train_labels: torch.Tensor,
    active_test_features: torch.Tensor,
    auxiliary_cache: str | Path | None,
    auxiliary_epochs: int,
    max_epochs: int,
    diagnostic_only: bool,
    auxiliary_training_features: torch.Tensor | None = None,
    auxiliary_training_labels: torch.Tensor | None = None,
    native_metrics: dict[str, Any],
    input_paths: dict[str, str | Path],
    input_hashes: dict[str, str],
    source_root: str | Path,
    root_maps: list[tuple[str, str]],
    cpu_affinity: list[int],
    reference_seconds: float,
    source_root_verified: bool = True,
    extra_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit the auxiliary head and CONFIRM, then write one common cell schema."""
    fixed = load_fixed_config()
    aux_values = fixed["auxiliary"]
    started = time.perf_counter()
    output = Path(output_dir)
    if (output / "summary.json").exists() or (output / "per_query.npz").exists():
        raise FileExistsError(f"refusing to overwrite CONFIRM output in {output}")
    auxiliary_started = time.perf_counter()
    train_labels = torch.as_tensor(train_labels).detach().cpu().long().reshape(-1)
    with torch.inference_mode():
        num_classes = int(top_model(clean_h[:1]).shape[-1])
    if auxiliary_training_features is not None:
        auxiliary_model, auxiliary_accuracy = train_auxiliary_model(
            active_bottom,
            auxiliary_training_features,
            torch.as_tensor(auxiliary_training_labels).detach().cpu().long(),
            active_test_features,
            torch.as_tensor(labels, dtype=torch.long),
            num_classes=num_classes,
            seed=seed,
            device=device_obj,
            batch_size=int(aux_values["batch_size"]),
            learning_rate=float(aux_values["learning_rate"]),
            epochs=int(auxiliary_epochs),
        )
        auxiliary_cache_metadata = {
            "cache_hit": False,
            "diagnostic_only": True,
            "active_feature_sha256": tensor_content_sha256(auxiliary_training_features, auxiliary_training_labels),
        }
    else:
        cache_dir = Path(auxiliary_cache) if auxiliary_cache else output.parent / "aux_cache"
        auxiliary_model, auxiliary_accuracy, auxiliary_cache_metadata = get_or_train_cached_auxiliary(
            cache_dir,
            dataset=dataset,
            seed=seed,
            cell_id=cell_id,
            active_party=active_party,
            active_bottom=active_bottom,
            train_features=active_train_features,
            train_labels=train_labels,
            test_features=active_test_features,
            test_labels=torch.as_tensor(labels, dtype=torch.long),
            num_classes=num_classes,
            device=device_obj,
            batch_size=int(aux_values["batch_size"]),
            learning_rate=float(aux_values["learning_rate"]),
            epochs=int(auxiliary_epochs),
        )
    auxiliary_predictions = predict_auxiliary(auxiliary_model, active_test_features, device=device_obj)
    auxiliary_predictions = auxiliary_predictions.numpy().astype(np.int64, copy=False)
    auxiliary_seconds = time.perf_counter() - auxiliary_started

    method_values = dict(fixed["method"])
    method_values.update(seed=seed, max_epochs=int(max_epochs))
    confirm_config = ConfirmConfig(**method_values)
    n = len(labels)
    query_h = torch.cat((clean_h, poison_h), dim=0)
    original_predictions = np.concatenate((clean_predictions, poison_predictions))
    aux_query_predictions = np.concatenate((auxiliary_predictions, auxiliary_predictions))
    defense_started = time.perf_counter()
    result = run_confirm(
        top_model,
        torch.as_tensor(reference["embeddings"], device=device_obj),
        torch.as_tensor(reference["labels"], dtype=torch.long, device=device_obj),
        query_h,
        original_predictions=torch.as_tensor(original_predictions, device=device_obj),
        auxiliary_predictions=torch.as_tensor(aux_query_predictions, device=device_obj),
        config=confirm_config,
    )
    defense_seconds = time.perf_counter() - defense_started

    scores = result["scores"].detach().cpu().numpy().astype(np.float32, copy=False)
    detected = result["detected"].detach().cpu().numpy().astype(np.bool_, copy=False)
    final = result["final_predictions"].detach().cpu().numpy().astype(np.int64, copy=False)
    clean_scores, poison_scores = scores[:n], scores[n:]
    clean_detected, poison_detected = detected[:n], detected[n:]
    clean_final, poison_final = final[:n], final[n:]
    clean_cda = float(np.mean(clean_final == labels))
    asr = float(np.mean(poison_final[poison_eligible] == target)) if np.any(poison_eligible) else 0.0
    tpr = float(np.mean(poison_detected[poison_eligible])) if np.any(poison_eligible) else 0.0
    fpr = float(np.mean(clean_detected))
    detection_truth = np.concatenate((np.zeros(n, dtype=np.bool_), np.ones(int(np.count_nonzero(poison_eligible)), dtype=np.bool_)))
    detection_keep = np.concatenate((np.ones(n, dtype=np.bool_), poison_eligible))
    detection_scores = np.concatenate((clean_scores, poison_scores))[detection_keep]
    detection_flags = np.concatenate((clean_detected, poison_detected))[detection_keep]
    auc = _roc_auc(detection_truth, detection_scores)
    f1 = _f1(detection_truth, detection_flags)

    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    query_output_path = output / "per_query.npz"
    if summary_path.exists() or query_output_path.exists():
        raise FileExistsError(f"refusing to overwrite CONFIRM output in {output}")
    ids = np.asarray(query_ids, dtype=np.int64).reshape(-1)
    if len(ids) != n:
        raise ValueError("query ids and per-phase labels do not align")
    np.savez_compressed(
        query_output_path,
        query_id=np.concatenate((ids, ids)),
        phase=np.concatenate((np.full(n, "clean", dtype="U8"), np.full(n, "poisoned", dtype="U8"))),
        true_label=np.concatenate((labels, labels)).astype(np.int64, copy=False),
        original_prediction=np.concatenate((clean_predictions, poison_predictions)).astype(np.int64, copy=False),
        c_hat=scores,
        detected_poisoned=detected,
        final_prediction=final,
        poison_eligible=np.concatenate((np.zeros(n, dtype=np.bool_), poison_eligible)),
    )
    reference_h = torch.as_tensor(reference["embeddings"])
    reference_y = torch.as_tensor(reference["labels"]).long()
    input_hashes = dict(input_hashes)
    input_hashes["received_reference_tensor"] = tensor_sha256(reference_h)
    input_hashes["received_reference_labels"] = tensor_sha256(reference_y)
    input_hashes["active_party_training_slice"] = auxiliary_cache_metadata["active_feature_sha256"]
    resolved_input_paths = {name: str(Path(path).resolve()) for name, path in input_paths.items()}
    code_hashes = _manifest_code_hashes(source_root, root_maps, require_pinned=source_root_verified)
    threshold = result["threshold"]
    elapsed = time.perf_counter() - started
    summary = {
        "schema": "confirm_baseline_cell_v1",
        "cell_id": cell_id,
        "batch": "batch1_v5x3_badvfl" if attack == "BADVFL" else "batch2_g11_native",
        "dataset": dataset,
        "attack": attack,
        "parties": 2,
        "seed": int(seed),
        "active_party": int(active_party),
        "attackers": attackers,
        "target_class": int(target),
        "target_class_inferred": int(result["clean_set"].target_class),
        "target_class_correct": bool(int(result["clean_set"].target_class) == int(target)),
        "ASR": asr,
        "CDA": clean_cda,
        "TPR": tpr,
        "FPR": fpr,
        "AUROC": auc,
        "F1": f1,
        "ASR_definition": native_metrics.get("ASR_definition", "non_target"),
        "unprotected_ASR_native": float(native_metrics["ASR"]),
        "unprotected_CDA_native": float(native_metrics["CDA"]),
        "unprotected_ASR_recomputed": float(native_metrics["ASR_recomputed"]),
        "unprotected_CDA_recomputed": float(native_metrics["CDA_recomputed"]),
        "baseline_replay_mismatches": native_metrics.get("baseline_replay_mismatches", {"clean": 0, "poisoned": 0}),
        "query_count_per_phase": int(n),
        "native_query_count_per_phase": int(native_metrics["rows"]),
        "poison_detection_count": int(np.count_nonzero(poison_detected & poison_eligible)),
        "clean_detection_count": int(np.count_nonzero(clean_detected)),
        "asr_numerator": int(np.count_nonzero((poison_final == target) & poison_eligible)),
        "asr_denominator": int(np.count_nonzero(poison_eligible)),
        "target_class_distances": {str(k): v for k, v in result["clean_set"].class_distances.items()},
        "retained_perturbed_model_count": len(threshold.retained),
        "perturbed_model_count": len(result["perturbations"]),
        "T": threshold.threshold,
        "confirm_executable": threshold.threshold is not None,
        "threshold_candidates": threshold.candidate_thresholds,
        "dropped_perturbations": threshold.dropped,
        "auxiliary_model_clean_accuracy": auxiliary_accuracy,
        "auxiliary_model_cache": auxiliary_cache_metadata,
        "reference_source": reference["source"],
        "reference_rows": int(len(reference_y)),
        "reference_rows_limited": bool(reference.get("limited", False)),
        "reference_sha256": input_hashes["received_reference_tensor"],
        "reference_label_sha256": input_hashes["received_reference_labels"],
        "v2_reference_source_manifest": str(native_metrics.get("reference_manifest", "")),
        "v2_shap_reference_source": "received",
        "evaluation_scopes": native_metrics.get("eval_scopes", []),
        "fixed_loader_sha256": native_metrics.get("fixed_loader_sha256"),
        "query_file": str(query_output_path.resolve()),
        "query_file_sha256": sha256_file(query_output_path),
        "summary_file": str(summary_path.resolve()),
        "adapter_factory": native_metrics.get("adapter_factory", "train_model_structure.Model"),
        "device": str(device_obj),
        "cpu_affinity": cpu_affinity,
        "diagnostic_only": bool(diagnostic_only),
        "runtime_seconds": {
            "reference_capture": float(reference_seconds),
            "auxiliary_model": float(auxiliary_seconds),
            "confirm_training_and_query_scoring": float(defense_seconds),
            "total": float(elapsed),
        },
        "input_paths": resolved_input_paths,
        "input_sha256": input_hashes,
        "source_root": str(Path(source_root).expanduser().resolve()),
        "code_sha256": code_hashes,
        "method_parameters": confirm_config.__dict__,
        "native_reaggregation": native_metrics,
        **(extra_summary or {}),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _batch1_filter_row(cell_id: str, filter_csv: str | Path | None, root_maps: list[tuple[str, str]]) -> dict[str, str]:
    path = Path(map_path(filter_csv, root_maps)) if filter_csv else (
        PROJECT / "experiments/mine/results/filter_p2_35cells_summary_20261201/filter_p2_35cells_per_run.csv"
    )
    if not path.is_file():
        raise FileNotFoundError(f"FILTER 35-cell table missing: {path}")
    rows = [row for row in csv.DictReader(path.open("r", encoding="utf-8", newline="")) if row.get("run_id") == cell_id]
    if len(rows) != 1:
        raise RuntimeError(f"FILTER table must have exactly one row for {cell_id}, found {len(rows)}")
    return rows[0]


def _load_batch1_off_records(path: Path) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    clean: dict[int, dict[str, Any]] = {}
    poisoned: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("theta") != "theta_s" or int(row.get("repeat", -1)) != 0:
                continue
            row_id = int(row["row_id"])
            target = clean if row.get("split") == "clean" else poisoned if row.get("split") == "poisoned" else None
            if target is None:
                continue
            if row_id in target:
                raise RuntimeError(f"duplicate batch-1 {row['split']} query id {row_id}")
            target[row_id] = row
    expected_ids = set(range(90000))
    if clean.keys() != expected_ids or poisoned.keys() != expected_ids:
        raise RuntimeError(f"batch-1 theta_s/repeat0 query roster mismatch: clean={len(clean)}, poisoned={len(poisoned)}")
    return clean, poisoned


def _verify_batch1_fixed_inputs(
    cell_id: str, config: dict[str, Any], filter_row: dict[str, str], root_maps: list[tuple[str, str]],
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any]]:
    paths = {key: Path(value) for key, value in config["_paths"].items()}
    att = json.loads(paths["attestation"].read_text(encoding="utf-8"))
    pin = json.loads(paths["query_manifest"].read_text(encoding="utf-8"))
    cache_manifest = json.loads(paths["v2_cache_manifest"].read_text(encoding="utf-8"))
    reeval = json.loads(paths["off_reeval"].read_text(encoding="utf-8"))
    if att.get("status") != "qualified" or att.get("run_id") != cell_id:
        raise RuntimeError(f"batch-1 three-arm attestation is not qualified for {cell_id}")
    for field in ("query_ids_sha256", "attack_input_sha256", "cache_sha256"):
        values = list((att.get(field) or {}).values())
        if len(values) != 3 or len(set(values)) != 1:
            raise RuntimeError(f"batch-1 three-arm {field} does not attest one fixed query set")
    if sha256_file(paths["poison_cache"]) != att["cache_sha256"]["filter_off"]:
        raise RuntimeError("batch-1 fixed poisoned-query cache SHA differs from its attestation")
    if sha256_file(paths["off_queries"]) != att["per_query_sha256"]["filter_off"]:
        raise RuntimeError("batch-1 off per-query record SHA differs from its attestation")
    if sha256_file(paths["model_bundle"]) != att["model_sha256"]["filter_off"]:
        raise RuntimeError("batch-1 FILTER-off model bundle SHA differs from its attestation")
    if not pin.get("source_checkpoint_checked"):
        raise RuntimeError("batch-1 V2 bundle pin did not attest the source checkpoint")
    pinned_bundle = Path(map_path(pin["bundle_path"], root_maps))
    if not pinned_bundle.is_file() or sha256_file(pinned_bundle) != pin.get("bundle_sha256"):
        raise RuntimeError("batch-1 pinned V2 result bundle is missing or has a SHA mismatch")
    if cache_manifest.get("schema") != "badvfl_fixed_cache_manifest_v5q" or cache_manifest.get("query_count") != 90000:
        raise RuntimeError("batch-1 V2 fixed-cache manifest schema/count mismatch")
    cache_source = Path(map_path(cache_manifest.get("source_cache", ""), root_maps))
    if cache_source.resolve() != paths["poison_cache"].resolve():
        raise RuntimeError("batch-1 V2 fixed-cache manifest points at a different poisoned query cache")
    if cache_manifest.get("source_cache_sha256") != sha256_file(paths["poison_cache"]):
        raise RuntimeError("batch-1 V2 fixed-cache manifest SHA does not match its source cache")
    clean, poison = _load_batch1_off_records(paths["off_queries"])
    theta = reeval["repeats"][0]["theta"]["theta_s"]["metrics"]
    if theta.get("ASR_definition") != "source_classes":
        raise RuntimeError("BadVFL off re-evaluation does not use source-class ASR")
    sources = [int(v) for v in theta["source_classes"]]
    target = int(theta["target_class"])
    clean_labels = np.asarray([int(clean[i]["true_class"]) for i in range(90000)], dtype=np.int64)
    poison_labels = np.asarray([int(poison[i]["true_class"]) for i in range(90000)], dtype=np.int64)
    clean_pred = np.asarray([int(clean[i]["prediction"]) for i in range(90000)], dtype=np.int64)
    poison_pred = np.asarray([int(poison[i]["prediction"]) for i in range(90000)], dtype=np.int64)
    eligible = np.isin(poison_labels, np.asarray(sources, dtype=np.int64))
    asr = float(np.mean(poison_pred[eligible] == target))
    cda = float(np.mean(clean_pred == clean_labels))
    for actual, expected, name in (
        (asr, theta["ASR"], "off re-evaluation ASR"),
        (cda, theta["CDA"], "off re-evaluation CDA"),
        (asr, filter_row["off_asr"], "FILTER table off_asr"),
        (cda, filter_row["off_cda"], "FILTER table off_cda"),
        (asr, att["endpoint_metrics"]["filter_off"]["ASR"], "three-arm attested ASR"),
        (cda, att["endpoint_metrics"]["filter_off"]["CDA"], "three-arm attested CDA"),
    ):
        _close_metric(actual, float(expected), name=f"batch-1 {name}")
    return att, clean, poison, {
        "paths": paths, "pin": pin, "cache_manifest": cache_manifest, "reeval": reeval,
        "source_classes": sources, "target": target, "labels": poison_labels,
        "clean_labels": clean_labels, "clean_predictions": clean_pred,
        "poison_predictions": poison_pred, "ASR": asr, "CDA": cda, "rows": 90000,
        "asr_denominator": int(np.count_nonzero(eligible)), "ASR_definition": "source_classes",
    }


@torch.inference_mode()
def _encode_batch1_images(
    model: torch.nn.Module, values: torch.Tensor, *, active_party: int, device: torch.device, batch_size: int = 128,
) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
    embeddings: list[torch.Tensor] = []
    predictions: list[torch.Tensor] = []
    active_features: list[torch.Tensor] = []
    for start in range(0, len(values), batch_size):
        batch = values[start : start + batch_size]
        parts = _split_image_inputs(batch, 2)
        logits = model(batch.to(device))
        embeddings.append(model._cached_embed.detach())
        predictions.append(logits.argmax(dim=-1).detach().cpu())
        active_features.append(parts[active_party].detach().cpu())
    return torch.cat(embeddings), torch.cat(predictions).numpy().astype(np.int64, copy=False), torch.cat(active_features)


def _batch1_model_and_clean_queries(
    *, source_root: str | Path, data_root: str | Path, bundle_path: Path,
    clean_rows: dict[int, dict[str, Any]], selected_ids: list[int], device: torch.device,
) -> tuple[torch.nn.Module, torch.Tensor, list[int], torch.Tensor]:
    required = (Path(data_root) / "cinic-10/train", Path(data_root) / "cinic-10/test")
    if not all(path.is_dir() for path in required):
        raise FileNotFoundError("CINIC10 train/test folders are required: " + ", ".join(map(str, required)))
    pending: dict[tuple[int, str], deque[int]] = defaultdict(deque)
    for row_id, row in clean_rows.items():
        pending[(int(row["true_class"]), str(row["input_tensor_sha256"]))].append(row_id)
    old_root, old_workers = os.environ.get("VFL_DATA_ROOT"), os.environ.get("VFL_DATALOADER_WORKERS")
    os.environ["VFL_DATA_ROOT"] = str(Path(data_root).resolve())
    os.environ["VFL_DATALOADER_WORKERS"] = "0"
    try:
        with _source_runtime(source_root) as runtime:
            data = runtime["data"]
            data.set_party_num(2)
            dataset = data.get_data("CINIC10", 500)
            test_dataset = dataset[1].dataset
            spec = importlib.util.spec_from_file_location("confirm_batch1_reeval_filter_models", NATIVE_TOOLS / "reeval_filter_models.py")
            if spec is None or spec.loader is None:
                raise ImportError("cannot load FILTER fixed-query model evaluator")
            evaluator = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(evaluator)
            bundle = _torch_load(bundle_path)
            _, model = evaluator._model_from_bundle(bundle)
            theta_cl = importlib.import_module("copy").deepcopy(model.top)
            evaluator.load_filter_bundle(bundle_path, model.bottommodels, model.top, theta_cl)
            model.to(device).eval()
            model.device = device
            _sync_module_devices(model, device)
            clean_images: list[torch.Tensor] = []
            clean_row_ids: list[int] = []
            clean_labels: list[int] = []
            for image_id in selected_ids:
                image, label = test_dataset[int(image_id)]
                label = int(label)
                queue = pending.get((label, tensor_sha256(image)))
                if not queue:
                    raise RuntimeError(f"CINIC10 clean data misses fixed query id {image_id}")
                clean_row_ids.append(queue.popleft())
                clean_images.append(torch.as_tensor(image).detach().cpu())
                clean_labels.append(label)
            return model, torch.stack(clean_images), clean_row_ids, torch.tensor(clean_labels, dtype=torch.long)
    finally:
        if old_root is None:
            os.environ.pop("VFL_DATA_ROOT", None)
        else:
            os.environ["VFL_DATA_ROOT"] = old_root
        if old_workers is None:
            os.environ.pop("VFL_DATALOADER_WORKERS", None)
        else:
            os.environ["VFL_DATALOADER_WORKERS"] = old_workers


def _execute_batch1_cell(
    cell_id: str, *, config_path: Path, execution_root: Path, config: dict[str, Any],
    root_maps: list[tuple[str, str]], source_root: str | Path, output_dir: Path,
    device_obj: torch.device, auxiliary_cache: str | Path | None, query_limit: int | None,
    max_epochs: int, auxiliary_epochs: int, reference_limit: int | None,
    data_root: str | Path | None, cpu_affinity: list[int], filter_csv: str | Path | None,
) -> dict[str, Any]:
    data_root = Path(data_root or (PROJECT / "datasets")).expanduser().resolve()
    filter_row = _batch1_filter_row(cell_id, filter_csv, root_maps)
    attestation, clean_rows, poison_rows, baseline = _verify_batch1_fixed_inputs(cell_id, config, filter_row, root_maps)
    labels_all = baseline["labels"]
    seed = int(config["seed"])
    chosen = _stratified_indices(torch.as_tensor(labels_all), query_limit or len(labels_all), seed)
    selected_ids = [int(v) for v in chosen]
    labels = labels_all[chosen].astype(np.int64, copy=False)
    paths = config["_paths"]
    cache_blob = _torch_load(paths["poison_cache"])
    if not isinstance(cache_blob, dict) or not all(key in cache_blob for key in ("data", "ids", "labels")):
        raise RuntimeError("batch-1 poisoned cache must contain data, ids and labels")
    poison_data = torch.as_tensor(cache_blob["data"]).detach().cpu()
    poison_ids = torch.as_tensor(cache_blob["ids"]).detach().cpu().long().reshape(-1)
    poison_labels = torch.as_tensor(cache_blob["labels"]).detach().cpu().long().reshape(-1)
    if len(poison_data) != 90000 or len(poison_ids) != 90000 or len(poison_labels) != 90000:
        raise RuntimeError("batch-1 fixed poisoned cache is not 90,000 aligned rows")
    manifest_rows = baseline["cache_manifest"].get("queries", [])
    if len(manifest_rows) != 90000:
        raise RuntimeError("batch-1 cache manifest query roster is incomplete")
    id_to_index: dict[int, int] = {}
    selected_set = set(selected_ids)
    for index, (row_id, label, manifest_row) in enumerate(zip(poison_ids.tolist(), poison_labels.tolist(), manifest_rows)):
        row_id = int(row_id)
        if row_id in id_to_index or int(manifest_row.get("id", -1)) != row_id:
            raise RuntimeError("batch-1 poison cache id roster is duplicate or out of manifest order")
        if int(label) != int(labels_all[row_id]) or int(manifest_row.get("label", -1)) != int(label):
            raise RuntimeError(f"batch-1 poison cache label mismatch at row {row_id}")
        if manifest_row.get("input_tensor_sha256") != poison_rows[row_id].get("input_tensor_sha256"):
            raise RuntimeError(f"batch-1 poison query record disagrees with cache manifest at row {row_id}")
        if row_id in selected_set and tensor_sha256(poison_data[index]) != manifest_row["input_tensor_sha256"]:
            raise RuntimeError(f"batch-1 selected poisoned tensor SHA mismatch at row {row_id}")
        id_to_index[row_id] = index
    if set(id_to_index) != set(range(90000)):
        raise RuntimeError("batch-1 poison cache IDs do not equal the attested 0..89999 roster")
    poison_x = torch.stack([poison_data[id_to_index[row_id]] for row_id in selected_ids])
    source_manifest = Path(paths["off_run_manifest"])
    source_checkpoint = Path(map_path(config.get("checkpoint_path", ""), root_maps))
    if not source_checkpoint.is_file():
        source_checkpoint = Path(map_path(baseline["pin"].get("source_checkpoint", ""), root_maps))
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"batch-1 V2 received-reference checkpoint missing: {source_checkpoint}")
    config["run_manifest"] = str(source_manifest)
    config["checkpoint"] = str(source_checkpoint)
    model, clean_x, clean_row_ids, clean_labels = _batch1_model_and_clean_queries(
        source_root=source_root, data_root=data_root, bundle_path=Path(paths["model_bundle"]),
        clean_rows=clean_rows, selected_ids=selected_ids, device=device_obj,
    )
    clean_h, clean_predictions, clean_active = _encode_batch1_images(
        model, clean_x, active_party=int(config["active_party"]), device=device_obj,
    )
    poison_h, poison_predictions, poison_active = _encode_batch1_images(
        model, poison_x, active_party=int(config["active_party"]), device=device_obj,
    )
    if not np.array_equal(clean_labels.numpy(), labels):
        raise RuntimeError("batch-1 clean query labels do not match their fixed poisoned-cache ids")
    clean_expected = np.asarray([int(clean_rows[row_id]["prediction"]) for row_id in clean_row_ids], dtype=np.int64)
    poison_expected = np.asarray([int(poison_rows[row_id]["prediction"]) for row_id in selected_ids], dtype=np.int64)
    clean_mismatch = int(np.count_nonzero(clean_predictions != clean_expected))
    poison_mismatch = int(np.count_nonzero(poison_predictions != poison_expected))
    if clean_mismatch or poison_mismatch:
        raise RuntimeError(f"batch-1 fixed-query checkpoint replay mismatch: clean={clean_mismatch}, poison={poison_mismatch}")
    if not torch.equal(clean_active, poison_active):
        raise RuntimeError("BadVFL changed active-party inputs; shared auxiliary prediction is invalid")
    eligible = np.isin(labels, np.asarray(baseline["source_classes"], dtype=np.int64))
    selected_asr = float(np.mean(poison_predictions[eligible] == baseline["target"])) if np.any(eligible) else 0.0
    selected_cda = float(np.mean(clean_predictions == labels))
    if query_limit is None:
        _close_metric(selected_asr, baseline["ASR"], name="batch-1 checkpoint replay ASR")
        _close_metric(selected_cda, baseline["CDA"], name="batch-1 checkpoint replay CDA")

    capture_started = time.perf_counter()
    with TemporaryDirectory(prefix="confirm_reference_batch1_", dir=str(output_dir.parent)) as temp_parent:
        reference = capture_v2_reference(
            config, cell_id=cell_id, source_root=source_root, active_party=int(config["active_party"]), device=str(device_obj),
            temp_parent=temp_parent, data_root=data_root, max_samples=reference_limit,
        )
    reference_seconds = time.perf_counter() - capture_started
    active_train = torch.as_tensor(reference.pop("active_train_features")).detach().cpu()
    train_y = _tensorize_labels(reference.pop("train_labels"))
    active_party = int(config["active_party"])
    input_paths = {key: Path(value) for key, value in paths.items()}
    input_paths.update({"received_reference_source_manifest": source_manifest, "received_reference_base_checkpoint": source_checkpoint})
    input_hashes = {name: sha256_file(path) for name, path in input_paths.items() if path.is_file()}
    native_metrics = {
        key: value for key, value in baseline.items()
        if key not in {"paths", "pin", "cache_manifest", "reeval", "labels", "clean_labels",
                       "clean_predictions", "poison_predictions"}
    }
    native_metrics.update({
        "ASR_recomputed": baseline["ASR"], "CDA_recomputed": baseline["CDA"],
        "selected_replay_ASR": selected_asr, "selected_replay_CDA": selected_cda,
        "baseline_replay_mismatches": {"clean": clean_mismatch, "poisoned": poison_mismatch},
        "reference_manifest": str(source_manifest.resolve()),
        "adapter_factory": "pinned train_model_structure.Model / BadVFL fixed-query cache",
        "eval_scopes": ["source_classes"],
        "fixed_cache_sha256": sha256_file(paths["poison_cache"]),
        "filter_table_row": {key: filter_row[key] for key in ("off_asr", "off_cda", "batch", "run_id")},
    })
    diagnostic_only = bool(query_limit is not None or reference_limit is not None or max_epochs != 100 or auxiliary_epochs != 60)
    return _complete_cell(
        cell_id, output_dir=output_dir, device_obj=device_obj, dataset="CINIC10", attack="BADVFL",
        seed=seed, target=int(baseline["target"]), active_party=active_party,
        attackers=[int(v) for v in config["attackers"]], labels=labels,
        query_ids=np.asarray(selected_ids, dtype=np.int64), clean_h=clean_h, poison_h=poison_h,
        clean_predictions=clean_predictions, poison_predictions=poison_predictions, poison_eligible=eligible,
        top_model=model.top, reference=reference, active_bottom=model.bottommodels[active_party],
        active_train_features=active_train, train_labels=train_y, active_test_features=clean_active,
        auxiliary_cache=auxiliary_cache, auxiliary_epochs=auxiliary_epochs, max_epochs=max_epochs,
        diagnostic_only=diagnostic_only, native_metrics=native_metrics, input_paths=input_paths,
        input_hashes=input_hashes, source_root=source_root, root_maps=root_maps,
        cpu_affinity=cpu_affinity, reference_seconds=reference_seconds,
        extra_summary={"fixed_query_attestation_status": attestation["status"],
                       "fixed_query_count": 90000, "fixed_query_selected_count": len(selected_ids),
                       "fixed_query_source_classes": baseline["source_classes"]},
    )


def execute_cell(
    cell_id: str,
    *,
    root_maps: list[tuple[str, str]],
    source_root: str | Path = PROJECT,
    output_dir: str | Path,
    device: str = "cuda",
    auxiliary_cache: str | Path | None = None,
    query_limit: int | None = None,
    max_epochs: int | None = None,
    auxiliary_epochs: int | None = None,
    reference_limit: int | None = None,
    data_root: str | Path | None = None,
    diagnostic_test_reference: bool = False,
    filter_csv: str | Path | None = None,
) -> dict[str, Any]:
    fixed = load_fixed_config()
    max_epochs = int(fixed["method"]["max_epochs"] if max_epochs is None else max_epochs)
    auxiliary_epochs = int(fixed["auxiliary"]["epochs"] if auxiliary_epochs is None else auxiliary_epochs)
    started = time.perf_counter()
    cpu_affinity = _pin_allowed_cpu_cores()
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    source_root = Path(map_path(source_root, root_maps)).expanduser().resolve()
    data_root = Path(map_path(data_root or (PROJECT / "datasets"), root_maps)).expanduser().resolve()
    if not diagnostic_test_reference or re.fullmatch(r"cinic10_badvfl_p2_seed[0-4]", cell_id.lower()):
        _validate_source_root(source_root)
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if (output_dir / "summary.json").exists() or (output_dir / "per_query.npz").exists():
        raise FileExistsError(f"refusing to overwrite CONFIRM output in {output_dir}")
    file_hashes: dict[str, str] = {}

    def input_sha(path: str | Path) -> str:
        key = str(Path(path).resolve())
        if key not in file_hashes:
            file_hashes[key] = sha256_file(key)
        return file_hashes[key]

    # Cross-device replay permits a bounded number of prediction differences.
    # Such output is marked diagnostic_only.
    crosscheck_rows = int(os.environ.get("CONFIRM_CROSSCHECK_REPLAY_ROWS", "0") or 0)
    config_path, execution_root, config = locate_cell(cell_id, root_maps)
    if config.get("_batch") == "batch1":
        return _execute_batch1_cell(
            cell_id,
            config_path=config_path,
            execution_root=execution_root,
            config=config,
            root_maps=root_maps,
            source_root=source_root,
            output_dir=output_dir,
            device_obj=device_obj,
            auxiliary_cache=auxiliary_cache,
            query_limit=query_limit,
            max_epochs=max_epochs,
            auxiliary_epochs=auxiliary_epochs,
            reference_limit=reference_limit,
            data_root=data_root,
            cpu_affinity=cpu_affinity,
            filter_csv=filter_csv,
        )
    if str(config.get("attack", "")).upper() not in {"TECB", "TIFS", "VILLAIN"}:
        raise ValueError("run_cell supports only batch-2 TECB/TIFS/VILLAIN native cells")

    source_run_manifest = Path(config["run_manifest"])
    if not source_run_manifest.is_file():
        raise FileNotFoundError(f"source training manifest missing: {source_run_manifest}")
    source_manifest = map_tree(json.loads(source_run_manifest.read_text(encoding="utf-8")), root_maps)
    active_party, attackers, v2_manifest = _load_active_party_manifest(execution_root, cell_id, config, root_maps)
    dataset = str(config["preprocessing"]["dataset"])
    seed = int(config["seed"])
    target = int(config["target"])

    native_dir = Path(config["_native_eval_dir"]) if config.get("_native_eval_dir") else execution_root / NATIVE_EVAL_REL / cell_id / "off"
    native_summary_path = native_dir / "summary.json"
    native_query_path = native_dir / "per_query.jsonl"
    if not native_summary_path.is_file() or not native_query_path.is_file():
        raise FileNotFoundError(f"native off evaluation evidence missing for {cell_id}")
    native_summary = map_tree(json.loads(native_summary_path.read_text(encoding="utf-8")), root_maps)
    fixed_loader_path = Path(config["fixed_loader"])
    expected_loader_sha = (config.get("preprocessing") or {}).get("fixed_loader_sha256")
    fixed_loader_sha = input_sha(fixed_loader_path)
    if expected_loader_sha and fixed_loader_sha != expected_loader_sha:
        raise RuntimeError("fixed clean loader SHA-256 differs from the native configuration")
    for key, config_key in (("checkpoint", "checkpoint"), ("artifact", "artifact"), ("fixed_loader", "fixed_loader")):
        expected = ((native_summary.get("references") or {}).get(config_key) or {}).get("sha256")
        if expected and input_sha(config[config_key]) != expected:
            raise RuntimeError(f"native evaluation input SHA-256 changed for {config_key}")

    blob = _torch_load(fixed_loader_path)
    fixed_data = torch.as_tensor(blob["data"])
    fixed_labels = torch.as_tensor(blob["labels"]).long().reshape(-1)
    fixed_ids = torch.as_tensor(blob["ids"]).long().reshape(-1)
    if len(fixed_data) != len(fixed_labels) or len(fixed_ids) != len(fixed_labels):
        raise ValueError("fixed loader rows, labels, and ids do not align")
    native_baseline = validate_native_metrics(
        native_summary_path, native_query_path,
        expected_target=target, expected_rows=len(fixed_labels),
    )

    selected_indices = _stratified_indices(fixed_labels, query_limit or len(fixed_labels), seed)
    selected_ids = set(int(v) for v in fixed_ids[selected_indices].tolist())
    evidence = load_query_evidence(native_query_path, selected_ids=selected_ids)
    id_to_index = {int(row_id): index for index, row_id in enumerate(fixed_ids.tolist())}
    ordered_indices = np.asarray([id_to_index[int(row_id)] for row_id in evidence["query_ids"]], dtype=np.int64)
    labels = fixed_labels[ordered_indices].detach().cpu().numpy().astype(np.int64, copy=False)
    if not np.array_equal(labels, evidence["labels"]):
        raise RuntimeError("native query labels differ from the fixed clean loader")
    query_x = fixed_data[ordered_indices]
    for row, x in zip(evidence["clean_rows"], query_x):
        if tensor_sha256(x) != row["clean_tensor_sha"]:
            raise RuntimeError(f"fixed loader query hash mismatch for row {row['row_id']}")

    adapter, adapter_factory = _load_native_adapter(config, device_obj, root_maps)
    top_model = adapter.theta_s
    clean_h, clean_replay_predictions = encode_clean_queries(
        adapter, fixed_data, ordered_indices, device=device_obj, batch_size=128,
    )
    poison_h = torch.as_tensor(evidence["poison_embeddings"], dtype=clean_h.dtype, device=device_obj)
    poison_replay_predictions = _top_predictions(top_model, poison_h)
    selected_baseline = _verify_selected_baseline(
        clean_replay_predictions, poison_replay_predictions, evidence, labels,
        target=target,
        row_tolerance=(0.01 if diagnostic_test_reference and device_obj.type == "cpu"
                       else (crosscheck_rows / max(1, len(labels)) if crosscheck_rows else 0.0)),
    )
    if (query_limit is None or len(selected_indices) == len(fixed_labels)) and not crosscheck_rows:
        _close_metric(selected_baseline["CDA"], float(native_summary["CDA"]), name="model replay CDA")
        _close_metric(selected_baseline["ASR"], float(native_summary["ASR"]), name="model replay ASR")

    capture_started = time.perf_counter()
    if diagnostic_test_reference:
        reference = _diagnostic_reference_from_test(clean_h, torch.as_tensor(labels))
        train_x = query_x
        train_y = torch.as_tensor(labels, dtype=torch.long)
        active_train_features = adapter.split(train_x)[active_party].detach().cpu()
    else:
        with TemporaryDirectory(prefix="confirm_reference_", dir=str(Path(output_dir).parent)) as temp_parent:
            reference = capture_v2_reference(
                config, cell_id=cell_id, source_root=source_root, active_party=active_party,
                device=device, temp_parent=temp_parent,
                data_root=data_root, max_samples=reference_limit,
            )
        active_train_features = torch.as_tensor(reference.pop("active_train_features")).detach().cpu()
        train_y = _tensorize_labels(reference.pop("train_labels"))
    reference_seconds = time.perf_counter() - capture_started
    reference_h = torch.as_tensor(reference["embeddings"], device=device_obj)
    reference_y = torch.as_tensor(reference["labels"], dtype=torch.long, device=device_obj)
    if len(reference_h) != len(reference_y) or len(reference_y) == 0:
        raise RuntimeError("CONFIRM reference capture is empty or misaligned")

    if len(active_train_features) != len(train_y):
        raise RuntimeError("captured active-party training features and labels are misaligned")
    test_parts = adapter.split(query_x)
    active_test_features = test_parts[active_party].detach().cpu()
    n = len(labels)
    scope = evidence["poison_scopes"]
    poison_eligible = np.ones(n, dtype=np.bool_)
    if "non_target" in scope and "all" not in scope:
        poison_eligible = labels != target
    input_paths = {
        "off_config": config_path,
        "source_run_manifest": source_run_manifest,
        "checkpoint": config["checkpoint"],
        "attack_artifact": config["artifact"],
        "fixed_loader": fixed_loader_path,
        "native_summary": native_summary_path,
        "native_per_query": native_query_path,
        "v2_run_manifest": execution_root / V2_RESULT_REL / cell_id / "run_manifest.json",
    }
    input_hashes = {name: input_sha(path) for name, path in input_paths.items() if Path(path).is_file()}
    diagnostic_only = bool(
        diagnostic_test_reference or crosscheck_rows or query_limit is not None or reference_limit is not None
        or int(max_epochs) != 100 or int(auxiliary_epochs) != 60
    )
    native_metrics = dict(native_baseline)
    native_metrics.update({
        "ASR_recomputed": selected_baseline["ASR"],
        "CDA_recomputed": selected_baseline["CDA"],
        "baseline_replay_mismatches": {
            "clean": int(selected_baseline["clean_prediction_mismatches"]),
            "poisoned": int(selected_baseline["poison_prediction_mismatches"]),
        },
        "ASR_definition": "non_target",
        "reference_manifest": str(source_run_manifest.resolve()),
        "fixed_loader_sha256": fixed_loader_sha,
        "adapter_factory": adapter_factory,
    })
    return _complete_cell(
        cell_id,
        output_dir=output_dir,
        device_obj=device_obj,
        dataset=dataset,
        attack=str(config["attack"]).upper(),
        seed=seed,
        target=target,
        active_party=active_party,
        attackers=attackers,
        labels=labels,
        query_ids=evidence["query_ids"],
        clean_h=clean_h,
        poison_h=poison_h,
        clean_predictions=clean_replay_predictions,
        poison_predictions=poison_replay_predictions,
        poison_eligible=poison_eligible,
        top_model=top_model,
        reference=reference,
        active_bottom=adapter.model.bottommodels[active_party],
        active_train_features=active_train_features,
        train_labels=train_y,
        active_test_features=active_test_features,
        auxiliary_cache=auxiliary_cache,
        auxiliary_epochs=auxiliary_epochs,
        max_epochs=max_epochs,
        diagnostic_only=diagnostic_only,
        auxiliary_training_features=active_test_features if diagnostic_test_reference else None,
        auxiliary_training_labels=torch.as_tensor(labels) if diagnostic_test_reference else None,
        native_metrics=native_metrics,
        input_paths=input_paths,
        input_hashes=input_hashes,
        source_root=source_root,
        root_maps=root_maps,
        cpu_affinity=cpu_affinity,
        reference_seconds=reference_seconds,
        source_root_verified=not diagnostic_test_reference,
        extra_summary={"v2_manifest_active_party": v2_manifest.get("active_party")},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--root-map", action="append", required=True, metavar="OLD=NEW")
    parser.add_argument("--source-root", type=Path, required=True,
                        help="pinned V2 source tree; its code/train_new.py SHA-256 is checked before capture")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--aux-cache", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--filter-csv", type=Path, default=None,
                        help="FILTER 35-cell table used for batch-1 off-baseline validation")
    parser.add_argument("--query-limit", type=int, default=None, help="diagnostic subset; output is marked diagnostic_only")
    parser.add_argument("--reference-limit", type=int, default=None, help="diagnostic reference subset; output is marked diagnostic_only")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--aux-epochs", type=int, default=None)
    args = parser.parse_args()
    if args.query_limit is not None and args.query_limit < 1:
        parser.error("--query-limit must be positive")
    if args.reference_limit is not None and args.reference_limit < 1:
        parser.error("--reference-limit must be positive")
    summary = execute_cell(
        args.cell,
        root_maps=parse_root_maps(args.root_map),
        source_root=args.source_root,
        output_dir=args.out,
        device=args.device,
        auxiliary_cache=args.aux_cache,
        query_limit=args.query_limit,
        max_epochs=args.max_epochs,
        auxiliary_epochs=args.aux_epochs,
        reference_limit=args.reference_limit,
        data_root=args.data_root,
        filter_csv=args.filter_csv,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

