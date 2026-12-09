"""Run GBD on one CONFIRM-aligned batch-1 or batch-2 cell."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT / "baselines" / "confirm"), str(PROJECT / "code")]

from baselines.confirm import run_cell as confirm  # noqa: E402
from baselines.gbd.gbd import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_REPEAT_TIMES,
    DEFAULT_THRESHOLD,
    evaluate_gbd,
)


CONFIRM_ROOT = Path("outputs/confirm")
DEFAULT_PRS = (0.1, 0.5)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _blocks_from_joined(embeddings: torch.Tensor, parties: int = 2) -> list[torch.Tensor]:
    value = torch.as_tensor(embeddings)
    if value.ndim != 2 or value.shape[1] % int(parties):
        raise ValueError(f"joined embedding width {tuple(value.shape)} is not divisible by {parties} parties")
    width = value.shape[1] // int(parties)
    if width < 1:
        raise ValueError("empty party embedding")
    return [value[:, party * width : (party + 1) * width].contiguous() for party in range(int(parties))]


def _assert_metric(actual: float, expected: float, *, name: str, tolerance: float = 1e-12) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tolerance):
        raise RuntimeError(f"{name} mismatch: replay={actual:.16g}, recorded={expected:.16g}")


def _batch2_trigger_eligibility(
    labels: np.ndarray,
    *,
    target: int,
    native_asr_denominator: int,
) -> np.ndarray:
    """Use the batch-2 native ASR contract, independent of poison eval scopes."""
    values = np.asarray(labels, dtype=np.int64)
    eligible = values != int(target)
    observed_denominator = int(np.count_nonzero(eligible))
    expected_denominator = int(native_asr_denominator)
    if observed_denominator != expected_denominator:
        raise RuntimeError(
            "batch-2 native ASR denominator mismatch: "
            f"eligible labels={observed_denominator}, native summary={expected_denominator}"
        )
    return eligible


def _confirm_consistency(
    cell_id: str,
    *,
    root_maps: list[tuple[str, str]],
    asr: float,
    acc: float,
    query_count: int,
    confirm_root: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(confirm.map_path(confirm_root or CONFIRM_ROOT, root_maps))
    summary_path = root / cell_id / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"CONFIRM baseline result required for replay consistency check: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("cell_id") != cell_id or summary.get("schema") != "confirm_baseline_cell_v1":
        raise RuntimeError(f"CONFIRM summary schema/cell mismatch at {summary_path}")
    if summary.get("diagnostic_only") or int(summary.get("query_count_per_phase", -1)) != int(query_count):
        raise RuntimeError("CONFIRM result is diagnostic or its query count differs from this GBD replay")
    comparisons: dict[str, Any] = {}
    for output_name, actual in (("unprotected_ASR_native", asr),
                                ("unprotected_CDA_native", acc)):
        if output_name not in summary:
            raise RuntimeError(f"CONFIRM summary lacks {output_name}: {summary_path}")
        expected = float(summary[output_name])
        _assert_metric(actual, expected, name=f"CONFIRM {output_name}")
        comparisons[output_name] = {"gbd_replay": float(actual), "confirm": expected, "absolute_difference": abs(float(actual) - expected)}
    return {
        "passed": True,
        "confirm_summary": str(summary_path.resolve()),
        "confirm_summary_sha256": sha256_file(summary_path),
        "comparisons": comparisons,
    }


def _load_batch1(
    cell_id: str,
    *,
    config: dict[str, Any],
    root_maps: list[tuple[str, str]],
    source_root: Path,
    data_root: Path,
    device: torch.device,
    filter_csv: str | Path | None,
) -> dict[str, Any]:
    filter_row = confirm._batch1_filter_row(cell_id, filter_csv, root_maps)
    attestation, clean_rows, poison_rows, baseline = confirm._verify_batch1_fixed_inputs(
        cell_id, config, filter_row, root_maps,
    )
    query_ids = list(range(int(baseline["rows"])))
    labels = np.asarray(baseline["labels"], dtype=np.int64)
    paths = config["_paths"]
    cache_blob = confirm._torch_load(paths["poison_cache"])
    poison_data = torch.as_tensor(cache_blob["data"]).detach().cpu()
    poison_ids = torch.as_tensor(cache_blob["ids"]).detach().cpu().long().reshape(-1)
    poison_labels = torch.as_tensor(cache_blob["labels"]).detach().cpu().long().reshape(-1)
    manifest_rows = baseline["cache_manifest"].get("queries", [])
    if len(poison_data) != len(query_ids) or len(poison_ids) != len(query_ids) or len(poison_labels) != len(query_ids):
        raise RuntimeError("BadVFL fixed poisoned cache is not 90,000 aligned rows")
    if len(manifest_rows) != len(query_ids):
        raise RuntimeError("BadVFL fixed-cache manifest query roster is incomplete")
    id_to_index: dict[int, int] = {}
    for index, (row_id, label, manifest_row) in enumerate(zip(poison_ids.tolist(), poison_labels.tolist(), manifest_rows)):
        row_id = int(row_id)
        if row_id in id_to_index or int(manifest_row.get("id", -1)) != row_id:
            raise RuntimeError("BadVFL poison cache IDs are duplicate or out of manifest order")
        if int(label) != int(labels[row_id]) or int(manifest_row.get("label", -1)) != int(label):
            raise RuntimeError(f"BadVFL poison cache label mismatch at row {row_id}")
        if manifest_row.get("input_tensor_sha256") != poison_rows[row_id].get("input_tensor_sha256"):
            raise RuntimeError(f"BadVFL poison query record disagrees with manifest at row {row_id}")
        if confirm.tensor_sha256(poison_data[index]) != manifest_row["input_tensor_sha256"]:
            raise RuntimeError(f"BadVFL poisoned tensor SHA mismatch at row {row_id}")
        id_to_index[row_id] = index
    if set(id_to_index) != set(query_ids):
        raise RuntimeError("BadVFL poison cache IDs do not equal the attested roster")
    poison_x = torch.stack([poison_data[id_to_index[row_id]] for row_id in query_ids])
    if not np.array_equal(poison_labels[[id_to_index[row_id] for row_id in query_ids]].numpy(), labels):
        raise RuntimeError("BadVFL fixed poisoned cache labels differ from the attested rows")

    model, clean_x, clean_row_ids, clean_labels = confirm._batch1_model_and_clean_queries(
        source_root=source_root,
        data_root=data_root,
        bundle_path=Path(paths["model_bundle"]),
        clean_rows=clean_rows,
        selected_ids=query_ids,
        device=device,
    )
    clean_h, clean_predictions, _ = confirm._encode_batch1_images(
        model, clean_x, active_party=int(config["active_party"]), device=device,
    )
    poison_h, poison_predictions, _ = confirm._encode_batch1_images(
        model, poison_x, active_party=int(config["active_party"]), device=device,
    )
    expected_clean = np.asarray([int(clean_rows[row_id]["prediction"]) for row_id in clean_row_ids], dtype=np.int64)
    expected_poison = np.asarray([int(poison_rows[row_id]["prediction"]) for row_id in query_ids], dtype=np.int64)
    clean_mismatches = int(np.count_nonzero(clean_predictions != expected_clean))
    poison_mismatches = int(np.count_nonzero(poison_predictions != expected_poison))
    if clean_mismatches or poison_mismatches:
        raise RuntimeError(f"BadVFL checkpoint replay mismatch: clean={clean_mismatches}, trigger={poison_mismatches}")
    if not np.array_equal(clean_labels.numpy(), labels):
        raise RuntimeError("BadVFL clean image labels differ from attested row order")

    eligible = np.isin(labels, np.asarray(baseline["source_classes"], dtype=np.int64))
    replay_asr = float(np.mean(poison_predictions[eligible] == int(baseline["target"])))
    replay_acc = float(np.mean(clean_predictions == labels))
    _assert_metric(replay_asr, float(baseline["ASR"]), name="BadVFL ASR")
    _assert_metric(replay_acc, float(baseline["CDA"]), name="BadVFL ACC")
    return {
        "dataset": "CINIC10",
        "attack": "BadVFL",
        "seed": int(config["seed"]),
        "target": int(baseline["target"]),
        "active_party": int(config["active_party"]),
        "clean_blocks": _blocks_from_joined(clean_h),
        "trigger_blocks_all": _blocks_from_joined(poison_h),
        "clean_labels": labels,
        "clean_predictions": clean_predictions,
        "trigger_predictions_all": poison_predictions,
        "trigger_eligible": eligible,
        "clean_query_ids": np.asarray(clean_row_ids, dtype=np.int64),
        "trigger_query_ids": np.asarray(query_ids, dtype=np.int64),
        "top_model": model.top,
        "unprotected_ASR": replay_asr,
        "unprotected_ACC": replay_acc,
        "query_count": len(labels),
        "baseline_replay_mismatches": {"clean": clean_mismatches, "trigger": poison_mismatches},
        "attestation_status": attestation["status"],
        "input_paths": {key: str(Path(path).resolve()) for key, path in paths.items()},
        "input_sha256": {key: sha256_file(path) for key, path in paths.items()},
        "adapter_factory": "pinned FILTER model bundle / BadVFL fixed-query cache",
    }


def _load_batch2(
    cell_id: str,
    *,
    config_path: Path,
    execution_root: Path,
    config: dict[str, Any],
    root_maps: list[tuple[str, str]],
    device: torch.device,
) -> dict[str, Any]:
    source_run_manifest = Path(config["run_manifest"])
    if not source_run_manifest.is_file():
        raise FileNotFoundError(f"source training manifest missing: {source_run_manifest}")
    active_party, attackers, _ = confirm._load_active_party_manifest(execution_root, cell_id, config, root_maps)
    dataset = str(config["preprocessing"]["dataset"])
    target = int(config["target"])
    native_dir = Path(config["_native_eval_dir"]) if config.get("_native_eval_dir") else execution_root / confirm.NATIVE_EVAL_REL / cell_id / "off"
    native_summary_path = native_dir / "summary.json"
    native_query_path = native_dir / "per_query.jsonl"
    if not native_summary_path.is_file() or not native_query_path.is_file():
        raise FileNotFoundError(f"native off evaluation evidence missing for {cell_id}")
    native_summary = json.loads(native_summary_path.read_text(encoding="utf-8"))
    fixed_loader_path = Path(config["fixed_loader"])
    loader_hash = sha256_file(fixed_loader_path)
    expected_loader_hash = (config.get("preprocessing") or {}).get("fixed_loader_sha256")
    if expected_loader_hash and loader_hash != expected_loader_hash:
        raise RuntimeError("fixed clean loader SHA-256 differs from native configuration")
    for key in ("checkpoint", "artifact", "fixed_loader"):
        expected_hash = ((native_summary.get("references") or {}).get(key) or {}).get("sha256")
        if expected_hash and sha256_file(config[key]) != expected_hash:
            raise RuntimeError(f"native evaluation input SHA-256 changed for {key}")

    blob = confirm._torch_load(fixed_loader_path)
    fixed_data = torch.as_tensor(blob["data"])
    fixed_labels = torch.as_tensor(blob["labels"]).long().reshape(-1)
    fixed_ids = torch.as_tensor(blob["ids"]).long().reshape(-1)
    if len(fixed_data) != len(fixed_labels) or len(fixed_ids) != len(fixed_labels):
        raise ValueError("fixed loader rows, labels and ids do not align")
    native = confirm.validate_native_metrics(
        native_summary_path, native_query_path, expected_target=target, expected_rows=len(fixed_labels),
    )
    query_ids = set(int(value) for value in fixed_ids.tolist())
    evidence = confirm.load_query_evidence(native_query_path, selected_ids=query_ids)
    id_to_index = {int(row_id): index for index, row_id in enumerate(fixed_ids.tolist())}
    ordered_indices = np.asarray([id_to_index[int(row_id)] for row_id in evidence["query_ids"]], dtype=np.int64)
    labels = fixed_labels[ordered_indices].detach().cpu().numpy().astype(np.int64, copy=False)
    if not np.array_equal(labels, evidence["labels"]):
        raise RuntimeError("native query labels differ from fixed clean loader")
    query_x = fixed_data[ordered_indices]
    for row, value in zip(evidence["clean_rows"], query_x):
        if confirm.tensor_sha256(value) != row["clean_tensor_sha"]:
            raise RuntimeError(f"fixed loader clean query SHA mismatch for row {row['row_id']}")

    adapter, adapter_factory = confirm._load_native_adapter(config, device, root_maps)
    top_model = adapter.theta_s
    clean_h, clean_predictions = confirm.encode_clean_queries(adapter, fixed_data, ordered_indices, device=device)
    trigger_h = torch.as_tensor(evidence["poison_embeddings"], dtype=clean_h.dtype, device=device)
    trigger_predictions = confirm._top_predictions(top_model, trigger_h)
    baseline = confirm._verify_selected_baseline(
        clean_predictions, trigger_predictions, evidence, labels, target=target,
    )
    _assert_metric(baseline["CDA"], float(native_summary["CDA"]), name="batch-2 native replay ACC")
    _assert_metric(baseline["ASR"], float(native_summary["ASR"]), name="batch-2 native replay ASR")

    scopes = evidence["poison_scopes"]
    if "asr_denominator" not in native_summary:
        raise RuntimeError(f"native summary lacks asr_denominator: {native_summary_path}")
    eligible = _batch2_trigger_eligibility(
        labels,
        target=target,
        native_asr_denominator=int(native_summary["asr_denominator"]),
    )
    replay_asr = float(np.mean(trigger_predictions[eligible] == target)) if np.any(eligible) else 0.0
    replay_acc = float(np.mean(clean_predictions == labels))
    return {
        "dataset": dataset,
        "attack": str(config["attack"]).upper(),
        "seed": int(config["seed"]),
        "target": target,
        "active_party": active_party,
        "attackers": attackers,
        "clean_blocks": _blocks_from_joined(clean_h),
        "trigger_blocks_all": _blocks_from_joined(trigger_h),
        "clean_labels": labels,
        "clean_predictions": clean_predictions,
        "trigger_predictions_all": trigger_predictions,
        "trigger_eligible": eligible,
        "clean_query_ids": evidence["query_ids"],
        "trigger_query_ids": evidence["query_ids"],
        "unprotected_ASR": replay_asr,
        "unprotected_ACC": replay_acc,
        "query_count": len(labels),
        "baseline_replay_mismatches": {
            "clean": int(baseline["clean_prediction_mismatches"]),
            "trigger": int(baseline["poison_prediction_mismatches"]),
        },
        "evaluation_scopes": scopes,
        "native_baseline": native,
        "input_paths": {
            "off_config": str(config_path.resolve()),
            "source_run_manifest": str(source_run_manifest.resolve()),
            "checkpoint": str(Path(config["checkpoint"]).resolve()),
            "attack_artifact": str(Path(config["artifact"]).resolve()),
            "fixed_loader": str(fixed_loader_path.resolve()),
            "native_summary": str(native_summary_path.resolve()),
            "native_per_query": str(native_query_path.resolve()),
        },
        "input_sha256": {
            "off_config": sha256_file(config_path),
            "source_run_manifest": sha256_file(source_run_manifest),
            "checkpoint": sha256_file(config["checkpoint"]),
            "attack_artifact": sha256_file(config["artifact"]),
            "fixed_loader": loader_hash,
            "native_summary": sha256_file(native_summary_path),
            "native_per_query": sha256_file(native_query_path),
        },
        "fixed_loader_sha256": loader_hash,
        "adapter_factory": adapter_factory,
        "top_model": top_model,
    }


def execute_cell(
    cell_id: str,
    *,
    root_maps: list[tuple[str, str]],
    source_root: str | Path,
    output_dir: str | Path,
    device: str = "cuda",
    data_root: str | Path | None = None,
    filter_csv: str | Path | None = None,
    prs: tuple[float, ...] = DEFAULT_PRS,
    confirm_root: str | Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "result.json"
    if result_path.exists():
        raise FileExistsError(f"refusing to overwrite GBD output: {result_path}")
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    mapped_source = Path(confirm.map_path(source_root, root_maps)).expanduser().resolve()
    mapped_data = Path(confirm.map_path(data_root or (PROJECT / "datasets"), root_maps)).expanduser().resolve()
    source_root_path, source_root_hashes = confirm._validate_source_root(mapped_source)
    config_path, execution_root, config = confirm.locate_cell(cell_id, root_maps)
    if config.get("_batch") == "batch1":
        loaded = _load_batch1(
            cell_id, config=config, root_maps=root_maps, source_root=mapped_source,
            data_root=mapped_data, device=device_obj, filter_csv=filter_csv,
        )
        top_model = loaded.pop("top_model")
    else:
        if str(config.get("attack", "")).upper() not in {"TECB", "TIFS", "VILLAIN"}:
            raise ValueError("GBD run_cell supports only batch-2 TECB/TIFS/VILLAIN cells")
        loaded = _load_batch2(
            cell_id, config_path=config_path, execution_root=execution_root, config=config,
            root_maps=root_maps, device=device_obj,
        )
        top_model = loaded.pop("top_model")
    if int(loaded["active_party"]) != 1:
        raise RuntimeError(f"GBD design fixes active_party=1 for two-party cells, got {loaded['active_party']}")
    top_model.to(device_obj).eval()
    clean_blocks = [block.to(device_obj) for block in loaded["clean_blocks"]]
    trigger_mask = np.asarray(loaded["trigger_eligible"], dtype=np.bool_)
    trigger_all_blocks = loaded["trigger_blocks_all"]
    trigger_blocks = [block[torch.as_tensor(trigger_mask, dtype=torch.bool, device=block.device)].to(device_obj)
                      for block in trigger_all_blocks]
    trigger_predictions = np.asarray(loaded["trigger_predictions_all"], dtype=np.int64)[trigger_mask]
    if len(trigger_predictions) == 0:
        raise RuntimeError("ASR-eligible trigger set is empty")
    clean_y = np.asarray(loaded["clean_labels"], dtype=np.int64)
    clean_pred = np.asarray(loaded["clean_predictions"], dtype=np.int64)
    clean_count = int(len(clean_y))
    trigger_count = int(len(trigger_predictions))
    baseline_asr = float(loaded["unprotected_ASR"])
    baseline_acc = float(loaded["unprotected_ACC"])
    consistency = _confirm_consistency(
        cell_id, root_maps=root_maps, asr=baseline_asr, acc=baseline_acc,
        query_count=clean_count, confirm_root=confirm_root,
    )

    by_pr: dict[str, Any] = {}
    for pr in prs:
        seed = 20261209 + int(loaded["seed"])
        metrics = evaluate_gbd(
            top_model,
            clean_blocks,
            trigger_blocks,
            clean_labels=clean_y,
            trigger_predictions=trigger_predictions,
            clean_predictions=clean_pred,
            target=int(loaded["target"]),
            pr=float(pr),
            stream_seed=seed,
            cap_seed=seed,
            active_id=1,
            repeat_times=DEFAULT_REPEAT_TIMES,
            threshold=DEFAULT_THRESHOLD,
            batch_size=DEFAULT_BATCH_SIZE,
            clean_query_ids=loaded["clean_query_ids"],
            device=device_obj,
        )
        by_pr[f"{float(pr):.1f}"] = metrics

    own_files = [
        PROJECT / "tools/gbd_baseline/__init__.py",
        PROJECT / "tools/gbd_baseline/gbd.py",
        PROJECT / "tools/gbd_baseline/run_cell.py",
        PROJECT / "tools/gbd_baseline/summarize.py",
    ]
    code_hashes = {path.name: sha256_file(path) for path in own_files if path.is_file()}
    code_hashes["confirm_run_cell.py"] = sha256_file(PROJECT / "tools/confirm_baseline/run_cell.py")
    code_digest = hashlib.sha256(json.dumps(code_hashes, sort_keys=True).encode("utf-8")).hexdigest()
    result = {
        "schema": "gbd_baseline_cell_v1",
        "cell_id": cell_id,
        "batch": "batch1_badvfl_fixed_queries" if config.get("_batch") == "batch1" else "batch2_native_contract",
        "dataset": loaded["dataset"],
        "attack": loaded["attack"],
        "parties": 2,
        "seed": int(loaded["seed"]),
        "target_class": int(loaded["target"]),
        "active_party": int(loaded["active_party"]),
        "query_count_per_phase": clean_count,
        "trigger_query_count_scored": trigger_count,
        "trigger_query_count_excluded": int(len(trigger_mask) - trigger_count),
        "trigger_eligibility_definition": (
            "source_classes" if loaded["attack"] == "BadVFL"
            else "true_label != target_class (native asr_denominator)"
        ),
        "unprotected_ASR": baseline_asr,
        "unprotected_ACC": baseline_acc,
        "unprotected_CDA": baseline_acc,
        "confirm_consistency": consistency,
        "baseline_replay_mismatches": loaded["baseline_replay_mismatches"],
        "metrics_by_pr": by_pr,
        "method_parameters": {
            "T": DEFAULT_REPEAT_TIMES,
            "sigma": DEFAULT_THRESHOLD,
            "batch_size": DEFAULT_BATCH_SIZE,
            "active_id": int(loaded["active_party"]),
            "CAP_rounding": "numpy.round(caps, 1)",
            "CAP_flag_condition": "CAP == 1.0",
            "batch_trigger_counts": {"0.1": round(0.1 * DEFAULT_BATCH_SIZE), "0.5": round(0.5 * DEFAULT_BATCH_SIZE)},
            "ACC_definition": "clean slots correct and not rejected divided by all clean slots",
            "FPR_definition": "rejected clean slots divided by all clean slots",
        },
        "diagnostic": {
            "evaluation_scopes": loaded.get("evaluation_scopes", ["source_classes"] if loaded["attack"] == "BadVFL" else ["all"]),
            "adapter_factory": loaded["adapter_factory"],
            "fixed_query_attestation_status": loaded.get("attestation_status"),
            "input_paths": loaded["input_paths"],
            "input_sha256": loaded["input_sha256"],
        },
        "code_sha256": code_hashes,
        "source_root_sha256": source_root_hashes,
        "source_root": str(source_root_path),
        "program_sha256": code_digest,
        "device": str(device_obj),
        "runtime_seconds": float(time.perf_counter() - started),
    }
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--pr", nargs="+", type=float, default=list(DEFAULT_PRS),
                        help="batch trigger proportions; defaults to 0.1 and 0.5")
    parser.add_argument("--root-map", action="append", required=True, metavar="OLD=NEW")
    parser.add_argument("--source-root", type=Path, default=PROJECT)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--filter-csv", type=Path, default=None)
    parser.add_argument("--confirm-root", type=Path, default=None,
                        help="CONFIRM result root; defaults to filter_pilot/confirm_baseline_r2")
    args = parser.parse_args()
    if any(value <= 0.0 or value >= 1.0 for value in args.pr):
        parser.error("each --pr value must be strictly between 0 and 1")
    summary = execute_cell(
        args.cell,
        root_maps=confirm.parse_root_maps(args.root_map),
        source_root=args.source_root,
        data_root=args.data_root,
        output_dir=args.out,
        device=args.device,
        filter_csv=args.filter_csv,
        prs=tuple(args.pr),
        confirm_root=args.confirm_root,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
