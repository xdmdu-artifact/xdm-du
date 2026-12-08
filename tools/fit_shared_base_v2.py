                                                                           
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

                                                              
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "6")

import numpy as np
import torch

import train_new_v2
from tools import fit_xdm_du as fit_base


class _QueryRecorder:
                                                                             

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir.resolve()
        self.phase: str | None = None
        self.batch: dict[str, Any] | None = None
        self.batch_counter = 0
        self.offset = 0
        self.rows: list[dict[str, Any]] = []
        self.pending_final = False
        self.hooks = []
        self.errors: list[str] = []
        self.orig_decisions = None
        self.orig_repair = None
        self.orig_clean = None
        self.orig_poisoned = None
        self.orig_badvfl_loader = None

    @staticmethod
    def _cpu_numpy(value, dtype=None):
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        array = np.asarray(value)
        return array.astype(dtype, copy=False) if dtype is not None else array

    def _start_batch(self, labels, inputs, phase: str):
        labels_np = self._cpu_numpy(labels, np.int64).reshape(-1)
        inputs_np = self._cpu_numpy(inputs)
        if inputs_np.ndim == 0 or inputs_np.shape[0] != len(labels_np):
            raise ValueError("per-query inputs and labels do not align")
        query_ids = []
        for index, row in enumerate(inputs_np):
            contiguous = np.ascontiguousarray(row)
            digest = hashlib.sha256()
            digest.update(contiguous.dtype.str.encode("ascii"))
            digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
            digest.update(contiguous.tobytes())
            digest.update(np.asarray([labels_np[index]], dtype=np.int64).tobytes())
            query_ids.append(digest.hexdigest())
        self.batch = {
            "phase": phase,
            "batch_index": self.batch_counter,
            "query_index": np.arange(self.offset, self.offset + len(labels_np), dtype=np.int64),
            "query_id": np.asarray(query_ids, dtype="U64"),
            "true_class": labels_np.copy(),
            "baseline_prediction": None,
            "risk": None,
            "threshold": None,
            "flagged": None,
            "flagged_parties": None,
            "final_prediction": None,
            "decision_count": 0,
            "repair_count": 0,
        }
        self.offset += len(labels_np)
        self.batch_counter += 1

    def _finish_batch(self):
        batch = self.batch
        if batch is None:
            return
        keys = ("baseline_prediction", "risk", "threshold", "flagged",
                "flagged_parties", "final_prediction")
        missing = [key for key in keys if batch[key] is None]
        if missing:
            self.errors.append(
                f"{batch['phase']} batch {batch['batch_index']} missing {','.join(missing)}"
            )
        else:
            n = len(batch["true_class"])
            for key in keys:
                if len(batch[key]) != n:
                    self.errors.append(
                        f"{batch['phase']} batch {batch['batch_index']} {key} rows="
                        f"{len(batch[key])}, expected={n}"
                    )
            if not self.errors:
                self.rows.append({key: batch[key] for key in (
                    "phase", "query_index", "query_id", "true_class", "baseline_prediction",
                    "risk", "threshold", "flagged", "flagged_parties",
                    "final_prediction",
                )})
        self.batch = None
        self.pending_final = False

    def wrap_loader(self, loader, phase: str):
        owner = self

        class RecordingLoader:
            def __len__(self):
                return len(loader)

            def __getattr__(self, name):
                return getattr(loader, name)

            def __iter__(self):
                owner._finish_batch()
                owner.phase = phase
                owner.batch_counter = 0
                owner.offset = 0
                for batch in loader:
                    owner._finish_batch()
                    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                        raise ValueError("per-query recorder expected (input, label) batches")
                    owner._start_batch(batch[1], batch[0], phase)
                    yield batch
                owner._finish_batch()
                owner.phase = None

        return RecordingLoader()

    def _attach_model_hooks(self, model):
        self._remove_model_hooks()

        def model_forward_hook(_module, _inputs, output):
            batch = self.batch
            if batch is None or batch["baseline_prediction"] is not None:
                return
            if not torch.is_tensor(output) or output.ndim < 2:
                return
            if output.shape[0] != len(batch["true_class"]):
                return
            batch["baseline_prediction"] = output.detach().argmax(dim=1).cpu().numpy().astype(np.int64)

        self.hooks.append(model.register_forward_hook(model_forward_hook))
        top = getattr(model, "top", None)
        if top is not None and hasattr(top, "register_forward_hook"):
            def repaired_top_hook(_module, _inputs, output):
                batch = self.batch
                if batch is None:
                    return
                if not torch.is_tensor(output) or output.ndim < 2:
                    return
                prediction = output.detach().argmax(dim=1).cpu().numpy().astype(np.int64)
                if self.pending_final:
                    batch["final_prediction"] = prediction
                    self.pending_final = False
                elif batch["baseline_prediction"] is None:
                                                                             
                                                                              
                    batch["baseline_prediction"] = prediction
            self.hooks.append(top.register_forward_hook(repaired_top_hook))

    def _remove_model_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def _record_decision(self, risks, flagged, threshold):
        batch = self.batch
        if batch is None:
            return
        batch["decision_count"] += 1
        if batch["decision_count"] != 1:
            return
        risks_np = self._cpu_numpy(risks, np.float64).reshape(-1)
        flagged_parties = [sorted({int(p) for p in parties}) for parties in flagged]
        n = len(batch["true_class"])
        if len(risks_np) != n or len(flagged_parties) != n:
            raise ValueError("dual-value decision output does not align with active query batch")
        batch["risk"] = risks_np.copy()
        batch["threshold"] = np.full(n, float(threshold), dtype=np.float64)
        batch["flagged"] = np.asarray([bool(parties) for parties in flagged_parties], dtype=np.bool_)
        batch["flagged_parties"] = flagged_parties

    def _arm_final_prediction(self):
        batch = self.batch
        if batch is None:
            return
        batch["repair_count"] += 1
        if batch["repair_count"] == 1 and batch["risk"] is not None:
            self.pending_final = True

    def install(self):
        import Attack
        import Defense
        import eval as ev

        self.orig_decisions = Defense.dual_value_union_decisions
        self.orig_repair = ev._apply_shapley_repair_mode
        self.orig_clean = ev.eval_clean_train
        self.orig_poisoned = ev.eval_poisoned_train
        self.orig_badvfl_loader = Attack.BadVFL_attack.get_poison_dataloader
        owner = self

        def decisions_wrapper(*args, **kwargs):
            result = owner.orig_decisions(*args, **kwargs)
            threshold = kwargs.get("risk_threshold")
            if threshold is None and len(args) >= 3:
                threshold = args[2]
            if threshold is not None:
                owner._record_decision(result[0], result[1], threshold)
            return result

        def repair_wrapper(*args, **kwargs):
            result = owner.orig_repair(*args, **kwargs)
            owner._arm_final_prediction()
            return result

        def clean_wrapper(model, testloader, args, defense_output):
            owner._attach_model_hooks(model)
            try:
                return owner.orig_clean(
                    model, owner.wrap_loader(testloader, "clean"), args, defense_output
                )
            finally:
                owner._finish_batch()
                owner._remove_model_hooks()
                owner.phase = None

        def poisoned_wrapper(model, dl_val_set, poisoned_testloader,
                             attacker_target_vec_dict, attacker_list, args, defense_output):
            owner._attach_model_hooks(model)
            try:
                return owner.orig_poisoned(
                    model, dl_val_set, owner.wrap_loader(poisoned_testloader, "poisoned"),
                    attacker_target_vec_dict, attacker_list, args, defense_output,
                )
            finally:
                owner._finish_batch()
                owner._remove_model_hooks()
                owner.phase = None

        def badvfl_loader_wrapper(instance, *args, **kwargs):
            loader = owner.orig_badvfl_loader(instance, *args, **kwargs)
            return owner.wrap_loader(loader, "poisoned")

        Defense.dual_value_union_decisions = decisions_wrapper
        ev._apply_shapley_repair_mode = repair_wrapper
        ev.eval_clean_train = clean_wrapper
        ev.eval_poisoned_train = poisoned_wrapper
        Attack.BadVFL_attack.get_poison_dataloader = badvfl_loader_wrapper
        return self

    def restore(self):
        if self.orig_decisions is None:
            return
        import Attack
        import Defense
        import eval as ev
        self._remove_model_hooks()
        Defense.dual_value_union_decisions = self.orig_decisions
        ev._apply_shapley_repair_mode = self.orig_repair
        ev.eval_clean_train = self.orig_clean
        ev.eval_poisoned_train = self.orig_poisoned
        Attack.BadVFL_attack.get_poison_dataloader = self.orig_badvfl_loader

    def save_and_check(self, output_dir: Path, options):
        self._finish_batch()
        if self.errors:
            raise RuntimeError("per-query capture incomplete: " + "; ".join(self.errors))
        if not self.rows or not any(row["phase"] == "clean" for row in self.rows):
            raise RuntimeError("per-query capture has no clean evaluation rows")
        phase = np.concatenate([
            np.full(len(row["query_index"]), row["phase"], dtype="U8") for row in self.rows
        ])
        arrays = {
            "phase": phase,
            "query_index": np.concatenate([row["query_index"] for row in self.rows]).astype(np.int64),
            "query_id": np.concatenate([row["query_id"] for row in self.rows]).astype("U64"),
            "true_class": np.concatenate([row["true_class"] for row in self.rows]).astype(np.int64),
            "baseline_prediction": np.concatenate([row["baseline_prediction"] for row in self.rows]).astype(np.int64),
            "risk": np.concatenate([row["risk"] for row in self.rows]).astype(np.float64),
            "threshold": np.concatenate([row["threshold"] for row in self.rows]).astype(np.float64),
            "flagged": np.concatenate([row["flagged"] for row in self.rows]).astype(np.bool_),
            "final_prediction": np.concatenate([row["final_prediction"] for row in self.rows]).astype(np.int64),
        }
        party_arrays = [row["flagged_parties"] for row in self.rows]
        max_party_slots = max((len(parties) for batch in party_arrays for parties in batch), default=0)
        encoded_parties = np.full((len(arrays["phase"]), max_party_slots), -1, dtype=np.int64)
        cursor = 0
        for batch in party_arrays:
            for parties in batch:
                if parties:
                    encoded_parties[cursor, :len(parties)] = parties
                cursor += 1
        arrays["flagged_parties"] = encoded_parties
        arrays["flagged_party_count"] = (encoded_parties >= 0).sum(axis=1).astype(np.int64)

        self.out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.out_dir / "per_query.npz"
        np.savez_compressed(npz_path, **arrays)
        clean = arrays["phase"] == "clean"
        clean_fpr = float(arrays["flagged"][clean].mean())
        clean_accuracy = float((arrays["final_prediction"][clean] == arrays["true_class"][clean]).mean())
        source_manifest = json.loads(options.source_manifest.resolve().read_text(encoding="utf-8"))
        target_label = int(source_manifest.get("target_label", 0))
        poisoned = arrays["phase"] == "poisoned"
        asr_rows = poisoned & (arrays["true_class"] != target_label)
        endpoints = {
            "clean_fpr": clean_fpr,
            "clean_accuracy": clean_accuracy,
            "poison_detection_rate": (
                float(arrays["flagged"][poisoned].mean()) if np.any(poisoned) else None
            ),
            "residual_asr": (
                float((arrays["final_prediction"][asr_rows] == target_label).mean())
                if np.any(asr_rows) else None
            ),
            "target_label": target_label,
            "clean_queries": int(np.count_nonzero(clean)),
            "poisoned_queries": int(np.count_nonzero(poisoned)),
            "asr_queries": int(np.count_nonzero(asr_rows)),
        }
        output_root = options.output_dir.resolve()
        summaries = sorted(output_root.rglob("summary_clean_*.json"))
        thresholds = sorted(output_root.rglob("threshold_compare_clean_*.json"))
        if len(summaries) != 1 or len(thresholds) != 1:
            raise RuntimeError(
                f"expected exactly one clean summary and threshold file, found {len(summaries)} and {len(thresholds)}"
            )
        summary = json.loads(summaries[0].read_text(encoding="utf-8"))
        threshold_payload = json.loads(thresholds[0].read_text(encoding="utf-8"))
        current = (threshold_payload.get("threshold_variants") or {}).get("current") or {}
        summary_clean_accuracy = (summary.get("reported") or {}).get("acc")
        summary_clean_fpr = current.get("flagged_rate")
        if summary_clean_accuracy is None or summary_clean_fpr is None:
            raise RuntimeError("summary/threshold outputs do not expose clean accuracy and clean FPR")
        deltas = {
            "clean_fpr_abs_diff": abs(clean_fpr - float(summary_clean_fpr)),
            "clean_accuracy_abs_diff": abs(clean_accuracy - float(summary_clean_accuracy)),
        }
        checks_passed = all(value <= 1e-12 for value in deltas.values())
        meta = {
            "schema": "xdm_du_v2_per_query_v1",
            "fields": {
                "query_index": "zero-based index within clean or poisoned evaluation split",
                "query_id": "SHA-256 of the actual input tensor row (dtype, shape, bytes) and true class",
                "true_class": "ground-truth class from the active evaluation batch",
                "baseline_prediction": "prediction from the evaluator's original model forward",
                "risk": "risk returned by the active dual-value union decision path",
                "threshold": "risk threshold passed to that decision call",
                "flagged": "whether the active detector returned one or more parties",
                "flagged_parties": "padded party IDs; -1 means unused slot",
                "final_prediction": "argmax from the evaluator's actual model.top call after repair",
            },
            "phase_counts": {
                value: int(np.count_nonzero(arrays["phase"] == value))
                for value in np.unique(arrays["phase"])
            },
            "npz": str(npz_path.resolve()),
            "summary": str(summaries[0].resolve()),
            "threshold_summary": str(thresholds[0].resolve()),
            "clean_fpr_from_rows": clean_fpr,
            "clean_accuracy_from_rows": clean_accuracy,
            "clean_fpr_from_threshold_summary": float(summary_clean_fpr),
            "clean_accuracy_from_summary": float(summary_clean_accuracy),
            "endpoints": endpoints,
            "self_check_abs_differences": deltas,
            "self_check_tolerance": 1e-12,
            "self_check_passed": checks_passed,
        }
        (self.out_dir / "per_query.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if not checks_passed:
            raise RuntimeError(f"per-query summary self-check failed: {deltas}")
        return meta


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--badvfl-eval-cache-root", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--run-timestamp", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--shap-reference-source", choices=["clean_snapshot", "clean_input", "received"], default="clean_snapshot")
    parser.add_argument("--reference-cleaning", choices=["none", "purity_gated_top_d"], default="none")
    parser.add_argument("--reference-calibration", choices=["kept", "purity_excluded"], default="kept")
    parser.add_argument("--reference-cleaning-d-min", type=float, default=3.5)
    parser.add_argument("--reference-cleaning-max-fraction", type=float, default=0.5)
    parser.add_argument("--reference-offline-artifact", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--data-loader-workers", type=int, default=0)
    parser.add_argument("--per-query-dump", type=Path, default=None)
    return parser


def _validate_options(options, parser=None):
    cleaning = options.reference_cleaning
    calibration = options.reference_calibration
    purity_pair = cleaning == "purity_gated_top_d" and calibration == "purity_excluded"
    if (cleaning == "purity_gated_top_d") != (calibration == "purity_excluded"):
        message = "purity_gated_top_d and purity_excluded must be selected together"
        if parser:
            parser.error(message)
        raise ValueError(message)
    if cleaning != "none" and options.shap_reference_source != "received":
        message = "--reference-cleaning requires --shap-reference-source received"
        if parser:
            parser.error(message)
        raise ValueError(message)
    if purity_pair and options.reference_cleaning_max_fraction != 0.5:
        message = "purity_gated_top_d freezes max_fraction=0.5"
        if parser:
            parser.error(message)
        raise ValueError(message)
    if options.reference_cleaning_d_min <= 0:
        message = "--reference-cleaning-d-min must be positive"
        if parser:
            parser.error(message)
        raise ValueError(message)
    if not 0.0 < options.reference_cleaning_max_fraction <= 0.5:
        message = "--reference-cleaning-max-fraction must be in (0, 0.5]"
        if parser:
            parser.error(message)
        raise ValueError(message)


def _enrich_result(options, query_meta=None):
    result_path = options.result_json.resolve()
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    diagnostics_path = options.output_dir.resolve() / "reference_cleaning.json"
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8")) if diagnostics_path.is_file() else {}
    branch = diagnostics.get("branch")
    selected = diagnostics.get("selected_cell") or {}
    if not selected:
        if branch == "B1":
            selected = (diagnostics.get("fused") or {}).get("chosen_cell") or {}
        else:
            selected = next(
                (cell for cell in diagnostics.get("cells", []) if cell.get("selected_top_cell")),
                {},
            )
    rows_removed = diagnostics.get("rows_removed_per_class") or {}
    calibration = diagnostics.get("calibration_exclusion") or {}
    if branch == "B1":
        calibration_excluded = int(calibration.get("excluded_count", 0))
    elif branch == "B3_pass":
        calibration_excluded = int(diagnostics.get("n_U") or 0)
    else:
        calibration_excluded = 0
    result["v2_diagnostics"] = {
        "branch": branch,
        "g3": diagnostics.get("g3"),
        "k_U": diagnostics.get("k_U"),
        "n_U": diagnostics.get("n_U"),
        "purity_passed": diagnostics.get("purity_passed"),
        "selected_class": selected.get("class"),
        "selected_party": selected.get("party"),
        "deleted_row_count": int(sum(int(n) for n in rows_removed.values())),
        "deleted_rows_per_class": rows_removed,
        "calibration_excluded_row_count": calibration_excluded,
        "calibration_excluded_rows_per_class": calibration.get("excluded_rows", {}),
    }
    if query_meta is not None:
        result["per_query_dump"] = query_meta
        result["endpoints"] = query_meta["endpoints"]
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def fit(options):
    _validate_options(options)
    if options.device == "cpu":
        torch.set_num_threads(6)
        try:
            torch.set_num_interop_threads(6)
        except RuntimeError:
                                                                            
                                                                          
            if torch.get_num_interop_threads() > 6:
                raise
    train_new_v2.load_patched_train_new()
    recorder = None
    if options.per_query_dump is not None:
        recorder = _QueryRecorder(options.per_query_dump).install()
    try:
        if options.data_root is not None:
            os.environ["VFL_DATA_ROOT"] = str(options.data_root.resolve())
        os.environ["VFL_DATALOADER_WORKERS"] = str(options.data_loader_workers)
        fit_base.fit(options)
        query_meta = recorder.save_and_check(options.output_dir, options) if recorder is not None else None
        return _enrich_result(options, query_meta)
    finally:
        if recorder is not None:
            recorder.restore()


def main():
    parser = _parser()
    options = parser.parse_args()
    _validate_options(options, parser)
    if options.device == "cpu":
        torch.set_num_threads(6)
    fit(options)


if __name__ == "__main__":
    main()
