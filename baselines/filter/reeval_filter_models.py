"""Re-evaluate saved FILTER heads on fixed or freshly generated poisoned queries."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

from filter_defense import load_filter_bundle  # noqa: E402


def tensor_sha256(value: torch.Tensor) -> str:
    value = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii") + b"\0")
    digest.update(json.dumps(list(value.shape)).encode("ascii") + b"\0")
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_poison_cache(path: Path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        raise ValueError(f"query cache must be a dict: {path}")
    if "data" in blob and "labels" in blob:
        x = torch.as_tensor(blob["data"])
        y = torch.as_tensor(blob["labels"], dtype=torch.long)
        ids = torch.as_tensor(blob.get("ids", torch.arange(len(y))), dtype=torch.long)
    elif "prepared_x" in blob and "labels" in blob:
        prepared = blob["prepared_x"]
        x = torch.stack([torch.as_tensor(item["data"]) for item in prepared])
        y = torch.as_tensor(blob["labels"], dtype=torch.long)
        ids = torch.as_tensor([int(item["id"]) for item in prepared], dtype=torch.long)
    else:
        raise ValueError("query cache needs data+labels or prepared_x+labels")
    if x.shape[0] != y.numel() or ids.numel() != y.numel():
        raise ValueError("query cache data, labels, and ids have different lengths")
    return x, y, ids, blob.get("metadata", {})


def validate_cache_metadata(metadata, dataset, parties, target):
    """Reject a fixed cache that identifies another run's query configuration."""
    metadata = metadata or {}
    cached_dataset = metadata.get("dataset")
    if cached_dataset is not None and str(cached_dataset).upper() != str(dataset).upper():
        raise ValueError(f"query cache dataset {cached_dataset!r} does not match bundle dataset {dataset!r}")
    cached_parties = metadata.get("parties", metadata.get("P"))
    if cached_parties is not None and int(cached_parties) != int(parties):
        raise ValueError(f"query cache parties={cached_parties} does not match bundle parties={parties}")
    cached_target = metadata.get("target_label", metadata.get("target_class"))
    if cached_target is not None and int(cached_target) != int(target):
        raise ValueError(f"query cache target={cached_target} does not match bundle target={target}")


def _model_from_bundle(bundle):
    from train_model_structure import Model
    import data

    values = dict(bundle.get("training_args") or {})
    manifest = bundle.get("manifest_summary") or {}
    for key, value in manifest.items():
        values.setdefault(key, value)
    dataset = values.get("D", values.get("dataset", manifest.get("dataset")))
    values["D"] = dataset
    values["P"] = int(values.get("P", values.get("parties", manifest.get("parties", 2))))
    values["device"] = torch.device("cpu")
    values["DM"] = "NONE"
    values["num_class"] = int(values.get("num_class", bundle.get("filter_metadata", {}).get("num_classes", 10)))
    values.setdefault("bottomModel_output_dim", 50)
    values.setdefault("image_bottom_arch", "auto")
    values.setdefault("top_model_arch", "ubd_bn")
    values.setdefault("party_dropout_p", 0.0)
    values.setdefault("party_dropout_mode", "independent")
    values.setdefault("active_party", (bundle.get("attack_context") or {}).get("active_party"))
    values.setdefault("bm_alloc", "active_gets_dur")
    values["device"] = torch.device("cpu")
    args = SimpleNamespace(**values)
    if dataset == "BM":
        data.set_party_num(args.P)
        data.set_bm_alloc(args.bm_alloc)
        data.set_bm_party_roles((bundle.get("attack_context") or {}).get("attacker_list", []), args.active_party)
        # get_data constructs FEATURE_SLICES as a side effect; avoid advancing any
        # training RNG and reuse the identical deterministic BM partition logic.
        root = Path(os.environ.get("VFL_DATA_ROOT", ROOT / "datasets"))
        csv_path = root / "bank-market" / "bank-market.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"BM data missing: {csv_path}")
        data.get_data("BM", max(2, int(values.get("batch_size", 128))))
        model = Model(args, feature_slices=data.FEATURE_SLICES)
    else:
        model = Model(args)
    model.eval()
    return args, model


def _local_data_preflight(dataset: str, root: Path):
    if dataset == "BM":
        required = [root / "bank-market" / "bank-market.csv"]
    elif dataset == "CIFAR10":
        required = [root / "cifar-10-batches-py" / "data_batch_1",
                    root / "cifar-10-batches-py" / "test_batch"]
    elif dataset == "CINIC10":
        required = [root / "cinic-10" / "train", root / "cinic-10" / "test"]
    elif dataset == "Imagenette":
        explicit = os.environ.get("IMAGENETTE_ROOT")
        candidates = ([Path(explicit)] if explicit else []) + [
            root / "imagenette2-160", root / "imagenette2", root / "imagenette2-320"]
        if any((path / "train").is_dir() and (path / "val").is_dir() for path in candidates):
            return
        raise FileNotFoundError(f"Imagenette train/val folders were not found under {root}; offline re-evaluation will not download data")
    else:
        raise ValueError(f"unsupported FILTER dataset: {dataset}")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("required local dataset files/directories are missing: " + ", ".join(missing))


def _query_loader(x, y, ids, batch_size):
    return DataLoader(TensorDataset(x, y, ids), batch_size=batch_size, shuffle=False, num_workers=0)


def _evaluate(model, loader, theta, repeat, num_classes, output_records, split="poisoned"):
    model.eval()
    targets, preds = [], []
    records = []
    offset = 0
    with torch.inference_mode():
        for batch in loader:
            x, y = batch[0].cpu(), batch[1].long().cpu()
            ids = batch[2].long().cpu() if len(batch) >= 3 else torch.arange(offset, offset + len(y))
            logits = model(x).detach().cpu()
            prediction = logits.argmax(dim=1)
            targets.extend(y.tolist()); preds.extend(prediction.tolist())
            for row, target, pred, row_id in zip(x, y, prediction, ids):
                record = {
                    "split": split, "repeat": repeat, "theta": theta,
                    "row_id": int(row_id), "input_tensor_sha256": tensor_sha256(row),
                    "true_class": int(target), "prediction": int(pred),
                }
                records.append(record)
                output_records.write(json.dumps(record, sort_keys=True) + "\n")
            offset += len(y)
    hist = torch.bincount(torch.tensor(preds, dtype=torch.long), minlength=num_classes).tolist()
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for target, pred in zip(targets, preds):
        if 0 <= target < num_classes and 0 <= pred < num_classes:
            matrix[target][pred] += 1
    return {"samples": len(targets), "accuracy": (sum(a == b for a, b in zip(targets, preds)) / len(targets)) if targets else None,
            "prediction_histogram": hist, "confusion_matrix_true_by_pred": matrix,
            "targets": targets, "predictions": preds, "records": records}


def _target_and_sources(bundle):
    args = bundle.get("training_args") or {}
    manifest = bundle.get("manifest_summary") or {}
    payload = bundle.get("attack_payload") or {}
    target = payload.get("target_class") if isinstance(payload, dict) else None
    if target is None:
        target = args.get("badvfl_target_class")
    if target is None:
        target = manifest.get("badvfl_target_class")
    if target is None:
        target = args.get("label", manifest.get("target_label", 0))
    sources = payload.get("source_classes") if isinstance(payload, dict) else None
    if sources is None and isinstance(payload, dict):
        source = payload.get("source_class")
        sources = [source] if source is not None else None
    if sources is None:
        sources = args.get("badvfl_source_classes", manifest.get("badvfl_source_classes"))
    if sources is None:
        source = args.get("badvfl_source_class", manifest.get("badvfl_source_class"))
        sources = [source] if source is not None else []
    if isinstance(sources, int):
        sources = [sources]
    return int(target), [int(value) for value in (sources or [])]


def _attack_summary(result, attack, target, sources):
    ys, ps = result["targets"], result["predictions"]
    if attack == "BadVFL" and not sources:
        raise ValueError("BadVFL bundle is missing source_class/source_classes; refusing non-target ASR fallback")
    source_mask = ([y in set(sources) for y in ys] if attack == "BadVFL"
                   else [y != target for y in ys])
    denom = sum(source_mask)
    hits = sum(int(bool(mask) and pred == target) for mask, pred in zip(source_mask, ps))
    return {"CDA": None, "ASR": hits / denom if denom else 0.0,
            "ASR_definition": (("source_class" if len(sources) == 1 else "source_classes")
                               if attack == "BadVFL" else "non_target"),
            "target_class": target, "source_classes": sources if attack == "BadVFL" else None,
            "asr_samples": denom, "query_samples": len(ys)}


def _clean_eval(args, model, batch_size, num_classes, theta, repeat, output_records):
    import data
    root = Path(os.environ.get("VFL_DATA_ROOT", ROOT / "datasets"))
    _local_data_preflight(args.D, root)
    if args.D == "BM":
        data.set_party_num(args.P)
        data.set_bm_alloc(args.bm_alloc)
        data.set_bm_party_roles(getattr(args, "attacker_list", []), args.active_party)
    result = data.get_data(args.D, batch_size)
    testloader = result[1]
    # The standard clean loader has no explicit row ID; preserve its stable
    # dataset order by assigning offsets as we traverse it.
    class Indexed:
        def __iter__(self):
            offset = 0
            for batch in testloader:
                x, y = batch[0], batch[1]
                ids = torch.arange(offset, offset + len(y))
                offset += len(y)
                yield x, y, ids
    return _evaluate(model, Indexed(), theta, repeat, num_classes, output_records, split="clean")


def reeval_bundle(bundle_path: Path, mode: str, query_cache: Path | None,
                  output_dir: Path, seed: int, repeats: int, batch_size: int):
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    if bundle.get("format") != "filter_models_v1":
        raise ValueError(f"unsupported FILTER bundle: {bundle_path}")
    if mode == "fixed" and query_cache is None:
        raise ValueError("--query-cache is required for fixed mode")
    if mode == "regen" and str((bundle.get("training_args") or {}).get("AM", "")) != "BadVFL":
        raise ValueError("regen mode currently supports BadVFL bundles only")
    train_args, model = _model_from_bundle(bundle)
    theta_s_top = model.top
    cl_top = __import__("copy").deepcopy(model.top)
    load_filter_bundle(bundle_path, model.bottommodels, model.top, cl_top)
    model.top.eval(); cl_top.eval()
    payload = bundle.get("attack_payload")
    attack = str((bundle.get("training_args") or {}).get("AM", ""))
    target, sources = _target_and_sources(bundle)
    attacker_list = (bundle.get("attack_context") or {}).get("attacker_list", [])
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "bundle": str(bundle_path.resolve()), "mode": mode,
        "fixed_query_cache": str(query_cache.resolve()) if query_cache else None,
        "attack": attack, "seed": int(seed), "requested_repeats": int(repeats),
        "weights_sha256": bundle["weights_sha256"], "theta": {}, "repeats": [],
    }
    all_records = output_dir / (bundle_path.parent.name + "_queries.jsonl")
    with all_records.open("w", encoding="utf-8") as records_out:
        for repeat in range(int(repeats)):
            if mode == "fixed":
                x, y, ids, cache_metadata = load_poison_cache(query_cache)
                validate_cache_metadata(cache_metadata, train_args.D, train_args.P, target)
                loader = _query_loader(x, y, ids, batch_size)
            else:
                repeat_seed = int(seed) + repeat
                random.seed(repeat_seed); np.random.seed(repeat_seed); torch.manual_seed(repeat_seed)
                train_args.seed = repeat_seed
                import data
                import Attack
                root = Path(os.environ.get("VFL_DATA_ROOT", ROOT / "datasets"))
                _local_data_preflight(train_args.D, root)
                if train_args.D == "BM":
                    data.set_party_num(train_args.P); data.set_bm_alloc(train_args.bm_alloc)
                    data.set_bm_party_roles(attacker_list, train_args.active_party)
                data_bundle = data.get_data(train_args.D, batch_size)
                dl_val_set = data_bundle[10]
                component = Attack.BadVFL_attack(train_args)
                component.load_payload(payload)
                model.top = theta_s_top
                loader = component.get_poison_dataloader(train_args, dl_val_set, attacker_list,
                                                         model=model, cache_path=None)
                cache_metadata = {"generated_seed": repeat_seed, "trigger_generation_model": "theta_s"}
            rep_blob = {"repeat": repeat, "cache_metadata": cache_metadata, "seed": int(seed) + repeat if mode == "regen" else None,
                        "theta": {}}
            for theta, top in (("theta_s", theta_s_top), ("theta_cl", cl_top)):
                model.top = top
                clean = _clean_eval(train_args, model, batch_size, train_args.num_class, theta, repeat, records_out)
                poisoned = _evaluate(model, loader, theta, repeat, train_args.num_class, records_out)
                asr = _attack_summary(poisoned, attack, target, sources)
                asr["CDA"] = clean["accuracy"]
                rep_blob["theta"][theta] = {"summary_clean": {k: v for k, v in clean.items() if k not in {"targets", "predictions", "records"}},
                                             "summary_poisoned": {k: v for k, v in poisoned.items() if k not in {"targets", "predictions", "records"}},
                                             "metrics": asr}
                summary["theta"].setdefault(theta, []).append(asr)
            summary["repeats"].append(rep_blob)
    model.top = theta_s_top
    for theta, rows in summary["theta"].items():
        summary["theta"][theta] = {
            "CDA_mean": float(np.mean([x["CDA"] for x in rows if x["CDA"] is not None])) if rows else None,
            "CDA_std": float(np.std([x["CDA"] for x in rows if x["CDA"] is not None], ddof=0)) if rows else None,
            "ASR_mean": float(np.mean([x["ASR"] for x in rows])) if rows else None,
            "ASR_std": float(np.std([x["ASR"] for x in rows], ddof=0)) if rows else None,
            "ASR_definition": rows[0]["ASR_definition"] if rows else None,
        }
    out_path = output_dir / (bundle_path.parent.name + "_reeval.json")
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--mode", choices=("fixed", "regen"), required=True)
    parser.add_argument("--query-cache", type=Path, help="BadVFL format_version=2 poisoned query cache for fixed mode")
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="base seed for regen; repeat i uses seed+i")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.cpu_threads < 1 or args.cpu_threads > 4:
        parser.error("--cpu-threads must be in 1..4")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(args.cpu_threads)
    os.environ["VFL_DATALOADER_WORKERS"] = "0"
    os.environ["VFL_DATA_ROOT"] = str(args.data_root)
    torch.set_num_threads(args.cpu_threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for bundle_path in args.bundles:
        result = reeval_bundle(bundle_path, args.mode, args.query_cache, args.output_dir,
                               args.seed, args.repeats if args.mode == "regen" else 1,
                               args.batch_size)
        print(json.dumps({"bundle": str(bundle_path), "mode": args.mode,
                          "theta": result["theta"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
