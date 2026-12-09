"""Inference-time trigger scaling evaluation for fitted XDM-DU models (Table 11).

The tensor helpers are independent of the training code so their invariants can
be tested on CPU. Runtime evaluation loads a fitted XDM-DU checkpoint and sweeps
the linear trigger scale lambda in {0.1, ..., 1.0} without retraining.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LAMBDAS = tuple(i / 10 for i in range(1, 11))
DATASETS = ("BM", "CIFAR10", "CINIC10", "Imagenette")
ATTACKS = ("TIFS", "VILLIAN", "BadVFL", "TECB")


def _lam(lam: float) -> float:
    lam = float(lam)
    if not math.isfinite(lam) or not 0 <= lam <= 1:
        raise ValueError("lambda must be finite and in [0, 1]")
    return lam


def scale_villian(clean: Any, delta: Any, lam: float) -> Any:
    return clean + _lam(lam) * delta


def scale_tifs(clean: Any, target: Any, lam: float) -> Any:
    x = _lam(lam)
    return (1.0 - x) * clean + x * target


def scale_tecb(clean: Any, delta: Any, lam: float, clamp_input) -> Any:
    return clamp_input(clean + _lam(lam) * delta)


def scale_badvfl_by_id(
    clean_ids: Iterable[int],
    clean_x: Any,
    full_ids: Iterable[int],
    full_x: Any,
    attacker_slice: slice,
    lam: float,
    atol: float = 1e-6,
) -> Any:
    """ID-align full triggers, verify other parties, and interpolate attacker."""
    import torch

    x = _lam(lam)
    clean_ids, full_ids = list(map(int, clean_ids)), list(map(int, full_ids))
    if len(set(clean_ids)) != len(clean_ids) or len(set(full_ids)) != len(full_ids):
        raise ValueError("duplicate sample IDs")
    full_pos = {v: i for i, v in enumerate(full_ids)}
    if set(clean_ids) != set(full_ids):
        raise ValueError("clean/full sample IDs differ")
    order = torch.tensor([full_pos[v] for v in clean_ids], dtype=torch.long, device=full_x.device)
    aligned = full_x.index_select(0, order)
    result = clean_x.clone()
    outside = torch.ones(clean_x.shape[1], dtype=torch.bool, device=clean_x.device)
    outside[attacker_slice] = False
    if outside.any() and not torch.allclose(clean_x[:, outside], aligned[:, outside], atol=atol, rtol=0):
        raise ValueError("BadVFL non-attacker feature slices differ")
    result[:, attacker_slice] = (1.0 - x) * clean_x[:, attacker_slice] + x * aligned[:, attacker_slice]
    return result


def scale_badvfl_parties(clean_parts, full_parts, attacker: int | Iterable[int], lam: float, atol: float = 1e-6):
    """Scale attacker party slices and preserve every other party (2D or 4D inputs)."""
    import torch

    if len(clean_parts) != len(full_parts):
        raise ValueError("party count differs")
    dim = 2 if clean_parts[0].ndim == 4 else 1
    attackers = [int(v) for v in attacker] if isinstance(attacker, (list, tuple, set)) else [int(attacker)]
    out = []
    for i, (c, f) in enumerate(zip(clean_parts, full_parts)):
        if i in attackers:
            out.append((1.0 - _lam(lam)) * c + _lam(lam) * f)
        else:
            if not torch.allclose(c, f, atol=atol, rtol=0):
                raise ValueError("BadVFL non-attacker feature slices differ")
            out.append(c)
    return torch.cat(out, dim=dim)


def install_tifs_scale_hooks(model, attacker_list, lam: float):
    """Scale attacker embeddings once before each baseline top forward pass."""
    x = _lam(lam)
    attackers = [int(v) for v in attacker_list] if isinstance(attacker_list, (list, tuple, set)) else [int(attacker_list)]
    attackers_set = set(attackers)
    dims, clean_emb, state = {}, {}, {"pending": False}
    handles = []
    for party in range(len(model.bottommodels)):
        def capture(_module, _inputs, output, party=party):
            dims[party] = output.shape[1]
            if party in attackers_set:
                clean_emb[party] = output.detach().clone()
                state["pending"] = True

        handles.append(model.bottommodels[party].register_forward_hook(capture))

    def scale_before_top(_module, inputs):
        if not state["pending"]:
            return None
        state["pending"] = False
        if x >= 1.0:
            return None
        vec = inputs[0]
        start = 0
        for party in sorted(dims):
            end = start + dims[party]
            if party in clean_emb:
                vec[:, start:end].copy_((1.0 - x) * clean_emb[party] + x * vec[:, start:end])
            start = end
        return None

    handles.append(model.top.register_forward_pre_hook(scale_before_top))
    return handles


def asr_mask(true_class: Any, attack: str, target_class: int, source_classes=None):
    import numpy as np

    y = np.asarray(true_class)
    if attack.lower() == "badvfl" and source_classes is not None:
        return np.isin(y, np.asarray(source_classes, dtype=int))
    return y != int(target_class)


def flag_rate_asr_mask(flagged: Any, true_class: Any, attack: str, target_class: int, source_classes=None) -> float:
    import numpy as np

    flags = np.asarray(flagged, dtype=bool).reshape(-1)
    mask = asr_mask(true_class, attack, target_class, source_classes).reshape(-1)
    if len(flags) != len(mask) or not mask.any():
        raise ValueError("flag array and nonempty ASR mask must align")
    return float(flags[mask].mean())


def choose_lambda(rows: Iterable[Mapping[str, Any]], metric: str = "defended_asr"):
    values: dict[float, list[float]] = defaultdict(list)
    for row in rows:
        values[float(row["lambda"])].append(float(row[metric]))
    if not values:
        raise ValueError("no lambda rows")
    means = {k: sum(v) / len(v) for k, v in values.items()}
    # Tie rule: choose the larger lambda.
    return max(means, key=lambda k: (means[k], k)), means


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["dataset"], r["attack"])].append(r)
    out = {}
    for condition, rows in sorted(groups.items()):
        cond_lam, means = choose_lambda(rows)
        by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_seed[int(r["seed"])].append(r)
        seed_best = {}
        for seed, sr in by_seed.items():
            best, sm = choose_lambda(sr)
            seed_best[seed] = {"lambda": best, "defended_asr": sm[best]}
        baseline = means.get(1.0)
        seed_avg = sum(v["defended_asr"] for v in seed_best.values()) / len(seed_best)
        out["/".join(condition)] = {
            "lambda_star_cond": cond_lam,
            "defended_asr_cond": means[cond_lam],
            "delta_cond": means[cond_lam] - baseline if baseline is not None else None,
            "lambda_star_seed": seed_best,
            "defended_asr_seed_mean": seed_avg,
            "delta_seed": seed_avg - baseline if baseline is not None else None,
        }
    return out


def find_models(root: Path, datasets=None, attacks=None, seeds=None):
    selected = []
    for fit in sorted(root.rglob("fit_result.json")):
        run = fit.parent.name
        payload = json.loads(fit.read_text(encoding="utf-8"))
        args = payload.get("args", {})
        ds = str(args.get("D", payload.get("dataset", "")))
        attack = str(args.get("AM", payload.get("attack", "")))
        seed = int(args.get("seed", payload.get("seed", 0)))
        if datasets and ds not in datasets:
            continue
        if attacks and attack not in attacks:
            continue
        if seeds and seed not in seeds:
            continue
        selected.append({"fit_path": str(fit), "fit": payload, "dataset": ds, "attack": attack, "seed": seed, "run_id": run})
    return selected


def summarize_files(out_root: Path):
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out_root / "runs").glob("*/result.json"))]
    out_root.mkdir(parents=True, exist_ok=True)
    flat = [dict(dataset=r["dataset"], attack=r["attack"], seed=r["seed"], **m) for r in results for m in r["lambdas"]]
    fields = sorted({k for row in flat for k in row}) or ["dataset", "attack", "seed", "lambda"]
    with (out_root / "scaling_per_lambda.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(flat)
    metrics = ("undefended_asr", "defended_asr", "flag_rate_asr_mask", "flag_rate_all", "clean_fpr")
    grouped: dict[tuple[str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in flat:
        grouped[(row["dataset"], row["attack"], float(row["lambda"]))].append(row)
    mean_rows = []
    for (dataset, attack, lam), items in sorted(grouped.items()):
        entry: dict[str, Any] = {
            "dataset": dataset,
            "attack": attack,
            "lambda": lam,
            "n_seeds": len({int(x["seed"]) for x in items}),
        }
        for metric in metrics:
            vals = [float(x[metric]) for x in items]
            entry[f"{metric}_mean"] = statistics.mean(vals)
            entry[f"{metric}_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        mean_rows.append(entry)
    mean_fields = list(mean_rows[0]) if mean_rows else ["dataset", "attack", "lambda", "n_seeds"]
    with (out_root / "scaling_per_lambda_mean.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=mean_fields)
        w.writeheader()
        w.writerows(mean_rows)
    cond = summarize(flat) if flat else {}
    bykey: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in flat:
        bykey[(row["dataset"], row["attack"])].append(row)
    rows = []
    for key, items in sorted(bykey.items()):
        s = cond["/".join(key)]
        chosen = [x for x in items if float(x["lambda"]) == s["lambda_star_cond"]]
        one = [x for x in items if float(x["lambda"]) == 1.0]
        seedvals = list(s["lambda_star_seed"].values())
        rows.append({
            "dataset": key[0],
            "attack": key[1],
            "lambda_1_undefended_asr": statistics.mean(float(x["undefended_asr"]) for x in one),
            "lambda_1_flag_rate_asr_mask": statistics.mean(float(x["flag_rate_asr_mask"]) for x in one),
            "lambda_1_flag_rate_all": statistics.mean(float(x["flag_rate_all"]) for x in one),
            "lambda_1_defended_asr": statistics.mean(float(x["defended_asr"]) for x in one),
            "lambda_star_cond": s["lambda_star_cond"],
            "defended_asr_cond": s["defended_asr_cond"],
            "undefended_asr_cond": statistics.mean(float(x["undefended_asr"]) for x in chosen),
            "flag_rate_asr_mask": statistics.mean(float(x["flag_rate_asr_mask"]) for x in chosen),
            "flag_rate_all": statistics.mean(float(x["flag_rate_all"]) for x in chosen),
            "clean_fpr": statistics.mean(float(x["clean_fpr"]) for x in items),
            "defended_asr_cond_sd": statistics.stdev(float(x["defended_asr"]) for x in chosen) if len(chosen) > 1 else 0.0,
            "defended_asr_seed_sd": statistics.stdev(v["defended_asr"] for v in seedvals) if len(seedvals) > 1 else 0.0,
            "seed_range": f"{min(int(x['seed']) for x in items)}-{max(int(x['seed']) for x in items)}",
            "lambda_star_seed": json.dumps({k: v["lambda"] for k, v in s["lambda_star_seed"].items()}, sort_keys=True),
            "defended_asr_seed_mean": s["defended_asr_seed_mean"],
            "defended_asr_seed_min": min(v["defended_asr"] for v in seedvals),
            "defended_asr_seed_max": max(v["defended_asr"] for v in seedvals),
            "delta_cond": s["delta_cond"],
            "delta_seed": s["delta_seed"],
        })
    with (out_root / "scaling_by_condition.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["dataset", "attack"])
        w.writeheader()
        w.writerows(rows)
    macro = {}
    if rows:
        for label, subset in [
            ("all", rows),
            ("embedding", [r for r in rows if r["attack"] in ("TIFS", "VILLIAN")]),
            ("input", [r for r in rows if r["attack"] in ("BadVFL", "TECB")]),
        ]:
            if subset:
                macro[label] = {
                    k: statistics.mean(float(r[k]) for r in subset)
                    for k in ("lambda_1_defended_asr", "defended_asr_cond", "defended_asr_seed_mean")
                }
    (out_root / "scaling_summary.json").write_text(
        json.dumps({"macro_averages": macro, "conditions": cond, "condition_details": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    return cond


def worker(config_path: Path) -> int:
    """Evaluate one fitted XDM-DU checkpoint across the requested lambda grid."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    data_root = cfg["data_root"]
    os.environ["VFL_DATA_ROOT"] = str(data_root)
    os.environ["VFL_DATALOADER_WORKERS"] = "0"
    for entry in (str(REPO_ROOT), str(REPO_ROOT / "code")):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    fit_module = importlib.import_module("tools.fit_shared_base_v2")
    manifest_config = importlib.import_module("manifest_config")
    eval_mod = importlib.import_module("eval")
    Attack = importlib.import_module("Attack")
    data = importlib.import_module("data")
    tms = importlib.import_module("train_model_structure")
    tn = fit_module.train_new_v2.load_patched_train_new()

    import numpy as np
    import torch

    fit_path = Path(cfg["fit_path"])
    run_dir = fit_path.parent
    fit_result = json.loads(fit_path.read_text(encoding="utf-8"))

    def resolve(key: str, fallback: Path) -> Path:
        value = fit_result.get(key) or cfg.get(key)
        p = Path(value) if value else fallback
        if not p.is_absolute():
            p = run_dir / p
        if not p.exists() and key == "checkpoint_bundle":
            p = run_dir / "checkpoints" / "fit" / Path(str(value)).name
        if not p.exists() and fallback.exists():
            p = fallback
        return p

    bundle = resolve("checkpoint_bundle", run_dir / "checkpoints" / "fit")
    manifest = resolve("run_manifest", run_dir / "fit" / "run_manifest.json")
    args = manifest_config._args_from_manifest(json.loads(manifest.read_text(encoding="utf-8")))
    args.device = torch.device(cfg["device"])
    args.checkpoint_path = str(bundle)
    args.data_loader_workers = 0
    args.skip_shapley_distribution_plots = True
    args.adaptive_attack_mode = "none"
    if args.tie_rand_seed is None:
        args.tie_rand_seed = args.seed
    tn._set_global_seed(args.seed)
    args.batch_size = args.batch_size or tn.return_batch_size(args)
    args.start_poison_epoch = Attack.get_start_poison_epoch(args)
    tn.check_poison_ratio(args)
    if cfg.get("badvfl_cache_root"):
        args.badvfl_eval_cache_root = str(cfg["badvfl_cache_root"])
    args.data_root = str(data_root)

    attacker_roles, active_role, _ = tn._attach_party_roles(args)
    data.set_party_num(args.P)
    data.set_bm_alloc(args.bm_alloc)
    data.set_bm_party_roles(attacker_roles, active_role)
    _, testloader, _, num_class, _, _, _, _, _, _, dl_val_set, poisoned_testloader = data.get_data(args.D, args.batch_size)
    args.num_class = num_class
    model = tms.Model(args, feature_slices=data.FEATURE_SLICES) if args.D in ("BM", "NUSWIDE") else tms.Model(args)
    attacker_list, target_vecs, active, passive, defense_output, _ = tn.load_run_checkpoint(args.checkpoint_path, args, model)
    threshold_variants = defense_output.get("threshold_variants", {})
    primary_detector_context = (
        threshold_variants.get("current", {}).get("detector_context") if isinstance(threshold_variants, dict) else None
    ) or defense_output.get("detector_context")
    args.attacker_list = attacker_list
    args.active_party = active
    args.passive_party = passive
    tn.Defense.apply_detector_runtime_selection(args, primary_detector_context)

    records = []
    with tempfile.TemporaryDirectory() as td:
        tn._attach_existing_output_dirs(args, td)
        recorder_cls = getattr(fit_module, "_QueryRecorder", None)
        if recorder_cls is None:
            raise RuntimeError("fit module lacks _QueryRecorder")
        rec = recorder_cls(Path(td) / "pq_clean")
        try:
            rec.install()
            eval_mod.eval_clean_train(model, testloader, args, defense_output)
            rec._finish_batch()
        finally:
            rec.restore()
        if rec.errors:
            raise AssertionError(f"clean query recording errors: {rec.errors}")
        clean_rows = [r for r in rec.rows if r["phase"] == "clean"]
        assert clean_rows
        true_class = np.concatenate([np.asarray(r["true_class"]).reshape(-1) for r in clean_rows])
        final_pred = np.concatenate([np.asarray(r["final_prediction"]).reshape(-1) for r in clean_rows])
        flagged = np.concatenate([np.asarray(r["flagged"]).reshape(-1) for r in clean_rows])
        clean_acc = float((final_pred == true_class).mean())
        clean_fpr = float(flagged.mean())
        clean_n = int(len(true_class))

        endpoints = fit_result.get("endpoints") or {}
        parity_diffs: dict[str, float] = {}
        if "clean_fpr" in endpoints and "clean_accuracy" in endpoints:
            parity_diffs["clean_fpr_abs_diff"] = abs(clean_fpr - float(endpoints["clean_fpr"]))
            parity_diffs["clean_acc_abs_diff"] = abs(clean_acc - float(endpoints["clean_accuracy"]))

        attack_name = str(args.AM)
        target_label = int(getattr(args, "label", 0))
        if isinstance(target_vecs, dict) and target_vecs.get("target_class") is not None:
            target_label = int(target_vecs["target_class"])
        source_classes = None
        if attack_name == "BadVFL" and isinstance(target_vecs, dict):
            raw_src = target_vecs.get("source_classes")
            if raw_src is None:
                raw_src = target_vecs.get("source_class")
            if raw_src is not None:
                source_classes = [int(v) for v in raw_src] if isinstance(raw_src, (list, tuple, set)) else [int(raw_src)]

        full_batches = None
        clean_by_id = None
        if attack_name == "BadVFL":
            helper = Attack.BadVFL_attack(args)
            cache_path = None
            if cfg.get("badvfl_cache_root") and (Path(cfg["badvfl_cache_root"]) / "cache_index.json").is_file():
                idx = json.loads((Path(cfg["badvfl_cache_root"]) / "cache_index.json").read_text(encoding="utf-8"))
                entry = idx.get(cfg["run_id"])
                if entry:
                    assert eval_mod._content_sha256(target_vecs) == entry["payload_sha256"]
                    args.badvfl_eval_cache_identity_sha256 = entry["identity_sha256"]
                    cache_path = str(Path(cfg["badvfl_cache_root"]) / entry["cache_file"])
            if cache_path is None:
                cache_path = eval_mod._badVFL_poison_cache_path(args, attacker_list, target_vecs)
            cached_loader = helper._load_poison_dataloader_cache(cache_path, args)
            if cached_loader is None:
                raise RuntimeError(f"BadVFL eval cache miss: {cache_path}")
            prep_x, prep_y = helper._dataset_to_prepared(dl_val_set)
            clean_by_id = {int(item["id"]): (item["data"].detach().cpu(), int(lbl)) for item, lbl in zip(prep_x, prep_y)}
            full_batches = [
                (x.detach().cpu(), y.detach().cpu(), [int(v) for v in (ids.tolist() if torch.is_tensor(ids) else ids)])
                for x, y, ids in cached_loader
            ]

        class _ScaledBadVFLLoader:
            def __init__(self, batches, clean_map, splitter, parties, dim, attackers, scale):
                self.batches = batches
                self.clean_map = clean_map
                self.splitter = splitter
                self.parties = parties
                self.dim = dim
                self.attackers = attackers
                self.scale = scale

            def __len__(self):
                return len(self.batches)

            def __iter__(self):
                for full_x, y_full, ids in self.batches:
                    clean_items = [self.clean_map[i] for i in ids]
                    if any(lbl != int(y) for (_, lbl), y in zip(clean_items, y_full.tolist())):
                        raise AssertionError("BadVFL clean label mismatch")
                    clean_x = torch.stack([x for x, _ in clean_items])
                    clean_parts = self.splitter(clean_x, self.parties, self.dim)
                    full_parts = self.splitter(full_x, self.parties, self.dim)
                    scaled_x = scale_badvfl_parties(clean_parts, full_parts, self.attackers, self.scale, atol=1e-6)
                    yield scaled_x, y_full, torch.tensor(ids, dtype=torch.long)

        for lam in cfg["lambdas"]:
            lam_f = float(lam)
            scaled_target_vecs = (
                {k: (v.detach().clone() * lam_f if torch.is_tensor(v) else v) for k, v in target_vecs.items()}
                if attack_name == "VILLIAN"
                else target_vecs
            )
            qdump = recorder_cls(Path(td) / f"pq_lam_{lam_f:.2f}")
            tifs_handles = []
            orig_tecb_load = None
            orig_badvfl_get = None
            try:
                if attack_name == "TIFS":
                    tifs_handles = install_tifs_scale_hooks(model, attacker_list, lam_f)
                elif attack_name == "TECB":
                    orig_tecb_load = Attack.TECB_attack.load_payload

                    def scaled_tecb_load(self, payload):
                        orig_tecb_load(self, payload)
                        self.delta_dict = {a: d * lam_f for a, d in self.delta_dict.items()}

                    Attack.TECB_attack.load_payload = scaled_tecb_load
                elif attack_name == "BadVFL":
                    orig_badvfl_get = Attack.BadVFL_attack.get_poison_dataloader

                    def scaled_badvfl_get(self, *_a, **_kw):
                        return _ScaledBadVFLLoader(
                            full_batches, clean_by_id, Attack._split_for_parties, args.P, args.D, attacker_list, lam_f
                        )

                    Attack.BadVFL_attack.get_poison_dataloader = scaled_badvfl_get
                qdump.install()
                eval_mod.eval_poisoned_train(
                    model, dl_val_set, poisoned_testloader, scaled_target_vecs, attacker_list, args, defense_output
                )
                qdump._finish_batch()
            finally:
                qdump.restore()
                for handle in tifs_handles:
                    handle.remove()
                if orig_tecb_load is not None:
                    Attack.TECB_attack.load_payload = orig_tecb_load
                if orig_badvfl_get is not None:
                    Attack.BadVFL_attack.get_poison_dataloader = orig_badvfl_get

            if qdump.errors:
                raise AssertionError(f"poison query recording errors: {qdump.errors}")
            poisoned_rows = [r for r in qdump.rows if r["phase"] == "poisoned"]
            assert poisoned_rows
            true_class = np.concatenate([np.asarray(r["true_class"]).reshape(-1) for r in poisoned_rows])
            baseline_pred = np.concatenate([np.asarray(r["baseline_prediction"]).reshape(-1) for r in poisoned_rows])
            final_pred = np.concatenate([np.asarray(r["final_prediction"]).reshape(-1) for r in poisoned_rows])
            flagged = np.concatenate([np.asarray(r["flagged"]).reshape(-1) for r in poisoned_rows])
            mask = asr_mask(true_class, attack_name, target_label, source_classes)
            undefended_asr = float((baseline_pred[mask] == target_label).mean())
            defended_asr = float((final_pred[mask] == target_label).mean())
            flag_mask = flag_rate_asr_mask(flagged, true_class, attack_name, target_label, source_classes)
            flag_all = float(flagged.mean())
            undefended_asr_all = float((baseline_pred == target_label).mean())
            defended_asr_all = float((final_pred == target_label).mean())
            if abs(lam_f - 1.0) < 1e-9 and "residual_asr" in endpoints:
                parity_diffs["lam1_defended_asr_abs_diff"] = abs(defended_asr - float(endpoints["residual_asr"]))
                if "poison_detection_rate" in endpoints:
                    parity_diffs["lam1_flag_all_abs_diff"] = abs(flag_all - float(endpoints["poison_detection_rate"]))
            records.append({
                "lambda": lam_f,
                "undefended_asr": undefended_asr,
                "defended_asr": defended_asr,
                "flag_rate_asr_mask": flag_mask,
                "flag_rate_all": flag_all,
                "undefended_asr_all": undefended_asr_all,
                "defended_asr_all": defended_asr_all,
                "n_poisoned": int(len(true_class)),
                "n_asr_mask": int(mask.sum()),
                "clean_acc": clean_acc,
                "clean_fpr": clean_fpr,
                "clean_samples": clean_n,
            })

    result = {
        "run_id": cfg["run_id"],
        "dataset": cfg["dataset"],
        "attack": cfg["attack"],
        "seed": cfg["seed"],
        "lambdas": records,
        "clean_acc": clean_acc,
        "clean_fpr": clean_fpr,
        "parity_diffs": parity_diffs,
    }
    dest = Path(cfg["out_root"]) / "runs" / cfg["run_id"] / "result.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit-result", type=Path, help="Single fitted XDM-DU fit_result.json to evaluate")
    p.add_argument("--runs-root", type=Path, help="Directory of fitted XDM-DU runs (containing */fit_result.json)")
    p.add_argument("--badvfl-cache-root", type=Path, default=None)
    p.add_argument("--data-root", type=Path, help="Dataset root directory")
    p.add_argument("--out-root", type=Path, required=True, help="Output directory for scaling results and CSVs")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--attacks", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--lambdas", nargs="+", type=float, default=list(DEFAULT_LAMBDAS))
    p.add_argument("--worker-config", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)

    if a.worker_config:
        return worker(a.worker_config)
    if a.summarize_only:
        summarize_files(a.out_root)
        return 0
    if not a.data_root:
        p.error("--data-root is required unless --summarize-only or --worker-config is set")

    if a.fit_result:
        payload = json.loads(a.fit_result.read_text(encoding="utf-8"))
        margs = payload.get("args", {})
        models = [{
            "fit_path": str(a.fit_result.resolve()),
            "dataset": str(margs.get("D", payload.get("dataset", ""))),
            "attack": str(margs.get("AM", payload.get("attack", ""))),
            "seed": int(margs.get("seed", payload.get("seed", 0))),
            "run_id": a.fit_result.resolve().parent.name,
        }]
    elif a.runs_root:
        models = find_models(a.runs_root, a.datasets, a.attacks, a.seeds)
    else:
        p.error("specify either --fit-result or --runs-root")

    a.out_root.mkdir(parents=True, exist_ok=True)
    for model_info in models:
        out_json = a.out_root / "runs" / model_info["run_id"] / "result.json"
        if a.resume and out_json.is_file():
            continue
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "worker_cfg.json"
            cfg_path.write_text(json.dumps({
                "fit_path": model_info["fit_path"],
                "run_id": model_info["run_id"],
                "dataset": model_info["dataset"],
                "attack": model_info["attack"],
                "seed": model_info["seed"],
                "lambdas": [float(v) for v in a.lambdas],
                "data_root": str(a.data_root.resolve()),
                "badvfl_cache_root": str(a.badvfl_cache_root.resolve()) if a.badvfl_cache_root else None,
                "out_root": str(a.out_root.resolve()),
                "device": a.device,
            }), encoding="utf-8")
            env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker-config", str(cfg_path)], check=True, env=env)
    summarize_files(a.out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
