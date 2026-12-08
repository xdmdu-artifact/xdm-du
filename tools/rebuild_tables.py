                                                                  
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

METHODS = ("base", "xdm_du", "ntl", "vflip")
METRICS = ("clean_accuracy", "residual_asr", "clean_fpr", "poison_detection_rate")


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def first_number(obj, keys):
    if isinstance(obj, dict):
        for key in keys:
            value = obj.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                return float(value)
        for value in obj.values():
            found = first_number(value, keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = first_number(value, keys)
            if found is not None:
                return found
    return None


def collect(root: Path | None, method: str):
    if root is None or not root.exists():
        return []
    results = []
    seen = set()
    for path in sorted(root.rglob("fit_result.json")):
        obj = read_json(path)
        if not isinstance(obj, dict):
            continue
        endpoints = obj.get("endpoints") or {}
        run = {
            "method": method,
            "dataset": str(obj.get("dataset", "")).lower(),
            "attack": str(obj.get("attack", "")).lower(),
            "parties": obj.get("parties"),
            "seed": obj.get("seed"),
        }
        if not run["dataset"]:
            continue
        for metric in METRICS:
            value = endpoints.get(metric)
            run[metric] = float(value) if isinstance(value, (int, float)) else None
        diag = obj.get("v2_diagnostics") or {}
        run["removed_reference_rows"] = diag.get("deleted_row_count")
        key = tuple(run[k] for k in ("dataset", "attack", "parties", "seed", "method"))
        if key not in seen:
            results.append(run)
            seen.add(key)
                                                                          
    for path in sorted(root.rglob("metrics/run_report_*.json")):
        report = read_json(path)
        if not isinstance(report, dict):
            continue
        dataset = str(report.get("dataset", "")).lower()
        if not dataset:
            continue
        key = (dataset, str(report.get("attack", "")).lower(), report.get("parties"), report.get("seed"), method)
        if key in seen:
            continue
        parent = path.parent
        clean = next(iter(sorted(parent.glob("summary_clean_*.json"))), None)
        poison = next(iter(sorted(parent.glob("summary_poisoned_*.json"))), None)
        c_obj = read_json(clean) if clean else {}
        p_obj = read_json(poison) if poison else {}
        clean_payload = (c_obj or {}).get("reported") or (c_obj or {}).get("defense_metrics") or (c_obj or {}).get("baseline") or {}
        poison_payload = (p_obj or {}).get("reported") or (p_obj or {}).get("defense_metrics") or (p_obj or {}).get("baseline") or {}
        run = {
            "method": method, "dataset": dataset,
            "attack": str(report.get("attack", "")).lower(),
            "parties": report.get("parties"), "seed": report.get("seed"),
            "clean_accuracy": first_number(clean_payload, ("clean_accuracy", "accuracy", "acc", "cda")),
            "residual_asr": first_number(poison_payload, ("residual_asr", "asr", "attack_success_rate")),
            "clean_fpr": first_number(clean_payload, ("clean_fpr", "fpr")),
            "poison_detection_rate": first_number(poison_payload, ("poison_detection_rate", "detection_rate", "pdr")),
            "removed_reference_rows": None,
        }
        results.append(run)
        seen.add(key)
    return results


def write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    groups = {}
    for row in rows:
        key = tuple(row.get(k) for k in ("method", "dataset", "attack", "parties"))
        groups.setdefault(key, []).append(row)
    output = []
    for key, values in sorted(groups.items()):
        row = dict(zip(("method", "dataset", "attack", "parties"), key))
        row["n_seeds"] = len(values)
        for metric in METRICS:
            xs = [float(r[metric]) for r in values if r.get(metric) is not None]
            row[f"{metric}_mean"] = statistics.mean(xs) if xs else None
            row[f"{metric}_sd"] = statistics.stdev(xs) if len(xs) > 1 else (0.0 if xs else None)
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for method in METHODS:
        parser.add_argument(f"--{method.replace('_', '-')}-root", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    roots = {method: getattr(args, f"{method}_root") for method in METHODS}
    runs = [row for method, root in roots.items() for row in collect(root, method)]
    if not runs:
        parser.error("no fit_result.json or training summary outputs were found")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    fields = ["method", "dataset", "attack", "parties", "seed", *METRICS, "removed_reference_rows"]
    write_csv(out / "table1_per_run.csv", runs, fields)
    write_csv(out / "table1_summary.csv", aggregate(runs),
              ["method", "dataset", "attack", "parties", "n_seeds"] +
              [f"{m}_{stat}" for m in METRICS for stat in ("mean", "sd")])
    cleaning = [r for r in runs if r["method"] == "xdm_du"]
    write_csv(out / "table2_reference_cleaning.csv", cleaning,
              ["dataset", "attack", "parties", "seed", "removed_reference_rows"])
    by_method = {m: {(r["dataset"], r["attack"], r["parties"], r["seed"]): r
                     for r in runs if r["method"] == m} for m in METHODS}
    comparisons = []
    for key, xdm in sorted(by_method["xdm_du"].items()):
        ntl = by_method["ntl"].get(key)
        if ntl is None:
            continue
        row = {"dataset": key[0], "attack": key[1], "parties": key[2], "seed": key[3]}
        for metric in ("clean_accuracy", "residual_asr"):
            row[f"xdm_du_{metric}"] = xdm.get(metric)
            row[f"ntl_{metric}"] = ntl.get(metric)
            a, b = xdm.get(metric), ntl.get(metric)
            row[f"delta_{metric}"] = a - b if a is not None and b is not None else None
        comparisons.append(row)
    write_csv(out / "table6_xdm_du_vs_ntl.csv", comparisons,
              ["dataset", "attack", "parties", "seed", "xdm_du_clean_accuracy", "ntl_clean_accuracy",
               "delta_clean_accuracy", "xdm_du_residual_asr", "ntl_residual_asr", "delta_residual_asr"])
    write_csv(out / "table7_vflip.csv", [r for r in runs if r["method"] == "vflip"], fields)
    print(f"Wrote {len(runs)} run rows to {out}")


if __name__ == "__main__":
    main()
