"""Summarize completed GBD cell results into per-cell and mean CSV files."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
EXPECTED_CELLS = (
    [f"cinic10_badvfl_p2_seed{seed}" for seed in range(5)]
    + [f"{dataset}_{attack}_p2_seed{seed}"
       for dataset in ("cinic10", "imagenette")
       for attack in ("tecb", "tifs", "villian")
       for seed in range(5)]
)
METRICS = ("ASR", "ACC", "FPR", "TPR", "F1", "unrefused_accuracy")


def _mean(values: Iterable[Any]) -> float | None:
    valid = [float(value) for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def load_rows(root: str | Path, *, allow_incomplete: bool = False) -> list[dict[str, Any]]:
    result_root = Path(root)
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(result_root.glob("*/result.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        cell = str(payload.get("cell_id", ""))
        if cell not in EXPECTED_CELLS:
            raise ValueError(f"unexpected cell result {cell!r}: {path}")
        if cell in found:
            raise ValueError(f"duplicate result for {cell}")
        if payload.get("schema") != "gbd_baseline_cell_v1":
            raise ValueError(f"unsupported GBD result schema in {path}")
        found[cell] = payload
    missing = sorted(set(EXPECTED_CELLS) - found.keys())
    if missing and not allow_incomplete:
        raise FileNotFoundError(f"missing {len(missing)} GBD cell results: {', '.join(missing)}")

    rows: list[dict[str, Any]] = []
    for cell in EXPECTED_CELLS:
        payload = found.get(cell)
        if payload is None:
            continue
        for pr in ("0.1", "0.5"):
            metric = payload["metrics_by_pr"].get(pr)
            if metric is None:
                raise ValueError(f"{cell} lacks pr={pr} metrics")
            rows.append({
                "cell_id": cell,
                "dataset": payload["dataset"],
                "attack": payload["attack"],
                "seed": payload["seed"],
                "pr": pr,
                "unprotected_ASR": payload["unprotected_ASR"],
                "unprotected_ACC": payload["unprotected_ACC"],
                **{key: metric.get(key) for key in METRICS},
                "trigger_queries": metric["counts"]["trigger_queries"],
                "clean_slots": metric["counts"]["clean_slots"],
                "batches": metric["counts"]["batches"],
                "clean_first_occurrence_FPR": metric["diagnostics"]["clean_first_occurrence_FPR"],
            })
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_summary(root: str | Path, out_dir: str | Path, *, allow_incomplete: bool = False) -> dict[str, str]:
    rows = load_rows(root, allow_incomplete=allow_incomplete)
    out = Path(out_dir)
    per_run_fields = [
        "cell_id", "dataset", "attack", "seed", "pr", "unprotected_ASR", "unprotected_ACC",
        *METRICS, "trigger_queries", "clean_slots", "batches", "clean_first_occurrence_FPR",
    ]
    per_run = out / "gbd_baseline_per_run.csv"
    _write_csv(per_run, rows, per_run_fields)

    group_keys = sorted({(row["dataset"], row["attack"], row["pr"]) for row in rows})
    by_group_rows: list[dict[str, Any]] = []
    for dataset, attack, pr in group_keys:
        group = [row for row in rows if (row["dataset"], row["attack"], row["pr"]) == (dataset, attack, pr)]
        by_group_rows.append({
            "dataset": dataset,
            "attack": attack,
            "pr": pr,
            "cell_count": len(group),
            **{f"{metric}_mean": _mean(row[metric] for row in group) for metric in METRICS},
            "unprotected_ASR_mean": _mean(row["unprotected_ASR"] for row in group),
            "unprotected_ACC_mean": _mean(row["unprotected_ACC"] for row in group),
        })
    by_group = out / "gbd_baseline_by_dataset_attack.csv"
    _write_csv(by_group, by_group_rows, [
        "dataset", "attack", "pr", "cell_count", *[f"{metric}_mean" for metric in METRICS],
        "unprotected_ASR_mean", "unprotected_ACC_mean",
    ])

    overall_rows: list[dict[str, Any]] = []
    for pr in ("0.1", "0.5"):
        group = [row for row in rows if row["pr"] == pr]
        if not group:
            continue
        overall_rows.append({
            "pr": pr,
            "cell_count": len({row["cell_id"] for row in group}),
            **{f"{metric}_mean": _mean(row[metric] for row in group) for metric in METRICS},
            "unprotected_ASR_mean": _mean(row["unprotected_ASR"] for row in group),
            "unprotected_ACC_mean": _mean(row["unprotected_ACC"] for row in group),
        })
    overall = out / "gbd_baseline_all_35_mean.csv"
    _write_csv(overall, overall_rows, [
        "pr", "cell_count", *[f"{metric}_mean" for metric in METRICS],
        "unprotected_ASR_mean", "unprotected_ACC_mean",
    ])
    return {"per_run": str(per_run), "by_dataset_attack": str(by_group), "all_35": str(overall)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gbd-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    paths = build_summary(args.gbd_root, args.out_dir, allow_incomplete=args.allow_incomplete)
    print(json.dumps(paths, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
