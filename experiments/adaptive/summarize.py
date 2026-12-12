"""Aggregate Table 7 adaptive reference-cleaning results into CSV tables."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "xdm_du_adaptive_result_v1"

PER_RUN_FIELDS = [
    "layer", "dataset", "attack", "parties", "seed", "family", "variant",
    "branch", "rows_removed", "poison_recall", "clean_false_deletion_rate",
    "g3", "n_U", "Residual ASR", "Clean ACC", "Clean FPR",
    "paired_delta_asr_vs_b1", "paired_delta_acc_vs_b1", "paired_delta_fpr_vs_b1",
    "with_test_noise_residual_asr",
]

GROUP_FIELDS = [
    "layer", "dataset", "attack", "parties", "family", "variant", "n_runs",
    "mean_residual_asr", "mean_clean_acc", "mean_clean_fpr",
    "mean_paired_delta_asr_vs_b1", "mean_paired_delta_acc_vs_b1", "mean_paired_delta_fpr_vs_b1",
    "mean_rows_removed", "mean_poison_recall", "mean_clean_false_deletion_rate",
    "mean_with_test_noise_residual_asr",
]


def _mean(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None


def _delta(value: Any, baseline: Any) -> float | None:
    if value is None or baseline is None:
        return None
    return float(value) - float(baseline)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(results_root: Path, out_dir: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for path in sorted(results_root.rglob("result.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") == SCHEMA:
            records.append(payload)
    if not records:
        raise RuntimeError(f"no {SCHEMA} result.json files found under {results_root}")

    b1_index: dict[tuple[Any, Any, Any, int], dict[str, Any]] = {}
    for rec in records:
        if rec.get("variant") in {"B1_standard", "B1_standard_v2"}:
            key = (rec.get("dataset"), rec.get("attack"), rec.get("parties"), int(rec.get("seed", 0)))
            b1_index[key] = rec

    per_run_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (rec.get("dataset"), rec.get("attack"), rec.get("parties"), int(rec.get("seed", 0)))
        base = b1_index.get(key) or {}
        with_noise = ((rec.get("test_conditions") or {}).get("with_test_noise") or {}).get("Residual ASR")
        row = {
            "layer": rec.get("layer"),
            "dataset": rec.get("dataset"),
            "attack": rec.get("attack"),
            "parties": rec.get("parties"),
            "seed": rec.get("seed"),
            "family": rec.get("family"),
            "variant": rec.get("variant"),
            "branch": rec.get("branch"),
            "rows_removed": rec.get("rows_removed"),
            "poison_recall": rec.get("poison_recall"),
            "clean_false_deletion_rate": rec.get("clean_false_deletion_rate"),
            "g3": rec.get("g3"),
            "n_U": rec.get("n_U"),
            "Residual ASR": rec.get("Residual ASR"),
            "Clean ACC": rec.get("Clean ACC"),
            "Clean FPR": rec.get("Clean FPR"),
            "paired_delta_asr_vs_b1": _delta(rec.get("Residual ASR"), base.get("Residual ASR")),
            "paired_delta_acc_vs_b1": _delta(rec.get("Clean ACC"), base.get("Clean ACC")),
            "paired_delta_fpr_vs_b1": _delta(rec.get("Clean FPR"), base.get("Clean FPR")),
            "with_test_noise_residual_asr": with_noise,
        }
        per_run_rows.append(row)
        grouped[(row["layer"], row["dataset"], row["attack"], row["parties"], row["family"], row["variant"])].append(row)

    group_rows: list[dict[str, Any]] = []
    for (layer, dataset, attack, parties, family, variant), items in sorted(grouped.items()):
        group_rows.append({
            "layer": layer,
            "dataset": dataset,
            "attack": attack,
            "parties": parties,
            "family": family,
            "variant": variant,
            "n_runs": len(items),
            "mean_residual_asr": _mean([x["Residual ASR"] for x in items]),
            "mean_clean_acc": _mean([x["Clean ACC"] for x in items]),
            "mean_clean_fpr": _mean([x["Clean FPR"] for x in items]),
            "mean_paired_delta_asr_vs_b1": _mean([x["paired_delta_asr_vs_b1"] for x in items]),
            "mean_paired_delta_acc_vs_b1": _mean([x["paired_delta_acc_vs_b1"] for x in items]),
            "mean_paired_delta_fpr_vs_b1": _mean([x["paired_delta_fpr_vs_b1"] for x in items]),
            "mean_rows_removed": _mean([x["rows_removed"] for x in items]),
            "mean_poison_recall": _mean([x["poison_recall"] for x in items]),
            "mean_clean_false_deletion_rate": _mean([x["clean_false_deletion_rate"] for x in items]),
            "mean_with_test_noise_residual_asr": _mean([x["with_test_noise_residual_asr"] for x in items]),
        })

    _write_csv(out_dir / "adaptive_per_run.csv", PER_RUN_FIELDS, per_run_rows)
    _write_csv(out_dir / "adaptive_by_group.csv", GROUP_FIELDS, group_rows)
    return {"runs": len(per_run_rows), "groups": len(group_rows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = summarize(args.results_root.resolve(), args.out_dir.resolve())
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
