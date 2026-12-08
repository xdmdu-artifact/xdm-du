"""Build the paired V2 / FILTER / CONFIRM P2 tables."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_FILTER_CSV = None
T_CRIT_DF4_95 = 2.7764451051977987


def _read_confirm_summaries(root: Path) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("schema") != "confirm_baseline_cell_v1":
            continue
        if summary.get("diagnostic_only"):
            raise ValueError(f"diagnostic-only result cannot enter the paired table: {path}")
        run_id = str(summary.get("cell_id") or "")
        if not run_id:
            raise ValueError(f"CONFIRM summary lacks cell_id: {path}")
        if run_id in found:
            raise ValueError(f"duplicate CONFIRM result for {run_id}")
        found[run_id] = summary
    return found


def _paired_stats(values: list[float], seed: int) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"n": 0, "mean_pp": None, "sd_pp": None, "t95_lo_pp": None, "t95_hi_pp": None}
    mean = float(array.mean())
    sd = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    se = sd / math.sqrt(len(array)) if len(array) > 1 else 0.0
    if len(array) == 5:
        tcrit = T_CRIT_DF4_95
    elif len(array) > 1:
        # The registered comparison uses df=4; other sizes are diagnostic only.
        tcrit = 1.96
    else:
        tcrit = 0.0
    rng = np.random.default_rng(seed)
    bootstrap_ids = rng.integers(0, len(array), size=(10000, len(array)))
    boot_means = array[bootstrap_ids].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(len(array)),
        "mean_pp": mean,
        "sd_pp": sd,
        "t95_lo_pp": mean - tcrit * se,
        "t95_hi_pp": mean + tcrit * se,
        "boot95_lo_pp": float(lo),
        "boot95_hi_pp": float(hi),
    }


def _seed_equal_weight(rows: list[dict[str, Any]], *, first_seed: int) -> dict[str, Any]:
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_seed.setdefault(int(row["seed"]), []).append(row)
    seeds = sorted(by_seed)
    per_seed: dict[int, dict[str, float]] = {}
    metrics = ("v2_asr", "v2_cda", "filter_asr", "filter_cda", "confirm_asr", "confirm_cda")
    for seed in seeds:
        per_seed[seed] = {
            key: float(np.mean([float(row[key]) for row in by_seed[seed]]))
            for key in metrics
        }
        per_seed[seed].update({
            "v2_minus_filter_asr_pp": float(np.mean([row["v2_minus_filter_asr_pp"] for row in by_seed[seed]])),
            "v2_minus_filter_cda_pp": float(np.mean([row["v2_minus_filter_cda_pp"] for row in by_seed[seed]])),
            "v2_minus_confirm_asr_pp": float(np.mean([row["v2_minus_confirm_asr_pp"] for row in by_seed[seed]])),
            "v2_minus_confirm_cda_pp": float(np.mean([row["v2_minus_confirm_cda_pp"] for row in by_seed[seed]])),
            "filter_minus_confirm_asr_pp": float(np.mean([row["filter_minus_confirm_asr_pp"] for row in by_seed[seed]])),
            "filter_minus_confirm_cda_pp": float(np.mean([row["filter_minus_confirm_cda_pp"] for row in by_seed[seed]])),
        })
    if seeds != list(range(5)):
        raise ValueError(f"overall bootstrap requires the registered five seeds 0-4; got {seeds}")
    sampled_counts = [len(by_seed[seed]) for seed in seeds]
    if len(set(sampled_counts)) != 1:
        raise ValueError(f"overall seed-equal bootstrap requires equal settings per seed; got {sampled_counts}")

    def overall_metric(key: str, bootstrap_seed: int) -> dict[str, Any]:
        values = np.asarray([per_seed[seed][key] for seed in seeds], dtype=np.float64)
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, len(values), size=(10000, len(values)))
        means = values[indices].mean(axis=1)
        return {
            "mean": float(values.mean()),
            "boot95_lo": float(np.percentile(means, 2.5)),
            "boot95_hi": float(np.percentile(means, 97.5)),
        }

    means = {
        key: float(np.mean([per_seed[seed][key] for seed in seeds]))
        for key in metrics
    }
    return {
        "cell_count": len(rows),
        "settings_per_seed": sampled_counts[0],
        "seeds": seeds,
        "per_seed": {str(seed): per_seed[seed] for seed in seeds},
        "means": means,
        "v2_minus_filter_asr_pp": overall_metric("v2_minus_filter_asr_pp", first_seed),
        "v2_minus_filter_cda_pp": overall_metric("v2_minus_filter_cda_pp", first_seed + 1),
        "v2_minus_confirm_asr_pp": overall_metric("v2_minus_confirm_asr_pp", first_seed + 2),
        "v2_minus_confirm_cda_pp": overall_metric("v2_minus_confirm_cda_pp", first_seed + 3),
        "filter_minus_confirm_asr_pp": overall_metric("filter_minus_confirm_asr_pp", first_seed + 4),
        "filter_minus_confirm_cda_pp": overall_metric("filter_minus_confirm_cda_pp", first_seed + 5),
    }


def build_summary(
    confirm_root: str | Path,
    *,
    filter_csv: str | Path = DEFAULT_FILTER_CSV,
    output_dir: str | Path,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    with Path(filter_csv).open("r", encoding="utf-8", newline="") as handle:
        filter_rows = list(csv.DictReader(handle))
    if len(filter_rows) != 35:
        raise ValueError(f"expected 35 rows in FILTER per-run table, got {len(filter_rows)}")
    confirm_by_id = _read_confirm_summaries(Path(confirm_root))
    expected_ids = {str(row["run_id"]) for row in filter_rows}
    unknown_ids = sorted(set(confirm_by_id) - expected_ids)
    if unknown_ids:
        raise ValueError(f"CONFIRM results absent from FILTER roster: {unknown_ids}")
    missing = sorted(expected_ids - set(confirm_by_id))
    if missing and not allow_incomplete:
        raise ValueError(f"CONFIRM results missing for {len(missing)} of 35 cells: {missing}")

    rows: list[dict[str, Any]] = []
    for source in filter_rows:
        run_id = str(source["run_id"])
        confirm = confirm_by_id.get(run_id)
        v2_asr = float(source["v2_asr"])
        v2_cda = float(source["v2_cda"])
        filter_asr = float(source["filter_on_asr"])
        filter_cda = float(source["filter_on_cda"])
        row: dict[str, Any] = {
            "run_id": run_id,
            "batch": source["batch"],
            "dataset": source["dataset"],
            "attack": source["attack"],
            "parties": int(source["parties"]),
            "seed": int(source["seed"]),
            "v2_asr": v2_asr,
            "v2_cda": v2_cda,
            "filter_asr": filter_asr,
            "filter_cda": filter_cda,
            "confirm_asr": None,
            "confirm_cda": None,
            "confirm_tpr": None,
            "confirm_fpr": None,
            "confirm_auroc": None,
            "confirm_f1": None,
            "confirm_executable": None,
            "confirm_status": "missing",
            "target_class_inferred": None,
            "retained_perturbed_model_count": None,
            "T": None,
            "auxiliary_model_clean_accuracy": None,
        }
        if confirm:
            checks = ("dataset", "seed", "attack")
            for key in checks:
                # Normalize the runner spelling to the table spelling.
                norm = lambda v: str(v).lower().replace("villian", "villain")
                if norm(confirm.get(key, "")) != norm(source[key]):
                    raise ValueError(f"cell metadata mismatch for {run_id}: {key}")
            executable = bool(confirm.get("confirm_executable", False))
            row["confirm_executable"] = executable
            row["confirm_status"] = "executable" if executable else "not_executable_excluded_from_averages"
            for key in ("ASR", "CDA", "TPR", "FPR", "AUROC", "F1", "target_class_inferred",
                        "retained_perturbed_model_count", "T", "auxiliary_model_clean_accuracy"):
                row[{"ASR": "confirm_asr", "CDA": "confirm_cda", "TPR": "confirm_tpr",
                     "FPR": "confirm_fpr", "AUROC": "confirm_auroc", "F1": "confirm_f1"}.get(key, key)] = confirm.get(key)
            row["v2_minus_filter_asr_pp"] = (v2_asr - filter_asr) * 100.0
            row["v2_minus_filter_cda_pp"] = (v2_cda - filter_cda) * 100.0
            if executable:
                row["v2_minus_confirm_asr_pp"] = (v2_asr - float(confirm["ASR"])) * 100.0
                row["v2_minus_confirm_cda_pp"] = (v2_cda - float(confirm["CDA"])) * 100.0
                row["filter_minus_confirm_asr_pp"] = (filter_asr - float(confirm["ASR"])) * 100.0
                row["filter_minus_confirm_cda_pp"] = (filter_cda - float(confirm["CDA"])) * 100.0
            else:
                for key in ("v2_minus_confirm_asr_pp", "v2_minus_confirm_cda_pp",
                            "filter_minus_confirm_asr_pp", "filter_minus_confirm_cda_pp"):
                    row[key] = None
        else:
            for key in ("v2_minus_filter_asr_pp", "v2_minus_filter_cda_pp", "v2_minus_confirm_asr_pp",
                        "v2_minus_confirm_cda_pp", "filter_minus_confirm_asr_pp", "filter_minus_confirm_cda_pp"):
                row[key] = None
        rows.append(row)

    present = [row for row in rows if row["confirm_status"] != "missing"]
    complete = [row for row in present if row["confirm_executable"] is True
                and row["confirm_asr"] is not None and row["confirm_cda"] is not None]
    non_executable = [row for row in present if row["confirm_executable"] is False]
    if missing and not allow_incomplete:
        raise ValueError("three-way paired table is missing CONFIRM result files")
    setting_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in present:
        setting_groups.setdefault((row["dataset"], row["attack"]), []).append(row)
    by_setting: list[dict[str, Any]] = []
    for (dataset, attack), group in sorted(setting_groups.items()):
        group = sorted(group, key=lambda row: row["seed"])
        executable_group = [row for row in group if row["confirm_executable"] is True
                            and row["confirm_asr"] is not None and row["confirm_cda"] is not None]
        excluded_ids = [row["run_id"] for row in group if row["confirm_executable"] is False]
        if len(executable_group) != 5:
            by_setting.append({
                "dataset": dataset,
                "attack": attack,
                "batch": group[0]["batch"],
                "n_seeds": len(executable_group),
                "result_cells": len(group),
                "excluded_non_executable_cells": excluded_ids,
                "status": "incomplete or CONFIRM not executable; paired t interval omitted",
                "paired_stats_pp": {},
            })
            continue
        group = sorted(executable_group, key=lambda row: row["seed"])
        stats = {}
        for key, offset in (
            ("v2_minus_filter_asr_pp", 0), ("v2_minus_filter_cda_pp", 1),
            ("v2_minus_confirm_asr_pp", 2), ("v2_minus_confirm_cda_pp", 3),
            ("filter_minus_confirm_asr_pp", 4), ("filter_minus_confirm_cda_pp", 5),
        ):
            values = [float(row[key]) for row in group]
            stats[key] = _paired_stats(values, seed=20261201 + offset)
        by_setting.append({
            "dataset": dataset,
            "attack": attack,
            "batch": group[0]["batch"],
            "n_seeds": len(group),
            "v2_asr_mean_pct": float(np.mean([row["v2_asr"] for row in group]) * 100.0),
            "filter_asr_mean_pct": float(np.mean([row["filter_asr"] for row in group]) * 100.0),
            "confirm_asr_mean_pct": float(np.mean([row["confirm_asr"] for row in group]) * 100.0),
            "v2_cda_mean_pct": float(np.mean([row["v2_cda"] for row in group]) * 100.0),
            "filter_cda_mean_pct": float(np.mean([row["filter_cda"] for row in group]) * 100.0),
            "confirm_cda_mean_pct": float(np.mean([row["confirm_cda"] for row in group]) * 100.0),
            "paired_stats_pp": stats,
        })

    overall: dict[str, Any] = {}
    groups = {
        "all_matched": complete,
        "batch2_30_native": [row for row in complete if row["batch"].startswith("batch2")],
        "batch1_5_badvfl": [row for row in complete if row["batch"].startswith("batch1")],
    }
    for name, group in groups.items():
        if not group:
            overall[name] = None
            continue
        counts: dict[int, int] = {}
        for row in group:
            counts[row["seed"]] = counts.get(row["seed"], 0) + 1
        if set(counts) == set(range(5)) and len(set(counts.values())) == 1:
            overall[name] = _seed_equal_weight(group, first_seed=20261201)
        else:
            overall[name] = {
                "cell_count": len(group),
                "status": "incomplete; seed-equal bootstrap omitted",
                "seed_counts": {str(k): v for k, v in sorted(counts.items())},
            }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_run_path = out / "confirm_baseline_35cells_per_run.csv"
    fields = list(rows[0].keys())
    with per_run_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})
    setting_path = out / "confirm_baseline_35cells_by_setting.json"
    setting_path.write_text(json.dumps(by_setting, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    overall_payload = {
        "schema": "confirm_baseline_35cells_summary_v1",
        "filter_source_csv": str(Path(filter_csv).resolve()),
        "confirm_result_root": str(Path(confirm_root).resolve()),
        "expected_cells": 35,
        "result_cells": len(present),
        "matched_cells": len(complete),
        "non_executable_cells": [
            {"run_id": row["run_id"], "dataset": row["dataset"], "attack": row["attack"],
             "seed": row["seed"], "retained_perturbed_model_count": row["retained_perturbed_model_count"],
             "T": row["T"], "ASR": row["confirm_asr"], "CDA": row["confirm_cda"]}
            for row in non_executable
        ],
        "missing_cell_ids": missing,
        "overall": overall,
        "by_setting_path": str(setting_path.resolve()),
        "per_run_path": str(per_run_path.resolve()),
    }
    overall_path = out / "confirm_baseline_35cells_overall.json"
    overall_path.write_text(json.dumps(overall_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    report_path = out / "confirm_baseline_35cells_report.md"
    report_lines = [
        "# Paired CONFIRM, FILTER, and XDM-DU Results",
        "",
        f"- Executable paired cells: {len(complete)} / 35.",
        f"- Results found: {len(present)} / 35; non-executable CONFIRM cells excluded from aggregates: {len(non_executable)}.",
        f"- Missing CONFIRM results: {len(missing)}.",
        "- Overall intervals use equal-weight setting means per seed and 10,000 bootstrap resamples across five seeds.",
        "- Per-setting intervals use paired Student-t 95% intervals with four degrees of freedom.",
        "- Paired differences are percentage points; ASR and CDA use the same query set.",
        "",
        "| Dataset | Attack | n | v2 ASR | FILTER ASR | CONFIRM ASR | v2 CDA | FILTER CDA | CONFIRM CDA | v2-CONFIRM ASR pp [95% t CI] | v2-CONFIRM CDA pp [95% t CI] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in by_setting:
        if row.get("status"):
            report_lines.append(
                f"| {row['dataset']} | {row['attack']} | {row['n_seeds']} | - | - | - | - | - | - | - | - |"
            )
            continue
        asr = row["paired_stats_pp"]["v2_minus_confirm_asr_pp"]
        cda = row["paired_stats_pp"]["v2_minus_confirm_cda_pp"]
        report_lines.append(
            f"| {row['dataset']} | {row['attack']} | {row['n_seeds']} | "
            f"{row['v2_asr_mean_pct']:.2f}% | {row['filter_asr_mean_pct']:.2f}% | {row['confirm_asr_mean_pct']:.2f}% | "
            f"{row['v2_cda_mean_pct']:.2f}% | {row['filter_cda_mean_pct']:.2f}% | {row['confirm_cda_mean_pct']:.2f}% | "
            f"{asr['mean_pp']:+.2f} [{asr['t95_lo_pp']:+.2f}, {asr['t95_hi_pp']:+.2f}] | "
            f"{cda['mean_pp']:+.2f} [{cda['t95_lo_pp']:+.2f}, {cda['t95_hi_pp']:+.2f}] |"
        )
    report_lines += ["", "## Per-cell Results", "", "| Run ID | CONFIRM status | XDM-DU ASR | FILTER ASR | CONFIRM ASR | XDM-DU CDA | FILTER CDA | CONFIRM CDA |", "|---|---|---:|---:|---:|---:|---:|---:"]
    for row in rows:
        confirm_asr = "-" if row["confirm_asr"] is None else f"{100*row['confirm_asr']:.2f}%"
        confirm_cda = "-" if row["confirm_cda"] is None else f"{100*row['confirm_cda']:.2f}%"
        report_lines.append(
            f"| `{row['run_id']}` | {row['confirm_status']} | {100*row['v2_asr']:.2f}% | {100*row['filter_asr']:.2f}% | {confirm_asr} | "
            f"{100*row['v2_cda']:.2f}% | {100*row['filter_cda']:.2f}% | {confirm_cda} |"
        )
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    overall_payload["report_path"] = str(report_path.resolve())
    overall_path.write_text(json.dumps(overall_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return overall_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-root", type=Path, required=True)
    parser.add_argument("--filter-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true", help="write a partial table with missing CONFIRM cells blank")
    args = parser.parse_args()
    payload = build_summary(
        args.confirm_root,
        filter_csv=args.filter_csv,
        output_dir=args.out_dir,
        allow_incomplete=args.allow_incomplete,
    )
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

