"""Aggregate Table 4 ablation, LOO, and post-hoc equal-FPR results into CSV tables."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "xdm_du_ablation_result_v1"

PER_RUN_FIELDS = [
    "dataset", "attack", "parties", "seed", "variant",
    "effective_detector_mode", "effective_passive_multiplicity",
    "branch", "rows_removed", "risk_threshold",
    "Residual ASR", "Poison Detection Rate", "Clean FPR", "Clean ACC",
    "cond_localization_all", "cond_localization_non_target",
    "attacker_only_rate_when_flagged", "mean_flagged_set_size_when_flagged",
]

GROUP_FIELDS = [
    "dataset", "attack", "parties", "variant", "n_runs",
    "mean_residual_asr", "mean_poison_detection_rate",
    "mean_clean_fpr", "mean_clean_acc", "mean_rows_removed",
    "mean_cond_localization_all", "mean_cond_localization_non_target",
    "mean_attacker_only_rate_when_flagged", "mean_flagged_set_size_when_flagged",
]

EQUAL_FPR_FIELDS = [
    "dataset", "attack", "parties", "target_fpr", "view", "n_runs",
    "equal_fpr_matched_runs", "mean_achieved_fpr_le",
    "mean_residual_asr", "mean_poison_detection_rate",
    "mean_clean_acc", "mean_auroc",
]


def _mean(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None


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

    per_run_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    eq_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        loc = rec.get("localization") or {}
        row = {
            "dataset": rec.get("dataset"),
            "attack": rec.get("attack"),
            "parties": rec.get("parties"),
            "seed": rec.get("seed"),
            "variant": rec.get("variant"),
            "effective_detector_mode": rec.get("effective_detector_mode"),
            "effective_passive_multiplicity": rec.get("effective_passive_multiplicity"),
            "branch": rec.get("branch"),
            "rows_removed": rec.get("rows_removed"),
            "risk_threshold": rec.get("risk_threshold"),
            "Residual ASR": rec.get("Residual ASR"),
            "Poison Detection Rate": rec.get("Poison Detection Rate"),
            "Clean FPR": rec.get("Clean FPR"),
            "Clean ACC": rec.get("Clean ACC"),
            "cond_localization_all": loc.get("cond_localization_all"),
            "cond_localization_non_target": loc.get("cond_localization_non_target"),
            "attacker_only_rate_when_flagged": loc.get("attacker_only_rate_when_flagged"),
            "mean_flagged_set_size_when_flagged": loc.get("mean_flagged_set_size_when_flagged"),
        }
        per_run_rows.append(row)
        grouped[(row["dataset"], row["attack"], row["parties"], row["variant"])].append(row)

        if rec.get("variant") == "equal_fpr" and rec.get("equal_fpr_by_target"):
            aurocs = rec.get("auroc_by_view") or {}
            for target_key, block in sorted(rec["equal_fpr_by_target"].items()):
                matched = bool(block.get("equal_fpr_matched"))
                for view, vdata in sorted((block.get("views") or {}).items()):
                    le = vdata.get("tau_le") or {}
                    th = vdata.get("thresholds") or {}
                    eq_groups[(row["dataset"], row["attack"], row["parties"], target_key, view)].append({
                        "matched": matched,
                        "achieved_fpr_le": th.get("achieved_fpr_le"),
                        "residual_asr": le.get("Residual ASR"),
                        "pdr": le.get("Poison Detection Rate"),
                        "clean_acc": le.get("Clean ACC"),
                        "auroc": aurocs.get(view),
                    })

    group_rows: list[dict[str, Any]] = []
    for (dataset, attack, parties, variant), items in sorted(grouped.items()):
        group_rows.append({
            "dataset": dataset,
            "attack": attack,
            "parties": parties,
            "variant": variant,
            "n_runs": len(items),
            "mean_residual_asr": _mean([x["Residual ASR"] for x in items]),
            "mean_poison_detection_rate": _mean([x["Poison Detection Rate"] for x in items]),
            "mean_clean_fpr": _mean([x["Clean FPR"] for x in items]),
            "mean_clean_acc": _mean([x["Clean ACC"] for x in items]),
            "mean_rows_removed": _mean([x["rows_removed"] for x in items]),
            "mean_cond_localization_all": _mean([x["cond_localization_all"] for x in items]),
            "mean_cond_localization_non_target": _mean([x["cond_localization_non_target"] for x in items]),
            "mean_attacker_only_rate_when_flagged": _mean([x["attacker_only_rate_when_flagged"] for x in items]),
            "mean_flagged_set_size_when_flagged": _mean([x["mean_flagged_set_size_when_flagged"] for x in items]),
        })

    _write_csv(out_dir / "ablation_per_run.csv", PER_RUN_FIELDS, per_run_rows)
    _write_csv(out_dir / "ablation_by_group.csv", GROUP_FIELDS, group_rows)

    eq_rows: list[dict[str, Any]] = []
    for (dataset, attack, parties, target_key, view), items in sorted(eq_groups.items()):
        eq_rows.append({
            "dataset": dataset,
            "attack": attack,
            "parties": parties,
            "target_fpr": target_key,
            "view": view,
            "n_runs": len(items),
            "equal_fpr_matched_runs": sum(int(x["matched"]) for x in items),
            "mean_achieved_fpr_le": _mean([x["achieved_fpr_le"] for x in items]),
            "mean_residual_asr": _mean([x["residual_asr"] for x in items]),
            "mean_poison_detection_rate": _mean([x["pdr"] for x in items]),
            "mean_clean_acc": _mean([x["clean_acc"] for x in items]),
            "mean_auroc": _mean([x["auroc"] for x in items]),
        })
    if eq_rows:
        _write_csv(out_dir / "equal_fpr_by_group.csv", EQUAL_FPR_FIELDS, eq_rows)

    return {"runs": len(per_run_rows), "groups": len(group_rows), "equal_fpr_groups": len(eq_rows)}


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
