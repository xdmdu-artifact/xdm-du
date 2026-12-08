"""Compare legacy VFLIP and XDM-DU on runs verified to use the same models."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


RUN_PATTERN = re.compile(r"(\w+?)_(villian|tifs|tecb|badvfl)_p(\d+)_seed(\d)")
TOLERANCE_PP = 0.05
FIELDS = (
    "run_id", "dataset", "attack", "P", "seed", "undef_asr_legacy", "undef_asr_main",
    "undef_acc", "vflip_asr", "vflip_acc", "xdm_asr", "xdm_acc", "xdm_fpr", "same_model",
)


def _find_summary(metrics_dir: Path, pattern: str) -> dict[str, object]:
    matches = sorted(metrics_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"no {pattern} under {metrics_dir}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def _metrics_dir(legacy_root: Path, run_id: str, manifest_value: str) -> Path:
    manifest = Path(manifest_value)
    candidates = [legacy_root / run_id / "metrics"]
    if manifest.is_absolute():
        parts = manifest.parts
        if run_id in parts:
            suffix = parts[parts.index(run_id):]
            candidates.insert(0, legacy_root.joinpath(*suffix[:-1], "metrics"))
        candidates.append(manifest.parent / "metrics")
    else:
        candidates.insert(0, (legacy_root / manifest).parent / "metrics")
        candidates.append(legacy_root / manifest.parent / "metrics")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"legacy metrics directory not found for {run_id}; checked {candidates}")


def _read_provenance(path: Path) -> dict[str, dict[str, str]]:
    selected: dict[str, dict[str, str]] = defaultdict(dict)
    required = (
        "checkpoint_path_agrees", "legacy_asr_cda_reproduced", "different_configuration_fields",
        "query_denominators_and_target_agree",
    )
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if (all(row[name] == "True" for name in (required[0], required[1], required[3]))
                    and row[required[2]] == ""):
                selected[row["run_id"]][row["arm"]] = row["legacy_manifest"]
    return selected


def _read_xdm(path: Path) -> dict[tuple[str, str, int, int], dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return {(row["dataset"], row["attack"], int(row["P"]), int(row["seed"])): row
                for row in csv.DictReader(handle)}


def build_rows(provenance_csv: Path, xdm_csv: Path, legacy_root: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    provenance = _read_provenance(provenance_csv)
    xdm = _read_xdm(xdm_csv)
    rows: list[dict[str, object]] = []
    excluded: list[dict[str, object]] = []
    for run_id in sorted(provenance):
        arms = provenance[run_id]
        if not {"VFLIP", "CoPur-NO"} <= set(arms):
            continue
        metrics_dir = _metrics_dir(legacy_root, run_id, arms["VFLIP"])
        poisoned = _find_summary(metrics_dir, "summary_poisoned*.json")
        clean = _find_summary(metrics_dir, "summary_clean*.json")
        match = RUN_PATTERN.fullmatch(run_id)
        if not match:
            continue
        dataset, attack, parties, seed = match.groups()
        key = (dataset, attack, int(parties), int(seed))
        if key not in xdm:
            raise KeyError(f"XDM-DU run is missing for {run_id}: {key}")
        x = xdm[key]
        legacy_undef = 100 * float(poisoned["baseline"]["asr_mask"])
        main_undef = 100 * float(x["undef_asr"])
        row = {
            "run_id": run_id,
            "dataset": dataset,
            "attack": attack,
            "P": int(parties),
            "seed": int(seed),
            "undef_asr_legacy": legacy_undef,
            "undef_asr_main": main_undef,
            "undef_acc": 100 * float(clean["baseline"]["acc"]),
            "vflip_asr": 100 * float(poisoned["reported"]["asr_mask"]),
            "vflip_acc": 100 * float(clean["reported"]["acc"]),
            "xdm_asr": 100 * float(x["asr"]),
            "xdm_acc": 100 * float(x["acc"]),
            "xdm_fpr": 100 * float(x["fpr"]),
        }
        (rows if abs(legacy_undef - main_undef) <= TOLERANCE_PP else excluded).append(row)
    return rows, excluded


def _summary_lines(rows: list[dict[str, object]]) -> list[str]:
    lines = []

    def summarize(selected: list[dict[str, object]], name: str) -> None:
        if not selected:
            lines.append(f"{name:22s} n=  0")
            return
        mean = lambda field: float(np.mean([float(row[field]) for row in selected]))
        lines.append(
            f"{name:22s} n={len(selected):3d} undefASR {mean('undef_asr_main'):5.1f} "
            f"VFLIP ASR {mean('vflip_asr'):5.1f} ACC {mean('vflip_acc'):5.1f} | "
            f"XDM ASR {mean('xdm_asr'):5.1f} ACC {mean('xdm_acc'):5.1f} FPR {mean('xdm_fpr'):4.1f} | "
            f"undefACC {mean('undef_acc'):5.1f} | "
            f"XDM lower ASR {sum(float(row['xdm_asr']) < float(row['vflip_asr']) for row in selected)}, "
            f"higher ACC {sum(float(row['xdm_acc']) > float(row['vflip_acc']) for row in selected)}"
        )

    for parties in (2, 4, 8, 16):
        summarize([row for row in rows if row["P"] == parties], f"P={parties}")
    summarize(rows, "all")
    for key in sorted({(str(row["dataset"]), str(row["attack"])) for row in rows}):
        summarize([row for row in rows if (row["dataset"], row["attack"]) == key], "/".join(key))
    summarize([row for row in rows if int(row["P"]) >= 4], "P>=4")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance-csv", type=Path, required=True)
    parser.add_argument("--xdm-csv", type=Path, required=True,
                        help="Output of success_conditioned_detection.py")
    parser.add_argument("--legacy-root", type=Path, required=True,
                        help="Root containing run directories with metrics summary files")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rows, excluded = build_rows(args.provenance_csv, args.xdm_csv, args.legacy_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "vflip_legacy_comparison_per_run.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "same_model": True})
        for row in excluded:
            writer.writerow({**row, "same_model": False})
    counts = Counter((row["dataset"], row["attack"]) for row in excluded)
    lines = [f"audited {len(rows) + len(excluded)} same model {len(rows)} excluded {len(excluded)} {counts}"]
    lines.extend(_summary_lines(rows))
    report = "\n".join(lines) + "\n"
    (args.out_dir / "vflip_legacy_comparison_summary.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
