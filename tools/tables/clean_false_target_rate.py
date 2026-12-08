"""Compute clean false-target rates and residual ASR by dataset and attack."""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


RUN_PATTERN = re.compile(r"(?:\w+_)?(bm|cifar10|cinic10|imagenette)_(villian|tifs|tecb|badvfl)_p(\d+)_seed(\d)$")
FIELDS = ("dataset", "attack", "false_target_undef", "false_target_xdmdu", "asr_xdmdu")


def _phase_mask(phase: np.ndarray, value: str) -> np.ndarray:
    encoded = value.encode("ascii")
    flat = np.asarray(phase).reshape(-1)
    return np.fromiter((item == value or item == encoded for item in flat), dtype=bool, count=len(flat)).reshape(phase.shape)


def build_rows(runs_root: Path) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(list)
    run_dirs = sorted(path for path in runs_root.glob("*_seed[0-4]") if path.is_dir())
    for run_dir in run_dirs:
        match = RUN_PATTERN.fullmatch(run_dir.name)
        if not match:
            continue
        dataset, attack, _parties, _seed = match.groups()
        with np.load(run_dir / "queries" / "per_query.npz") as queries:
            phase = queries["phase"]
            true_class = queries["true_class"]
            target = 0
            clean = _phase_mask(phase, "clean") & (true_class != target)
            poisoned = _phase_mask(phase, "poisoned") & (true_class != target)
            values = (
                float((queries["baseline_prediction"][clean] == target).mean() * 100),
                float((queries["final_prediction"][clean] == target).mean() * 100),
                float((queries["final_prediction"][poisoned] == target).mean() * 100),
            )
        grouped[(dataset, attack)].append(values)

    rows = []
    for (dataset, attack), values in grouped.items():
        means = np.asarray(values, dtype=float).mean(axis=0)
        rows.append({
            "dataset": dataset,
            "attack": attack,
            "false_target_undef": float(means[0]),
            "false_target_xdmdu": float(means[1]),
            "asr_xdmdu": float(means[2]),
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True,
                        help="Root containing <prefix>_<dataset>_<attack>_p<P>_seed<k> run directories")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = build_rows(args.runs_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "clean_false_target_rate.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] if key in ("dataset", "attack") else f"{float(row[key]):.2f}"
                             for key in FIELDS})
    print(f"wrote {len(rows)} conditions to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
