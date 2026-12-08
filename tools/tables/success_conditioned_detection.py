"""Compare XDM-DU detection on all and successful poisoned queries."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


RUN_PATTERN = re.compile(r"(?:\w+_)?(bm|cifar10|cinic10|imagenette)_(villian|tifs|tecb|badvfl)_p(\d+)_seed(\d)$")
FIELDS = (
    "dataset", "attack", "P", "seed", "n", "asr_check", "undef_asr",
    "det_all", "det_succ", "det_ep", "asr", "fpr", "acc",
)


def _phase_mask(phase: np.ndarray, value: str) -> np.ndarray:
    encoded = value.encode("ascii")
    flat = np.asarray(phase).reshape(-1)
    return np.fromiter((item == value or item == encoded for item in flat), dtype=bool, count=len(flat)).reshape(phase.shape)


def build_rows(runs_root: Path) -> list[dict[str, object]]:
    rows = []
    run_dirs = sorted(path for path in runs_root.glob("*_seed[0-4]") if path.is_dir())
    for run_dir in run_dirs:
        match = RUN_PATTERN.fullmatch(run_dir.name)
        if not match:
            continue
        dataset, attack, parties, seed = match.groups()
        with np.load(run_dir / "queries" / "per_query.npz", allow_pickle=True) as queries:
            keys = set(queries.files)
            phase = queries["phase"] if "phase" in keys else None
            prefix = "poisoned_" if "poisoned_true_class" in keys else ""
            if prefix:
                true_class = queries["poisoned_true_class"]
                baseline = queries["poisoned_baseline_prediction"]
                flagged = queries["poisoned_flagged"]
                final = queries["poisoned_final_prediction"]
            else:
                if phase is None:
                    raise KeyError(f"phase is missing from {run_dir}")
                selected = _phase_mask(phase, "poisoned")
                true_class = queries["true_class"][selected]
                baseline = queries["baseline_prediction"][selected]
                flagged = queries["flagged"][selected]
                final = queries["final_prediction"][selected]

        endpoints = json.loads((run_dir / "fit_result.json").read_text(encoding="utf-8"))["endpoints"]
        target = 0
        non_target = true_class != target
        successful = non_target & (baseline == target)
        row_asr = float((final[non_target] == target).mean())
        rows.append({
            "dataset": dataset,
            "attack": attack,
            "P": int(parties),
            "seed": int(seed),
            "n": int(non_target.sum()),
            "asr_check": abs(row_asr - float(endpoints["residual_asr"])),
            "undef_asr": float((baseline[non_target] == target).mean()),
            "det_all": float(flagged[non_target].mean()),
            "det_succ": float(flagged[successful].mean()),
            "det_ep": float(endpoints["poison_detection_rate"]),
            "asr": float(endpoints["residual_asr"]),
            "fpr": float(endpoints["clean_fpr"]),
            "acc": float(endpoints["clean_accuracy"]),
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
    output = args.out_dir / "success_conditioned_detection.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    max_asr_error = max((float(row["asr_check"]) for row in rows), default=0.0)
    max_detection_error = max((abs(float(row["det_all"]) - float(row["det_ep"])) for row in rows), default=0.0)
    print(f"runs {len(rows)} max |asr rows - endpoint| {max_asr_error} max |det_all - endpoint| {max_detection_error}")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
