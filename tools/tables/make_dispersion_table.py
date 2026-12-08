"""Build the appendix mean and sample-SD table from run-level CSV inputs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


DATASET_NAMES = {"bm": "BM", "cifar10": "CIFAR-10", "cinic10": "CINIC-10", "imagenette": "Imagenette"}
ATTACK_NAMES = {"villian": "VILLAIN", "tifs": "He et al.", "badvfl": "BadVFL", "tecb": "TECB"}
MEASURES = ("asr", "nasr", "acc", "nacc", "det", "succ")


def _read_success(path: Path) -> dict[tuple[str, str, int, int], dict[str, float]]:
    values = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], row["attack"], int(row["P"]), int(row["seed"]))
            values[key] = {name: float(row[name]) * 100 for name in
                           ("asr", "acc", "det_all", "det_succ", "undef_asr", "fpr")}
    return values


def _read_ntl(path: Path) -> dict[tuple[str, str, int, int], tuple[float, float]]:
    values = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["ntl_plain_asr"]:
                key = (row["dataset"].lower(), row["attack"].lower(), int(row["parties"]), int(row["seed"]))
                values[key] = (float(row["ntl_plain_asr"]) * 100, float(row["ntl_plain_cda"]) * 100)
    return values


def _read_floor(path: Path) -> dict[tuple[str, str], float]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return {(row["dataset"], row["attack"]): float(row["false_target_undef"])
                for row in csv.DictReader(handle)}


def build_table(success_csv: Path, ntl_csv: Path, floor_csv: Path) -> tuple[str, dict[str, float]]:
    xdm = _read_success(success_csv)
    ntl = _read_ntl(ntl_csv)
    if set(ntl) != set(xdm):
        raise ValueError(f"NTL and XDM-DU keys differ: {len(ntl)} vs {len(xdm)}")
    floor = _read_floor(floor_csv)
    conditions = sorted({(key[0], key[1]) for key in xdm},
                        key=lambda item: (list(DATASET_NAMES).index(item[0]), list(ATTACK_NAMES).index(item[1])))
    overall: dict[str, list[float]] = defaultdict(list)
    lines = []
    previous_dataset = None
    for dataset, attack in conditions:
        parties = sorted({key[2] for key in xdm if key[:2] == (dataset, attack)})
        by_seed: dict[int, dict[str, list[float]]] = {
            seed: defaultdict(list) for seed in range(5)
        }
        for seed in range(5):
            for party_count in parties:
                x = xdm[(dataset, attack, party_count, seed)]
                y = ntl[(dataset, attack, party_count, seed)]
                by_seed[seed]["asr"].append(x["asr"])
                by_seed[seed]["acc"].append(x["acc"])
                by_seed[seed]["nasr"].append(y[0])
                by_seed[seed]["nacc"].append(y[1])
                by_seed[seed]["det"].append(x["det_all"])
                if x["det_succ"] == x["det_succ"]:
                    by_seed[seed]["succ"].append(x["det_succ"])
        cells = []
        for measure in MEASURES:
            mean, sd = np.asarray([np.mean(by_seed[seed][measure]) for seed in range(5)]).mean(), \
                np.asarray([np.mean(by_seed[seed][measure]) for seed in range(5)]).std(ddof=1)
            cells.append(f"{mean:.1f}$\\pm${sd:.1f}")
            overall[measure].append(float(mean))
        if previous_dataset is not None and previous_dataset != dataset:
            lines.append("\\midrule")
        display_dataset = DATASET_NAMES[dataset] if previous_dataset != dataset else ""
        lines.append(f"{display_dataset} & {ATTACK_NAMES[attack]} & {' & '.join(cells)} & {floor[(dataset, attack)]:.1f} \\\\")
        previous_dataset = dataset
    overall_means = {name: round(float(np.mean(values)), 2) for name, values in overall.items()}
    return "\n".join(lines) + "\n", overall_means


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--success-csv", type=Path, required=True,
                        help="Output of success_conditioned_detection.py")
    parser.add_argument("--ntl-csv", type=Path, required=True,
                        help="Per-run NTL observed analysis CSV")
    parser.add_argument("--floor-csv", type=Path, required=True,
                        help="Output of clean_false_target_rate.py")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    latex, overall = build_table(args.success_csv, args.ntl_csv, args.floor_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.out_dir / "table6_dispersion.tex"
    summary_path = args.out_dir / "table6_dispersion_overall.json"
    table_path.write_text(latex, encoding="ascii")
    summary_path.write_text(json.dumps(overall, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(latex, end="")
    print("% overall (mean of condition means):", overall)
    print(f"wrote {table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
