"""Aggregate Table 9 in-training random-epoch collection results into CSV tables."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "xdm_du_hardening_result_v1"
CLEANING_ACTED_BRANCHES = frozenset({"B1", "B3_pass"})

ROW_ORDER = {
    "post_training": 0,
    "random_epoch": 1,
    "decoys_all": 2,
    "decoys_window": 3,
    "decoys_two": 4,
}

PER_RUN_FIELDS = [
    "dataset", "attack", "parties", "seed", "schedule", "decoy_rho", "row", "eval_name",
    "recorded_epoch", "decoy_count", "undefended_asr", "undefended_acc",
    "residual_asr", "clean_acc", "clean_fpr", "branch", "g3",
    "rows_removed", "cleaning_acted",
]

TABLE9_FIELDS = [
    "dataset", "attack", "parties", "row", "decoy_rho", "n_runs",
    "mean_undefended_asr", "mean_residual_asr", "mean_clean_acc", "mean_clean_fpr",
    "cleaning_acted_runs",
    "mean_hit_residual_asr", "mean_miss_residual_asr",
    "mean_hit_clean_fpr", "mean_miss_clean_fpr",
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


def _cleaning_acted(branch: Any) -> int:
    return 1 if str(branch) in CLEANING_ACTED_BRANCHES else 0


def summarize(results_root: Path, out_dir: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for path in sorted(results_root.rglob("result.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") == SCHEMA:
            records.append(payload)
    if not records:
        raise RuntimeError(f"no {SCHEMA} result.json files found under {results_root}")

    per_run_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        dataset = str(rec["dataset"]).upper()
        attack = str(rec["attack"]).upper()
        parties = int(rec["parties"])
        seed = int(rec["seed"])
        schedule = str(rec["schedule"])
        decoy_rho = 0.0 if schedule == "none" else float(rec.get("decoy_rho", 0.01))
        rho_suffix = "" if (schedule == "none" or abs(decoy_rho - 0.01) < 1e-12) else f"_rho{f'{decoy_rho:g}'.replace('.', 'p')}"
        decoy_count = len(rec.get("decoy_epochs") or [])
        win_len = len(rec.get("window_epochs") or []) or 10
        undef_asr = float(rec["stage1_undefended"]["undefended_asr_non_target"])
        undef_acc = float(rec["stage1_undefended"]["undefended_clean_acc"])
        evals = rec.get("evaluations") or {}

        def add_per_run(row_name: str, eval_name: str, ev: dict[str, Any]) -> None:
            per_run_rows.append({
                "dataset": dataset,
                "attack": attack,
                "parties": parties,
                "seed": seed,
                "schedule": schedule,
                "decoy_rho": decoy_rho,
                "row": row_name,
                "eval_name": eval_name,
                "recorded_epoch": ev.get("recorded_epoch"),
                "decoy_count": decoy_count,
                "undefended_asr": undef_asr,
                "undefended_acc": undef_acc,
                "residual_asr": float(ev["residual_asr"]),
                "clean_acc": float(ev["clean_accuracy"]),
                "clean_fpr": float(ev["clean_fpr"]),
                "branch": ev.get("branch"),
                "g3": ev.get("g3"),
                "rows_removed": int(ev.get("rows_removed", 0)),
                "cleaning_acted": _cleaning_acted(ev.get("branch")),
            })

        if schedule == "none":
            if "post_training" in evals:
                ev = evals["post_training"]
                add_per_run("post_training", "post_training", ev)
                grouped[(dataset, attack, parties, "post_training")].append({
                    "undefended_asr": undef_asr,
                    "residual_asr": float(ev["residual_asr"]),
                    "clean_acc": float(ev["clean_accuracy"]),
                    "clean_fpr": float(ev["clean_fpr"]),
                    "cleaning_acted": _cleaning_acted(ev.get("branch")),
                })
            if "random_epoch" in evals:
                ev = evals["random_epoch"]
                add_per_run("random_epoch", "random_epoch", ev)
                grouped[(dataset, attack, parties, "random_epoch")].append({
                    "undefended_asr": undef_asr,
                    "residual_asr": float(ev["residual_asr"]),
                    "clean_acc": float(ev["clean_accuracy"]),
                    "clean_fpr": float(ev["clean_fpr"]),
                    "cleaning_acted": _cleaning_acted(ev.get("branch")),
                })
        elif schedule in {"all", "window"}:
            row_name = ("decoys_all" if schedule == "all" else "decoys_window") + rho_suffix
            ev = evals["random_epoch"]
            add_per_run(row_name, "random_epoch", ev)
            grouped[(dataset, attack, parties, row_name)].append({
                "decoy_rho": decoy_rho,
                "undefended_asr": undef_asr,
                "residual_asr": float(ev["residual_asr"]),
                "clean_acc": float(ev["clean_accuracy"]),
                "clean_fpr": float(ev["clean_fpr"]),
                "cleaning_acted": _cleaning_acted(ev.get("branch")),
            })
        elif schedule == "two":
            row_name = "decoys_two" + rho_suffix
            ev_hit = evals["hit"]
            ev_miss = evals["miss"]
            add_per_run(row_name, "hit", ev_hit)
            add_per_run(row_name, "miss", ev_miss)
            p_hit = decoy_count / float(win_len)
            exp_asr = p_hit * float(ev_hit["residual_asr"]) + (1.0 - p_hit) * float(ev_miss["residual_asr"])
            exp_acc = p_hit * float(ev_hit["clean_accuracy"]) + (1.0 - p_hit) * float(ev_miss["clean_accuracy"])
            exp_fpr = p_hit * float(ev_hit["clean_fpr"]) + (1.0 - p_hit) * float(ev_miss["clean_fpr"])
            grouped[(dataset, attack, parties, row_name)].append({
                "decoy_rho": decoy_rho,
                "undefended_asr": undef_asr,
                "residual_asr": exp_asr,
                "clean_acc": exp_acc,
                "clean_fpr": exp_fpr,
                "cleaning_acted": None,
                "hit_residual_asr": float(ev_hit["residual_asr"]),
                "miss_residual_asr": float(ev_miss["residual_asr"]),
                "hit_clean_fpr": float(ev_hit["clean_fpr"]),
                "miss_clean_fpr": float(ev_miss["clean_fpr"]),
            })
        else:
            raise ValueError(f"unsupported schedule in result.json: {schedule}")

    table9_rows: list[dict[str, Any]] = []
    sorted_keys = sorted(
        grouped.keys(),
        key=lambda item: (item[0], item[1], item[2], ROW_ORDER.get(item[3], 50), item[3]),
    )
    for dataset, attack, parties, row_name in sorted_keys:
        items = grouped[(dataset, attack, parties, row_name)]
        acted_values = [x["cleaning_acted"] for x in items if x["cleaning_acted"] is not None]
        table9_rows.append({
            "dataset": dataset,
            "attack": attack,
            "parties": parties,
            "row": row_name,
            "decoy_rho": items[0].get("decoy_rho", 0.0),
            "n_runs": len(items),
            "mean_undefended_asr": _mean([x["undefended_asr"] for x in items]),
            "mean_residual_asr": _mean([x["residual_asr"] for x in items]),
            "mean_clean_acc": _mean([x["clean_acc"] for x in items]),
            "mean_clean_fpr": _mean([x["clean_fpr"] for x in items]),
            "cleaning_acted_runs": sum(acted_values) if acted_values else None,
            "mean_hit_residual_asr": _mean([x.get("hit_residual_asr") for x in items]),
            "mean_miss_residual_asr": _mean([x.get("miss_residual_asr") for x in items]),
            "mean_hit_clean_fpr": _mean([x.get("hit_clean_fpr") for x in items]),
            "mean_miss_clean_fpr": _mean([x.get("miss_clean_fpr") for x in items]),
        })

    _write_csv(out_dir / "hardening_per_run.csv", PER_RUN_FIELDS, per_run_rows)
    _write_csv(out_dir / "hardening_table9.csv", TABLE9_FIELDS, table9_rows)
    return {"per_run_rows": len(per_run_rows), "table9_rows": len(table9_rows)}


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
