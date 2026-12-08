                                                                             
import argparse
import csv
import json
from pathlib import Path

SETTINGS = ("paper_setting", "honest_received", "received_cleaning")
METRICS = ("clean_accuracy", "residual_asr", "clean_fpr", "poison_detection_rate")


def load_rows(root, setting):
    rows = {}
    if root is None:
        return rows
    for path in Path(root).rglob("fit_result.json"):
        obj = json.loads(path.read_text(encoding="utf-8"))
        ep = obj.get("endpoints") or {}
        ds = str(obj.get("dataset", "")).upper()
        atk = str(obj.get("attack", "")).upper()
        parties = obj.get("parties")
        seed = obj.get("seed")
        if not ds or not atk or parties is None or seed is None:
            continue
        rows[(ds, atk, int(parties), int(seed))] = {m: ep.get(m) for m in METRICS}
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in SETTINGS:
        p.add_argument(f"--{name.replace('_', '-')}-root", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, required=True)
    a = p.parse_args()
    data = {name: load_rows(getattr(a, name), name) for name in SETTINGS}
    keys = sorted(set().union(*(set(x) for x in data.values())))
    fields = ["dataset", "attack", "parties", "seed", "paper_setting_label", "honest_received_label", "ashman_label"]
    for method in SETTINGS:
        for metric in METRICS:
            fields.append(f"{method}_{metric}")
    rows = []
    for key in keys:
        row = dict(zip(("dataset", "attack", "parties", "seed"), key))
        row.update({"paper_setting_label": "paper setting", "honest_received_label": "honest received",
                    "ashman_label": "received + cleaning"})
        for method in SETTINGS:
            for metric in METRICS:
                row[f"{method}_{metric}"] = data[method].get(key, {}).get(metric)
        rows.append(row)
    a.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with a.out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {a.out_csv}")


if __name__ == "__main__":
    main()
