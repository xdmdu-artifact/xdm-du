                                                                             
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

RUNNER = r'''import json, os, runpy, sys
from pathlib import Path
sys.dont_write_bytecode = True
root = Path(sys.argv[1]).resolve()
removed_path = Path(sys.argv[2]).resolve()
sys.path[:0] = [str(root / "code"), str(root)]
import train_new_v2
tn = train_new_v2.load_patched_train_new()
original = tn.purity_gated_removal_masks

def capture(*args, **kwargs):
    result = original(*args, **kwargs)
    masks = result[0]
    payload = {str(int(cls)): np.flatnonzero(np.asarray(mask, dtype=bool)).astype(int).tolist()
               for cls, mask in masks.items()}
    removed_path.parent.mkdir(parents=True, exist_ok=True)
    removed_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return result

import numpy as np
tn.purity_gated_removal_masks = capture
sys.argv = [str(root / "tools" / "fit_shared_base_v2.py"), *sys.argv[3:]]
runpy.run_module("tools.fit_shared_base_v2", run_name="__main__")
'''


def run_one(root: Path, label: str, args, work: Path, data_root: Path):
    out = work / label
    out.mkdir(parents=True, exist_ok=True)
    dump_dir = out / "queries" / "per_query.npz"
    dump = dump_dir / "per_query.npz"
    result = out / "fit_result.json"
    removed = out / "removed_reference_rows.json"
    cli = [
        "--source-manifest", str(args.source_manifest),
        "--base-checkpoint", str(args.base_checkpoint),
        "--output-dir", str(out / "fit"),
        "--checkpoint-root", str(out / "checkpoints"),
        "--badvfl-eval-cache-root", str(out / "cache"),
        "--result-json", str(result),
        "--run-timestamp", f"equivalence-{args.case_id}",
        "--device", args.device,
        "--shap-reference-source", "received",
        "--reference-cleaning", "purity_gated_top_d",
        "--reference-calibration", "purity_excluded",
        "--data-root", str(data_root),
        "--per-query-dump", str(dump_dir),
    ]
    cmd = [sys.executable, "-c", RUNNER, str(root), str(removed), *cli]
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["VFL_DATA_ROOT"] = str(data_root)
    env["VFL_DATALOADER_WORKERS"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    subprocess.run(cmd, cwd=root, env=env, check=True)
    return result, dump, removed


_OUTPUT_LOCATION_KEYS = {
    "npz", "summary", "threshold_summary", "output", "output_path", "output_dir",
    "checkpoint_path", "artifact_dir", "work_dir",
}
_METHOD_FILENAME = re.compile(
    r"(?i)(?<![a-z0-9])(?:repair|xdm[_-]du|vflip|ntl)(?![a-z0-9])"
)


def _normalize_filename(value: str) -> str:
    name = Path(value).name
    return _METHOD_FILENAME.sub("METHOD", name)


def _summary_for_comparison(value):
    """Drop output locations and normalize method-specific artifact filenames."""
    if isinstance(value, dict):
        normalized = {}
        for key, item in value.items():
            key_text = str(key)
            key_lower = key_text.lower()
            if (key_lower in _OUTPUT_LOCATION_KEYS
                    or key_lower.endswith(("_path", "_dir", "_root", "_file"))):
                continue
            normalized_key = _normalize_filename(key_text) if Path(key_text).suffix else key_text
            normalized[normalized_key] = _summary_for_comparison(item)
        return normalized
    if isinstance(value, list):
        return [_summary_for_comparison(item) for item in value]
    if isinstance(value, str) and (
            "/" in value or "\\" in value
            or Path(value).suffix.lower() in {".json", ".npz", ".pt", ".pth", ".csv", ".npy"}):
        return _normalize_filename(value)
    return value


_TIMING_KEY = re.compile(r"(?i)tim(e|ing)|_s$|_ms$|seconds|elapsed|wall|per_sample|throughput|duration|timestamp")


def _numeric_leaves(value, prefix=""):
    """Flatten a JSON value to {path: number} for numeric and boolean leaves, skipping timings."""
    out = {}
    if isinstance(value, dict):
        for key, item in value.items():
            out.update(_numeric_leaves(item, f"{prefix}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            out.update(_numeric_leaves(item, f"{prefix}[{index}]"))
    elif isinstance(value, (bool, int, float)) and not _TIMING_KEY.search(prefix.rsplit(".", 1)[-1]):
        out[prefix] = "nan" if isinstance(value, float) and value != value else value
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    original = run_one(args.original_root.resolve(), "original", args, work, args.data_root.resolve())
    artifact = run_one(args.artifact_root.resolve(), "artifact", args, work, args.data_root.resolve())
    orig_result, orig_dump, orig_removed = original
    art_result, art_dump, art_removed = artifact
    with np.load(orig_dump, allow_pickle=False) as a, np.load(art_dump, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise SystemExit(f"query fields differ: {set(a.files) ^ set(b.files)}")
        for key in a.files:
            if not np.array_equal(a[key], b[key]):
                raise SystemExit(f"per-query output mismatch: {key}")
    old = json.loads(orig_result.read_text(encoding="utf-8"))
    new = json.loads(art_result.read_text(encoding="utf-8"))
    # Compare every numeric and boolean value of the fit summary; strings differ only in
    # output locations and in the method label, and timings differ between any two runs.
    fa, fb = _numeric_leaves(old), _numeric_leaves(new)
    if fa != fb:
        diff = sorted(set(fa.items()) ^ set(fb.items()))[:5]
        raise SystemExit(f"fit result numeric values differ: {diff}")
    for key in ("clean_fpr", "clean_accuracy", "poison_detection_rate", "residual_asr"):
        if old["endpoints"].get(key) != new["endpoints"].get(key):
            raise SystemExit(f"endpoint mismatch: {key}")
    if json.loads(orig_removed.read_text()) != json.loads(art_removed.read_text()):
        raise SystemExit("removed reference row indices differ")
    if old.get("v2_diagnostics") != new.get("v2_diagnostics"):
        raise SystemExit("reference cleaning diagnostics differ")
    print("PASS: predictions, flags, ASR, ACC, FPR, and removed reference rows are identical")


if __name__ == "__main__":
    main()
