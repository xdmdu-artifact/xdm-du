                                                                     
from __future__ import annotations

import re
import sys
from pathlib import Path

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
ABS_PATH = re.compile(r"(?<![A-Za-z0-9:/])" + r"/" + r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]*")
IPV4 = re.compile(r"(?<![0-9])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9])")
EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
HOST_SUFFIX = re.compile(r"(?<![0-9])\.(?:12|14)\b")
TOKEN_PG = re.compile(r"(?i)\bpg\b")
NON_ASCII = re.compile(r"[^\x00-\x7f]")
ASCII_ONLY_SUFFIXES = {".py", ".sh", ".json", ".yml", ".yaml", ".csv", ".md"}
BLOCKED = tuple(
    part.lower()
    for part in (
        "tsu" + "basa", "sen" + "ior", "/" + "data2", "/" + "home",
        "lab" + "12", "jim" + "my", "N" + "ICT", "N" + "DSS",
        "C" + "VPR", "SHAP" + "_MAE_" + "C" + "VPR",
        "shap" + "_mae_mask", "offline_" + "shap" + "mae", "shap" + "mae",
        "SHAP" + "_MAE", "SHAP" + "(MAE)", "SHAP" + "(MAE_D)",
        "SHAP" + "_pred", "SHAP" + "_pred_c", "cum_SHAP" + "_acc",
        "cum_SHAP" + "_mask_label_equal_target_count",
    )
)


def files_under(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and ".git" not in path.parts:
            yield path


def scan(root: Path):
    failures = []
    for path in files_under(root):
        try:
            data = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            failures.append((path, "non-UTF-8 file"))
            continue
        checks = (
            (CJK, "CJK text"), (ABS_PATH, "absolute path"), (IPV4, "IP address"),
            (EMAIL, "email address"), (HOST_SUFFIX, "blocked host suffix"),
            (TOKEN_PG, "blocked user token"),
        )
        if path.suffix.lower() in ASCII_ONLY_SUFFIXES:
            match = NON_ASCII.search(data)
            if match:
                line = data.count(chr(10), 0, match.start()) + 1
                failures.append((path, f"non-ASCII character: line {line}"))
        lower = data.lower()
        for pattern, label in checks:
            match = pattern.search(data)
            if match:
                failures.append((path, f"{label}: line {data.count(chr(10), 0, match.start()) + 1}"))
        for term in BLOCKED:
            if term in lower:
                failures.append((path, f"blocked string: line {lower.count(chr(10), 0, lower.index(term)) + 1}"))
    return failures


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    failures = scan(root)
    if failures:
        for path, issue in failures:
            print(f"FAIL {path.relative_to(root)}: {issue}")
        return 1
    print(f"PASS: scanned {sum(1 for _ in files_under(root))} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
