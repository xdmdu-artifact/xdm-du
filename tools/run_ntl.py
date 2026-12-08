                                                                    

import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

import runpy


if __name__ == "__main__":
    sys.argv.extend(["--DM", "NTL_LMAE", "--protocol", "shared_base"])
    runpy.run_path(str(CODE / "train_new.py"), run_name="__main__")
