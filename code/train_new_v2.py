import importlib
import runpy
from pathlib import Path


def load_patched_train_new():
    return importlib.import_module("train_new")


def main():
    path = Path(__file__).with_name("train_new.py")
    return runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
