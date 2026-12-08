"""Configure deterministic CPU thread count for FILTER evaluation metadata."""
from __future__ import annotations

import os


def profile_from_env(torch_module):
    threads = int(os.environ.get("OMP_NUM_THREADS", "2"))
    if not 1 <= threads <= 16:
        raise ValueError("OMP_NUM_THREADS must be in 1..16")
    torch_module.set_num_threads(threads)
    env = {
        name: os.environ.get(name)
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    }
    return {
        "profile": {"threads": threads},
        "thread_env": env,
        "torch_num_threads": torch_module.get_num_threads(),
        "torch_num_interop_threads": torch_module.get_num_interop_threads(),
    }
