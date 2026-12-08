                                                                              
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

TRAIN = r'''import json, runpy, sys, torch
from pathlib import Path
sys.dont_write_bytecode = True
script = Path(sys.argv[1]).resolve()
loss_path = Path(sys.argv[2]).resolve()
train_args = sys.argv[3:]
losses = []
original_backward = torch.Tensor.backward

def record_backward(self, *args, **kwargs):
    if self.numel() == 1:
        losses.append(float(self.detach().cpu()))
    return original_backward(self, *args, **kwargs)

torch.Tensor.backward = record_backward
sys.path.insert(0, str(script.parent))
import eval
eval.eval_poisoned_train = lambda *args, **kwargs: None
sys.argv = [str(script), *train_args]
try:
    runpy.run_path(str(script), run_name="__main__")
except SystemExit as exc:
    if exc.code not in (None, 0):
        raise
loss_path.write_text(json.dumps(losses, separators=(",", ":")) + "\n", encoding="utf-8")
'''


def run(root: Path, entry: Path, out: Path, data_root: Path):
    out.mkdir(parents=True, exist_ok=True)
    losses = out / "losses.json"
    args = [
        "--D", "BM", "--P", "2", "--epochs", "2", "--batch_size", "500",
        "--seed", "0", "--lr_main", "0.001", "--DM", "NONE", "--AM", "VILLIAN",
        "--AN", "1", "--AL", "C", "--label", "0", "--poison_ratio", "0.03",
        "--bottomModel_output_dim", "50", "--top_model_arch", "ubd_bn",
        "--bm_alloc", "active_gets_dur", "--protocol", "shared_base",
        "--output_root", str(out / "outputs"), "--checkpoint_root", str(out / "checkpoints"),
    ]
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update({"VFL_DATA_ROOT": str(data_root), "VFL_DATALOADER_WORKERS": "0",
                "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "MPLBACKEND": "Agg"})
    command = [sys.executable, "-c", TRAIN, str(entry), str(losses), *args]
    subprocess.run(command, cwd=root, env=env, check=True)
    manifests = list((out / "outputs").rglob("run_manifest.json"))
    if len(manifests) != 1:
        raise RuntimeError(f"expected one run manifest under {out / 'outputs'}, got {len(manifests)}")
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    checkpoint = Path(manifest["checkpoint_path"])
    if not checkpoint.is_file():
        checkpoint = next((out / "checkpoints").rglob("*.pt"), None)
    if checkpoint is None:
        raise RuntimeError(f"no checkpoint found under {out / 'checkpoints'}")
    return json.loads(losses.read_text()), checkpoint


def tensor_state(path):
    import torch
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "model_state", "state_dict"):
        if isinstance(bundle, dict) and isinstance(bundle.get(key), dict):
            return bundle[key]
    if isinstance(bundle, dict):
        for value in bundle.values():
            if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
                return value
    raise RuntimeError(f"could not find model tensors in {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original-root", type=Path, required=True)
    p.add_argument("--artifact-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    a = p.parse_args()
    orig_loss, orig_ckpt = run(a.original_root.resolve(), a.original_root.resolve() / "code" / "train_new.py",
                               a.work_dir.resolve() / "original", a.data_root.resolve())
    art_loss, art_ckpt = run(a.artifact_root.resolve(), a.artifact_root.resolve() / "code" / "main.py",
                             a.work_dir.resolve() / "artifact", a.data_root.resolve())
    if orig_loss != art_loss:
        raise SystemExit("training losses differ")
    x, y = tensor_state(orig_ckpt), tensor_state(art_ckpt)
    if set(x) != set(y):
        raise SystemExit("model tensor keys differ")
    import torch
    for key in x:
        if not torch.equal(x[key], y[key]):
            raise SystemExit(f"model tensor differs: {key}")
    print(f"PASS: {len(orig_loss)} scalar losses and {len(x)} tensors match bitwise")


if __name__ == "__main__":
    main()
