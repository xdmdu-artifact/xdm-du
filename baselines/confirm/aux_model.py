"""Active-party auxiliary model construction, training, and cache validation."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


class LocalAuxiliaryModel(nn.Module):
    def __init__(self, bottom: nn.Module, output_dim: int, num_classes: int):
        super().__init__()
        self.bottom = bottom
        self.classifier = nn.Linear(int(output_dim), int(num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.bottom(x)
        if isinstance(features, (tuple, list)):
            features = features[0]
        if features.ndim > 2:
            features = torch.flatten(features, start_dim=1)
        return self.classifier(features)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_content_sha256(features: Any, labels: Any, chunk_size: int = 2048) -> str:
    """Hash the ordered active-party feature slice and its labels in chunks."""
    x = torch.as_tensor(features).detach().cpu()
    y = torch.as_tensor(labels).detach().cpu().long().reshape(-1)
    if len(x) != len(y):
        raise ValueError("active-party features and labels do not align")
    digest = hashlib.sha256()
    digest.update(str(x.dtype).encode("ascii") + b"\0")
    digest.update(json.dumps(list(x.shape), separators=(",", ":")).encode("ascii") + b"\0")
    digest.update(str(y.dtype).encode("ascii") + b"\0")
    for start in range(0, len(x), max(1, int(chunk_size))):
        xb = x[start : start + chunk_size].contiguous()
        yb = y[start : start + chunk_size].contiguous()
        digest.update(xb.numpy().tobytes())
        digest.update(yb.numpy().tobytes())
    return digest.hexdigest()


def architecture_sha256(module: nn.Module) -> str:
    shape_rows = [
        (name, type(child).__module__ + "." + type(child).__qualname__)
        for name, child in module.named_modules()
    ]
    parameter_rows = [
        (name, list(parameter.shape), str(parameter.dtype))
        for name, parameter in module.named_parameters()
    ]
    payload = json.dumps(
        {"modules": shape_rows, "parameters": parameter_rows},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _reset_parameters(module: nn.Module) -> None:
    for child in module.modules():
        reset = getattr(child, "reset_parameters", None)
        if callable(reset):
            reset()


def make_auxiliary_model(
    active_bottom: nn.Module,
    sample_input: torch.Tensor,
    num_classes: int,
    *,
    seed: int,
    device: str | torch.device = "cpu",
) -> LocalAuxiliaryModel:
    device = torch.device(device)
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" and device.index is not None else []):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        bottom = deepcopy(active_bottom).to(device)
        _reset_parameters(bottom)
        bottom.eval()
        with torch.no_grad():
            output = bottom(torch.as_tensor(sample_input[:1], device=device))
        if isinstance(output, (tuple, list)):
            output = output[0]
        if output.ndim > 2:
            output = torch.flatten(output, start_dim=1)
        model = LocalAuxiliaryModel(bottom, int(output.shape[-1]), int(num_classes)).to(device)
    return model


def train_auxiliary_model(
    active_bottom: nn.Module,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    *,
    num_classes: int,
    seed: int,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    learning_rate: float = 0.02,
    epochs: int = 60,
) -> tuple[LocalAuxiliaryModel, float]:
    """Train Alg. 5 on the active party's raw local features and labels."""
    if len(train_features) != len(train_labels) or len(train_labels) == 0:
        raise ValueError("auxiliary training requires aligned non-empty data")
    if batch_size < 1 or epochs < 1 or learning_rate <= 0:
        raise ValueError("invalid auxiliary model training settings")
    device = torch.device(device)
    model = make_auxiliary_model(
        active_bottom, train_features, num_classes,
        seed=seed, device=device,
    )
    dataset = TensorDataset(
        torch.as_tensor(train_features).detach().cpu(),
        torch.as_tensor(train_labels).detach().cpu().long().reshape(-1),
    )
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=True, generator=generator)
    optimizer = torch.optim.SGD(model.parameters(), lr=float(learning_rate))
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" and device.index is not None else []):
        torch.manual_seed(int(seed) + 29)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed) + 29)
        for _ in range(int(epochs)):
            model.train()
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                optimizer.step()
    accuracy = evaluate_auxiliary_accuracy(model, test_features, test_labels, device=device)
    return model.eval(), accuracy


@torch.inference_mode()
def predict_auxiliary(
    model: nn.Module,
    features: torch.Tensor,
    *,
    device: str | torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    device = torch.device(device)
    model.eval()
    predictions: list[torch.Tensor] = []
    for start in range(0, len(features), max(1, int(batch_size))):
        logits = model(torch.as_tensor(features[start : start + batch_size], device=device))
        predictions.append(logits.argmax(dim=-1).detach().cpu())
    return torch.cat(predictions) if predictions else torch.empty(0, dtype=torch.long)


def evaluate_auxiliary_accuracy(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    device: str | torch.device,
    batch_size: int = 512,
) -> float:
    y = torch.as_tensor(labels).detach().cpu().long().reshape(-1)
    predictions = predict_auxiliary(model, features, device=device, batch_size=batch_size)
    if len(y) != len(predictions) or len(y) == 0:
        raise ValueError("auxiliary accuracy requires aligned non-empty evaluation data")
    return float((predictions == y).float().mean().item())


def get_or_train_cached_auxiliary(
    cache_dir: str | Path,
    *,
    dataset: str,
    seed: int,
    cell_id: str,
    active_party: int,
    active_bottom: nn.Module,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    device: str | torch.device,
    batch_size: int = 64,
    learning_rate: float = 0.02,
    epochs: int = 60,
) -> tuple[LocalAuxiliaryModel, float, dict[str, Any]]:
    """Load/train the (dataset, seed) model and attest feature identity by cell."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset.lower()}_seed{int(seed)}"
    model_path = cache_dir / f"{stem}.pt"
    manifest_path = cache_dir / f"{stem}.json"
    feature_sha = tensor_content_sha256(train_features, train_labels)
    arch_sha = architecture_sha256(active_bottom)
    feature_shape = list(torch.as_tensor(train_features).shape)
    manifest: dict[str, Any]

    if model_path.exists() != manifest_path.exists():
        raise RuntimeError(f"incomplete auxiliary cache pair for {dataset} seed {seed}")
    cache_hit = model_path.is_file()
    if cache_hit:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks = {
            "dataset": dataset,
            "seed": int(seed),
            "active_party": int(active_party),
            "active_feature_sha256": feature_sha,
            "active_bottom_architecture_sha256": arch_sha,
            "num_classes": int(num_classes),
            "active_feature_shape": feature_shape,
        }
        mismatches = [key for key, expected in checks.items() if manifest.get(key) != expected]
        if mismatches:
            raise ValueError(
                "cached active-party feature/model identity mismatch: " + ", ".join(mismatches)
            )
        if sha256_file(model_path) != manifest.get("model_sha256"):
            raise ValueError("auxiliary model cache SHA-256 mismatch")
        model = make_auxiliary_model(
            active_bottom, train_features, num_classes,
            seed=seed, device=device,
        )
        bundle = torch.load(model_path, map_location=device, weights_only=False)
        if bundle.get("schema") != "confirm_aux_model_v1":
            raise ValueError("unsupported auxiliary model cache schema")
        model.load_state_dict(bundle["state_dict"], strict=True)
        accuracy = evaluate_auxiliary_accuracy(model, test_features, test_labels, device=device)
    else:
        model, accuracy = train_auxiliary_model(
            active_bottom, train_features, train_labels, test_features, test_labels,
            num_classes=num_classes, seed=seed, device=device,
            batch_size=batch_size, learning_rate=learning_rate, epochs=epochs,
        )
        bundle = {
            "schema": "confirm_aux_model_v1",
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        }
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(prefix=f".{stem}.", suffix=".tmp", dir=cache_dir, delete=False) as handle:
                temp_name = handle.name
            torch.save(bundle, temp_name)
            os.replace(temp_name, model_path)
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
        manifest = {
            "schema": "confirm_aux_cache_v1",
            "dataset": dataset,
            "seed": int(seed),
            "active_party": int(active_party),
            "active_feature_sha256": feature_sha,
            "active_feature_source": "data.get_data training tensors split with the native model adapter",
            "active_feature_shape": feature_shape,
            "active_feature_dtype": str(torch.as_tensor(train_features).dtype),
            "active_bottom_architecture_sha256": arch_sha,
            "num_classes": int(num_classes),
            "training": {
                "batch_size": int(batch_size), "learning_rate": float(learning_rate),
                "epochs": int(epochs), "optimizer": "SGD", "seed": int(seed),
            },
            "model_sha256": sha256_file(model_path),
            "verified_cells": [],
        }

    verified = manifest.setdefault("verified_cells", [])
    previous = next((row for row in verified if row.get("cell_id") == cell_id), None)
    if previous and previous.get("active_feature_sha256") != feature_sha:
        raise ValueError(f"active-party feature slice changed for repeated cell {cell_id}")
    if not previous:
        verified.append({"cell_id": cell_id, "active_feature_sha256": feature_sha})
    # Every additional attack cell must match the original feature slice exactly.
    if any(row.get("active_feature_sha256") != feature_sha for row in verified):
        raise ValueError("same dataset/seed attacks do not share an identical active-party feature slice")
    manifest["model_sha256"] = sha256_file(model_path)
    tmp_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return model.eval(), accuracy, {
        "cache_hit": cache_hit,
        "model_path": str(model_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "model_sha256": manifest["model_sha256"],
        "active_feature_sha256": feature_sha,
        "active_bottom_architecture_sha256": arch_sha,
        "verified_cells": [row["cell_id"] for row in verified],
    }

