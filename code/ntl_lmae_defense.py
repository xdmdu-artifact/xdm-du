import math
from contextlib import contextmanager
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def _getattr(args, name: str, default):
    return getattr(args, name, default) if args is not None else default


def _as_device(args, fallback: torch.device) -> torch.device:
    device = _getattr(args, "device", fallback)
    return torch.device(device)


def _compatible_heads(hidden_dim: int, requested_heads: int) -> int:
    requested_heads = max(1, int(requested_heads))
    if hidden_dim % requested_heads == 0:
        return requested_heads
    for h in range(min(requested_heads, hidden_dim), 0, -1):
        if hidden_dim % h == 0:
            return h
    return 1


@contextmanager
def _cuda_math_sdp_only():
                                                                                  
    cuda_backend = getattr(torch.backends, "cuda", None)
    if cuda_backend is None or not torch.cuda.is_available():
        yield
        return

    get_flash = getattr(cuda_backend, "flash_sdp_enabled", None)
    get_mem = getattr(cuda_backend, "mem_efficient_sdp_enabled", None)
    get_math = getattr(cuda_backend, "math_sdp_enabled", None)
    set_flash = getattr(cuda_backend, "enable_flash_sdp", None)
    set_mem = getattr(cuda_backend, "enable_mem_efficient_sdp", None)
    set_math = getattr(cuda_backend, "enable_math_sdp", None)
    if not (callable(set_flash) and callable(set_mem) and callable(set_math)):
        yield
        return

    old_flash = bool(get_flash()) if callable(get_flash) else True
    old_mem = bool(get_mem()) if callable(get_mem) else True
    old_math = bool(get_math()) if callable(get_math) else True
    try:
        set_flash(False)
        set_mem(False)
        set_math(True)
        yield
    finally:
        set_flash(old_flash)
        set_mem(old_mem)
        set_math(old_math)


class NTLLMAEDefense(nn.Module):
                                                                                

                                                                                 
                                                                           
                                                                               
                                                                                 
               
       

    def __init__(self, args, active_party: Optional[int] = None):
        super().__init__()
        self.args = args
        self.P = int(_getattr(args, "P", 2))
        self.block_dim = int(_getattr(args, "bottomModel_output_dim", 50))
        self.active_party = int(active_party if active_party is not None else _getattr(args, "active_party", 0))
        self.active_party_or_not = bool(_getattr(args, "act", True))
        if self.active_party_or_not and 0 <= self.active_party < self.P:
            self.candidate_parties = [p for p in range(self.P) if p != self.active_party]
        else:
            self.candidate_parties = list(range(self.P))

        hidden_dim = int(_getattr(args, "ntl_hidden_dim", 0) or max(64, self.block_dim))
        requested_heads = int(_getattr(args, "ntl_heads", 4))
        heads = _compatible_heads(hidden_dim, requested_heads)
        num_layers = int(_getattr(args, "ntl_transformer_layers", 2))
        dropout = float(_getattr(args, "ntl_dropout", 0.1))

        self.hidden_dim = hidden_dim
        self.num_heads = heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.threshold_quantile = float(_getattr(args, "ntl_threshold_quantile", 0.95))
        self.inference_score = str(_getattr(args, "ntl_inference_score", "re")).lower()
        self.threshold_fit = str(_getattr(args, "ntl_threshold_fit", "gamma")).lower()
        self.eps = float(_getattr(args, "ntl_eps", 1e-8))

        self.input_proj = nn.Linear(self.block_dim + 1, hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.P, hidden_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=max(hidden_dim * 4, hidden_dim),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.block_dim),
        )

        self.register_buffer("threshold", torch.tensor(float("inf")))
        self.register_buffer("party_thresholds", torch.full((self.P,), float("inf")))
        self.training_history: List[float] = []
        self.calibration: Dict[str, object] = {}
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        final = self.decoder[-1]
        if isinstance(final, nn.Linear):
            nn.init.xavier_uniform_(final.weight)
            nn.init.zeros_(final.bias)

    def _blocks(self, vec: torch.Tensor) -> torch.Tensor:
        if vec.dim() != 2:
            raise ValueError(f"NTL-LMAE expects a 2D concat embedding, got shape {tuple(vec.shape)}")
        expected = self.P * self.block_dim
        if vec.size(1) != expected:
            raise ValueError(
                f"NTL-LMAE expected embedding dim {expected} (=P*d), got {vec.size(1)}"
            )
        return vec.view(vec.size(0), self.P, self.block_dim)

    def _party_tensor(self, parties: Optional[Sequence[int]] = None) -> List[int]:
        if parties is None:
            parties = self.candidate_parties
        return [int(p) for p in parties]

    def reconstruct_party(self, vec: torch.Tensor, party: int) -> torch.Tensor:
        party = int(party)
        blocks = self._blocks(vec)
        masked = blocks.clone()
        masked[:, party, :] = 0.0
        indicator = torch.zeros(
            masked.size(0),
            self.P,
            1,
            dtype=masked.dtype,
            device=masked.device,
        )
        indicator[:, party, 0] = 1.0
        tokens = torch.cat([masked, indicator], dim=2)
        h = self.input_proj(tokens) + self.pos_embed.to(tokens.device, tokens.dtype)
        with _cuda_math_sdp_only():
            h = self.encoder(h)
        return self.decoder(h[:, party, :])

    def forward(self, vec: torch.Tensor, party: int) -> torch.Tensor:
        return self.reconstruct_party(vec, party)

    def normalized_reconstruction_error(self, vec: torch.Tensor, party: int) -> torch.Tensor:
        true_block = self._blocks(vec)[:, int(party), :]
        recon = self.reconstruct_party(vec, party)
        numerator = torch.sum((recon - true_block) ** 2, dim=1)
        denominator = torch.sum(true_block ** 2, dim=1).clamp_min(self.eps)
        return numerator / denominator

    def raw_reconstruction_error(self, vec: torch.Tensor, party: int) -> torch.Tensor:
        true_block = self._blocks(vec)[:, int(party), :]
        recon = self.reconstruct_party(vec, party)
        return torch.sum((recon - true_block) ** 2, dim=1)

    def inference_reconstruction_error(self, vec: torch.Tensor, party: int) -> torch.Tensor:
        if self.inference_score == "nre":
            return self.normalized_reconstruction_error(vec, party)
        return self.raw_reconstruction_error(vec, party)

    def reconstruction_errors(
        self,
        vec: torch.Tensor,
        parties: Optional[Sequence[int]] = None,
        batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        parties = self._party_tensor(parties)
        if len(parties) == 0:
            return vec.new_zeros((vec.size(0), 0))

        if batch_size is None or vec.size(0) <= batch_size:
            return torch.stack(
                [self.inference_reconstruction_error(vec, party) for party in parties],
                dim=1,
            )

        chunks = []
        for start in range(0, vec.size(0), batch_size):
            chunks.append(self.reconstruction_errors(vec[start:start + batch_size], parties, None))
        return torch.cat(chunks, dim=0)

    def _sampled_training_loss(self, vec: torch.Tensor) -> torch.Tensor:
        parties = self.candidate_parties
        if len(parties) == 0:
            raise ValueError("NTL-LMAE needs at least one passive party to train.")
        sampled = torch.randint(0, len(parties), (vec.size(0),), device=vec.device)
        losses = []
        for local_idx, party in enumerate(parties):
            mask = sampled == local_idx
            if not mask.any():
                continue
            losses.append(self.normalized_reconstruction_error(vec[mask], party))
        if len(losses) == 0:
            return vec.new_tensor(0.0)
        return torch.cat(losses, dim=0).mean()

    def fit(self, H_train: torch.Tensor, args=None) -> "NTLLMAEDefense":
        args = args or self.args
        if H_train is None or H_train.numel() == 0:
            raise ValueError("NTL-LMAE fit requires non-empty training embeddings.")

        device = _as_device(args, next(self.parameters()).device)
        self.to(device)
        train_tensor = H_train.detach().float().cpu()
        batch_size = int(_getattr(args, "ntl_batch_size", 0) or _getattr(args, "batch_size", 128) or 128)
        epochs = _getattr(args, "ntl_epochs", None)
        if epochs is None:
            epochs = _getattr(args, "mae_epochs", None)
        if epochs is None:
            epochs = 50 if str(_getattr(args, "D", "")).lower() == "imagenette" else 20
        epochs = int(epochs)
        lr = float(_getattr(args, "ntl_lr", 1e-3))
        weight_decay = float(_getattr(args, "ntl_weight_decay", 1e-4))

        loader = DataLoader(
            TensorDataset(train_tensor),
            batch_size=max(1, batch_size),
            shuffle=True,
            drop_last=False,
        )
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

        self.training_history = []
        self.train()
        for epoch in range(epochs):
            total = 0.0
            count = 0
            for (batch,) in loader:
                batch = batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with _cuda_math_sdp_only():
                    loss = self._sampled_training_loss(batch)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
                optimizer.step()
                total += float(loss.detach().cpu()) * batch.size(0)
                count += batch.size(0)
            epoch_loss = total / max(count, 1)
            self.training_history.append(epoch_loss)
            print(f"[NTL-LMAE Offline] Epoch {epoch + 1}/{epochs}: nre_loss = {epoch_loss:.6f}")

        self.calibrate_threshold(train_tensor, args=args)
        self.eval()
        return self

    def parallel_train_step(self, vec: torch.Tensor, optimizer: torch.optim.Optimizer) -> float:
                                                                                   
        if vec is None or vec.numel() == 0:
            return 0.0
        self.train()
        batch = vec.detach().float().to(next(self.parameters()).device)
        optimizer.zero_grad(set_to_none=True)
        with _cuda_math_sdp_only():
            loss = self._sampled_training_loss(batch)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
        optimizer.step()
        return float(loss.detach().cpu())

    @torch.no_grad()
    def calibrate_threshold(self, H_train: torch.Tensor, args=None) -> None:
        args = args or self.args
        device = _as_device(args, next(self.parameters()).device)
        self.to(device)
        device = next(self.parameters()).device
        batch_size = int(_getattr(args, "ntl_batch_size", 0) or _getattr(args, "batch_size", 128) or 128)
        q = min(max(float(_getattr(args, "ntl_threshold_quantile", self.threshold_quantile)), 0.0), 1.0)
        self.threshold_quantile = q
        self.eval()

        all_errors = []
        party_errors: Dict[int, List[torch.Tensor]] = {p: [] for p in self.candidate_parties}
        train_tensor = H_train.detach().float().cpu()
        for start in range(0, train_tensor.size(0), max(1, batch_size)):
            batch = train_tensor[start:start + max(1, batch_size)].to(device=device, non_blocking=True)
            errors = self.reconstruction_errors(batch, self.candidate_parties)
            all_errors.append(errors.detach().cpu().reshape(-1))
            for col, party in enumerate(self.candidate_parties):
                party_errors[party].append(errors[:, col].detach().cpu())

        flat = torch.cat(all_errors, dim=0) if all_errors else torch.tensor([float("inf")])
        threshold, threshold_fit_used, threshold_fit_params = self._fit_threshold(flat, q)
        self.threshold.copy_(threshold.to(self.threshold.device))

        party_thresholds = torch.full((self.P,), float("inf"))
        for party, values in party_errors.items():
            if values:
                party_thresholds[party], _, _ = self._fit_threshold(torch.cat(values, dim=0), q)
        self.party_thresholds.copy_(party_thresholds.to(self.party_thresholds.device))
        self.calibration = {
            "threshold": float(threshold.item()),
            "threshold_quantile": q,
            "inference_score": self.inference_score,
            "threshold_fit": threshold_fit_used,
            "threshold_fit_params": threshold_fit_params,
            "candidate_parties": list(self.candidate_parties),
            "num_error_values": int(flat.numel()),
            "party_thresholds": {
                int(p): float(party_thresholds[p].item())
                for p in self.candidate_parties
            },
        }
        print(
            "[NTL-LMAE] calibrated threshold "
            f"score={self.inference_score}, fit={threshold_fit_used}, "
            f"q={q:.3f}, threshold={float(threshold.item()):.6f}, "
            f"values={int(flat.numel())}"
        )

    def _fit_threshold(self, errors: torch.Tensor, q: float) -> Tuple[torch.Tensor, str, Dict[str, float]]:
        finite = errors.detach().float()
        finite = finite[torch.isfinite(finite)]
        if finite.numel() == 0:
            return torch.tensor(float("inf")), "empty", {}
        if self.threshold_fit == "gamma":
            try:
                from scipy.stats import gamma as scipy_gamma

                arr = finite.clamp_min(self.eps).cpu().numpy()
                shape, loc, scale = scipy_gamma.fit(arr, floc=0.0)
                value = float(scipy_gamma.ppf(float(q), shape, loc=loc, scale=scale))
                if math.isfinite(value):
                    return (
                        torch.tensor(value, dtype=finite.dtype),
                        "gamma",
                        {"shape": float(shape), "loc": float(loc), "scale": float(scale)},
                    )
            except Exception as exc:
                print(f"[NTL-LMAE][Warn] gamma threshold fit failed; using empirical quantile. reason={exc}")
        return torch.quantile(finite, float(q)), "empirical", {}

    @torch.no_grad()
    def repair_by_parties(
        self,
        vec: torch.Tensor,
        flagged_parties: torch.Tensor,
        confirmed_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        repaired = vec.clone()
        if confirmed_mask is None:
            confirmed_mask = torch.ones(vec.size(0), dtype=torch.bool, device=vec.device)
        blocks = repaired.view(repaired.size(0), self.P, self.block_dim)
        for party in self.candidate_parties:
            mask = (flagged_parties == party) & confirmed_mask
            if not mask.any():
                continue
            recon = self.reconstruct_party(vec[mask], party)
            blocks[mask, party, :] = recon
        return repaired

    @torch.no_grad()
    def predict_logits(self, top_model: nn.Module, vec: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        self.eval()
        base_logits = top_model(vec)
        base_pred = base_logits.argmax(dim=1)
        parties = self.candidate_parties
        if len(parties) == 0:
            return base_logits, {
                "confirmed_mask": torch.zeros(vec.size(0), dtype=torch.bool, device=vec.device),
                "flagged_parties": torch.full((vec.size(0),), -1, dtype=torch.long, device=vec.device),
                "max_errors": torch.zeros(vec.size(0), dtype=vec.dtype, device=vec.device),
            }

        errors = self.reconstruction_errors(vec, parties)
        max_errors, max_cols = errors.max(dim=1)
        party_tensor = torch.tensor(parties, dtype=torch.long, device=vec.device)
        flagged_parties = party_tensor[max_cols]

        candidate_logits = []
        candidate_preds = []
        for party in parties:
            party_flags = torch.full((vec.size(0),), party, dtype=torch.long, device=vec.device)
            repaired_vec = self.repair_by_parties(vec, party_flags)
            logits = top_model(repaired_vec)
            candidate_logits.append(logits)
            candidate_preds.append(logits.argmax(dim=1))

        preds_by_party = torch.stack(candidate_preds, dim=1)
        candidate_changed = preds_by_party.gather(1, max_cols.view(-1, 1)).squeeze(1) != base_pred
        if len(parties) > 1:
            other_same = []
            for col in range(len(parties)):
                other_same.append(
                    torch.where(
                        max_cols == col,
                        torch.ones_like(candidate_changed),
                        preds_by_party[:, col] == base_pred,
                    )
                )
            other_same_mask = torch.stack(other_same, dim=1).all(dim=1)
        else:
            other_same_mask = torch.ones_like(candidate_changed)

        threshold = self.threshold.to(vec.device, vec.dtype)
        confirmed = (max_errors > threshold) & candidate_changed & other_same_mask
        final_logits = base_logits.clone()
        for col, _party in enumerate(parties):
            mask = (max_cols == col) & confirmed
            if mask.any():
                final_logits[mask] = candidate_logits[col][mask]

        info = {
            "confirmed_mask": confirmed,
            "flagged_parties": flagged_parties,
            "max_errors": max_errors,
            "errors": errors,
            "base_pred": base_pred,
            "repaired_pred": final_logits.argmax(dim=1),
        }
        return final_logits, info

    def state_dict_payload(self) -> Dict[str, object]:
        return {
            "class_name": type(self).__name__,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "attrs": {
                "P": self.P,
                "block_dim": self.block_dim,
                "active_party": self.active_party,
                "active_party_or_not": self.active_party_or_not,
                "candidate_parties": list(self.candidate_parties),
                "hidden_dim": self.hidden_dim,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "threshold_quantile": self.threshold_quantile,
                "inference_score": self.inference_score,
                "threshold_fit": self.threshold_fit,
                "parallel_train": bool(_getattr(self.args, "ntl_parallel_train", False)),
                "training_history": list(self.training_history),
                "calibration": dict(self.calibration),
            },
        }

    def load_state_dict_payload(self, payload: Dict[str, object]) -> "NTLLMAEDefense":
        payload = payload or {}
        self.load_state_dict(payload.get("state_dict", {}), strict=False)
        attrs = payload.get("attrs", {}) or {}
        self.training_history = list(attrs.get("training_history", []))
        self.calibration = dict(attrs.get("calibration", {}))
        self.threshold_quantile = float(attrs.get("threshold_quantile", self.threshold_quantile))
        self.inference_score = str(attrs.get("inference_score", self.inference_score)).lower()
        self.threshold_fit = str(attrs.get("threshold_fit", self.threshold_fit)).lower()
        return self

    def diagnostics(self) -> Dict[str, object]:
        return {
            "method": "NTL_LMAE",
            "active_party": self.active_party,
            "active_party_or_not": self.active_party_or_not,
            "candidate_parties": list(self.candidate_parties),
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "inference_score": self.inference_score,
            "threshold_fit": self.threshold_fit,
            "parallel_train": bool(_getattr(self.args, "ntl_parallel_train", False)),
            "training_history": list(self.training_history),
            "calibration": dict(self.calibration),
        }
