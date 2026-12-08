"""FILTER training entry point. Installs hooks around train_new's existing loop."""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time

import torch

from filter_defense import (FilterConfig, embedding_filter, epoch_schedule, filter_score,
                            select_bottom, select_top, shuffle_labels, precision_recall,
                            make_filter_bundle, save_filter_bundle, official_branch_profile,
                            state_dict_sha256, embedding_filter_statistics)


def _read_summary_path(args, phase):
    suffix = getattr(args, "run_suffix", "")
    path = Path(args.metric_dir) / f"summary_{phase}_{suffix}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _summary_value(summary, *keys):
    if not isinstance(summary, dict):
        return None
    reported = summary.get("reported") or summary.get("baseline") or {}
    for key in keys:
        if reported.get(key) is not None:
            return reported[key]
    return None


def _write_off_mode_result(args, filter_profile="unified", legacy_global_rng=False):
    """Record the shadow-model metrics even when the FILTER hook is disabled."""
    if not getattr(args, "output_dir", None):
        return
    clean = _read_summary_path(args, "clean")
    poisoned = _read_summary_path(args, "poisoned")
    asr = _summary_value(poisoned, "asr_mask", "asr", "ASR")
    asr_src = None
    if isinstance(poisoned, dict):
        reported = poisoned.get("reported") or poisoned.get("baseline") or {}
        if reported.get("asr_mask_definition") in {"source_class", "source_classes"}:
            asr_src = asr
    if getattr(args, "AM", None) == "BadVFL" and asr_src is not None:
        asr = asr_src
    payload = {
        "dataset": args.D,
        "attack": args.AM,
        "parties": int(args.P),
        "seed": int(args.seed),
        "num_classes": int(getattr(args, "num_class", 10) or 10),
        "metrics": {
            "theta_s": {"CDA": _summary_value(clean, "acc"), "ASR": asr, "ASR_src": asr_src},
            "theta_cl": None,
        },
        "decisions": {},
        "runtime_seconds": None,
        "filter": {"enabled": 0, "profile": filter_profile,
                    "rng": "legacy_global" if legacy_global_rng else "isolated_torch_generator",
                    "parameters": None},
        "training": {key: getattr(args, key, None) for key in (
            "epochs", "batch_size", "lr_main", "bottomModel_output_dim", "image_bottom_arch",
            "top_model_arch", "poison_ratio", "label", "AN", "AL", "bm_alloc")},
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "filter_metrics.json").write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


class FilterHook:
    def __init__(self, args):
        self.args = args
        self.vec = self.model = self.ids = self.labels = None
        self.epoch = -1
        self.cl = self.opt = None
        self.p = float(getattr(args, "filter_p_init", None) or .15)
        self._p_epoch = None
        self.last_swapped = set()
        self.last_low = set()
        self.swap_events = set()
        self.low_events = set()
        self.oracle_ids = set()
        self._last_seen_epoch = None
        self.started_at = time.time()
        self._batch_replacement = None
        self._batch_poison_mask = None
        self._orig = {}
        self._eval = {}
        self.loss_shadow = self.scores = None
        self._epoch_diag = {}
        self._diag_path = None
        self._student_losses = []
        self.attack_payload = None
        self.attacker_list = []
        self.active_party = None
        self.candidate_events = set()
        self.swap_events = set()
        self.final_change_events = set()
        self._active_eval_capture = None
        self._artifact_dir = None
        self._filter_generators = {}
        self._filter_cpu_rng_state = None
        self._filter_cuda_rng_states = {}
        self.official_profile = None
        self._trace_path = None
        self._trace_batch_index = 0
        self._shadow_optimizer_epoch = None

    @staticmethod
    def cached_embedding(frame):
        model = frame.get("model")
        value = getattr(model, "_cached_embed", None)
        return value.detach().clone() if torch.is_tensor(value) else None

    @staticmethod
    def same_main_labels(logits, labels, frame):
        original = frame.get("y_in")
        return (frame.get("main_pred") is logits and torch.is_tensor(original) and
                torch.is_tensor(labels) and labels.ndim == original.ndim == 1 and
                len(labels) == len(original) and
                (labels is original or torch.equal(labels.detach().cpu(), original.detach().cpu())))

    def clear_batch(self):
        self._batch_replacement = None
        self._batch_poison_mask = None
        self.vec = self.ids = self.labels = None
        self.loss_shadow = self.scores = None

    def configure(self, args):
        self.args = args
        self._filter_generators = {}
        self.official_profile = None
        if args.filter_profile == "official_branch":
            self.official_profile = official_branch_profile(args.AM, args.D)
            for key in ("filter_tau", "filter_p_init", "filter_p_max"):
                if getattr(args, key) is None:
                    setattr(args, key, self.official_profile[key.removeprefix("filter_")])
            if args.filter_start_epoch is None:
                args.filter_start_epoch = int(self.official_profile["shadow_server_epoch"])
            if args.filter_stage2_epoch is None:
                args.filter_stage2_epoch = int(self.official_profile["distill_epoch"])
            if args.filter_stage3_epoch is None:
                args.filter_stage3_epoch = int(self.official_profile["distill_epoch"]) + 1
            if args.filter_embedding_start_epoch is None:
                args.filter_embedding_start_epoch = self.official_profile["embedding_start_epoch"]
            if args.filter_embedding_start_epoch is None:
                # Some official YAMLs do not define this dataset. Retain the selected
                # unified embedding start and record that the branch has no YAML value.
                args.filter_embedding_start_epoch = getattr(args, "_unified_embedding_start_epoch", args.filter_start_epoch)
        else:
            args.filter_tau = .001 if args.filter_tau is None else args.filter_tau
            args.filter_p_init = .15 if args.filter_p_init is None else args.filter_p_init
            args.filter_p_max = .9 if args.filter_p_max is None else args.filter_p_max
            if args.filter_start_epoch is None:
                args.filter_start_epoch = getattr(args, "_unified_embedding_start_epoch", 0)
            if args.filter_stage2_epoch is None:
                args.filter_stage2_epoch = args.filter_start_epoch + 1
            if args.filter_stage3_epoch is None:
                args.filter_stage3_epoch = max(0, int(args.epochs) - int(args.filter_unlearn_epochs))
            if args.filter_embedding_start_epoch is None:
                args.filter_embedding_start_epoch = args.filter_start_epoch
        args.filter_cl_lr = .001 if args.filter_cl_lr is None else args.filter_cl_lr
        args.filter_cl_weight_decay = .0001 if args.filter_cl_weight_decay is None else args.filter_cl_weight_decay
        args.filter_cl_eps = 1e-8 if args.filter_cl_eps is None else args.filter_cl_eps
        if self.official_profile is not None:
            shadow = self.official_profile["shadow_optimizer"]
            args.filter_shadow_lr = shadow["lr"] if args.filter_shadow_lr is None else args.filter_shadow_lr
            args.filter_shadow_weight_decay = shadow["weight_decay"] if args.filter_shadow_weight_decay is None else args.filter_shadow_weight_decay
            args.filter_shadow_eps = shadow["eps"] if args.filter_shadow_eps is None else args.filter_shadow_eps
            args.filter_shadow_reset_optimizer = (shadow["recreated_each_epoch"] if args.filter_shadow_reset_optimizer is None
                                                  else bool(args.filter_shadow_reset_optimizer))
        else:
            args.filter_shadow_lr = None if args.filter_shadow_lr is None else args.filter_shadow_lr
            args.filter_shadow_weight_decay = None if args.filter_shadow_weight_decay is None else args.filter_shadow_weight_decay
            args.filter_shadow_eps = None if args.filter_shadow_eps is None else args.filter_shadow_eps
            args.filter_shadow_reset_optimizer = bool(args.filter_shadow_reset_optimizer or False)
        self.p = float(args.filter_p_init)

    def _label_generator(self, device):
        if bool(getattr(self.args, "filter_legacy_global_rng", False)):
            return None
        dev = torch.device(device)
        key = str(dev)
        if key not in self._filter_generators:
            # A FILTER-only stream: label shuffles cannot advance loader, dropout,
            # or attack-generation RNG state.
            seed = (int(getattr(self.args, "seed", 0)) + 0x5F17_3A91) % (2**63 - 1)
            generator = torch.Generator(device=dev)
            generator.manual_seed(seed)
            self._filter_generators[key] = generator
        return self._filter_generators[key]

    @contextmanager
    def _isolated_filter_rng(self, device):
        """Run theta_cl dropout on a private stream and restore caller RNGs."""
        dev = torch.device(device)
        global_cpu = torch.random.get_rng_state()
        if self._filter_cpu_rng_state is None:
            private = torch.Generator(device="cpu")
            private.manual_seed((int(getattr(self.args, "seed", 0)) + 0x7A31_9D2B) % (2**63 - 1))
            self._filter_cpu_rng_state = private.get_state()
        global_cuda, cuda_index = None, None
        if dev.type == "cuda" and torch.cuda.is_available():
            cuda_index = dev.index if dev.index is not None else torch.cuda.current_device()
            global_cuda = torch.cuda.get_rng_state(cuda_index)
            if cuda_index not in self._filter_cuda_rng_states:
                private_cuda = torch.Generator(device=f"cuda:{cuda_index}")
                private_cuda.manual_seed((int(getattr(self.args, "seed", 0)) + 0x7A31_9D2B) % (2**63 - 1))
                self._filter_cuda_rng_states[cuda_index] = private_cuda.get_state()
        try:
            torch.random.set_rng_state(self._filter_cpu_rng_state)
            if cuda_index is not None:
                torch.cuda.set_rng_state(self._filter_cuda_rng_states[cuda_index], cuda_index)
            yield
        finally:
            self._filter_cpu_rng_state = torch.random.get_rng_state()
            if cuda_index is not None:
                self._filter_cuda_rng_states[cuda_index] = torch.cuda.get_rng_state(cuda_index)
                torch.cuda.set_rng_state(global_cuda, cuda_index)
            torch.random.set_rng_state(global_cpu)

    def install(self, ns):
        if not int(getattr(self.args, "filter_enable", 1)):
            # Optional audit tracing wraps the loss call without changing its inputs.
            if bool(getattr(self.args, "filter_consistency_trace", False)):
                original = ns["_supervised_ce_loss"]
                def traced_supervised(*call_args, **call_kwargs):
                    self._record_trace(sys._getframe(1).f_locals)
                    return original(*call_args, **call_kwargs)
                ns["_supervised_ce_loss"] = traced_supervised
            return
        self._orig = {k: ns[k] for k in ("_top_model_training_input", "_supervised_ce_loss", "_maybe_train_ntl_lmae_parallel")}
        self.ns = ns
        self._orig_clean = ns["eval"].eval_clean_train if "eval" in ns else None
        
        def top_input(model, vec, args):
            self.model = model
            self.vec = vec.detach().clone()
            frame = sys._getframe(1).f_locals
            self._capture(frame)
            return self._orig["_top_model_training_input"](model, vec, args)

        def supervised(logits, labels, args, reduction="mean"):
            frame = sys._getframe(1).f_locals
            self._record_trace(frame)
            self._prepare_shadow_optimizer(frame)
            epoch = frame.get("epoch", self.epoch)
            if self.vec is None:
                model = frame.get("model")
                cached = getattr(model, "_cached_embed", None)
                if torch.is_tensor(cached):
                    self.model = model
                    self.vec = cached.detach().clone()
                    self._capture(frame)
            if self.vec is None:
                self.vec = self.cached_embedding(frame)
                if self.vec is not None: self.model = frame.get("model")
            same_labels = self.same_main_labels(logits, labels, frame)
            valid = (self.args.filter_enable and self.vec is not None and
                     int(epoch) >= self.args.filter_embedding_start_epoch and same_labels and
                     logits.shape[0] == self.vec.shape[0])
            use = labels
            if valid:
                if self._batch_replacement is None:
                    num_classes = int(logits.shape[1])
                    real_ids = self.ids if self.ids is not None and len(self.ids) == len(labels) else None
                    ids = real_ids if real_ids is not None else torch.arange(len(labels))
                    replaced, selected, detail = embedding_filter(
                        self.vec, labels.detach().cpu(), ids.detach().cpu(), int(args.P),
                        num_classes, tau=args.filter_tau,
                        generator=self._label_generator(labels.device), return_details=True)
                    self._batch_replacement = replaced.to(labels.device)
                    filter_stats = embedding_filter_statistics(detail, self.oracle_ids)
                    self.last_swapped = set(filter_stats["executed_replacements"]["sample_ids"]) if real_ids is not None else set()
                    candidates = set(filter_stats["candidate_max_group"]["sample_ids"]) if real_ids is not None else set()
                    final_changed = set(filter_stats["final_label_changes"]["sample_ids"]) if real_ids is not None else set()
                    self.candidate_events.update(candidates)
                    self.swap_events.update(self.last_swapped)
                    self.final_change_events.update(final_changed)
                    d = self._epoch_record(int(epoch))
                    if real_ids is not None:
                        d["candidate_ids"].update(candidates)
                        d["executed_ids"].update(self.last_swapped)
                        d["final_changed_ids"].update(final_changed)
                    else:
                        d["missing_real_id_batches"] += 1
                    d = self._epoch_diag[int(epoch)]
                    d["candidate_rows"] += len(candidates)
                    d["executed_rows"] += len(self.last_swapped)
                    d["final_changed_rows"] += len(final_changed)
                    d["swapped"] += len(self.last_swapped)
                    mask = frame.get("poison_mask")
                    if torch.is_tensor(mask) and real_ids is not None:
                        batch_poison_ids = set(ids[mask.detach().cpu().bool()].tolist())
                        d["poison_swapped"] += len(self.last_swapped & batch_poison_ids)
                        d["poison_candidates"] += len(candidates & batch_poison_ids)
                        d["poison_final_changed"] += len(final_changed & batch_poison_ids)
                use = self._batch_replacement
                if self.loss_shadow is None:
                    self.loss_shadow = torch.nn.functional.cross_entropy(logits.detach(), use.to(logits.device), reduction="none")
            return self._orig["_supervised_ce_loss"](logits, use, args, reduction=reduction)

        def maybe(args, defense_model, ntl_optimizer, vec, runtime_train=None):
            frame = sys._getframe(1).f_locals
            self._capture(frame)
            if self.args.filter_enable and self.model is not None and self.vec is not None:
                epoch = int(frame.get("epoch", self.epoch))
                self.epoch = epoch
                labels = frame.get("y_in", self.labels)
                if torch.is_tensor(labels) and len(labels) == len(self.vec):
                    with self._isolated_filter_rng(self.vec.device):
                        self._server_update(epoch, labels.detach().to(self.vec.device))
            result = self._orig["_maybe_train_ntl_lmae_parallel"](args, defense_model, ntl_optimizer, vec, runtime_train)
            self.clear_batch()
            return result

        ns["_top_model_training_input"] = top_input
        ns["_supervised_ce_loss"] = supervised
        ns["_maybe_train_ntl_lmae_parallel"] = maybe
        # Existing eval functions are reused for both models. Capture their actual
        # predictions so each head gets its own histograms and confusion matrices.
        import eval as eval_module
        orig_clean, orig_poison = eval_module.eval_clean_train, eval_module.eval_poisoned_train
        self._eval = {"clean": orig_clean, "poison": orig_poison}

        class CaptureLoader:
            def __init__(capture_self, loader, capture):
                capture_self.loader = loader
                capture_self.capture = capture
            def __len__(capture_self): return len(capture_self.loader)
            def __iter__(capture_self):
                for batch in capture_self.loader:
                    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
                        capture_self.capture["labels"].extend(torch.as_tensor(batch[1]).detach().cpu().long().tolist())
                        if len(batch) >= 3:
                            capture_self.capture["ids"].extend(torch.as_tensor(batch[2]).detach().cpu().long().tolist())
                    yield batch

        def eval_clean(model, testloader, args, defense_output):
            self._eval["defense_output"] = defense_output
            def run_clean(theta):
                capture = {"labels": [], "ids": [], "logits": []}
                top_ref = model.top
                handle = top_ref.register_forward_hook(
                    lambda _module, _inputs, output: capture["logits"].append(output.detach().cpu())
                    if torch.is_tensor(output) else None
                )
                try:
                    result = orig_clean(model, CaptureLoader(testloader, capture), args, defense_output)
                finally:
                    handle.remove()
                self._write_eval_artifacts(theta, "clean", capture, args)
                return result

            result_s = run_clean("theta_s")
            self._eval["clean_s"] = self._read_summary(args, "clean")
            self._save_eval_summary("theta_s", "clean", self._eval["clean_s"], args)
            if self.cl is not None:
                student_top = model.top
                model.top = self.cl
                old_suffix = args.run_suffix
                args.run_suffix = old_suffix + "_theta_cl"
                try:
                    result_cl = run_clean("theta_cl")
                    self._eval["clean_cl"] = self._read_summary(args, "clean")
                    self._save_eval_summary("theta_cl", "clean", self._eval["clean_cl"], args)
                finally:
                    args.run_suffix = old_suffix
                    model.top = student_top
                self._eval["model"] = model
                self._eval["eval_args"] = args
            if str(getattr(args, "AM", "")) == "None":
                self._write_result()
            return result_s
        def eval_poison(model, *a, **kw):
            args = a[4] if len(a) > 4 else kw.get("args")
            self.attack_payload = a[2] if len(a) > 2 else kw.get("attacker_target_vec_dict")
            self.attacker_list = list(a[3]) if len(a) > 3 else list(kw.get("attacker_list", []))
            self.active_party = getattr(args, "active_party", None)

            def run_poison(theta):
                capture = {"labels": [], "ids": [], "logits": []}
                top_ref = model.top
                handle = top_ref.register_forward_hook(
                    lambda _module, _inputs, output: capture["logits"].append(output.detach().cpu())
                    if torch.is_tensor(output) else None
                )
                call_args = list(a)
                call_kwargs = dict(kw)
                attack_cls = None
                attack_get = None
                if str(getattr(args, "AM", "")) == "BadVFL":
                    import Attack
                    attack_cls = Attack.BadVFL_attack
                    attack_get = attack_cls.get_poison_dataloader
                    def capture_bad_vfl_loader(component, *get_args, **get_kwargs):
                        return CaptureLoader(attack_get(component, *get_args, **get_kwargs), capture)
                    attack_cls.get_poison_dataloader = capture_bad_vfl_loader
                elif len(call_args) > 1:
                    call_args[1] = CaptureLoader(call_args[1], capture)
                try:
                    result = orig_poison(model, *call_args, **call_kwargs)
                finally:
                    if attack_cls is not None:
                        attack_cls.get_poison_dataloader = attack_get
                    handle.remove()
                self._write_eval_artifacts(theta, "poisoned", capture, args)
                return result

            result = run_poison("theta_s")
            self._eval["poison_s"] = self._read_summary(args, "poisoned")
            self._save_eval_summary("theta_s", "poisoned", self._eval["poison_s"], args)
            if self.cl is not None:
                student_top = model.top
                model.top = self.cl
                old_suffix = args.run_suffix
                args.run_suffix = old_suffix + "_theta_cl"
                try:
                    result_cl = run_poison("theta_cl")
                    self._eval["poison_cl"] = self._read_summary(args, "poisoned")
                    self._save_eval_summary("theta_cl", "poisoned", self._eval["poison_cl"], args)
                finally:
                    args.run_suffix = old_suffix
                    model.top = student_top
            self._write_result()
            return result
        eval_module.eval_clean_train = eval_clean
        eval_module.eval_poisoned_train = eval_poison

    def _capture(self, frame):
        e = frame.get("epoch")
        if e is not None:
            self.epoch = int(e)
            self._last_seen_epoch = self.epoch
            self._epoch_record(self.epoch)
        ids = next((frame.get(key) for key in ("id_in", "index", "sample_ids", "ids", "_")
                    if torch.is_tensor(frame.get(key)) and frame[key].ndim == 1
                    and torch.is_tensor(frame.get("y_in"))
                    and len(frame[key]) == len(frame["y_in"])), None)
        if torch.is_tensor(ids):
            self.ids = ids.detach().cpu().long().clone()
            if e is not None:
                self._epoch_record(int(e))["row_ids"].update(self.ids.tolist())
        labels = frame.get("y_in")
        if torch.is_tensor(labels): self.labels = labels.detach().clone()
        mask = frame.get("poison_mask")
        if torch.is_tensor(mask): self._batch_poison_mask = mask.detach().cpu().bool()
        if torch.is_tensor(mask) and torch.is_tensor(ids):
            self.oracle_ids.update(ids[mask.detach().cpu().bool()].tolist())
        steal_ids = frame.get("steal_id_cpu")
        if torch.is_tensor(steal_ids):
            self.oracle_ids.update(steal_ids.detach().cpu().long().tolist())

    def _record_trace(self, frame):
        if not bool(getattr(self.args, "filter_consistency_trace", False)):
            return
        args = frame.get("args")
        model = frame.get("model")
        if args is None or model is None:
            return
        ids = next((frame.get(key) for key in ("id_in", "index", "sample_ids", "ids", "_")
                    if torch.is_tensor(frame.get(key)) and frame[key].ndim == 1
                    and torch.is_tensor(frame.get("y_in"))
                    and len(frame[key]) == len(frame["y_in"])), None)
        labels = frame.get("y_in")
        if ids is None or not torch.is_tensor(labels) or ids.ndim != 1 or len(ids) != len(labels):
            row_ids = None
        else:
            row_ids = ids.detach().cpu().long().tolist()
        output_dir = getattr(args, "output_dir", None)
        if not output_dir:
            return
        if self._trace_path is None:
            self._trace_path = Path(output_dir) / "filter_consistency_trace.jsonl"
            self._trace_path.parent.mkdir(parents=True, exist_ok=True)
        row = {"batch": self._trace_batch_index, "epoch": frame.get("epoch"),
               "row_ids": row_ids, "missing_real_row_ids": row_ids is None,
               "model_state_sha256": state_dict_sha256(model.state_dict())}
        with self._trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        self._trace_batch_index += 1

    def _prepare_shadow_optimizer(self, frame):
        if not bool(getattr(self.args, "filter_shadow_reset_optimizer", False)):
            return
        epoch = frame.get("epoch")
        optimizer = frame.get("optimizer_clf")
        if epoch is None or optimizer is None or int(epoch) < int(self.args.filter_start_epoch):
            return
        epoch = int(epoch)
        if epoch != self._shadow_optimizer_epoch:
            # The official branch constructs a fresh shadow Adam each epoch.
            optimizer.state.clear()
            self._shadow_optimizer_epoch = epoch
        for group in optimizer.param_groups:
            group["lr"] = float(self.args.filter_shadow_lr)
            group["weight_decay"] = float(self.args.filter_shadow_weight_decay)
            group["eps"] = float(self.args.filter_shadow_eps)

    def _epoch_record(self, epoch):
        return self._epoch_diag.setdefault(int(epoch), {
            "row_ids": set(), "candidate_ids": set(), "executed_ids": set(),
            "final_changed_ids": set(), "missing_real_id_batches": 0,
            "swapped": 0, "poison_swapped": 0, "candidate_rows": 0,
            "executed_rows": 0, "final_changed_rows": 0,
            "poison_candidates": 0, "poison_final_changed": 0,
            "scores_poison": [], "scores_clean": [], "high_poison": [],
            "low_poison": [], "student_loss": [], "p": self.p,
        })

    def _save_eval_summary(self, theta, phase, summary, args):
        if not getattr(args, "output_dir", None) or summary is None:
            return
        out = Path(args.output_dir) / "filter_eval" / theta
        out.mkdir(parents=True, exist_ok=True)
        (out / f"summary_{phase}.json").write_text(
            json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")

    def _write_eval_artifacts(self, theta, phase, capture, args):
        logits = torch.cat(capture["logits"], dim=0) if capture["logits"] else torch.empty((0, int(args.num_class)))
        labels = torch.as_tensor(capture["labels"], dtype=torch.long)
        if len(logits) != len(labels):
            raise RuntimeError(f"FILTER evaluation capture mismatch: {len(logits)} logits, {len(labels)} labels ({theta}/{phase})")
        preds = logits.argmax(1) if len(logits) else torch.empty(0, dtype=torch.long)
        nclass = int(args.num_class)
        hist = torch.bincount(preds, minlength=nclass).tolist()
        matrix = [[0 for _ in range(nclass)] for _ in range(nclass)]
        for target, pred in zip(labels.tolist(), preds.tolist()):
            if 0 <= int(target) < nclass and 0 <= int(pred) < nclass:
                matrix[int(target)][int(pred)] += 1
        payload = {
            "theta": theta, "split": phase, "num_classes": nclass,
            "samples": len(labels), "prediction_histogram": hist,
            "confusion_matrix_true_by_pred": matrix,
            "row_ids": capture["ids"] if capture["ids"] else None,
        }
        if getattr(args, "output_dir", None):
            out = Path(args.output_dir) / "filter_eval" / theta
            out.mkdir(parents=True, exist_ok=True)
            (out / f"prediction_hist_{phase}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            (out / f"confusion_matrix_{phase}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload

    def _ensure_cl(self):
        if self.cl is None:
            cpu_rng = torch.random.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            self.cl = copy.deepcopy(self.model.top)
            for module in self.cl.modules():
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None: torch.cuda.set_rng_state_all(cuda_rng)
            self.cl.to(self.vec.device).train()
            self.opt = torch.optim.Adam(
                self.cl.parameters(), lr=self.args.filter_cl_lr,
                weight_decay=self.args.filter_cl_weight_decay,
                eps=self.args.filter_cl_eps)

    def _server_update(self, epoch, labels):
        self._ensure_cl()
        if epoch <= self.args.filter_start_epoch:
            return
        shadow_labels = self._batch_replacement.to(labels.device) if self._batch_replacement is not None else labels
        with torch.no_grad():
            loss_s = self.loss_shadow
            if loss_s is None:
                logits_s = self.model.top(self.vec)
                loss_s = torch.nn.functional.cross_entropy(logits_s, shadow_labels, reduction="none")
            # Official code forwards the full batch through the student only in partition epochs
            # (epoch > warm-up); doing it earlier would also move the student's BatchNorm statistics.
            loss_cl = None
            if epoch != self.args.filter_stage2_epoch:
                loss_cl = torch.nn.functional.cross_entropy(self.cl(self.vec), shadow_labels, reduction="none")
        if epoch == self.args.filter_stage2_epoch:
            chosen = torch.topk(loss_s, k=max(0, int(self.args.filter_p_init * len(loss_s)))).indices
            target = shadow_labels[chosen]
            self.opt.zero_grad(); warm_loss = torch.nn.functional.cross_entropy(self.cl(self.vec[chosen]), target)
            warm_loss.backward(); self.opt.step()
            self._epoch_record(epoch)["student_loss"].append(float(warm_loss.detach()))
            return
        else:
            if self._p_epoch is None or epoch != self._p_epoch:
                self.p = min(self.args.filter_p_max, self.p + (1 - self.p) * self.args.filter_p_init)
                self._p_epoch = epoch
            scores = filter_score(loss_s, loss_cl)
            self.scores = scores.detach()
            diag = self._epoch_record(epoch)
            diag["p"] = self.p
            mask = getattr(self, "_batch_poison_mask", None)
            if mask is not None:
                mask = mask.to(scores.device); diag["scores_poison"].extend(scores[mask].cpu().tolist()); diag["scores_clean"].extend(scores[~mask].cpu().tolist())
            if self.official_profile is not None and epoch >= self.args.filter_stage3_epoch:
                if self.official_profile["branch"] == "BadVFL":
                    label_shift = (int(self.args.epochs) - int(epoch)) < int(self.official_profile["label_shift_epoch"])
                else:
                    label_shift = not (
                        self.p < self.args.filter_p_max and
                        int(self.args.epochs) - int(epoch) >= int(self.official_profile["label_shift_epoch"])
                    )
                high = select_top(scores, self.p)
                low = select_bottom(scores, 1 - self.args.filter_p_max) if label_shift else torch.empty(0, dtype=torch.long, device=scores.device)
                self.last_low = set(self.ids[low.cpu()].tolist()) if self.ids is not None and len(self.ids) == len(scores) else set()
                self.low_events.update(self.last_low)
                if mask is not None:
                    diag["high_poison"].extend(mask.cpu()[high.cpu()].float().tolist())
                    if len(low): diag["low_poison"].extend(mask.cpu()[low.cpu()].float().tolist())
                x = self.vec[high]
                y = shadow_labels[high]
                if label_shift:
                    x = torch.cat([x, self.vec[low]])
                    y = torch.cat([y, shuffle_labels(
                        shadow_labels[low], int(self.args.num_class),
                        self._label_generator(shadow_labels.device))])
                self.opt.zero_grad(); unlearn_loss = torch.nn.functional.cross_entropy(self.cl(x), y)
                unlearn_loss.backward(); self.opt.step()
                diag["student_loss"].append(float(unlearn_loss.detach()))
                diag["label_shift_active"] = bool(label_shift)
                return
            if epoch >= self.args.filter_stage3_epoch:
                # Stage 3 adapts the normal high-score partition and unlearns its lowest-score rows.
                high = select_top(scores, self.p)
                low = select_bottom(scores, 1 - self.args.filter_p_max)
                self.last_low = set(self.ids[low.cpu()].tolist()) if self.ids is not None else set(low.cpu().tolist())
                self.low_events.update(self.last_low)
                if mask is not None:
                    diag["high_poison"].extend(mask.cpu()[high.cpu()].float().tolist()); diag["low_poison"].extend(mask.cpu()[low.cpu()].float().tolist())
                x = torch.cat([self.vec[high], self.vec[low]])
                y = torch.cat([shadow_labels[high], shuffle_labels(
                    shadow_labels[low], int(self.args.num_class),
                    self._label_generator(shadow_labels.device))])
                self.opt.zero_grad(); unlearn_loss = torch.nn.functional.cross_entropy(self.cl(x), y)
                unlearn_loss.backward(); self.opt.step()
                diag["student_loss"].append(float(unlearn_loss.detach()))
                return
            chosen = select_top(scores, self.p)
            target = shadow_labels[chosen]
        self.opt.zero_grad()
        train_loss = torch.nn.functional.cross_entropy(self.cl(self.vec[chosen]), target)
        train_loss.backward()
        self.opt.step()
        self._epoch_record(epoch)["student_loss"].append(float(train_loss.detach()))

    @staticmethod
    def _metric_blob(x):
        if isinstance(x, (dict, list, str, int, float, bool)) or x is None: return x
        if torch.is_tensor(x): return x.detach().cpu().tolist()
        return str(x)

    @staticmethod
    def _read_summary(args, phase):
        suffix = args.run_suffix if hasattr(args, "run_suffix") else ""
        path = Path(args.metric_dir) / f"summary_{phase}_{suffix}.json"
        try: return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError): return None

    def _write_result(self):
        if not self.args.output_dir: return
        poison_ids = self.oracle_ids
        candidate = precision_recall(self.candidate_events, poison_ids)
        embedding = precision_recall(self.swap_events, poison_ids)
        final_change = precision_recall(self.final_change_events, poison_ids)
        low = precision_recall(self.low_events, poison_ids)
        def clean_metric(summary):
            if not isinstance(summary, dict): return None
            reported = summary.get("reported") or summary.get("baseline") or {}
            return reported.get("acc")
        def attack_metrics(summary):
            if not isinstance(summary, dict): return {"ASR": None, "ASR_src": None}
            reported = summary.get("reported") or summary.get("baseline") or {}
            asr = reported.get("asr_mask", reported.get("asr", reported.get("ASR")))
            is_source = reported.get("asr_mask_definition") in {"source_class", "source_classes"}
            src = asr if is_source else reported.get("asr_src", reported.get("ASR_src"))
            return {"ASR": src if self.args.AM == "BadVFL" else asr, "ASR_src": src}
        def combined(clean, attack):
            return {"CDA": clean_metric(clean), **attack_metrics(attack)}
        filter_metadata = {
            "enabled": bool(self.args.filter_enable),
            "profile": getattr(self.args, "filter_profile", "unified"),
            "official_branch_reference": self.official_profile,
            "tau": getattr(self.args, "filter_tau", .001), "p_init": getattr(self.args, "filter_p_init", .15),
            "p_max": getattr(self.args, "filter_p_max", .9),
            "p_update_rule": "min(p_max, p + (1-p)*p_init), once per epoch after warm-up",
            "schedule": ("official_branch" if getattr(self.args, "filter_profile", "unified") == "official_branch" else getattr(self.args, "filter_schedule", "tail16")),
            "embedding_start_epoch": getattr(self.args, "filter_embedding_start_epoch", None),
            "shadow_start_epoch": getattr(self.args, "filter_start_epoch", None),
            "stage2_epoch": getattr(self.args, "filter_stage2_epoch", None),
            "stage3_epoch": getattr(self.args, "filter_stage3_epoch", None),
            "warmup_epoch": getattr(self.args, "filter_start_epoch", None),
            "unlearn_epochs": getattr(self.args, "filter_unlearn_epochs", None),
            "legacy_global_rng": bool(getattr(self.args, "filter_legacy_global_rng", False)),
            "consistency_trace": bool(getattr(self.args, "filter_consistency_trace", False)),
            "optimizer": {"theta_cl": "Adam", "lr": getattr(self.args, "filter_cl_lr", .001),
                          "weight_decay": getattr(self.args, "filter_cl_weight_decay", .0001),
                          "eps": getattr(self.args, "filter_cl_eps", 1e-8),
                          "state_recreated_each_epoch": False,
                          "shadow_model_optimizer": {
                              "name": "Adam",
                              "lr": getattr(self.args, "filter_shadow_lr", None),
                              "weight_decay": getattr(self.args, "filter_shadow_weight_decay", None),
                              "eps": getattr(self.args, "filter_shadow_eps", None),
                              "state_recreated_each_epoch": bool(getattr(self.args, "filter_shadow_reset_optimizer", False)),
                              "implementation": ("shared_optimizer_clf_state_reset_each_epoch"
                                                 if getattr(self.args, "filter_shadow_reset_optimizer", False)
                                                 else "train_new_optimizer_clf_state_persists"),
                              "separate_official_shadow_optimizer": False,
                          }},
            "rng": {"label_generator": "legacy_global" if getattr(self.args, "filter_legacy_global_rng", False) else "isolated_torch_generator",
                    "seed_derivation": "seed + 0x5F173A91"},
        }
        payload = {"dataset": self.args.D, "attack": self.args.AM, "parties": self.args.P,
                   "seed": self.args.seed, "num_classes": self.args.num_class,
                   "metrics": {"theta_s": combined(self._eval.get("clean_s"), self._eval.get("poison_s")),
                               "theta_cl": combined(self._eval.get("clean_cl"), self._eval.get("poison_cl"))},
                   "decisions": {"embedding": {**embedding, "basis": "rows with a label replacement executed",
                                                  "sample_ids": sorted(self.swap_events),
                                                  "candidate_max_group": {**candidate, "sample_ids": sorted(self.candidate_events)},
                                                  "final_label_changes": {**final_change, "sample_ids": sorted(self.final_change_events)}},
                                 "loss": {**low, "sample_ids": sorted(self.low_events)}},
                   "runtime_seconds": time.time() - self.started_at,
                   "filter": filter_metadata,
                   "training": {k: getattr(self.args, k, None) for k in (
                       "epochs", "batch_size", "lr_main", "bottomModel_output_dim", "image_bottom_arch",
                       "top_model_arch", "poison_ratio", "label", "start_poison_epoch", "AN", "AL", "bm_alloc")},
                   "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                                   "device": str(getattr(self.args, "device", "cpu")),
                                   "cpu_threads": torch.get_num_threads()}}
        out = Path(self.args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Eval summaries from older FILTER branches can leave theta_cl metrics null
        # even though the exact clean/poison confusion matrices were saved.
        theta_cl = payload["metrics"].get("theta_cl")
        if not isinstance(theta_cl, dict) or theta_cl.get("CDA") is None or theta_cl.get("ASR") is None:
            clean_path = out / "filter_eval" / "theta_cl" / "confusion_matrix_clean.json"
            poison_path = out / "filter_eval" / "theta_cl" / "confusion_matrix_poisoned.json"
            if clean_path.is_file() and poison_path.is_file():
                clean_cm = json.loads(clean_path.read_text(encoding="utf-8"))["confusion_matrix_true_by_pred"]
                poison_cm = json.loads(poison_path.read_text(encoding="utf-8"))["confusion_matrix_true_by_pred"]
                clean_n = sum(sum(row) for row in clean_cm)
                cda = (sum(clean_cm[i][i] for i in range(min(len(clean_cm), len(clean_cm[0])))) / clean_n
                       if clean_n else None)
                target = getattr(self.args, "badvfl_target_class", None)
                if target is None:
                    target = getattr(self.args, "label", 0)
                if self.args.AM == "BadVFL":
                    sources = getattr(self.args, "badvfl_source_classes", None)
                    if sources is None:
                        source = getattr(self.args, "badvfl_source_class", None)
                        sources = [source] if source is not None else []
                    if isinstance(sources, int):
                        sources = [sources]
                    source_rows = [int(value) for value in (sources or [])]
                else:
                    source_rows = [i for i in range(len(poison_cm)) if i != int(target)]
                denom = sum(sum(poison_cm[i]) for i in source_rows if 0 <= i < len(poison_cm))
                hits = sum(poison_cm[i][int(target)] for i in source_rows
                           if 0 <= i < len(poison_cm) and 0 <= int(target) < len(poison_cm[i]))
                asr = hits / denom if denom else None
                if not isinstance(theta_cl, dict):
                    theta_cl = {}
                theta_cl.update({"CDA": cda, "ASR": asr, "ASR_src": asr if self.args.AM == "BadVFL" else None,
                                 "CDA_samples": clean_n, "ASR_samples": denom,
                                 "ASR_definition": "source_class" if self.args.AM == "BadVFL" else "non_target"})
                payload["metrics"]["theta_cl"] = theta_cl
        body = json.dumps(payload, indent=2, default=str)+"\n"
        (out / "filter_result.json").write_text(body)
        (out / "filter_metrics.json").write_text(body)
        try:
            manifest_path = out / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
            allowed = (str, int, float, bool, list, dict, type(None))
            training_args = {key: self._metric_blob(value) for key, value in vars(self.args).items()
                             if isinstance(value, allowed) or torch.is_tensor(value) or isinstance(value, torch.device)}
            training_args["device"] = str(getattr(self.args, "device", "cpu"))
            bundle = make_filter_bundle(
                self.model.bottommodels, self.model.top, self.cl, self.attack_payload,
                manifest, filter_metadata, training_args,
                {"attacker_list": self.attacker_list, "active_party": self.active_party},
            )
            save_filter_bundle(out / "filter_models.pt", bundle)
        except Exception as exc:
            payload["bundle_error"] = f"{type(exc).__name__}: {exc}"
            body = json.dumps(payload, indent=2, default=str) + "\n"
            (out / "filter_result.json").write_text(body)
            (out / "filter_metrics.json").write_text(body)
        with (out / "filter_epoch_log.jsonl").open("w", encoding="utf-8") as f:
            cumulative_rows, cumulative_candidates = set(), set()
            cumulative_executed, cumulative_final = set(), set()
            for epoch, d in sorted(self._epoch_diag.items()):
                phase = ("embedding_only" if epoch < self.args.filter_start_epoch else
                         "warmup" if epoch == self.args.filter_stage2_epoch else
                         "unlearning" if epoch >= self.args.filter_stage3_epoch else "partition")
                def mean(xs): return sum(xs) / len(xs) if xs else None
                cumulative_rows.update(d.get("row_ids", set()))
                cumulative_candidates.update(d.get("candidate_ids", set()))
                cumulative_executed.update(d.get("executed_ids", set()))
                cumulative_final.update(d.get("final_changed_ids", set()))
                row = {"epoch": epoch, "stage": phase, "p": d.get("p", self.p),
                       "row_ids": sorted(d.get("row_ids", set())),
                       "unique_row_count": len(d.get("row_ids", set())),
                       "cumulative_unique_row_count": len(cumulative_rows),
                       "candidate_ids": sorted(d.get("candidate_ids", set())),
                       "candidate_unique_count": len(d.get("candidate_ids", set())),
                       "candidate_cumulative_unique_count": len(cumulative_candidates),
                       "executed_ids": sorted(d.get("executed_ids", set())),
                       "executed_unique_count": len(d.get("executed_ids", set())),
                       "executed_cumulative_unique_count": len(cumulative_executed),
                       "final_changed_ids": sorted(d.get("final_changed_ids", set())),
                       "final_changed_unique_count": len(d.get("final_changed_ids", set())),
                       "final_changed_cumulative_unique_count": len(cumulative_final),
                       "missing_real_id_batches": d.get("missing_real_id_batches", 0),
                       "candidate_rows": d.get("candidate_rows", 0),
                       "executed_rows": d.get("executed_rows", 0),
                       "final_changed_rows": d.get("final_changed_rows", 0),
                       "swapped_rows": d.get("swapped", 0), "poison_swapped_rows": d.get("poison_swapped", 0),
                       "poison_swap_fraction": (d.get("poison_swapped", 0) / d.get("swapped", 1)) if d.get("swapped", 0) else None,
                       "mean_score_poison": mean(d.get("scores_poison", [])),
                       "mean_score_clean": mean(d.get("scores_clean", [])),
                       "high_poison_fraction": mean(d.get("high_poison", [])),
                       "low_poison_fraction": mean(d.get("low_poison", [])),
                       "theta_cl_mean_training_loss": mean(d.get("student_loss", [])),
                       "label_shift_active": d.get("label_shift_active")}
                f.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--filter_enable", type=int, choices=(0, 1), default=1)
    parser.add_argument("--filter_tau", type=float)
    parser.add_argument("--filter_p_init", type=float)
    parser.add_argument("--filter_p_max", type=float)
    parser.add_argument("--filter_profile", choices=("unified", "official_branch"), default="unified")
    parser.add_argument("--filter_start_epoch", type=int)
    parser.add_argument("--filter_stage2_epoch", type=int)
    parser.add_argument("--filter_stage3_epoch", type=int)
    parser.add_argument("--filter_embedding_start_epoch", type=int)
    parser.add_argument("--filter_cl_lr", type=float)
    parser.add_argument("--filter_cl_weight_decay", type=float)
    parser.add_argument("--filter_cl_eps", type=float)
    parser.add_argument("--filter_shadow_lr", type=float)
    parser.add_argument("--filter_shadow_weight_decay", type=float)
    parser.add_argument("--filter_shadow_eps", type=float)
    parser.add_argument("--filter_shadow_reset_optimizer", type=int, choices=(0, 1))
    parser.add_argument("--filter-legacy-global-rng", "--filter_legacy_global_rng", dest="filter_legacy_global_rng", action="store_true")
    parser.add_argument("--filter-consistency-trace", action="store_true")
    parser.add_argument("--filter_schedule", choices=("tail16", "proportional"), default="tail16")
    parser.add_argument("--filter_shadow_epoch", type=int)
    parser.add_argument("--filter_warmup_epoch", type=int)
    parser.add_argument("--filter_unlearn_epochs", type=int)
    parser.add_argument("--paper-setting", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--verify-manifest-only", action="store_true",
                        help="Write train_new's initial run_manifest.json and exit before training")
    known, remainder = parser.parse_known_args()
    # Execute the existing train_new CLI in an isolated namespace with hook installation
    # immediately before its original parser and main body.
    train_path = Path(__file__).resolve().parents[2] / "code" / "train_new.py"
    src = train_path.read_text(encoding="utf-8")
    if known.verify_manifest_only:
        pretrain_marker = "    _prepare_output_dirs(args)\n    _save_run_manifest(args)\n"
        if pretrain_marker not in src:
            raise RuntimeError("train_new initial manifest-write marker not found")
        src = src.replace(
            pretrain_marker,
            pretrain_marker + "    if os.environ.get('FILTER_VERIFY_MANIFEST_ONLY') == '1': raise SystemExit(0)\n",
            1,
        )
        os.environ["FILTER_VERIFY_MANIFEST_ONLY"] = "1"
    if not int(known.filter_enable):
        if known.data_root: os.environ["VFL_DATA_ROOT"] = known.data_root
        if known.device == "cpu": os.environ["CUDA_VISIBLE_DEVICES"] = ""
        ns = {"__name__": "__main__", "__file__": str(train_path), "__package__": None}
        if known.filter_consistency_trace:
            marker = "if __name__ == '__main__':"
            if marker not in src:
                raise RuntimeError("train_new CLI marker not found for consistency tracing")
            trace_hook = FilterHook(known)
            src = src.replace(marker, "__filter_hook.install(globals())\nif True:", 1)
            ns["__filter_hook"] = trace_hook
        sys.argv = [str(train_path), *remainder]
        try:
            exec(compile(src, str(train_path), "exec"), ns)
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        run_args = ns.get("args")
        if run_args is not None:
            _write_off_mode_result(run_args, known.filter_profile, known.filter_legacy_global_rng)
        return
    marker = "if __name__ == '__main__':"
    if marker not in src: raise RuntimeError("train_new CLI marker not found")
    hook = FilterHook(known)
    custom = "\n".join([
        "    parser.add_argument('--filter_enable', type=int, choices=(0,1), default=1)",
        "    parser.add_argument('--filter_tau', type=float, default=None)",
        "    parser.add_argument('--filter_p_init', type=float, default=None)",
        "    parser.add_argument('--filter_p_max', type=float, default=None)",
        "    parser.add_argument('--filter_profile', choices=('unified','official_branch'), default='unified')",
        "    parser.add_argument('--filter_start_epoch', type=int, default=None)",
        "    parser.add_argument('--filter_stage2_epoch', type=int, default=None)",
        "    parser.add_argument('--filter_stage3_epoch', type=int, default=None)",
        "    parser.add_argument('--filter_embedding_start_epoch', type=int, default=None)",
        "    parser.add_argument('--filter_cl_lr', type=float, default=None)",
        "    parser.add_argument('--filter_cl_weight_decay', type=float, default=None)",
        "    parser.add_argument('--filter_cl_eps', type=float, default=None)",
        "    parser.add_argument('--filter_shadow_lr', type=float, default=None)",
        "    parser.add_argument('--filter_shadow_weight_decay', type=float, default=None)",
        "    parser.add_argument('--filter_shadow_eps', type=float, default=None)",
        "    parser.add_argument('--filter_shadow_reset_optimizer', type=int, choices=(0,1), default=None)",
        "    parser.add_argument('--filter-legacy-global-rng', '--filter_legacy_global_rng', dest='filter_legacy_global_rng', action='store_true')",
        "    parser.add_argument('--filter-consistency-trace', action='store_true')",
        "    parser.add_argument('--filter_schedule', choices=('tail16','proportional'), default='tail16')",
        "    parser.add_argument('--filter_shadow_epoch', type=int, default=None)",
        "    parser.add_argument('--filter_warmup_epoch', type=int, default=None)",
        "    parser.add_argument('--filter_unlearn_epochs', type=int, default=None)",
        "    parser.add_argument('--paper-setting', action='store_true')",
        "    parser.add_argument('--device', choices=('cpu','cuda'), default=None)",
        "    parser.add_argument('--data-root', default=None)",
    ])
    injected = src.replace(marker, "__filter_hook.install(globals())\nif True:", 1)
    injected = injected.replace("    args = parser.parse_args()", custom + "\n    args = parser.parse_args()\n    if args.data_root: os.environ['VFL_DATA_ROOT'] = args.data_root\n    from filter_defense import epoch_schedule as _filter_epoch_schedule\n    _S, _W, _U = _filter_epoch_schedule(args.epochs, args.filter_schedule, args.filter_shadow_epoch, args.filter_warmup_epoch, args.filter_unlearn_epochs)\n    args._unified_embedding_start_epoch = _S\n    if args.filter_profile == 'unified':\n        args.filter_start_epoch = args.filter_start_epoch if args.filter_start_epoch is not None else _S\n        args.filter_stage2_epoch = args.filter_stage2_epoch if args.filter_stage2_epoch is not None else _W\n        args.filter_stage3_epoch = args.filter_stage3_epoch if args.filter_stage3_epoch is not None else _U\n    __filter_hook.configure(args)", 1)
    injected = injected.replace('device = torch.device("cuda" if torch.cuda.is_available() else "cpu")', 'device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))', 1)
    ns = {"__name__": "__main__", "__file__": str(train_path), "__package__": None}
    ns["__filter_hook"] = hook
    sys.argv = [str(train_path), *remainder]
    for key in ("filter_enable", "filter_tau", "filter_p_init", "filter_p_max", "filter_profile",
                "filter_start_epoch", "filter_stage2_epoch", "filter_stage3_epoch",
                "filter_embedding_start_epoch", "filter_cl_lr", "filter_cl_weight_decay", "filter_cl_eps",
                "filter_shadow_lr", "filter_shadow_weight_decay", "filter_shadow_eps", "filter_shadow_reset_optimizer",
                "filter_schedule", "filter_shadow_epoch", "filter_warmup_epoch",
                "filter_unlearn_epochs"):
        value = getattr(known, key, None)
        if value is not None:
            sys.argv.extend(("--" + key, str(value)))
    if getattr(known, "filter_legacy_global_rng", False): sys.argv.append("--filter-legacy-global-rng")
    if getattr(known, "filter_consistency_trace", False): sys.argv.append("--filter-consistency-trace")
    if getattr(known, "paper_setting", False): sys.argv.append("--paper-setting")
    # --device / --data-root are consumed by the outer parser; forward them so the
    # filter-on run honours them exactly like the off-mode branch does.
    if known.device:
        sys.argv.extend(("--device", known.device))
        if known.device == "cpu": os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if known.data_root: sys.argv.extend(("--data-root", known.data_root))
    exec(compile(injected, str(train_path), "exec"), ns)


if __name__ == "__main__": main()
