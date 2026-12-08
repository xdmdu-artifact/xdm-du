                                                               

from __future__ import annotations

import numpy as np


EXDUP_M_MIN = 0.01                                                   
FUSED_PRIMARY = "exdup_cell_top_d"
FUSED_ABLATIONS = ("exdup_anchor_top_d", "exdup_then_top_d")
FUSED_MODES = (FUSED_PRIMARY, *FUSED_ABLATIONS)


def certified_exclusion_masks(audit, class_lengths):
                                                                               
    masks = {int(c): np.zeros(int(n), dtype=bool) for c, n in class_lengths.items()}
    if not audit["gate_passed"]:
        return masks
    for c, rows in audit["step_a_rows"].items():
        mask = masks[int(c)]
        indices = np.asarray(rows, dtype=np.int64)
        if np.any(indices < 0) or np.any(indices >= mask.size):
            raise ValueError("certified G rows do not align with references")
        mask[indices] = True
    return masks


def exclusive_duplicate_cells(embeddings):
                                                                            

                                                                        
                                                                              
                                                
       
    classes = sorted(embeddings, key=int)
    parties = sorted({p for refs in embeddings.values() for p in refs}, key=int)
    cells = []
    for party in parties:
        chunks = []
        for cls in classes:
            x = np.asarray(embeddings[cls][party])
            if x.ndim != 2 or not np.isfinite(x).all():
                raise ValueError("embeddings must be finite [rows, dimensions] arrays")
            chunks.append(x)
        joined = np.concatenate(chunks, axis=0)
        _, inverse, total_counts = np.unique(joined, axis=0, return_inverse=True, return_counts=True)
        offset = 0
        for cls, x in zip(classes, chunks):
            n = len(x)
            groups = inverse[offset:offset + n]
            offset += n
            counts = np.bincount(groups, minlength=len(total_counts))
            eligible = np.flatnonzero((counts >= 2) & (counts == total_counts))
            first = np.full(len(total_counts), n, dtype=np.int64)
            np.minimum.at(first, groups, np.arange(n))
            chosen = min(eligible, key=lambda g: (-int(counts[g]), int(first[g]))) if eligible.size else None
            rows = np.flatnonzero(groups == chosen).tolist() if chosen is not None else []
            cells.append({
                "class": int(cls), "party": int(party), "n": n,
                "mass": len(rows) / n if n else 0.0,
                "group_size": len(rows), "other_class_matches": 0,
                "group_row_indices": rows, "group_row_indices_count": len(rows),
            })
    return sorted(cells, key=lambda c: (c["class"], c["party"]))


def fused_removal_masks(embeddings, margin_references, variant, max_fraction=0.5):
                                                                  

                                                                             
                                                                               
                                                                         
                                                                             
       
    if variant not in FUSED_MODES:
        raise ValueError(f"unknown fused variant {variant!r}")
    baseline, baseline_cells, _ = single_target_top_d_removal_masks(margin_references, max_fraction)
    normalized = {int(c): {int(p): _as_numpy(v) for p, v in refs.items()}
                  for c, refs in margin_references.items()}
    embedded = {int(c): {int(p): np.asarray(v) for p, v in refs.items()}
                for c, refs in embeddings.items()}
    if set(embedded) != set(normalized):
        raise ValueError("embedding and margin classes must align")
    for c, refs in normalized.items():
        if set(embedded[c]) != set(refs) or any(len(embedded[c][p]) != len(v) for p, v in refs.items()):
            raise ValueError("embedding and margin rows/parties must align")
    s1x = exclusive_duplicate_cells(embedded)
    chosen = min(s1x, key=lambda c: (-c["mass"], c["class"], c["party"],
                                    min(c["group_row_indices"], default=float("inf")))) if s1x else None
    passed = chosen is not None and chosen["mass"] >= EXDUP_M_MIN
    step_a = {c: np.zeros_like(mask) for c, mask in baseline.items()}
    if passed and variant == FUSED_PRIMARY:
        c, p = chosen["class"], chosen["party"]
        step_a[c][chosen["group_row_indices"]] = True
        cut, fraction, d = best_split(normalized[c][p])
        eligible = cut is not None and fraction <= max_fraction
        upper = {k: np.zeros_like(mask) for k, mask in baseline.items()}
        if eligible:
            upper[c] = normalized[c][p] > cut
        step_b = {k: upper[k] & ~step_a[k] for k in baseline}
        cells = [{"class": c, "party": p, "cut": cut, "upper_fraction": fraction,
                  "ashman_d": d, "selected_top_cell": True, "eligible": bool(eligible),
                  "triggered": bool(upper[c].any()), "rows_marked": int(upper[c].sum())}]
    elif passed:
        step_a[chosen["class"]][chosen["group_row_indices"]] = True
        remaining = {c: {p: v[~step_a[c]] for p, v in refs.items()} for c, refs in normalized.items()}
        if variant == "exdup_then_top_d":
            compact_b, cells, _ = single_target_top_d_removal_masks(remaining, max_fraction)
        else:
            c, p = chosen["class"], chosen["party"]
            cut, fraction, d = best_split(remaining[c][p])
            eligible = cut is not None and fraction <= max_fraction
            compact_b = {k: np.zeros(int((~v).sum()), dtype=bool) for k, v in step_a.items()}
            if eligible:
                compact_b[c] = remaining[c][p] > cut
            cells = [{"class": c, "party": p, "cut": cut, "upper_fraction": fraction,
                      "ashman_d": d, "selected_top_cell": True, "eligible": bool(eligible),
                      "triggered": bool(compact_b[c].any()), "rows_marked": int(compact_b[c].sum())}]
        step_b = {c: np.zeros_like(mask) for c, mask in baseline.items()}
        for c in step_b:
            step_b[c][~step_a[c]] = compact_b[c]
    else:
        step_b, cells = baseline, baseline_cells
    masks = {c: step_a[c] | step_b[c] for c in baseline}
    audit = {
        "s1x_cells": s1x, "chosen_cell": chosen,
        "m_min": EXDUP_M_MIN, "gate_mass": chosen["mass"] if chosen else 0.0,
        "gate_passed": bool(passed), "row_index_space": "original_class_relative",
        "step_a_rows": {str(c): np.flatnonzero(m).tolist() for c, m in step_a.items()},
        "ashman_rows": {str(c): np.flatnonzero(m).tolist() for c, m in step_b.items()},
    }
    if variant == FUSED_PRIMARY:
                                                                                
        if not passed:
            upper = step_b
        overlap = {c: step_a[c] & upper[c] for c in baseline}
        for name, part in (("g_rows", step_a), ("upper_rows", upper),
                           ("overlap_rows", overlap), ("upper_minus_g_rows", step_b),
                           ("union_rows", masks)):
            audit[name] = {str(c): np.flatnonzero(m).tolist() for c, m in part.items()}
        audit["full_cell_ashman_d"] = cells[0]["ashman_d"] if passed else None
        audit["split_input"] = "full_received_cell" if passed else "single_target_top_d_fallback"
        audit["row_counts"] = {name: sum(len(rows) for rows in audit[name].values())
                               for name in ("g_rows", "upper_rows", "overlap_rows",
                                            "upper_minus_g_rows", "union_rows")}
    return masks, cells, {c: int(m.sum()) for c, m in masks.items()}, audit


def fused_oracle_diagnostics(audit, poison_masks):
                                                                               
    result = {}
    flags = {int(c): np.asarray(v, dtype=bool).reshape(-1) for c, v in poison_masks.items()}
    total = sum(int(v.sum()) for v in flags.values())
    parts = ("step_a_rows", "ashman_rows")
    if "union_rows" in audit:
        parts += ("g_rows", "upper_minus_g_rows", "union_rows")
    for part in parts:
        rows = audit[part]
        removed = sum(len(v) for v in rows.values())
        tp = sum(int(flags[int(c)][indices].sum()) for c, indices in rows.items())
        result[part] = {"removed": removed, "removed_poisoned": tp, "poisoned_total": total,
                        "precision": tp / removed if removed else None,
                        "recall": tp / total if total else None}
    return result


def _as_numpy(values):
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64).reshape(-1)


def best_split(values):
                                                                             

                                                                             
                                                            
       
    order = np.sort(_as_numpy(values))
    n = int(order.size)
    if n < 2:
        return None, 0.0, 0.0
    if not np.isfinite(order).all():
        raise ValueError("reference values must all be finite")

    prefix = np.cumsum(order, dtype=np.float64)
    prefix_sq = np.cumsum(order * order, dtype=np.float64)
    k = np.arange(1, n)
    mean_lo = prefix[:-1] / k
    mean_hi = (prefix[-1] - prefix[:-1]) / (n - k)
    between = k * (n - k) * (mean_hi - mean_lo) ** 2
    i = int(np.argmax(between))
    n_lo = i + 1
    n_hi = n - n_lo
    var_lo = max(float(prefix_sq[i] / n_lo - mean_lo[i] ** 2), 0.0)
    var_hi = max(
        float((prefix_sq[-1] - prefix_sq[i]) / n_hi - mean_hi[i] ** 2),
        0.0,
    )
    ashman_d = (
        np.sqrt(2.0) * abs(mean_hi[i] - mean_lo[i])
        / np.sqrt(var_lo + var_hi + 1e-12)
    )
    cut = (order[i] + order[i + 1]) / 2.0
    return float(cut), float(n_hi / n), float(ashman_d)


def ashman_removal_masks(margin_references, d_min=3.5, max_fraction=0.5):
                                                                            

                                                                              
                                                                         
       
    if float(d_min) <= 0:
        raise ValueError("d_min must be positive")
    if not 0.0 < float(max_fraction) <= 0.5:
        raise ValueError("max_fraction must be in (0, 0.5]")

    removal_masks = {}
    cells = []
    rows_removed = {}
    for class_id in sorted(margin_references, key=int):
        party_references = margin_references[class_id]
        class_mask = None
        reference_count = None
        for party_id in sorted(party_references, key=int):
            values = _as_numpy(party_references[party_id])
            if reference_count is None:
                reference_count = int(values.size)
                class_mask = np.zeros(reference_count, dtype=bool)
            elif values.size != reference_count:
                raise ValueError(
                    f"class {class_id} party reference lengths do not align"
                )

            cut, upper_fraction, ashman_d = best_split(values)
            triggered = (
                cut is not None
                and ashman_d >= float(d_min)
                and upper_fraction <= float(max_fraction)
            )
            cell_mask = values > cut if triggered else np.zeros(values.size, dtype=bool)
            class_mask |= cell_mask
            cells.append({
                "class": int(class_id),
                "party": int(party_id),
                "ashman_d": ashman_d,
                "upper_fraction": upper_fraction,
                "cut": cut,
                "triggered": bool(triggered),
                "rows_marked": int(cell_mask.sum()),
            })
        if class_mask is None:
            class_mask = np.zeros(0, dtype=bool)
        removal_masks[int(class_id)] = class_mask
        rows_removed[int(class_id)] = int(class_mask.sum())
    return removal_masks, cells, rows_removed


def single_target_top_d_removal_masks(margin_references, max_fraction=0.5):
                                                                           

                                                                         
                                                                          
                                                                           
                             
       
    if not 0.0 < float(max_fraction) <= 0.5:
        raise ValueError("max_fraction must be in (0, 0.5]")

    removal_masks = {}
    cell_data = []
    for class_id in sorted(margin_references, key=int):
        party_references = margin_references[class_id]
        reference_count = None
        removal_masks[int(class_id)] = None
        for party_id in sorted(party_references, key=int):
            values = _as_numpy(party_references[party_id])
            if reference_count is None:
                reference_count = int(values.size)
                removal_masks[int(class_id)] = np.zeros(reference_count, dtype=bool)
            elif values.size != reference_count:
                raise ValueError(
                    f"reference lengths do not align for class {class_id}"
                )
            cut, upper_fraction, ashman_d = best_split(values)
            cell_data.append({
                "class": int(class_id), "party": int(party_id),
                "values": values, "n": int(values.size), "cut": cut,
                "upper_fraction": float(upper_fraction),
                "ashman_d": float(ashman_d),
            })
        if reference_count is None:
            removal_masks[int(class_id)] = np.zeros(0, dtype=bool)

    eligible = [
        i for i, cell in enumerate(cell_data)
        if cell["cut"] is not None and cell["upper_fraction"] <= float(max_fraction)
    ]
    selected = (
        max(eligible, key=lambda i: (
            cell_data[i]["ashman_d"],
            -cell_data[i]["class"],
            -cell_data[i]["party"],
        )) if eligible else None
    )
    diagnostics = []
    for i, cell in enumerate(cell_data):
        chosen = i == selected
        marked = (
            cell["values"] > cell["cut"]
            if chosen and cell["cut"] is not None
            else np.zeros(cell["n"], dtype=bool)
        )
        if chosen:
            removal_masks[cell["class"]] |= marked
        diagnostics.append({
            "rule": "single_target_top_d",
            "class": cell["class"], "party": cell["party"], "n": cell["n"],
            "ashman_d": cell["ashman_d"],
            "upper_fraction": cell["upper_fraction"], "cut": cell["cut"],
            "selected_top_cell": bool(chosen),
            "triggered": bool(chosen and marked.any()),
            "rows_marked": int(marked.sum()),
        })
    rows_removed = {
        class_id: int(mask.sum()) for class_id, mask in removal_masks.items()
    }
    return removal_masks, diagnostics, rows_removed
