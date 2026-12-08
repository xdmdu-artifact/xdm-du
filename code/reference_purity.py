                                                                          

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from reference_cleaning import (
    certified_exclusion_masks,
    fused_removal_masks,
    single_target_top_d_removal_masks,
)


def support_purity_g3(party_embeddings, labels, upper_rows, class_id, k=10, rel_tol=1e-12):
                                                                              

                                                                       
                                                               
       
    x = np.asarray(party_embeddings, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    upper = np.asarray(upper_rows, dtype=np.int64).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.size or not np.isfinite(x).all():
        raise ValueError("party embeddings and labels must be finite and row aligned")
    if upper.size and (upper.min() < 0 or upper.max() >= y.size):
        raise ValueError("upper row outside reference set")
    if int(k) < 1 or float(rel_tol) < 0:
        raise ValueError("k must be positive and rel_tol nonnegative")
    if upper.size < 2:
        return None, None, {"applicable": False, "upper_rows": upper.tolist(),
                            "all_neighbors_target": [], "neighbor_rows": {}}
    k_u = min(int(k), int(upper.size) - 1)
    scale = max(1.0, float(np.linalg.norm(x, axis=1).max(initial=0.0)))
    tolerance = float(rel_tol) * scale
    tree = cKDTree(x)
    q = x[upper]
    distances, _ = tree.query(q, k=min(x.shape[0], k_u + 1), eps=0.0, p=2, workers=1)
    distances = np.asarray(distances, dtype=np.float64)
    if distances.ndim == 1:
        distances = distances[:, None]
    kth = distances[:, -1]
    neighbor_rows = {}
    all_same = []
    for start in range(0, upper.size, 2048):
        stop = min(start + 2048, upper.size)
        radii = np.nextafter(kth[start:stop] + tolerance, math.inf)
        candidates = tree.query_ball_point(q[start:stop], radii, eps=0.0, workers=1)
        for offset, candidate_rows in enumerate(candidates):
            pos = start + offset
            row = int(upper[pos])
            ids = np.asarray(candidate_rows, dtype=np.int64)
            ids = ids[ids != row]
            delta = x[ids] - x[row]
            actual = np.sqrt(np.einsum("ij,ij->i", delta, delta))
            ids = ids[actual <= kth[pos] + tolerance]
            neighbor_rows[row] = ids
            all_same.append(bool(np.all(y[ids] == int(class_id))))
    return float(np.mean(all_same)), k_u, {
        "applicable": True, "upper_rows": upper.tolist(),
        "all_neighbors_target": all_same, "neighbor_rows": neighbor_rows,
        "n_all_target": int(np.sum(all_same)), "n_upper": int(upper.size),
    }


def purity_gated_removal_masks(embeddings, margin_references, max_fraction=0.5,
                                g3_threshold=0.9, k=10):
                                                                               
    frozen_masks, cells, frozen_removed, fused = fused_removal_masks(
        embeddings, margin_references, "exdup_cell_top_d", max_fraction=max_fraction)
    frozen_count = int(sum(frozen_removed.values()))
    chosen = fused.get("chosen_cell") or {}
    if fused["gate_passed"]:
        final = {int(c): np.asarray(mask, dtype=bool).copy() for c, mask in frozen_masks.items()}
        branch, purity_passed, g3, k_u = "B1", None, None, None
        n_u = int(sum(len(rows) for rows in fused.get("upper_rows", {}).values()))
    else:
        top_masks, top_cells, _ = single_target_top_d_removal_masks(
            margin_references, max_fraction=max_fraction)
        eligible = [cell for cell in top_cells if cell["selected_top_cell"]]
        selected = eligible[0] if eligible else None
        if selected is None or not selected["triggered"] or not np.any(top_masks[selected["class"]]):
            final = {int(c): np.zeros_like(mask, dtype=bool) for c, mask in frozen_masks.items()}
            branch, purity_passed, g3, k_u, n_u = "B2", False, None, None, 0
            chosen = {}
            cells = top_cells
        else:
            cls, party = int(selected["class"]), int(selected["party"])
            upper = np.flatnonzero(np.asarray(top_masks[cls], dtype=bool))
                                                                                                  
            classes = sorted(embeddings, key=int)
            party_ids = sorted(embeddings[cls], key=int)
            if party not in party_ids:
                raise ValueError("selected party embedding missing")
            party_chunks = [np.asarray(embeddings[c][party]) for c in classes]
            labels = np.concatenate([np.full(len(embeddings[c][party]), int(c), dtype=np.int64)
                                     for c in classes])
            offset = sum(len(embeddings[c][party]) for c in classes if int(c) < cls)
            global_upper = upper + offset
            n_u = int(upper.size)
            if n_u < 2:
                                                                              
                                                                        
                g3, k_u, details = None, None, {
                    "applicable": False,
                    "upper_rows": global_upper.tolist(),
                    "all_neighbors_target": [],
                    "neighbor_rows": {},
                }
            else:
                g3, k_u, details = support_purity_g3(
                    np.concatenate(party_chunks, axis=0), labels, global_upper, cls, k=k)
            purity_passed = n_u >= 2 and g3 is not None and g3 >= float(g3_threshold)
            final = {int(c): np.zeros_like(mask, dtype=bool) for c, mask in frozen_masks.items()}
            if purity_passed:
                final[cls] = np.asarray(top_masks[cls], dtype=bool).copy()
                branch = "B3_pass"
            else:
                branch = "B3_fail"
            chosen = {"class": cls, "party": party}
            cells = top_cells
    rows_removed = {int(c): int(m.sum()) for c, m in final.items()}
    audit = {
        "branch": branch, "gate_passed": bool(fused["gate_passed"]),
        "purity_passed": purity_passed, "g3": g3, "k_U": k_u, "n_U": n_u,
        "selected_cell": {"class": chosen.get("class"), "party": chosen.get("party")},
        "frozen_rows_removed": frozen_count, "rule_uses_oracle": False,
        "fused_audit": fused,
    }
    return final, cells, rows_removed, audit


def purity_calibration_exclusion_masks(audit, sizes):
                                                              
    masks = {int(c): np.zeros(int(n), dtype=bool) for c, n in sizes.items()}
    branch = audit["branch"]
    if branch == "B1":
        return certified_exclusion_masks(audit["fused_audit"], sizes)
    if branch == "B3_pass":
        selected = audit.get("selected_cell") or {}
        cls = int(selected["class"])
        upper = np.asarray(audit["fused_audit"]["upper_rows"][str(cls)], dtype=np.int64)
        if np.any(upper < 0) or np.any(upper >= masks[cls].size):
            raise ValueError("U rows do not align with calibration references")
        masks[cls][upper] = True
    elif branch not in {"B2", "B3_fail"}:
        raise ValueError(f"unknown purity branch {branch!r}")
    return masks
