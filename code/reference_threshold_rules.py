                                                                     

                                                                           
                                                                         
                                                         
                                                                         
                                                                          
   

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.stats import skewnorm

from reference_cleaning import ashman_removal_masks, best_split


DEFAULT_ALPHA_FWER = 0.05
DEFAULT_MAX_FRACTION = 0.5
DEFAULT_RELATIVE_K = 4.0


def _inputs(margin_values, labels):
    margins = np.asarray(margin_values, dtype=np.float64)
    y = np.asarray(labels).reshape(-1)
    if margins.ndim == 1:
        margins = margins[:, None]
    if margins.ndim != 2 or margins.shape[0] != y.size:
        raise ValueError("margin_values must have shape (rows, parties) and align with labels")
    if not np.isfinite(margins).all():
        raise ValueError("margin_values must all be finite")
    if y.size and not np.issubdtype(y.dtype, np.integer):
        if not np.all(np.equal(y, np.floor(y))):
            raise ValueError("labels must be integer class IDs")
        y = y.astype(np.int64)
    return margins, y.astype(np.int64, copy=False)


def _cell_rows(margins, labels):
                                                                                   
    for class_id in sorted(np.unique(labels).tolist(), key=int):
        positions = np.flatnonzero(labels == class_id)
        for party_id in range(margins.shape[1]):
            values = margins[positions, party_id]
            cut, upper_fraction, ashman_d = best_split(values)
            yield {
                "class": int(class_id),
                "party": int(party_id),
                "n": int(values.size),
                "ashman_d": float(ashman_d),
                "upper_fraction": float(upper_fraction),
                "cut": None if cut is None else float(cut),
                "positions": positions,
                "values": values,
            }


def _result_from_cells(margins, labels, cells, thresholds, max_fraction=DEFAULT_MAX_FRACTION):
    removal = np.zeros(labels.size, dtype=bool)
    diagnostics = []
    for cell, threshold in zip(cells, thresholds):
        triggered = (
            cell["cut"] is not None
            and cell["ashman_d"] >= float(threshold)
            and cell["upper_fraction"] <= float(max_fraction)
        )
        marked = np.zeros(cell["n"], dtype=bool)
        if triggered:
            marked = cell["values"] > cell["cut"]
            removal[cell["positions"]] |= marked
        diagnostics.append({
            "class": cell["class"],
            "party": cell["party"],
            "n": cell["n"],
            "ashman_d": cell["ashman_d"],
            "upper_fraction": cell["upper_fraction"],
            "cut": cell["cut"],
            "threshold": float(threshold),
            "triggered": bool(triggered),
            "rows_marked": int(marked.sum()),
        })
    return removal, diagnostics


def baseline_rule(margin_values, labels, d_min=3.5, max_fraction=DEFAULT_MAX_FRACTION):
                                                                                 
    margins, y = _inputs(margin_values, labels)
    references = {
        int(class_id): {
            int(party): margins[y == class_id, party]
            for party in range(margins.shape[1])
        }
        for class_id in np.unique(y)
    }
    per_class, source_cells, _ = ashman_removal_masks(
        references, d_min=d_min, max_fraction=max_fraction
    )
    removal = np.zeros(y.size, dtype=bool)
    for class_id, mask in per_class.items():
        removal[np.flatnonzero(y == int(class_id))] = mask
    diagnostics = []
    for cell in source_cells:
        diagnostics.append({
            "class": int(cell["class"]),
            "party": int(cell["party"]),
            "n": int(np.sum(y == int(cell["class"]))),
            "ashman_d": float(cell["ashman_d"]),
            "upper_fraction": float(cell["upper_fraction"]),
            "cut": cell["cut"],
            "threshold": float(d_min),
            "triggered": bool(cell["triggered"]),
            "rows_marked": int(cell["rows_marked"]),
        })
    return removal, diagnostics


def robust_relative_rule(
    margin_values,
    labels,
    k=DEFAULT_RELATIVE_K,
    max_fraction=DEFAULT_MAX_FRACTION,
):
                                                                         

                                                                             
                                                                           
                                                                             
       
    margins, y = _inputs(margin_values, labels)
    cells = list(_cell_rows(margins, y))
    ds = np.asarray([cell["ashman_d"] for cell in cells], dtype=np.float64)
    median = float(np.median(ds)) if ds.size else 0.0
    mad = float(np.median(np.abs(ds - median))) if ds.size else 0.0
    scale = 1.4826 * mad
    threshold = median + float(k) * scale
    thresholds = [threshold] * len(cells)
    removal, diagnostics = _result_from_cells(margins, y, cells, thresholds, max_fraction)
    for row in diagnostics:
        row.update({"relative_median": median, "relative_mad_scaled": scale, "relative_k": float(k)})
    return removal, diagnostics


def load_critical_table(path):
                                                                                
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "family": row["family"],
                "n": int(row["n"]),
                "alpha": float(row["alpha"]),
                "critical_value": float(row["critical_value"]),
            })
    if not rows:
        raise ValueError(f"empty Monte-Carlo critical-value table: {path}")
    return rows


def critical_value(table, n, alpha, family="gaussian"):
                                                               

                                                                            
                                                                          
                                                            
       
    rows = [r for r in table if r["family"] == family]
    if not rows:
        raise ValueError(f"no critical values for null family {family!r}")
    alphas = np.asarray(sorted({r["alpha"] for r in rows}), dtype=np.float64)
    if alpha < alphas[0] - 1e-15 or alpha > alphas[-1] + 1e-15:
        raise ValueError(f"alpha={alpha} is outside cached range [{alphas[0]}, {alphas[-1]}]")
                                                                           
                                                                              
                                                                             
                                                                     
    per_alpha = []
    for sample_alpha in alphas:
        column = [r for r in rows if r["alpha"] == float(sample_alpha)]
        ns = np.asarray(sorted({r["n"] for r in column}), dtype=np.float64)
        lookup = {r["n"]: r["critical_value"] for r in column}
        per_alpha.append(float(np.interp(
            np.log(max(float(n), ns[0])), np.log(ns),
            np.asarray([lookup[int(sample_n)] for sample_n in ns], dtype=np.float64),
        )))
    return float(np.interp(alpha, alphas, np.asarray(per_alpha, dtype=np.float64)))


def _mc_rule(margin_values, labels, table, alpha_fwer=DEFAULT_ALPHA_FWER,
             family="gaussian", max_fraction=DEFAULT_MAX_FRACTION):
    margins, y = _inputs(margin_values, labels)
    cells = list(_cell_rows(margins, y))
    class_count = int(np.unique(y).size)
    party_count = int(margins.shape[1])
    alpha_cell = float(alpha_fwer) / max(1, class_count * party_count)
    thresholds = [critical_value(table, cell["n"], alpha_cell, family) for cell in cells]
    removal, diagnostics = _result_from_cells(margins, y, cells, thresholds, max_fraction)
    for row in diagnostics:
        row.update({
            "null_family": family,
            "alpha_fwer": float(alpha_fwer),
            "alpha_cell_bonferroni": alpha_cell,
            "tested_cells": class_count * party_count,
        })
    return removal, diagnostics


def gaussian_mc_rule(margin_values, labels, table, alpha_fwer=DEFAULT_ALPHA_FWER,
                     max_fraction=DEFAULT_MAX_FRACTION):
                                                                            
    return _mc_rule(margin_values, labels, table, alpha_fwer, "gaussian", max_fraction)


def skewnorm_mc_rule(margin_values, labels, table, alpha_fwer=DEFAULT_ALPHA_FWER,
                     max_fraction=DEFAULT_MAX_FRACTION):
                                                                                   
    return _mc_rule(margin_values, labels, table, alpha_fwer, "skewnorm_envelope", max_fraction)


def student_t4_mc_rule(margin_values, labels, table, alpha_fwer=DEFAULT_ALPHA_FWER,
                       max_fraction=DEFAULT_MAX_FRACTION):
                                                                             
    return _mc_rule(margin_values, labels, table, alpha_fwer, "student_t4", max_fraction)


def calibrated_relative_rule(
    margin_values,
    labels,
    table,
    alpha_fwer=DEFAULT_ALPHA_FWER,
    k=DEFAULT_RELATIVE_K,
    max_fraction=DEFAULT_MAX_FRACTION,
):
                                                                            

                                                                              
                                                                               
                                                                            
                                                              
       
    margins, y = _inputs(margin_values, labels)
    cells = list(_cell_rows(margins, y))
    class_count = int(np.unique(y).size)
    party_count = int(margins.shape[1])
    alpha_cell = float(alpha_fwer) / max(1, class_count * party_count)
    ds = np.asarray([cell["ashman_d"] for cell in cells], dtype=np.float64)
    median = float(np.median(ds)) if ds.size else 0.0
    scale = float(np.median(np.abs(ds - median)) * 1.4826) if ds.size else 0.0
    relative_threshold = median + float(k) * scale
    thresholds = [
        max(critical_value(table, cell["n"], alpha_cell, "gaussian"), relative_threshold)
        for cell in cells
    ]
    removal, diagnostics = _result_from_cells(margins, y, cells, thresholds, max_fraction)
    for row in diagnostics:
        row.update({
            "null_family": "gaussian_plus_run_relative",
            "alpha_fwer": float(alpha_fwer),
            "alpha_cell_bonferroni": alpha_cell,
            "tested_cells": class_count * party_count,
            "relative_median": median,
            "relative_mad_scaled": scale,
            "relative_k": float(k),
        })
    return removal, diagnostics


def _hull_deviation(x, y, convex):
                                                                              
    hull = []
    for index in range(len(x)):
        hull.append(index)
        while len(hull) >= 3:
            a, b, c = hull[-3:]
            slope_ab = (y[b] - y[a]) / (x[b] - x[a])
            slope_bc = (y[c] - y[b]) / (x[c] - x[b])
            violates = slope_ab >= slope_bc if convex else slope_ab <= slope_bc
            if not violates:
                break
            hull.pop(-2)
    max_deviation = 0.0
    for a, b in zip(hull[:-1], hull[1:]):
        if b <= a + 1:
            continue
        fitted = y[a] + (y[b] - y[a]) * (x[a + 1:b] - x[a]) / (x[b] - x[a])
        delta = y[a + 1:b] - fitted if convex else fitted - y[a + 1:b]
        if delta.size:
            max_deviation = max(max_deviation, float(np.max(delta)))
    return max(0.0, max_deviation)


def hartigan_dip_statistic(values):
                                                                                

                                                                            
                                                                              
                                                                          
                                                                        
                                                                          
                                               
       
    sample = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(sample).all():
        raise ValueError("dip-test values must all be finite")
    if sample.size < 2:
        return 0.0
    unique, counts = np.unique(np.sort(sample), return_counts=True)
    n = int(counts.sum())
    if unique.size < 2:
        return 0.0
    before = np.cumsum(counts) - counts
    y = (before + 0.5 * counts) / float(n)
    if unique.size == 2:
                                                                             
                                                                
        return float(max(counts) / (2.0 * n))

    best = float("inf")
    for mode in range(unique.size):
        left_gap = (
            _hull_deviation(unique[:mode + 1], y[:mode + 1], convex=True)
            if mode >= 2 else 0.0
        )
        right_gap = (
            _hull_deviation(unique[mode:], y[mode:], convex=False)
            if unique.size - mode >= 3 else 0.0
        )
        best = min(best, 0.5 * max(left_gap, right_gap))
                                                                           
                                                                         
    return float(max(best, float(np.max(counts)) / (2.0 * n)))


def _dip_subsample(values, sample_size, seed):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size <= sample_size:
        return values
    rng = np.random.default_rng(seed)
    indices = rng.choice(values.size, size=int(sample_size), replace=False)
    return values[indices]


def dip_test_rule(
    margin_values,
    labels,
    table,
    alpha_fwer=DEFAULT_ALPHA_FWER,
    max_fraction=DEFAULT_MAX_FRACTION,
    sample_size=32,
    seed=20261026,
):
                                                                     

                                                                        
                                                                         
                                                                       
                                                                         
       
    margins, y = _inputs(margin_values, labels)
    cells = list(_cell_rows(margins, y))
    class_count = int(np.unique(y).size)
    party_count = int(margins.shape[1])
    alpha_cell = float(alpha_fwer) / max(1, class_count * party_count)
    statistics = []
    thresholds = []
    for cell in cells:
        effective_n = min(int(sample_size), cell["n"])
        cell_seed = int(seed + 1009 * cell["class"] + 9176 * cell["party"])
        values = _dip_subsample(cell["values"], effective_n, cell_seed)
        statistic = hartigan_dip_statistic(values)
        threshold = critical_value(table, effective_n, alpha_cell, "dip_uniform")
        statistics.append(statistic)
        thresholds.append(threshold)
                                                                              
                                                 
    removal = np.zeros(y.size, dtype=bool)
    diagnostics = []
    for cell, statistic, threshold in zip(cells, statistics, thresholds):
        triggered = (
            cell["cut"] is not None
            and statistic >= threshold
            and cell["upper_fraction"] <= float(max_fraction)
        )
        marked = np.zeros(cell["n"], dtype=bool)
        if triggered:
            marked = cell["values"] > cell["cut"]
            removal[cell["positions"]] |= marked
        diagnostics.append({
            "class": cell["class"],
            "party": cell["party"],
            "n": cell["n"],
            "ashman_d": cell["ashman_d"],
            "upper_fraction": cell["upper_fraction"],
            "cut": cell["cut"],
            "threshold": threshold,
            "dip_statistic": statistic,
            "dip_sample_size": min(int(sample_size), cell["n"]),
            "alpha_fwer": float(alpha_fwer),
            "alpha_cell_bonferroni": alpha_cell,
            "tested_cells": class_count * party_count,
            "triggered": bool(triggered),
            "rows_marked": int(marked.sum()),
        })
    return removal, diagnostics


def _best_split_d_batch(sorted_values):
                                                                                
    samples = np.asarray(sorted_values, dtype=np.float64)
    batch, n = samples.shape
    if n < 2:
        return np.zeros(batch), np.zeros(batch)
    prefix = np.cumsum(samples, axis=1, dtype=np.float64)
    prefix_sq = np.cumsum(samples * samples, axis=1, dtype=np.float64)
    k = np.arange(1, n, dtype=np.float64)[None, :]
    total = prefix[:, -1, None]
    mean_lo = prefix[:, :-1] / k
    mean_hi = (total - prefix[:, :-1]) / (n - k)
    between = k * (n - k) * (mean_hi - mean_lo) ** 2
    i = np.argmax(between, axis=1)
    row = np.arange(batch)
    n_lo = i + 1
    n_hi = n - n_lo
    lo_mean = mean_lo[row, i]
    hi_mean = mean_hi[row, i]
    lo_var = np.maximum(prefix_sq[row, i] / n_lo - lo_mean ** 2, 0.0)
    hi_var = np.maximum((prefix_sq[:, -1] - prefix_sq[row, i]) / n_hi - hi_mean ** 2, 0.0)
    d = np.sqrt(2.0) * np.abs(hi_mean - lo_mean) / np.sqrt(lo_var + hi_var + 1e-12)
    return d, n_hi / n


def _mc_samples(n, repetitions, family, rng, batch_size=128, skew_shape=8.0):
                                                                   
    for start in range(0, int(repetitions), int(batch_size)):
        count = min(int(batch_size), int(repetitions) - start)
        if family == "gaussian":
            sample = rng.standard_normal((count, int(n)))
        elif family == "skewnorm_positive":
            sample = skewnorm.rvs(skew_shape, size=(count, int(n)), random_state=rng)
        elif family == "skewnorm_negative":
            sample = skewnorm.rvs(-skew_shape, size=(count, int(n)), random_state=rng)
        elif family == "student_t4":
            sample = rng.standard_t(df=4, size=(count, int(n)))
        else:
            raise ValueError(f"unknown Monte-Carlo family {family!r}")
        sample.sort(axis=1)
        d, upper_fraction = _best_split_d_batch(sample)
        yield d[upper_fraction <= 0.5]


def _upper_mc_quantile(values, alpha, confidence_z=1.645):
                                                                              
    values = np.asarray(values, dtype=np.float64)
    if values.size < 100:
        raise ValueError("too few Monte-Carlo draws satisfy the minority condition")
    mc_margin = confidence_z * np.sqrt(float(alpha) * (1.0 - float(alpha)) / values.size)
    effective_alpha = max(np.finfo(float).eps, float(alpha) - mc_margin)
    return float(np.quantile(values, 1.0 - effective_alpha, method="higher"))


def _monotonize_critical_rows(rows):
                                                                      
    result = [dict(row) for row in rows]
    for family in sorted({r["family"] for r in result}):
        family_rows = [r for r in result if r["family"] == family]
        ns = sorted({int(r["n"]) for r in family_rows})
        alphas = sorted({float(r["alpha"]) for r in family_rows})
        matrix = np.asarray([
            [next(r["critical_value"] for r in family_rows if int(r["n"]) == n and float(r["alpha"]) == a)
             for a in alphas]
            for n in ns
        ], dtype=np.float64)
                                                                  
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1] - 2, -1, -1):
                matrix[i, j] = max(matrix[i, j], matrix[i, j + 1])
                                                                          
                                                                              
                                             
        for i in range(1, matrix.shape[0]):
            if family == "student_t4":
                matrix[i] = np.maximum(matrix[i], matrix[i - 1])
            else:
                matrix[i] = np.minimum(matrix[i], matrix[i - 1])
        for i, n in enumerate(ns):
            for j, alpha in enumerate(alphas):
                for row in result:
                    if row["family"] == family and int(row["n"]) == n and float(row["alpha"]) == alpha:
                        row["critical_value"] = float(matrix[i, j])
    return result


def monte_carlo_critical_table(
    sample_sizes: Iterable[int],
    alpha_levels: Iterable[float],
    repetitions=50000,
    seed=20261026,
    batch_size=128,
    families=("gaussian", "skewnorm_envelope"),
):
                                                                              

                                                                             
                                                                          
                                                                          
                                                                          
                                                                                              
                                                                    
                                                                         
                                                                    
       
    sizes = sorted({int(n) for n in sample_sizes})
    alphas = sorted({float(a) for a in alpha_levels})
    if not sizes or any(n < 2 for n in sizes):
        raise ValueError("sample_sizes must contain integers >= 2")
    if not alphas or any(not 0.0 < a < 1.0 for a in alphas):
        raise ValueError("alpha_levels must lie in (0, 1)")
    rows = []
    for n_index, n in enumerate(sizes):
        for family in families:
            if family == "dip_uniform":
                rng = np.random.default_rng(seed + n_index * 1009 + 700001)
                dip_values = np.empty(int(repetitions), dtype=np.float64)
                for draw in range(int(repetitions)):
                    dip_values[draw] = hartigan_dip_statistic(rng.random(int(n)))
                for alpha in alphas:
                    rows.append({
                        "family": family,
                        "n": n,
                        "alpha": alpha,
                        "critical_value": _upper_mc_quantile(dip_values, alpha),
                        "repetitions_per_shape": int(repetitions),
                        "minority_draws_min": int(repetitions),
                        "confidence": 0.95,
                        "seed": int(seed + n_index * 1009 + 700001),
                    })
                continue
            source_families = (
                ["gaussian"] if family == "gaussian"
                else ["gaussian", "skewnorm_positive"] if family == "skewnorm_envelope"
                else ["student_t4"] if family == "student_t4"
                else None
            )
            if source_families is None:
                raise ValueError(f"unknown null family {family!r}")
            source_values = []
            for source_index, source_family in enumerate(source_families):
                rng = np.random.default_rng(seed + n_index * 1009 + source_index * 100003)
                batches = list(_mc_samples(n, repetitions, source_family, rng, batch_size))
                source_values.append(np.concatenate(batches) if batches else np.empty(0))
            for alpha in alphas:
                source_thresholds = [
                    _upper_mc_quantile(values, alpha) for values in source_values
                ]
                rows.append({
                    "family": family,
                    "n": n,
                    "alpha": alpha,
                    "critical_value": max(source_thresholds),
                    "repetitions_per_shape": int(repetitions),
                    "minority_draws_min": min(v.size for v in source_values),
                    "confidence": 0.95,
                    "seed": int(seed + n_index * 1009),
                })
    return _monotonize_critical_rows(rows)


def write_critical_table(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "family", "n", "alpha", "critical_value", "repetitions_per_shape",
        "minority_draws_min", "confidence", "seed",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
