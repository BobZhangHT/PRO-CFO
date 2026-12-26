"""ADEMP operating characteristics, equally weighted across independent trials."""

from collections.abc import Iterable

import numpy as np


def summarize_trials(
    trials: Iterable[dict],
    true_mtd: int,
    n_planned=None,
    p_c=None,
    p_p=None,
    phi_c=0.25,
    phi_p=0.35,
) -> dict[str, float]:
    """Percentages and MCSEs in percentage points. Duration uses the accrual unit.

    Supply both true curves for target exceedance. For no acceptable dose, nonselection is correct and every allocation is overdose.
    Binary MCSE uses the binomial plug-in formula. Other means use replicate SD.
    """
    rows = list(trials)
    if len(rows) < 2:
        raise ValueError("MCSE requires at least two trials")
    a = np.stack([r["allocations"] for r in rows])
    n = a.sum(1)
    if not 0 <= true_mtd <= a.shape[1] or np.any(n <= 0):
        raise ValueError("Invalid trial or true MTD")
    selected = np.array([r["selected_dose"] for r in rows])
    out = {}

    def add(key, x, binary=False, scale=100.0):
        mu = np.mean(x)
        sd = np.sqrt(mu * (1 - mu)) if binary else np.std(x, ddof=1)
        out[key] = float(scale * mu)
        out[key + "_mcse"] = float(scale * sd / np.sqrt(len(rows)))

    add("pcs", selected == true_mtd, True)
    add("mtd_allocation", a[:, true_mtd - 1] / n if true_mtd else np.zeros_like(n))
    add("overdose_selection", selected > true_mtd, True)
    add("overdose_allocation", a[:, true_mtd:].sum(1) / n)
    for endpoint in ("c", "p"):
        add(
            "dlt_" + endpoint,
            np.array([np.sum(r["dlts_" + endpoint]) for r in rows]) / n,
        )
    planned = (
        np.array([r["n_planned"] for r in rows]) if n_planned is None else n_planned
    )
    if np.any(n > planned):
        raise ValueError("Enrollment exceeds planned size")
    add("nonselection_pct", selected == 0, True)
    add("early_stop_pct", (selected == 0) & (n < planned), True)
    add("mean_n", n, scale=1.0)
    if p_c is not None or p_p is not None:
        exceed = target_exceed_mask(p_c, p_p, phi_c, phi_p)
        add("target_exceed_alloc_pct", a[:, exceed].sum(1) / n)
    if any("duration" in r for r in rows):
        add("mean_duration", [r["duration"] for r in rows], scale=1.0)
    return out


def target_exceed_mask(p_c, p_p, phi_c, phi_p):
    return (np.asarray(p_c) > phi_c) | (np.asarray(p_p) > phi_p)
