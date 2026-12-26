"""Staggered enrollment, pooled Kaplan-Meier imputation and TITE comparators."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import betaincc

from .designs import (
    Decision,
    _iso,
    _prior,
    _probabilities,
    _result,
    _transition,
    select_dt_mtd,
)
from .dgm import copula_uniforms
from .thresholds import cran_comparison


def kaplan_meier_survival(
    times: ArrayLike, events: ArrayLike, eval_times: ArrayLike
) -> np.ndarray:
    """Right-continuous product limit, with failures before tied censorings."""
    t, e = np.asarray(times, float), np.asarray(events)
    if (
        t.ndim != 1
        or e.shape != t.shape
        or not np.all(np.isfinite(t) & (t >= 0))
        or not np.isin(e, [0, 1]).all()
    ):
        raise ValueError("Invalid survival observations")
    grid, inv, counts = np.unique(t, return_inverse=True, return_counts=True)
    deaths = np.bincount(inv.ravel(), weights=e, minlength=len(grid))
    risk = counts[::-1].cumsum()[::-1]
    survival = np.r_[1.0, np.cumprod(1 - deaths / risk)]
    return survival[np.searchsorted(grid, eval_times, side="right")]


def fractional_pro_counts(
    doses: ArrayLike,
    followup: ArrayLike,
    onsets: ArrayLike,
    window: float,
    n_doses: int | None = None,
    *,
    km_tol: float = 0.0,
) -> np.ndarray:
    """Aggregate fractional events by one-based dose. Times are since enrollment."""
    d, u, t = np.asarray(doses), np.asarray(followup, float), np.asarray(onsets, float)
    if (
        window <= 0
        or d.ndim != 1
        or d.shape != u.shape
        or d.shape != t.shape
        or not np.all((d >= 1) & (d % 1 == 0) & (u >= 0) & (t >= 0))
    ):
        raise ValueError("Invalid follow-up data")
    J = int(d.max(initial=0)) if n_doses is None else n_doses
    if np.any(d > J):
        raise ValueError("Dose outside study")
    u = np.minimum(u, window)
    seen = t <= u
    pending = (~seen) & (u < window)
    y = seen.astype(float)
    if pending.any() and seen.any():
        survival = kaplan_meier_survival(
            np.minimum(t, u), seen, np.r_[u[pending] + km_tol, window]
        )
        s = survival[:-1]
        y[pending] = np.clip(
            np.divide(s - survival[-1], s, out=np.zeros_like(s), where=s > 0), 0, 1
        )
    return np.bincount(d.astype(int) - 1, weights=y, minlength=J)


def generate_arrivals(n: int, rate: float, rng=None) -> np.ndarray:
    """Poisson arrival epochs measured from study opening."""
    if rate <= 0:
        raise ValueError("Nonpositive accrual rate")
    return np.random.default_rng(rng).exponential(1 / rate, n).cumsum()


def weibull_onsets(
    probabilities: ArrayLike, windows: ArrayLike, kappa: float, uniforms: ArrayLike
) -> np.ndarray:
    """Invert Weibull CDFs calibrated to each window risk. Infinity denotes no DLT."""
    p, w, u = np.broadcast_arrays(probabilities, windows, uniforms)
    if kappa <= 0 or not np.all((p >= 0) & (p <= 1) & (w > 0) & (u >= 0) & (u < 1)):
        raise ValueError("Invalid Weibull parameters")
    out = np.full(p.shape, np.inf)
    ix = u < p
    with np.errstate(divide="ignore"):
        out[ix] = w[ix] * (np.log1p(-u[ix]) / np.log1p(-p[ix])) ** (1 / kappa)
    return out


def _acfo(current, m, x, phi, banned, tau, cache):
    """Fang et al., Eq. 3 and Table 2. Sum comparisons on each available side."""
    k = current - 1

    def vote(indices, right):
        odds = threshold = 0.0
        for j in indices:
            a, b = (k, j) if right else (j, k)
            v, g = cran_comparison(x[a], int(m[a]), x[b], int(m[b]), phi, right)
            odds += v
            threshold += g
        return odds > threshold

    left = vote(range(k), False)
    right = current + 1 not in banned and vote(range(k + 1, len(m)), True)
    return Decision(current + int(right) - int(left), banned, left, right)


def _delayed_decision(
    current, m, xs, phi_c, phi_p, banned, tau, cache_c, cache_p, *, observed, **options
):
    """Screen fractional clinician counts for f-aCFO and observed counts for PRO-CFO."""
    if len(xs) == 1:
        banned = frozenset()  # aCFO re-evaluates imputed safety at every cohort.
    for j, n in enumerate(m):
        if j + 1 in banned:
            break  # eliminated doses always form a suffix
        if n >= 3 and any(
            betaincc(phi + x[j], (1 - phi) + (n - x[j]), phi) >= tau
            for x, phi in zip(xs if len(xs) == 1 else observed, (phi_c, phi_p))
        ):
            banned = frozenset(range(j + 1, len(m) + 1))
            if current in banned:
                return Decision(current - 1 if len(xs) == 1 and j else j, banned)
            break
    if len(xs) == 1:
        return _acfo(current, m, xs[0], phi_c, banned, tau, cache_c)
    return _transition(
        current,
        m,
        [(xs[0], phi_c, cache_c), (xs[1], phi_p, cache_p)],
        banned,
        tau,
        options.pop("use_coherence_guard", True),
        options.pop("escalation_rule", "and"),
        safety_checked=True,
        **options,
    )


def run_delayed_trial(
    design_name: str,
    p_c: ArrayLike,
    p_p: ArrayLike,
    phi_c: float = 0.25,
    phi_p: float = 0.35,
    n_cohorts: int = 10,
    cohort_size: int = 3,
    rho: float = 0,
    rng=None,
    *,
    T_c: float = 1.0,
    T_p: float = 2.0,
    rate: float = 2.0,
    kappa: float = 1.0,
    tte_para: float | None = None,
    arrivals=None,
    uniforms=None,
    suspend: bool = False,
    min_complete: float = 0.0,
    min_pro_frac: float = 0.5,
    minwin: float = 1.0,
    tite_post_stop_enrollment: bool = True,
    tau_elim: float = 0.95,
    gam: float = 0.5,
    trajectory: bool = False,
    cache_c=None,
    cache_p=None,
    mtd_selector: str = "posterior_prob",
    **options,
) -> dict:
    """Matched patient arrivals with queues shifted by any enrollment pause.

    f-aCFO reviews cohorts. f-PRO-CFO reviews arrivals after cohort one. min_complete requires
    a fraction of current-dose patients to finish the clinician window.
    For f-aCFO, tte_para specifies the fraction of DLTs by half-window.
    Duration includes both follow-up windows for every method.
    TITE-ISO uses the matched cutoff by default (published example .99999).
    For phi_p >= 0.5, iso_prior substitutes the binary patient prior
    because the TITE quantile 2*phi_p lies outside the open unit interval.
    For replication, onetitecdp unconditionally counts the next arrival after
    an interim stop. Set tite_post_stop_enrollment=False for immediate closure.
    The extra patient has no decision and is excluded from the decision trace.
    """
    name = design_name.lower()
    if name not in ("f-pro-cfo", "pro-cfo", "tite-pro-iso", "f-acfo"):
        raise ValueError("Unknown delayed design")
    iso = name == "tite-pro-iso"
    single = name == "f-acfo"
    blind_esc_p = False
    if single:
        mtd_selector = "cfo_isotonic"
    if not single and not iso:
        anchor = options.pop("alpha_11", None)
        if anchor is not None:
            _prior(phi_c, phi_p, anchor)
    p = _probabilities(p_c, p_p)
    J = len(p)
    windows = np.array([T_c, T_p])
    N = n_cohorts * cohort_size
    if (
        min(n_cohorts, cohort_size) < 1
        or not 0 < tau_elim < 1
        or not 0 < T_c <= T_p
        or not 0 <= min_complete <= 1
        or not 0 <= min_pro_frac <= 1
        or minwin < 0
    ):
        raise ValueError("Invalid sample size or window")
    rng = np.random.default_rng(rng)
    epochs = (
        generate_arrivals(N, rate, rng)
        if arrivals is None
        else np.asarray(arrivals, float).copy()
    )
    draws = copula_uniforms(N, rho, rng) if uniforms is None else np.asarray(uniforms)
    if (
        epochs.shape != (N,)
        or not np.all(np.isfinite(epochs) & (epochs >= 0))
        or np.any(np.diff(epochs) < 0)
        or draws.shape != (N, 2)
    ):
        raise ValueError("Invalid matched stream")
    shapes = np.full(J, kappa, dtype=float)
    if tte_para is not None:
        if (
            not single
            or not 0 < tte_para < 1
            or np.any((p[:, 0] <= 0) | (p[:, 0] >= 1))
        ):
            raise ValueError(
                "Fang half-window calibration requires interior f-aCFO risks"
            )
        shapes = np.log2(np.log1p(-p[:, 0]) / np.log1p(-tte_para * p[:, 0]))
    onset = np.empty((N, 2))
    dose = np.empty(N, int)
    current = 1
    banned = frozenset()
    trace = [] if trajectory else None
    step = cohort_size if single or name == "pro-cfo" else 1
    first = 1 if iso else cohort_size
    for end in range(first, N + 1, step):
        block = slice(0 if end == first else end - step, end)
        dose[block] = current
        onset[block] = weibull_onsets(
            p[current - 1], windows, shapes[current - 1], draws[block]
        )
        start = epochs[:end]
        t = onset[:end]
        d = dose[:end]
        m = np.bincount(d, minlength=J + 1)[1:]
        final = end == N
        now = start[-1] + T_p if final else epochs[end]
        if name == "pro-cfo":
            now = start[-1] + T_p
        if not final and name in ("f-pro-cfo", "f-acfo"):
            mask = d == current
            if suspend:
                known = np.sort(start[mask] + np.minimum(t[mask, 0], T_c))
                now = max(now, known[(len(known) - 1) // 2])
            if min_complete:
                now = max(
                    now, start[mask][int(np.ceil(mask.sum() * min_complete)) - 1] + T_c
                )
        age = now - start
        age = np.where(
            age >= T_p - 1e-12, T_p, np.where(abs(age - T_c) < 1e-12, T_c, age)
        )
        # Compare event epochs on the same clock as the suspension release.
        # Subtracting enrollment can otherwise lose a failure at that instant.
        t = np.where(start[:, None] + t <= now, np.minimum(t, age[:, None]), t)
        if iso:
            xs, weights, eligible = [], [], []
            for s, w in enumerate(windows):
                seen = t[:, s] <= age
                weight = np.where(seen, 1.0, np.minimum(age / w, 1))
                xs.append(np.bincount(d - 1, weights=seen, minlength=J))
                weights.append(np.bincount(d - 1, weights=weight, minlength=J))
                eligible.append(
                    np.bincount(
                        d - 1,
                        weights=(~seen) & (np.minimum(age, w) >= minwin),
                        minlength=J,
                    )
                    > 0
                )
            nxt, selected = _iso(
                current, m, xs, (phi_c, phi_p), tau_elim, gam, weights, eligible
            )
            decision = Decision(nxt)
        else:
            xs = [
                fractional_pro_counts(
                    d, age, t[:, s], w, J, km_tol=1e-5 if single else 0.0
                )
                for s, w in enumerate(windows)
                if not single or s == 0
            ]
            observed = [
                np.bincount(d - 1, weights=t[:, s] <= age, minlength=J)
                for s in range(len(xs))
            ]
            decision = _delayed_decision(
                current,
                m,
                xs,
                phi_c,
                phi_p,
                banned,
                tau_elim,
                cache_c,
                cache_p,
                observed=observed,
                **options,
            )
            if (
                decision.next_dose > current
                and not m[current]
                and (
                    m[current - 1] < cohort_size
                    or (
                        name == "f-pro-cfo"
                        and not final
                        and not np.any(
                            (age[mask] >= min_pro_frac * T_p - 1e-12)
                            | (t[mask, 1] <= age[mask])
                        )
                    )
                )
            ):
                decision = Decision(
                    current, decision.eliminated, decision.v_L, False, decision.odds
                )
            banned = decision.eliminated
            if final and decision.next_dose:
                # Both windows have closed and the all-dose safety scan has run.
                selected = select_dt_mtd(
                    m,
                    observed[0],
                    None if single else observed[1],
                    phi_c,
                    phi_p,
                    eliminated=banned,
                    mtd_selector=mtd_selector,
                    tau_elim=tau_elim,
                )
        if not final and decision.next_dose > current and not m[decision.next_dose - 1]:
            mask = d == current
            if not np.any((age[mask] >= 0.5 * T_p - 1e-12) | (t[mask, 1] <= age[mask])):
                blind_esc_p = True
        if trajectory:
            trace.append(
                {"dose": current, "time": now, "decision": decision, "counts": xs}
            )
        if not decision.next_dose:
            selected = 0
            if iso and not final and tite_post_stop_enrollment:
                # The R script appends one last patient outside its interim loop.
                dose[end] = current
                onset[end] = weibull_onsets(p[current - 1], windows, kappa, draws[end])
                start, d, t = epochs[: end + 1], dose[: end + 1], onset[: end + 1]
            break
        if not final and now > epochs[end]:
            epochs[end:] += now - epochs[end]
        current = decision.next_dose
    # Complete ascertainment for reporting, never for interim decisions.
    events = np.isfinite(t)
    cells = np.zeros((J, 4), int)
    np.add.at(cells, (d - 1, events[:, 0] + 2 * events[:, 1]), 1)
    return dict(
        **_result(selected, cells, trace, N),
        blind_esc_p=blind_esc_p,
        decision_time=float(now),
        duration=float(max(now, start[-1] + T_p)),
        enrollment_times=start.copy(),
        doses=d.copy(),
    )
