"""Cohort transitions and matched binary trials. Doses are one-based, zero means stop."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.special import betainc, betaincc, betaincinv

from .dgm import copula_uniforms
from .thresholds import (
    CFOThresholdCache,
    boin_boundaries,
    comparison,
    cran_comparison,
    pava,
)


@dataclass(frozen=True)
class Decision:
    next_dose: int
    eliminated: frozenset[int] = frozenset()
    v_L: bool = False
    v_R: bool = False
    # Per source (left OR, right OR), None for unavailable comparisons.
    odds: tuple = ()


def _prior(c, p, a):
    a = c * p if a is None else a
    if not max(0, c + p - 1) < a < min(c, p):
        raise ValueError("Invalid Dirichlet anchor")
    alpha = np.array([1 - c - p + a, c - a, p - a, a], float)
    if not np.all(np.isfinite(alpha) & (alpha > 0)):
        raise ValueError("Invalid Dirichlet anchor")
    return alpha


def joint_dirichlet_posterior(
    n_cells: ArrayLike,
    phi_c: float = 0.25,
    phi_p: float = 0.35,
    alpha_11: float | None = None,
    level: float = 0.95,
) -> dict:
    """Posterior shapes and equal-tailed interval for P(P=1 | C=0), cells 00,10,01,11."""
    n = np.asarray(n_cells)
    if n.shape != (4,) or not np.all((n >= 0) & (n % 1 == 0)) or not 0 < level < 1:
        raise ValueError("Invalid cells or interval level")
    q = n + _prior(phi_c, phi_p, alpha_11)

    def marginal(x, phi):
        return (phi + x, (1 - phi) + (n.sum() - x))

    return {
        "alpha": q,
        "marginal_c": marginal(n[1] + n[3], phi_c),
        "marginal_p": marginal(n[2] + n[3], phi_p),
        "discordance_mean": q[2] / (q[0] + q[2]),
        "discordance_ci": tuple(
            betaincinv(q[2], q[0], [(1 - level) / 2, (1 + level) / 2])
        ),
    }


Cache = CFOThresholdCache | None


def _transition(
    current,
    m,
    sources,
    eliminated,
    tau,
    guard,
    rule,
    boin=False,
    safety_checked=False,
    untried_rule: str = "and",
    prior_shape: str = "order",
) -> Decision:
    k = current - 1
    J = len(m)
    banned = frozenset(eliminated)
    if (
        not 0 <= k < J
        or current in banned
        or m[k] <= 0
        or not 0 < tau < 1
        or rule not in ("and", "relaxed")
        or untried_rule not in ("and", "geom")
    ):
        raise ValueError("Invalid current dose or decision settings")
    single = len(sources) == 1
    for x, phi, _ in sources:
        if (
            len(x) != J
            or not 0 < phi < 1
            or any(not 0 <= v <= s or int(s) != s for v, s in zip(x, m))
        ):
            raise ValueError("Invalid counts or target")
    n = int(m[k])
    if single and not guard and not boin and not safety_checked:
        x, phi, cache = sources[0]
        if cache is not None and (
            cache.phi != phi or cache.prior_shape != "uniform" or max(m) > cache.m_max
        ):
            raise ValueError("Cache mismatch")
        for j in range(max(k - 1, 0), min(k + 2, J)):
            if m[j] >= 3 and betaincc(phi + x[j], 1 - phi + (m[j] - x[j]), phi) >= tau:
                banned = banned.union(range(j + 1, J + 1))
                if j <= k:
                    return Decision(k, banned)
                break
    elif not safety_checked and n >= 3:
        for x, phi, _ in sources:
            uniform = boin and single
            a, b = (1, 1) if uniform else (phi, 1 - phi)
            prob = betaincc(a + x[k], b + (n - x[k]), phi)
            if prob > tau or (not uniform and prob == tau):
                return Decision(k, banned.union(range(current, J + 1)))
    left = k > 0 and k not in banned
    right = current < J and current + 1 not in banned
    geometric = untried_rule == "geom" and not (boin or single)
    product = 1.0
    down, up, under, over, odds = [], [], [], [], []
    for x, phi, cache in sources:
        rate = x[k] / n
        under.append(rate < phi - 1e-12)
        over.append(rate > phi + 1e-12)
        if boin:
            e, d = boin_boundaries(phi)
            down.append(left and rate > d + 1e-12)
            up.append(right and rate <= e + 1e-12)
        else:

            def compare(x, m, y, n, phi, right, cache, prior):
                if single and not guard:
                    return cran_comparison(x, m, y, n, phi, right)
                return comparison(x, m, y, n, phi, right, cache, prior)

            l = r = None
            if left:
                l, gl = compare(
                    x[k - 1], int(m[k - 1]), x[k], n, phi, False, cache, prior_shape
                )
            if right:
                r, gr = compare(
                    x[k], n, x[k + 1], int(m[k + 1]), phi, True, cache, prior_shape
                )
                if geometric and m[k + 1] == 0:
                    product *= r / max(gr, 1e-15)
            down.append(left and l > gl * (1 + 1e-12))
            up.append(right and r > gr * (1 + 1e-12))
            odds.append((l, r))
    vl = any(down)
    if geometric:
        vr = product > 1.0 if right and m[k + 1] == 0 else all(up)
    else:
        vr = all(up) if rule == "and" else any(up) and not vl and all(under)
    if guard:
        vl = vl and any(over)
        vr = vr and all(under)
    if single and vl and vr:  # Jin & Yin Table 1
        vl = vr = False
    return Decision(
        current + (-1 if vl else 1 if vr else 0),
        banned,
        bool(vl),
        bool(vr),
        tuple(odds),
    )


def pro_cfo_next_dose(
    current: int,
    m: ArrayLike,
    x_c: ArrayLike,
    x_p: ArrayLike,
    phi_c: float = 0.25,
    phi_p: float = 0.35,
    *,
    eliminated=(),
    tau_elim: float = 0.95,
    use_coherence_guard: bool = True,
    escalation_rule: str = "and",
    untried_rule: str = "and",
    prior_shape: str = "order",
    alpha_11: float | None = None,
    cache_c: Cache = None,
    cache_p: Cache = None,
) -> Decision:
    """Apply dual safety elimination, then aggregate adjacent ordered-odds votes."""
    if alpha_11 is not None:
        _prior(phi_c, phi_p, alpha_11)
    return _transition(
        current,
        m,
        [(x_c, phi_c, cache_c), (x_p, phi_p, cache_p)],
        eliminated,
        tau_elim,
        use_coherence_guard,
        escalation_rule,
        untried_rule=untried_rule,
        prior_shape=prior_shape,
    )


def cfo_next_dose(
    current: int,
    m: ArrayLike,
    x_c: ArrayLike,
    phi_c: float = 0.25,
    *,
    eliminated=(),
    tau_elim: float = 0.95,
    use_coherence_guard: bool = False,
    cache_c: Cache = None,
) -> Decision:
    """CRAN CFO by default. Guarded reduction uses full-support uniform thresholds."""
    return _transition(
        current,
        m,
        [(x_c, phi_c, cache_c)],
        eliminated,
        tau_elim,
        use_coherence_guard,
        "and",
        prior_shape="uniform",
    )


def boin_next_dose(
    current: int,
    m: ArrayLike,
    x_c: ArrayLike,
    phi_c: float = 0.25,
    *,
    eliminated=(),
    tau_elim: float = 0.95,
) -> Decision:
    """Clinician-only BOIN with strict uniform-prior elimination."""
    return _transition(
        current, m, [(x_c, phi_c, None)], eliminated, tau_elim, False, "and", True
    )


def pro_boin_next_dose(
    current: int,
    m: ArrayLike,
    x_c: ArrayLike,
    x_p: ArrayLike,
    phi_c: float = 0.25,
    phi_p: float = 0.35,
    *,
    eliminated=(),
    tau_elim: float = 0.95,
) -> Decision:
    """Use BOIN boundaries with PRO-CFO dual Beta(phi, 1-phi) elimination at >= tau."""
    return _transition(
        current,
        m,
        [(x_c, phi_c, None), (x_p, phi_p, None)],
        eliminated,
        tau_elim,
        True,
        "and",
        True,
    )


def _pick_closest(values, target, idx) -> int:
    """Return a one-based dose, breaking ties downward only if all exceed target."""
    values = np.asarray(values)
    loss = np.abs(values - target)
    ties = np.flatnonzero(loss <= loss.min() + 1e-12)
    lower = ties[values[ties] <= target + 1e-12]
    i = lower[-1] if len(lower) else ties[0]
    return int(idx[i]) + 1


def select_dt_mtd(
    m: ArrayLike,
    x_c: ArrayLike,
    x_p: ArrayLike | None = None,
    phi_c: float = 0.25,
    phi_p: float = 0.35,
    *,
    eliminated=(),
    mtd_selector: str = "posterior_prob",
    boin: bool = False,
    tau_elim: float = 0.95,
) -> int:
    """Restrict PAVA to eligible tried doses. Omit x_p for clinician-only selection."""
    m = np.asarray(m)
    cfo = mtd_selector == "cfo_isotonic"
    if x_p is None and (cfo or boin):
        a, b = (phi_c, 1 - phi_c) if cfo else (1, 1)
        y = np.asarray(x_c)
        unsafe = np.flatnonzero(
            (m >= 3) & (betaincc(a + y, b + (m - y), phi_c) > tau_elim)
        )
        if unsafe.size:
            eliminated = set(eliminated).union(range(unsafe[0] + 1, len(m) + 1))
    idx = np.array(
        [i for i, n in enumerate(m) if n > 0 and i + 1 not in eliminated], int
    )
    if not len(idx):
        return 0
    n = m[idx]

    if mtd_selector not in (
        "posterior_prob",
        "normalized_load",
        "component_min",
        "cfo_isotonic",
    ):
        raise ValueError("Unknown selector")
    posterior = not boin and mtd_selector == "posterior_prob"

    def fit(x, phi):
        y = np.asarray(x)[idx]
        if cfo or boin or mtd_selector == "component_min":
            a, b = (phi, 1 - phi) if cfo else (0.05, 0.05)
            total = n + a + b
            var = (y + a) * (n - y + b) / (total**2 * (total + 1))
            return pava((y + a) / total, 1 / var) + np.arange(1, len(n) + 1) * 1e-10
        if posterior:
            return pava(betaincc(phi + y, (1 - phi) + (n - y), phi), n)
        mu = (y + 0.05) / (n + 0.1)
        return pava(mu, n)

    c = fit(x_c, phi_c)
    if not boin and mtd_selector == "normalized_load":
        load = c / phi_c
        if x_p is not None:
            load = np.maximum(load, fit(x_p, phi_p) / phi_p)
        return _pick_closest(load, 1.0, idx)
    if cfo or boin or mtd_selector == "component_min":
        kc = int(idx[np.argmin(abs(c - phi_c))]) + 1
        if x_p is None:
            return kc
        return min(kc, int(idx[np.argmin(abs(fit(x_p, phi_p) - phi_p))]) + 1)
    kc = _pick_closest(c, 0.5 if posterior else phi_c, idx)
    if x_p is None:
        return kc
    kp = _pick_closest(fit(x_p, phi_p), 0.5 if posterior else phi_p, idx)
    return min(kc, kp)


@lru_cache(64)
def iso_prior(
    phi: float, patient: bool = False, tite: bool = False
) -> tuple[float, float]:
    """Mean-constrained Beta prior from procdp or onetitecdp.

    Adaptation for TITE-PRO-ISO at patient targets such as 0.55:
    when 2*phi >= 1, the TITE 95th percentile is infeasible. Use the
    binary patient prior with 90th percentile 1.5*phi and mean phi.
    """
    binary_patient = patient and (not tite or 2 * phi >= 1)
    mult, q = (1.5, 0.90) if binary_patient else (2, 0.95)
    if not 0 < phi < 1 / mult:
        raise ValueError("ISO quantile outside (0,1)")
    ratio = phi / (1 - phi)
    b = brentq(lambda b: betainc(ratio * b, b, mult * phi) - q, 0.0001, 100)
    return ratio * b, b


def _iso(
    current,
    m,
    xs,
    targets,
    tau,
    gam,
    weights=None,
    eligible=None,
    *,
    text_prior=False,
    disable_stop=False,
):
    """Return next dose and final suggestion separately, following wagesn/PRO-ISO."""
    tite = weights is not None
    tried = np.flatnonzero(m)
    moves = []
    choices = []
    for s, (x, phi) in enumerate(zip(xs, targets)):
        a, b = iso_prior(phi, bool(s), tite or text_prior)
        n = weights[s] if tite else m
        if not disable_stop and betaincc(a + x[0], b + n[0] - x[0], phi) > tau:
            return 0, 0
        if not tite and len(tried) < len(m) and not x.any():
            moves.append(current + 1)
            choices.append(current + 1)
            continue
        y, z = x[tried], n[tried]
        med = (
            betaincinv(a + y, b + z - y, 0.5)
            if tite
            else (y + a - 1 / 3) / (z + a + b - 2 / 3)
        )
        fit = pava(med, m[tried])
        loss = np.where(fit > phi, (1 - gam) * (fit - phi), gam * (phi - fit))
        ties = np.flatnonzero(loss == loss.min())
        i = ties[0] if np.all(fit[ties] > phi) else ties[-1]
        k = int(tried[i] + 1)
        choices.append(k)
        advance = (
            fit[i] < phi
            and k < len(m)
            and m[k] == 0
            and (eligible is None or eligible[s][k - 1])
        )
        moves.append(k + int(advance))
    return min(moves), min(choices)


def _probabilities(p_c, p_p):
    p = np.stack([p_c, p_p], axis=1)
    if p.ndim != 2 or len(p) < 2 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid dose curves")
    return p


def _result(selected, cells, trace, n_planned):
    return {
        "selected_dose": int(selected),
        "stopped_early": bool(selected == 0 and cells.sum() < n_planned),
        "n_planned": n_planned,
        "allocations": cells.sum(1),
        "dlts_c": cells[:, 1] + cells[:, 3],
        "dlts_p": cells[:, 2] + cells[:, 3],
        "cell_counts": cells,
        "trajectory": trace,
    }


def run_binary_trial(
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
    outcomes=None,
    uniforms=None,
    trajectory: bool = False,
    tau_elim: float = 0.95,
    gam: float = 0.5,
    mtd_selector: str | None = None,
    **options,
) -> dict:
    """Matched binary pairs shaped (cohorts,size,2) or (cohorts,size,J,2).

    Alternatively supply shared uniforms of shape (cohorts,size,2).
    """
    p = _probabilities(p_c, p_p)
    J = len(p)
    if min(n_cohorts, cohort_size) < 1:
        raise ValueError("Empty trial")
    name = design_name.lower()
    if mtd_selector is None:
        mtd_selector = "cfo_isotonic" if name == "cfo" else "posterior_prob"
    matched = name == "pro-boin-postprob"
    text_prior = name == "pro-iso-text"
    disable_stop = name == "pro-iso-nostop"
    if matched:
        name = "pro-boin"
        mtd_selector = "posterior_prob"
    if text_prior or disable_stop:
        name = "pro-iso"
    if name == "pro-cfo-unifprior":
        options["prior_shape"] = "uniform"
    elif name == "pro-cfo-loadsel":
        mtd_selector = "normalized_load"
    elif name in ("pro-cfo-minsel", "pro-cfo-ratemin"):
        mtd_selector = "component_min"
    elif name == "pro-cfo-noguard":
        options["use_coherence_guard"] = False
    elif name == "pro-cfo-relaxed":
        options["escalation_rule"] = "relaxed"
    elif name == "pro-cfo-geomuntried":
        options["untried_rule"] = "geom"
    elif name.startswith("pro-cfo-"):
        raise ValueError("Unknown binary design")
    if name.startswith("pro-cfo-"):
        name = "pro-cfo"
    rules = {
        "cfo": cfo_next_dose,
        "boin": boin_next_dose,
        "pro-cfo": pro_cfo_next_dose,
        "pro-boin": pro_boin_next_dose,
    }
    if name not in rules and name != "pro-iso":
        raise ValueError("Unknown binary design")
    dual = name.startswith("pro-")
    shape = (n_cohorts, cohort_size)
    if outcomes is None:
        u = (
            copula_uniforms(shape, rho, rng)
            if uniforms is None
            else np.asarray(uniforms)
        )
        if u.shape != shape + (2,) or not np.all((u >= 0) & (u <= 1)):
            raise ValueError("Invalid uniforms")
    else:
        outcomes = np.asarray(outcomes)
        if (
            uniforms is not None
            or outcomes.shape not in (shape + (2,), shape + (J, 2))
            or not np.isin(outcomes, [0, 1]).all()
        ):
            raise ValueError("Invalid matched outcomes")
    cells = np.zeros((J, 4), int)
    m, xc, xp = np.zeros((3, J), int)
    trace = [] if trajectory else None
    current = 1
    banned = frozenset()
    for i in range(n_cohorts):
        k = current - 1
        y = (
            u[i] < p[k]
            if outcomes is None
            else (outcomes[i] if outcomes.ndim == 3 else outcomes[i, :, k])
        )
        cells[k] += np.bincount((y[:, 0] + 2 * y[:, 1]).astype(int), minlength=4)
        m[k] += cohort_size
        xc[k], xp[k] = cells[k, 1:3] + cells[k, 3]
        if name == "pro-iso":
            nxt, selected = _iso(
                current,
                m,
                (xc, xp),
                (phi_c, phi_p),
                tau_elim,
                gam,
                text_prior=text_prior,
                disable_stop=disable_stop,
            )
            d = Decision(nxt)
        else:
            args = (xp, phi_c, phi_p) if dual else (phi_c,)
            d = rules[name](
                current, m, xc, *args, eliminated=banned, tau_elim=tau_elim, **options
            )
            banned = d.eliminated
        if trajectory:
            trace.append({"dose": current, "decision": d, "cell_counts": cells.copy()})
        current = d.next_dose
        if not current:
            return _result(0, cells, trace, n_cohorts * cohort_size)
    if name != "pro-iso":
        selected = select_dt_mtd(
            m,
            xc,
            xp if dual else None,
            phi_c,
            phi_p,
            eliminated=banned,
            mtd_selector=mtd_selector,
            tau_elim=tau_elim,
            boin=not matched and name in ("boin", "pro-boin"),
        )
    return _result(selected, cells, trace, n_cohorts * cohort_size)


def pro_iso_trial(p_c: ArrayLike, p_p: ArrayLike, **kwargs) -> dict:
    """Binary PRO-ISO with the software prior and active stopping."""
    return run_binary_trial("PRO-ISO", p_c, p_p, **kwargs)
