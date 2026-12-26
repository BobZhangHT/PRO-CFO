"""Matched potential outcomes and frozen scenario definitions."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit, logit, ndtr


def regime(s):
    if not s["true_mtd"]:
        return "overtoxic"
    if s["k_c"] == s["k_p"]:
        return "concordant"
    return "PRO-discordant" if s["k_c"] > s["k_p"] else "clinician-discordant"


def _scenario(c, p, kc, kp):
    s = {
        "p_c": tuple(c),
        "p_p": tuple(p),
        "k_c": kc,
        "k_p": kp,
        "true_mtd": min(kc or 0, kp or 0),
    }
    s["regime"] = regime(s)
    return s


FIXED_SCENARIOS = {
    "S1": _scenario(
        (0.05, 0.05, 0.25, 0.40, 0.55), (0.17, 0.18, 0.35, 0.50, 0.65), 3, 3
    ),
    "S2": _scenario(
        (0.05, 0.25, 0.40, 0.55, 0.70), (0.10, 0.15, 0.35, 0.50, 0.65), 2, 3
    ),
    "S3": _scenario(
        (0.01, 0.02, 0.05, 0.10, 0.25), (0.04, 0.09, 0.17, 0.20, 0.35), 5, 5
    ),
    "S4": _scenario(
        (0.02, 0.05, 0.10, 0.25, 0.40), (0.09, 0.17, 0.20, 0.35, 0.50), 4, 4
    ),
    "S5": _scenario(
        (0.05, 0.10, 0.16, 0.25, 0.40), (0.05, 0.20, 0.35, 0.50, 0.65), 4, 3
    ),
    "S6": _scenario(
        (0.05, 0.18, 0.20, 0.25, 0.40), (0.17, 0.35, 0.50, 0.65, 0.80), 4, 2
    ),
    "S7": _scenario(
        (0.01, 0.05, 0.10, 0.16, 0.25), (0.04, 0.05, 0.20, 0.35, 0.50), 5, 4
    ),
    "S8": _scenario(
        (0.10, 0.25, 0.42, 0.58, 0.72), (0.05, 0.12, 0.20, 0.35, 0.52), 2, 4
    ),
    "S9": _scenario(
        (0.25, 0.42, 0.55, 0.68, 0.80), (0.35, 0.52, 0.65, 0.78, 0.88), 1, 1
    ),
    "S10": _scenario(
        (0.05, 0.10, 0.15, 0.25, 0.40), (0.35, 0.55, 0.70, 0.82, 0.90), 4, 1
    ),
    "S11": _scenario(
        (0.45, 0.58, 0.70, 0.80, 0.88), (0.55, 0.68, 0.78, 0.86, 0.92), None, None
    ),
    "S12": _scenario(
        (0.08, 0.14, 0.20, 0.25, 0.38), (0.58, 0.68, 0.78, 0.85, 0.92), 4, None
    ),
}


def spawn_rngs(seed: int, n: int) -> list[np.random.Generator]:
    """Independent replicate streams. Reuse each replicate's draws across designs."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def copula_uniforms(size, rho: float, rng=None) -> np.ndarray:
    """Last axis contains two uniforms with latent normal correlation rho."""
    if not -1 <= rho <= 1:
        raise ValueError("Invalid latent correlation")
    z = np.random.default_rng(rng).standard_normal((2,) + tuple(np.atleast_1d(size)))
    z[1] = rho * z[0] + np.sqrt(1 - rho * rho) * z[1]
    return np.moveaxis(ndtr(z), 0, -1)


def sample_bivariate_bernoulli(
    p_c: ArrayLike, p_p: ArrayLike, rho: float = 0, size=None, rng=None
) -> np.ndarray:
    """Draw pairs in C,P order. Size defaults to the broadcast probability shape."""
    p = np.stack(np.broadcast_arrays(p_c, p_p), axis=-1)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid probabilities")
    u = copula_uniforms(p.shape[:-1] if size is None else size, rho, rng)
    return (u < p).astype(int)


def generate_random_bivariate_scenarios(
    n: int = 1000,
    J: int = 5,
    phi_c: float = 0.25,
    phi_p: float = 0.35,
    delta: float | None = None,
    rng=None,
) -> list[dict]:
    """Uniform regime and target indices, jittered uniform gaps near each target.

    Saturate remote gaps smoothly on the logit scale to stay inside (0,1).
    """
    r = np.random.default_rng(rng)
    if (
        J < 2
        or n < 0
        or not 0 < phi_c < 1
        or not 0 < phi_p < 1
        or (delta is not None and delta <= 0)
    ):
        raise ValueError("Invalid scenario parameters")

    def curve(k, phi, gap):
        offsets = np.arange(1, J + 1) - k
        steps = np.r_[0, np.cumsum(r.uniform(0.75, 1.25, J - 1))]
        base = steps - steps[k - 1]
        # Center the adjacent gap at the requested value before jitter.
        edge = np.clip(
            phi + np.sign(offsets) * min(gap, 0.95 * min(phi, 1 - phi)), 1e-6, 1 - 1e-6
        )
        values = expit(logit(phi) + base * np.abs(logit(edge) - logit(phi)))
        values[k - 1] = phi  # avoid rounding a target into a strict exceedance
        return values

    out = []
    for _ in range(n):
        gap = delta if delta is not None else r.choice([0.07, 0.10, 0.15])
        kc, kp = sorted(r.choice(np.arange(1, J + 1), 2, replace=False))
        regime = r.integers(3)
        if regime == 0:
            kc = kp = r.integers(1, J + 1)
        elif regime == 1:
            kc, kp = kp, kc
        out.append(
            dict(
                **_scenario(
                    curve(kc, phi_c, gap), curve(kp, phi_p, gap), int(kc), int(kp)
                ),
                delta=float(gap),
            )
        )
    return out
