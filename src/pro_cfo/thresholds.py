"""Ordered Beta probabilities, risk-optimal CFO partitions and isotonic regression."""

import math
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import betainc, betaincc, betaln, comb, roots_legendre

_t, _w = roots_legendre(64)
_t = (_t + 1) / 2
_w = _w / 2


@lru_cache(64)
def _nodes(h: float):
    # Power substitution removes the integrable singularity at zero.
    # Geometric panels resolve a second boundary layer for h near one.
    end = min(h, 0.75)
    u = [end * _t**8]
    w = [8 * end * _w * _t**7]
    while end < h:
        nxt = min(h, 1 - (1 - end) / 4)
        u.append(end + (nxt - end) * _t)
        w.append((nxt - end) * _w)
        end = nxt
    return np.concatenate(u), np.concatenate(w)


@lru_cache(256)
def _integer_basis(m: int, h: float):
    """Reuse quadrature factors across all neighboring sample sizes."""
    x = np.arange(m + 1)
    a, b = h + x, (1 - h) + (m - x)
    u, w = _nodes(h)
    return betainc(a[:, None], b[:, None], u), _weighted_pdf(a, b, u, w)


def _weighted_pdf(c, d, u, w):
    return (
        np.exp(
            (c[:, None] - 1) * np.log(u)
            + (d[:, None] - 1) * np.log1p(-u)
            - betaln(c, d)[:, None]
        )
        * w
    )


@lru_cache(8192)
def _fractional_factor(a, b, h, density):
    # A fractional current dose enters every comparison on its side.
    u, w = _nodes(h)
    if density:
        return _weighted_pdf(np.array([a]), np.array([b]), u, w)
    return betainc(a, b, u)[None, :]


def _triangle(a, b, c, d, h, integer=False, reflected=False):
    """Matrix of P(X < Y <= h), X~Beta(a,b), Y~Beta(c,d)."""
    if integer:
        f = _integer_basis(len(a) - 1, h)[0]
        g = _integer_basis(len(c) - 1, h)[1]
        if reflected:
            f, g = f[::-1], g[::-1]
    elif len(a) == len(c) == 1:
        f = _fractional_factor(a[0], b[0], h, False)
        g = _fractional_factor(c[0], d[0], h, True)
    else:
        u, w = _nodes(h)
        f = betainc(a[:, None], b[:, None], u)
        g = _weighted_pdf(c, d, u, w)
    out = f @ g.T
    # Integrate the leading power analytically for nearly singular priors.
    if h < 0.125:
        power = a[:, None] + c
        i, j = np.where(power < 0.5)
        if i.size:
            p = power[i, j]
            coef = np.exp(-betaln(a[i], b[i]) - betaln(c[j], d[j])) / a[i]
            out[i, j] += coef * h**p * (1 / p - 8 * (_t ** (8 * p[:, None] - 1) @ _w))
    return out


def _parts(x, m, y, n, phi, integer=False):
    if not 0 < phi < 1 or not (
        np.all((0 <= x) & (x <= m)) and np.all((0 <= y) & (y <= n))
    ):
        raise ValueError("Invalid target or toxicity count")
    a, b = phi + x, (1 - phi) + (m - x)
    c, d = phi + y, (1 - phi) + (n - y)
    low = _triangle(a, b, c, d, phi, integer)
    high = _triangle(d, c, b, a, 1 - phi, integer, True).T
    cross = np.outer(betainc(a, b, phi), betaincc(c, d, phi))
    return low, high, cross


def ordered_integrals(
    x: float, m: int, y: float, n: int, phi: float
) -> tuple[float, ...]:
    """For X < Y return masses Y>phi, Y<=phi, X<=phi, X>phi in that order."""
    l, h, z = _parts(np.array([x]), m, np.array([y]), n, phi)
    return tuple(float(v.item()) for v in (h + z, l, l + z, h))


def _grid(x, m, y, n, phi, integer=False):
    l, h, z = _parts(x, m, y, n, phi, integer)
    # The two ordered odds share the same cross-target rectangle.
    with np.errstate(divide="ignore", over="ignore"):
        l, h = np.maximum(l, 1e-300), np.maximum(h, 1e-300)
        log_or = (np.log(h + z) - np.log(l)) + (np.log(h) - np.log(l + z))
        return np.exp(log_or), np.exp(-log_or)


@lru_cache(16384)
def _single(x, m, y, n, phi):
    return tuple(v.item() for v in _grid(np.array([x]), m, np.array([y]), n, phi))


def OR_L(x_l: float, m_l: int, x_c: float, m_c: int, phi: float) -> float:
    """Left comparison, allowing fractional event counts."""
    return _single(x_l, m_l, x_c, m_c, phi)[0]


def OR_R(x_c: float, m_c: int, x_r: float, m_r: int, phi: float) -> float:
    """Right comparison, allowing fractional event counts."""
    return _single(x_c, m_c, x_r, m_r, phi)[1]


def U(j: ArrayLike, m: int, a: float, b: float):
    """Binomial mass averaged over a uniform probability in [a,b]."""
    j = np.asarray(j)
    if not 0 <= a < b <= 1 or np.any((j < 0) | (j > m) | (j % 1 != 0)):
        raise ValueError("Invalid count or interval")
    if m == 0:
        return np.ones_like(j, dtype=float)
    p, q = j + 1, m - j + 1
    lower = betainc(p, q, a)
    return np.where(
        lower > 0.5, betaincc(p, q, a) - betaincc(p, q, b), betainc(p, q, b) - lower
    ) / ((b - a) * (m + 1))


def _order_counts(j, m, phi):
    j = np.asarray(j, float)
    if not 0 < phi < 1 or m < 0 or np.any((j < 0) | (j > m) | (j % 1 != 0)):
        raise ValueError("Invalid count or target")
    return j


def U_order_below(j: ArrayLike, m: int, phi: float):
    """Predictive mass for the larger of two independent draws below target."""
    j = _order_counts(j, m, phi)
    if not m:
        return np.ones_like(j)
    return 2 / phi**2 * ((j + 1) / ((m + 1) * (m + 2))) * betainc(j + 2, m - j + 1, phi)


def U_order_above(j: ArrayLike, m: int, phi: float):
    """Predictive mass for the smaller of two independent draws above target."""
    j = _order_counts(j, m, phi)
    if not m:
        return np.ones_like(j)
    if phi >= 0.5:
        return U_order_below(m - j, m, 1 - phi)
    u = 2 * phi

    def interval(a):
        b = m - j + 1
        lo = betainc(a, b, phi)
        return np.where(
            lo > 0.5, betaincc(a, b, phi) - betaincc(a, b, u), betainc(a, b, u) - lo
        )

    i0 = interval(j + 1) / (m + 1)
    i1 = ((j + 1) / ((m + 1) * (m + 2))) * interval(j + 2)
    return 2 / (u - phi) ** 2 * (u * i0 - i1)


@lru_cache(512)
def _weights(m, phi, prior_shape):
    if prior_shape not in ("order", "uniform"):
        raise ValueError("Unknown threshold prior")
    order = prior_shape == "order"
    j = np.arange(m + 1)
    return (
        comb(m, j) * phi**j * (1 - phi) ** (m - j),
        U_order_below(j, m, phi) if order else U(j, m, 0, phi),
        U_order_above(j, m, phi) if order else U(j, m, phi, min(2 * phi, 1)),
    )


def _optimal(odds, above, below):
    order = np.argsort(odds.ravel(), kind="stable")
    v = odds.ravel()[order]
    cuts = np.r_[0, np.flatnonzero(v[1:] > v[:-1]) + 1, len(v)]
    # Opposing cumulative sums avoid cancellation at both ends.
    prefix = np.r_[0, np.cumsum(below.ravel()[order], dtype=np.longdouble)]
    suffix = np.r_[np.cumsum(above.ravel()[order[::-1]], dtype=np.longdouble)[::-1], 0]
    risk = (prefix + suffix)[cuts]
    best = int(np.argmin(risk))
    tied = risk <= risk[best] + 1e-12
    first = last = best
    while first and tied[first - 1]:
        first -= 1
    while last + 1 < len(cuts) and tied[last + 1]:
        last += 1
    k = cuts[first]
    if cuts[last] == len(v):
        return float(v[-1])
    lo, hi = (v[k - 1] if k else 0), v[cuts[last]]
    mid = math.sqrt(lo) * math.sqrt(hi) if lo else hi / 2
    if abs(mid - 1) < 1e-14:
        return 1.0
    return float(mid if lo <= mid < hi else lo)


@lru_cache(4096)
def _pair(m, n, phi, prior_shape):
    left, right = _grid(np.arange(m + 1), m, np.arange(n + 1), n, phi, True)
    bm, lm, _ = _weights(m, phi, prior_shape)
    bn, _, hn = _weights(n, phi, prior_shape)
    a, b = np.outer(lm, bn), np.outer(bm, hn)
    left.flags.writeable = right.flags.writeable = False
    return _optimal(left, a, b), _optimal(right, b, a), left, right


def gamma_L(m_l: int, m_c: int, phi: float, prior_shape: str = "order") -> float:
    """Left risk minimizer for a treated current dose."""
    if m_l < 0 or m_c < 1:
        raise ValueError("Invalid sample sizes")
    return _pair(m_l, m_c, phi, prior_shape)[0]


def gamma_R(m_c: int, m_r: int, phi: float, prior_shape: str = "order") -> float:
    """Right risk minimizer for a treated current dose."""
    if m_r < 0 or m_c < 1:
        raise ValueError("Invalid sample sizes")
    return _pair(m_c, m_r, phi, prior_shape)[1]


class CFOThresholdCache:
    """Pickleable matrices indexed by ordered sample sizes, optionally with odds."""

    def __init__(
        self,
        phi: float,
        m_max: int,
        store_odds: bool = True,
        prior_shape: str = "order",
    ):
        self.prior_shape = prior_shape
        self.phi, self.m_max = phi, m_max
        self.gamma_L = np.full((m_max + 1, m_max + 1), np.nan)
        self.gamma_R = self.gamma_L.copy()
        self.OR_L, self.OR_R = {}, {}
        for m, n in np.ndindex(self.gamma_L.shape):
            if m + n == 0:
                continue
            l, r, a, b = _pair(m, n, phi, prior_shape)
            if n:
                self.gamma_L[m, n] = l
            if m:
                self.gamma_R[m, n] = r
            if store_odds:
                self.OR_L[m, n] = a
                self.OR_R[m, n] = b


def comparison(
    x: float,
    m: int,
    y: float,
    n: int,
    phi: float,
    right: bool,
    cache: CFOThresholdCache | None = None,
    prior_shape: str = "order",
) -> tuple[float, float]:
    """Lookup integer odds or integrate fractional observations on demand."""
    if cache is None:
        pair = _pair(m, n, phi, prior_shape)
        threshold, table = pair[int(right)], pair[2 + int(right)]
    else:
        if (
            cache.prior_shape != prior_shape
            or cache.phi != phi
            or max(m, n) > cache.m_max
        ):
            raise ValueError("Cache mismatch")
        threshold = (cache.gamma_R if right else cache.gamma_L)[m, n]
        table = (cache.OR_R if right else cache.OR_L).get((m, n))
    if table is not None and int(x) == x and int(y) == y:
        return float(table[int(x), int(y)]), float(threshold)
    return _single(x, m, y, n, phi)[int(right)], float(threshold)


@lru_cache(128)
def boin_boundaries(
    phi: float, p1: float | None = None, p2: float | None = None
) -> tuple[float, float]:
    """Local BOIN boundaries for two simple alternatives."""
    p1 = 0.6 * phi if p1 is None else p1
    p2 = 1.4 * phi if p2 is None else p2
    if not 0 < p1 < phi < p2 < 1:
        raise ValueError("Require 0 < p1 < phi < p2 < 1")

    def boundary(p):
        t = math.log((1 - p) / (1 - phi))
        return t / (t + math.log(phi / p))

    return boundary(p1), boundary(p2)


def pava(y: ArrayLike, w: ArrayLike) -> np.ndarray:
    """Weighted least-squares nondecreasing fit in linear time."""
    y, w = np.asarray(y, float), np.asarray(w, float)
    if (
        y.ndim != 1
        or y.shape != w.shape
        or not np.all(np.isfinite(y) & np.isfinite(w) & (w > 0))
    ):
        raise ValueError("Expected finite vectors and positive weights")
    blocks = []
    for val, weight in zip(y, w):
        size = 1
        while blocks and blocks[-1][0] > val:
            v, b, k = blocks.pop()
            val = (val * weight + v * b) / (weight + b)
            weight += b
            size += k
        blocks.append((val, weight, size))
    return np.array([v for v, _, k in blocks for _ in range(k)])


def _cran_odds(x, m, y, n, phi, integer=False):
    # CFO.next normalizes the min and max integrals separately at 0.999.
    low, high, cross = _parts(x, m, y, n, phi, integer)
    a, b = phi + x, (1 - phi) + (m - x)
    c, d = phi + y, (1 - phi) + (n - y)
    tail = _triangle(d, c, b, a, 0.001).T
    strip = np.outer(betainc(a, b, 0.999), betaincc(c, d, 0.999))
    above = np.maximum(high - tail, 1e-300)
    with np.errstate(over="ignore", divide="ignore"):
        left = above / (low + cross) * (np.maximum(above + cross - strip, 1e-300) / low)
        return left, 1 / left


@lru_cache(1024)
def _cran_pair(m, n, phi):
    tables = _cran_odds(np.arange(m + 1), m, np.arange(n + 1), n, phi, True)
    bm, lm, _ = _weights(m, phi, "uniform")
    bn, _, hn = _weights(n, phi, "uniform")
    h0, h1 = np.outer(bm, hn), np.outer(lm, bn)

    def cutoff(table, a, b):
        order = np.argsort(table.ravel(), kind="stable")
        risk = (
            np.cumsum(a.ravel()[order])[:-1] + np.cumsum(b.ravel()[order[::-1]])[-2::-1]
        )
        i = risk.argmin()
        return 0.0 if risk[i] > 1 else table.flat[order[i]]

    return cutoff(tables[0], h0, h1), cutoff(tables[1], h1, h0), *tables


@lru_cache(8192)
def _cran_marginal(x, m, phi):
    a, b = phi + x, (1 - phi) + (m - x)
    return (
        betainc(a, b, phi),
        betaincc(a, b, phi),
        betainc(a, b, 0.999),
        betaincc(a, b, 0.999),
        _fractional_factor(a, b, phi, False),
        _fractional_factor(a, b, phi, True),
        _fractional_factor(b, a, 1 - phi, False),
        _fractional_factor(b, a, 1 - phi, True),
        _fractional_factor(b, a, 0.001, False),
        _fractional_factor(b, a, 0.001, True),
    )


@lru_cache(32768)
def cran_comparison(x, m, y, n, phi, right):
    pair = _cran_pair(m, n, phi)
    i = int(right)
    if int(x) == x and int(y) == y:
        v = pair[2 + i][int(x), int(y)]
    else:
        if 0.125 <= phi <= 0.75 and max(m, n) <= 100:
            # For these shapes the singular-power correction in _triangle is zero.
            below, _, trunc, _, cdf, _, _, upper_pdf, _, tail_pdf = _cran_marginal(
                x, m, phi
            )
            _, above, _, strip, _, pdf, upper_cdf, _, tail_cdf, _ = _cran_marginal(
                y, n, phi
            )
            low = (cdf @ pdf.T).item()
            high = max(
                (upper_cdf @ upper_pdf.T).item() - (tail_cdf @ tail_pdf.T).item(),
                1e-300,
            )
            cross = below * above
            left = (
                high / (low + cross) * (max(high + cross - trunc * strip, 1e-300) / low)
            )
            v = 1 / left if right else left
        else:
            v = _cran_odds(np.array([x]), m, np.array([y]), n, phi)[i].item()
    return float(v), float(pair[i])
