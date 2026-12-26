"""Independent numerical references and finite-state checks for PRO-CFO."""

import itertools
import math
import pickle
from unittest.mock import patch

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import beta, betainc, betaincc
from scipy.stats import binom

import pro_cfo as pc
from pro_cfo import designs
from pro_cfo.delayed import _delayed_decision


@pytest.mark.parametrize(
    "x,m,y,n,p",
    [
        (1, 4, 3, 6, 0.25),
        (0, 3, 0, 0, 0.25),
        (0, 0, 0, 3, 0.35),
        (3, 3, 6, 6, 0.35),
        (0.73, 3, 1.23, 6, 0.25),
        (2.6, 3, 0, 3, 0.35),
        (0, 42, 16, 42, 0.35),
        (10, 42, 11, 42, 0.25),
    ],
)
def test_ordered_quadrature(x, m, y, n, p):
    a, b, c, d = x + p, m - x + 1 - p, y + p, n - y + 1 - p

    # QUADPACK algebraic weights absorb endpoint singularities.
    def lower(a, b, c, d, h):
        return quad(
            lambda t: (1 - t) ** (d - 1) * betainc(a, b, t) / beta(c, d),
            0,
            h,
            weight="alg",
            wvar=(c - 1, 0),
            epsabs=2e-13,
            epsrel=2e-13,
            limit=400,
        )[0]

    l = lower(a, b, c, d, p)
    h = lower(d, c, b, a, 1 - p)
    z = betainc(a, b, p) * betaincc(c, d, p)
    np.testing.assert_allclose(
        pc.ordered_integrals(x, m, y, n, p), [h + z, l, l + z, h], atol=1e-10, rtol=0
    )
    assert pc.OR_L(x, m, y, n, p) == pytest.approx(
        (h + z) * h / (l * (l + z)), rel=1e-9
    )
    assert pc.OR_R(x, m, y, n, p) * pc.OR_L(x, m, y, n, p) == pytest.approx(1)


def test_uniform_binomial():
    for m in (0, 1, 3, 12):
        for a, b in ((0, 0.25), (0.25, 0.5), (0.9999, 1)):
            for j in range(m + 1):
                ref = quad(
                    lambda t, m=m, j=j: math.comb(m, j) * t**j * (1 - t) ** (m - j),
                    a,
                    b,
                )[0] / (b - a)
                assert abs(pc.U(j, m, a, b) - ref) < 1e-12


@pytest.mark.parametrize("m", [4, 6])
def test_symmetric_minimizing_interval(m):
    assert pc.gamma_L(m, m, 0.5) == pytest.approx(1.0, abs=1e-12, rel=0)


@pytest.mark.parametrize("p", [0.20, 0.25, 0.35, 0.55, 0.9999])
@pytest.mark.parametrize("m,n", [(0, 3), (3, 0), (3, 3), (6, 3), (3, 6), (5, 7)])
@pytest.mark.parametrize("shape", ["order", "uniform"])
def test_global_risk_partition(m, n, p, shape):
    i, j = np.indices((m + 1, n + 1))
    a = binom.pmf(j, n, p) * (
        pc.U(i, m, 0, p) if shape == "uniform" else pc.U_order_below(i, m, p)
    )
    b = binom.pmf(i, m, p) * (
        pc.U(j, n, p, min(2 * p, 1))
        if shape == "uniform"
        else pc.U_order_above(j, n, p)
    )
    for right in (False, True):
        if (m if right else n) == 0:
            continue
        f, g = (pc.OR_R, pc.gamma_R) if right else (pc.OR_L, pc.gamma_L)
        odds = np.array(
            [[f(x, m, y, n, p) for y in range(n + 1)] for x in range(m + 1)]
        )
        gamma = g(m, n, p, shape)

        def risk(t, odds=odds, right=right):
            return np.where(odds > t, b if right else a, a if right else b).sum()

        candidates = np.unique(odds)
        best = min(map(risk, np.r_[0, candidates]))
        assert abs(risk(gamma) - best) < 1e-13
        lo, hi = candidates[candidates <= gamma], candidates[candidates > gamma]
        if lo.size and hi.size:
            assert gamma == pytest.approx(math.sqrt(lo[-1] * hi[0]), rel=1e-12, abs=0)
    if m == n and p < 0.5:
        assert 0 < pc.gamma_L(m, n, p) < 1.5
        assert pc.gamma_R(m, n, p) > pc.gamma_L(m, n, p)


def test_cache():
    c = pickle.loads(pickle.dumps(pc.CFOThresholdCache(0.25, 6)))
    assert c.gamma_L[0, 3] == pc.gamma_L(0, 3, 0.25)
    assert c.OR_R[3, 6][0, 3] == pytest.approx(pc.OR_R(0, 3, 3, 6, 0.25))
    for x in (0, 0.43, 2):
        state = (2, [3, 3, 0], [0, x, 0])
        a = pc.cfo_next_dose(*state)
        for cache in (
            pc.CFOThresholdCache(0.25, 3, store, "uniform") for store in (True, False)
        ):
            b = pc.cfo_next_dose(*state, cache_c=cache)
            assert a.next_dose == b.next_dose
            np.testing.assert_allclose(a.odds, b.odds)


def test_anchor_invariance():
    post = [
        pc.joint_dirichlet_posterior([4, 1, 2, 1], alpha_11=a)
        for a in (0.01, 0.12, 0.24)
    ]
    assert (
        len({p["marginal_c"] for p in post})
        == len({p["marginal_p"] for p in post})
        == 1
    )
    assert len({p["discordance_mean"] for p in post}) == 3
    for p in post:
        q = p["alpha"]
        assert q.sum() == pytest.approx(9)
        np.testing.assert_allclose(
            betainc(q[2], q[0], p["discordance_ci"]), [0.025, 0.975]
        )
    with pytest.raises(ValueError):
        pc.joint_dirichlet_posterior([0] * 4, alpha_11=0.25)
    for i, j in itertools.product(range(7), repeat=2):
        args = (2, [3, 6, 0], [0, i, 0], [1, j, 0])
        assert pc.pro_cfo_next_dose(*args, alpha_11=0.01) == pc.pro_cfo_next_dose(
            *args, alpha_11=0.24
        )


def test_reduction_and_dominance():
    rng = np.random.default_rng(2026)
    for _ in range(1000):
        k = int(rng.integers(1, 6))
        m = rng.integers(0, 10, 5)
        m[k - 1] += 1
        x, y = rng.integers(m + 1), rng.integers(m + 1)
        cut = int(rng.integers(k + 1, 7))
        banned = set(range(cut, 6))
        more = set(range(int(rng.integers(k + 1, cut + 1)), 6))
        c = pc.cfo_next_dose(k, m, x, use_coherence_guard=True, eliminated=banned)
        reduced = pc.pro_cfo_next_dose(
            k, m, x, m * 0, phi_p=0.9999, eliminated=banned, prior_shape="uniform"
        )
        assert (reduced.next_dose, reduced.eliminated, reduced.v_L, reduced.v_R) == (
            c.next_dose,
            c.eliminated,
            c.v_L,
            c.v_R,
        )
        assert pc.select_dt_mtd(
            m, x, m * 0, phi_p=0.9999, eliminated=banned
        ) == pc.select_dt_mtd(m, x, eliminated=banned)
        dual = pc.pro_cfo_next_dose(k, m, x, y, eliminated=more, prior_shape="uniform")
        assert dual.eliminated >= c.eliminated and dual.next_dose <= c.next_dose


def test_exhaustive_coherence():
    for n in range(1, 7):
        for a, b in itertools.product(range(n + 1), repeat=2):
            for l, r, u, v in itertools.product(range(4), repeat=4):
                d = pc.pro_cfo_next_dose(2, [3, n, 3], [l, a, r], [u, b, v])
                assert not (d.v_L and d.v_R)
                if a / n >= 0.25 or b / n >= 0.35:
                    assert d.next_dose <= 2
                if a / n <= 0.25 and b / n <= 0.35:
                    assert d.next_dose >= 2


def test_selectors_and_elimination():
    np.testing.assert_allclose(
        pc.pava([3, 2, 1, 5, 4], [1, 1, 2, 1, 3]), [1.75] * 3 + [4.25] * 2
    )
    assert pc.select_dt_mtd([3, 3], [1, 0], [0, 0]) == 2
    assert pc.select_dt_mtd([0, 3], [0, 0], [0, 0], eliminated=[2]) == 0
    assert pc.select_dt_mtd([4, 4], [0, 1], [1, 2], mtd_selector="component_min") == 1
    assert pc.pro_cfo_next_dose(2, [3, 3, 0], [0, 0, 0], [0, 3, 0]).eliminated == {2, 3}
    assert pc.pro_boin_next_dose(1, [3, 0], [0, 0], [3, 0]).next_dose == 0
    assert pc.boin_next_dose(1, [3, 0], [0, 0]).next_dose == 2
    assert pc.boin_boundaries(0.25) == pytest.approx((0.1968, 0.2984), abs=0.0001)
    tau = betaincc(4, 1, 0.25)
    assert not pc.boin_next_dose(1, [3, 0], [3, 0], tau_elim=tau).eliminated
    assert (
        pc.cfo_next_dose(
            1, [3, 0], [3, 0], tau_elim=betaincc(3.25, 0.75, 0.25)
        ).next_dose
        == 0
    )


@pytest.mark.parametrize(
    "values, expected",
    [
        ([0.3, 0.3], 2),
        ([0.5, 0.5], 2),
        ([0.7, 0.7], 1),
        ([0.5000000000000001] * 2, 2),
        ([0.5, 0.5 + 5e-13], 2),
        ([0.5 + 2e-12] * 2, 1),
        ([0.4, 0.6], 1),
        ([0.4, 0.4, 0.6], 2),
        ([0.6, 0.4, 0.6], 2),
        ([0.4, 0.6 - 5e-13], 1),
        ([0.4, 0.6 - 2e-12], 2),
        ([0.4, 0.6 + 5e-13], 1),
        ([0.4, 0.6 + 2e-12], 1),
    ],
)
def test_directional_ties(values, expected):
    assert designs._pick_closest(values, 0.5, np.arange(len(values))) == expected


def test_posterior_prob_uses_eligible_exceedances_before_pooling():
    # The zero-event posteriors differ even though the observed rates coincide.
    with patch.object(designs, "pava", wraps=pc.pava) as fit:
        selected = pc.select_dt_mtd([3, 0, 6, 3], [0, 0, 0, 1], eliminated={4})
    assert selected == 3
    q, weights = fit.call_args.args
    np.testing.assert_allclose(q, betaincc(0.25, np.array([3, 6]) + 0.75, 0.25))
    np.testing.assert_array_equal(weights, [3, 6])
    assert q[0] > q[1]


def test_posterior_prob_monotonicity_and_binding_endpoint():
    # Increasing toxicity at the upper dose moves the recommendation down.
    m = [3, 6]
    assert [pc.select_dt_mtd(m, [0, x]) for x in range(7)] == [2] * 4 + [1] * 3
    assert pc.select_dt_mtd(m, [0, 3], [0, 0], mtd_selector="posterior_prob") == 2
    assert pc.select_dt_mtd(m, [0, 3], [0, 6]) == 1
    assert pc.select_dt_mtd(m, [0, 4], [0, 0]) == 1
    assert pc.select_dt_mtd([3, 3], [2, 1]) == 1


def test_pro_boin_precision_weighted_pooling():
    m = np.array([3, 6, 3])
    c, p = np.zeros(3, dtype=int), np.array([0, 4, 0])
    # The last two PRO rates pool above target by size and below by precision.
    mu = (p + 0.05) / (m + 0.1)
    precision = (m + 1.1) / (mu * (1 - mu))
    assert np.average(mu[1:], weights=precision[1:]) < 0.35
    assert np.average(mu[1:], weights=m[1:]) > 0.35
    assert pc.select_dt_mtd(m, c, p, mtd_selector="component_min") == 2
    with patch.object(designs, "pava", wraps=pc.pava) as fit:
        assert pc.select_dt_mtd(m, c, p, boin=True) == 3
    for call, counts in zip(fit.call_args_list, (c, p), strict=True):
        rates, weights = call.args
        expected = (counts + 0.05) / (m + 0.1)
        np.testing.assert_allclose(rates, expected)
        np.testing.assert_allclose(weights, (m + 1.1) / (expected * (1 - expected)))


@pytest.mark.parametrize(
    "m, c, p, expected",
    [
        ([3, 0], [0, 0], [1, 0], 2),
        ([6, 0], [1, 0], [1, 0], 2),
        ([3, 3], [0, 0], [1, 1], 1),
    ],
)
def test_geom_escalation_only_for_untried_neighbor(m, c, p, expected):
    args = (1, m, c, p)
    strict = 2 if m[0] == 6 else 1
    assert pc.pro_cfo_next_dose(*args).next_dose == strict
    assert pc.pro_cfo_next_dose(*args, untried_rule="and").next_dose == strict
    assert pc.pro_cfo_next_dose(*args, untried_rule="geom").next_dose == expected


@pytest.mark.parametrize(
    "name, selector, options",
    [
        ("PRO-CFO", "posterior_prob", {}),
        ("PRO-CFO-UnifPrior", "posterior_prob", {"prior_shape": "uniform"}),
        ("PRO-CFO-LoadSel", "normalized_load", {}),
        ("PRO-CFO-RateMin", "component_min", {}),
        ("PRO-CFO-MinSel", "component_min", {}),
        ("PRO-CFO-NoGuard", "posterior_prob", {"use_coherence_guard": False}),
        ("PRO-CFO-Relaxed", "posterior_prob", {"escalation_rule": "relaxed"}),
        ("PRO-CFO-GeomUntried", "posterior_prob", {"untried_rule": "geom"}),
    ],
)
def test_binary_ablation_routing(name, selector, options):
    with (
        patch.object(designs, "pro_cfo_next_dose", wraps=pc.pro_cfo_next_dose) as step,
        patch.object(designs, "select_dt_mtd", wraps=pc.select_dt_mtd) as select,
    ):
        pc.run_binary_trial(name, *P, n_cohorts=1, outcomes=np.zeros((1, 3, 2)))
    assert options.items() <= step.call_args.kwargs.items()
    assert select.call_args.kwargs["mtd_selector"] == selector
    assert not select.call_args.kwargs.get("boin", False)


@pytest.mark.parametrize("name", ["BOIN", "PRO-BOIN", "CFO"])
def test_binary_comparator_selector(name):
    with patch.object(designs, "select_dt_mtd", wraps=pc.select_dt_mtd) as select:
        pc.run_binary_trial(name, *P, n_cohorts=1, outcomes=np.zeros((1, 3, 2)))
    assert select.call_args.kwargs.get("boin", False) == (name != "CFO")
    if name == "CFO":
        assert select.call_args.kwargs["mtd_selector"] == "cfo_isotonic"


def test_cfo_observed_rate_pooling_and_final_selection():
    # Pooling by sample size gives 3/12 exactly. Equal weights or smoothing
    # would put the common estimate above target and select dose 1.
    assert pc.select_dt_mtd([3, 9], [2, 1], mtd_selector="cfo_isotonic") == 2
    outcomes = np.zeros((2, 3, 2), int)
    outcomes[1, :2, 0] = 1
    curves = ([0.5] * 2, [0.5] * 2)
    binary = pc.run_binary_trial("CFO", *curves, n_cohorts=2, outcomes=outcomes)
    delayed = pc.run_delayed_trial(
        "f-aCFO",
        *curves,
        n_cohorts=2,
        arrivals=np.repeat([0.0, 2.0], 3),
        uniforms=np.where(outcomes.reshape(6, 2), 0.1, 0.99),
    )
    for trial in (binary, delayed):
        np.testing.assert_array_equal(trial["allocations"], [3, 3])
        np.testing.assert_array_equal(trial["dlts_c"], [0, 2])
        assert trial["selected_dose"] == 1
    assert pc.select_dt_mtd([3, 3], [0, 2], mtd_selector="posterior_prob") == 2
    assert delayed["duration"] == 4.0


def test_pro_boin_postprob_changes_only_selection():
    outcomes = np.zeros((2, 3, 2), int)
    outcomes[1, :2, 0] = 1

    def run(name):
        return pc.run_binary_trial(
            name, *P, n_cohorts=2, outcomes=outcomes, trajectory=True
        )

    standard, matched = run("PRO-BOIN"), run("PRO-BOIN-PostProb")
    assert [r["decision"] for r in matched["trajectory"]] == [
        r["decision"] for r in standard["trajectory"]
    ]
    np.testing.assert_array_equal(standard["cell_counts"], matched["cell_counts"])
    assert standard["selected_dose"] == 1
    assert matched["selected_dose"] == run("PRO-CFO")["selected_dose"] == 2
    outcomes[0, :, 1] = 1
    for name in ("PRO-BOIN", "PRO-BOIN-PostProb"):
        trial = run(name)
        assert trial["stopped_early"] and trial["selected_dose"] == 0
        assert trial["trajectory"][0]["decision"].eliminated == set(range(1, 6))


S = pc.FIXED_SCENARIOS["S1"]
P = S["p_c"], S["p_p"]


@pytest.mark.parametrize(
    "name",
    [
        "PRO-CFO",
        "CFO",
        "BOIN",
        "PRO-BOIN",
        "PRO-BOIN-PostProb",
        "PRO-ISO",
        "PRO-ISO-text",
        "PRO-ISO-nostop",
        "PRO-CFO-minSel",
        "PRO-CFO-noGuard",
        "PRO-CFO-relaxed",
    ],
)
def test_binary(name):
    u = pc.copula_uniforms((10, 3), 0.3, 24)
    outcomes = u[:, :, None, :] < np.stack(P, axis=1)
    a = pc.run_binary_trial(name, *P, uniforms=u, trajectory=True)
    b = pc.run_binary_trial(name, *P, outcomes=outcomes)
    np.testing.assert_array_equal(a["cell_counts"], b["cell_counts"])
    assert len(a["trajectory"]) * 3 == sum(a["allocations"])
    assert a["selected_dose"] == b["selected_dose"]
    assert 0 <= a["selected_dose"] <= 5


def test_iso():
    for patient, tite, phi, h, q in [
        (False, False, 0.25, 0.5, 0.95),
        (True, False, 0.35, 0.525, 0.9),
        (True, True, 0.35, 0.7, 0.95),
    ]:
        a, b = pc.iso_prior(phi, patient, tite)
        assert a / (a + b) == pytest.approx(phi)
        assert betainc(a, b, h) == pytest.approx(q)
    a = pc.pro_iso_trial(*P, outcomes=np.zeros((2, 3, 2)), n_cohorts=2)
    assert a["selected_dose"] == 3
    for tau, none_selected in [(0.95, True), (0.999999, False)]:
        b = pc.pro_iso_trial(*P, outcomes=np.ones((2, 3, 2)), n_cohorts=2, tau_elim=tau)
        assert (b["selected_dose"] == 0) == none_selected
        assert not b["stopped_early"] and b["allocations"].sum() == 6


@pytest.mark.parametrize("endpoint,phi", [(0, 0.25), (1, 0.35)])
def test_iso_text_prior_and_literal_no_stop(endpoint, phi):
    outcomes = np.zeros((10, 3, 2), int)
    outcomes[:, :, endpoint] = 1
    for name in ("PRO-ISO", "PRO-ISO-text"):
        text = name == "PRO-ISO-text"
        a, b = pc.iso_prior(phi, patient=bool(endpoint), tite=text)
        mult, q = (2, 0.95) if text or not endpoint else (1.5, 0.90)
        assert betainc(a, b, mult * phi) == pytest.approx(q)
        # Bracket the first-cohort posterior to check the actual trial prior.
        cutoff = betaincc(a + 3, b, phi)
        for delta in (-1e-6, 1e-6):
            trial = pc.run_binary_trial(
                name, *P, outcomes=outcomes, tau_elim=cutoff + delta
            )
            assert (trial["allocations"].sum() == 3) == (delta < 0)
    approx = pc.run_binary_trial("PRO-ISO", *P, outcomes=outcomes, tau_elim=0.999999)
    assert approx["stopped_early"]
    full = pc.run_binary_trial("PRO-ISO-nostop", *P, outcomes=outcomes)
    assert not full["stopped_early"] and full["selected_dose"] == 1
    assert full["allocations"][0] == 30


def test_km():
    np.testing.assert_allclose(
        pc.kaplan_meier_survival([1, 1, 2, 3], [1, 0, 1, 1], [0, 1, 1.5, 2, 3, 4]),
        [1, 0.75, 0.75, 0.375, 0, 0],
    )
    # One pending patient censored before a later failure among two at risk.
    np.testing.assert_allclose(
        pc.fractional_pro_counts([1, 2, 2], [0.2, 1, 1], [0.9, 0.5, np.inf], 1),
        [0.5, 1],
    )
    np.testing.assert_allclose(
        pc.fractional_pro_counts([1, 1], [0.2, 0.4], [0.3, 0.8], 1), [0]
    )


@pytest.mark.parametrize("name", ["f-PRO-CFO", "PRO-CFO", "TITE-PRO-ISO", "f-aCFO"])
def test_delayed(name):
    t = pc.generate_arrivals(30, 4, 11)
    u = pc.copula_uniforms(30, 0.6, 55)
    a = pc.run_delayed_trial(name, *P, arrivals=t, uniforms=u, trajectory=True, kappa=2)
    assert a["duration"] == a["enrollment_times"][-1] + 2
    assert sum(a["allocations"]) == len(a["doses"])
    assert np.all(np.diff(a["enrollment_times"]) > 0)
    if name == "PRO-CFO":
        b = pc.run_binary_trial(name, *P, uniforms=u.reshape(10, 3, 2))
        assert a["selected_dose"] == b["selected_dose"]
        np.testing.assert_array_equal(a["cell_counts"], b["cell_counts"])
        assert np.all(np.diff(a["enrollment_times"])[2::3] >= 2 - 1e-12)


def test_delayed_suspension_and_no_lookahead():
    t = np.arange(6) * 0.01

    def trial(u, suspend):
        return pc.run_delayed_trial(
            "f-PRO-CFO",
            *P,
            n_cohorts=2,
            arrivals=t,
            uniforms=np.full((6, 2), u),
            trajectory=True,
            suspend=suspend,
        )

    assert trial(0.99, True)["enrollment_times"][3] == pytest.approx(1.01)
    a, b = trial(0.99, False), trial(0.04, False)
    assert a["trajectory"][0]["decision"] == b["trajectory"][0]["decision"]
    assert a["duration"] < trial(0.99, True)["duration"]


def test_dgm():
    assert [s["true_mtd"] for s in pc.FIXED_SCENARIOS.values()] == [
        3,
        2,
        5,
        4,
        3,
        2,
        4,
        2,
        1,
        1,
        0,
        0,
    ]
    for s in list(pc.FIXED_SCENARIOS.values()) + pc.generate_random_bivariate_scenarios(
        100, rng=24
    ):
        for key, p in [("c", 0.25), ("p", 0.35)]:
            y = np.array(s["p_" + key])
            assert np.all(np.diff(y) >= 0)
            assert s["k_" + key] == (
                None if y[0] > p + 0.15 else np.argmin(abs(y - p)) + 1
            )
    r1, r2 = pc.spawn_rngs(4, 2)
    assert r1.random() != r2.random()
    y = pc.sample_bivariate_bernoulli(0.5, 0.5, 0.6, 100000, r1)
    np.testing.assert_allclose(y.mean(0), 0.5, atol=0.005)
    assert np.corrcoef(y.T)[0, 1] == pytest.approx(2 * np.arcsin(0.6) / np.pi, abs=0.01)
    u = pc.copula_uniforms(10000, 0.3, r2)
    for k in [0.5, 1.0, 2.0]:
        t = pc.weibull_onsets([0.25, 0.35], [1, 2], k, u)
        assert np.array_equal(np.isfinite(t), u < [0.25, 0.35])


def test_metrics():
    rows = [
        {
            "selected_dose": k,
            "allocations": np.array([3, 3]),
            "dlts_c": [1, 0],
            "dlts_p": [1, 2],
            "stopped_early": k == 0,
            "duration": t,
        }
        for k, t in [(0, 2), (1, 4)]
    ]
    a = pc.summarize_trials(rows, 1, 6, [0.25, 0.2], [0.35, 0.5])
    assert a["pcs"] == a["overdose_allocation"] == a["dlt_p"] == 50
    assert a["pcs_mcse"] == pytest.approx(50 / np.sqrt(2))
    assert a["mean_duration_mcse"] == pytest.approx(1)
    assert a["nonselection_pct"] == a["target_exceed_alloc_pct"] == 50
    assert a["early_stop_pct"] == 0 and a["mean_n"] == 6
    b = pc.summarize_trials(rows, 0, n_planned=9)
    assert b["early_stop_pct"] == 50
    assert b["overdose_allocation"] == 100 and b["pcs"] == 50


def test_ablation_contrasts():
    f = pc.pro_cfo_next_dose
    state = (1, [3, 3], [0, 0], [0, 3])
    assert f(*state).next_dose == 1
    assert f(*state, escalation_rule="relaxed").next_dose == 2
    state = (1, [3, 3], [1, 0], [0, 0])
    assert f(*state).next_dose == 1
    assert f(*state, use_coherence_guard=False).next_dose == 2
    final = ([3, 6, 3], [0, 0, 1], [0, 3, 0])
    assert pc.select_dt_mtd(*final) == 2
    assert pc.select_dt_mtd(*final, mtd_selector="normalized_load") == 2
    assert pc.select_dt_mtd(*final, mtd_selector="component_min") == 3


def test_accumulative_comparison():
    from pro_cfo.delayed import _acfo

    state = (3, [3, 3, 3], [1, 0, 1])
    assert pc.cfo_next_dose(*state).next_dose == 3
    assert _acfo(*state, 0.25, frozenset(), 0.95, None).next_dose == 2


def test_tite_enrollment_and_stop():
    args = {
        "n_cohorts": 2,
        "cohort_size": 3,
        "arrivals": np.arange(6) * 0.1,
        "trajectory": True,
    }
    a = pc.run_delayed_trial(
        "TITE-PRO-ISO", *P, uniforms=np.full((6, 2), 0.99), minwin=1, **args
    )
    assert list(a["doses"]) == [1] * 6
    b = pc.run_delayed_trial("TITE-PRO-ISO", [1, 1], [1, 1], rng=5, **args)
    assert b["stopped_early"] and len(b["doses"]) < 6
    assert len(b["trajectory"]) + 1 == len(b["doses"])
    immediate = pc.run_delayed_trial(
        "TITE-PRO-ISO", [1, 1], [1, 1], rng=5, tite_post_stop_enrollment=False, **args
    )
    np.testing.assert_array_equal(immediate["doses"], b["doses"][:-1])
    assert immediate["selected_dose"] == b["selected_dose"] == 0


def test_event_at_suspension_release():
    # Two clinical failures end the pause, including the triggering failure.
    u = np.array([[0.09, 0.9], [0.12, 0.9], [0.9, 0.9]] * 2)
    a = pc.run_delayed_trial(
        "f-PRO-CFO",
        [0.5, 0.5],
        [0.5, 0.5],
        n_cohorts=2,
        suspend=True,
        arrivals=100 + np.arange(6) * 0.01,
        uniforms=u,
        trajectory=True,
    )
    assert a["trajectory"][0]["counts"][0][0] >= 2


def test_extreme_odds():
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        for p in (0.25, 0.35, 0.9999):
            for x, y in itertools.product([0, 42], repeat=2):
                vals = [f(x, 42, y, 42, p) for f in (pc.OR_L, pc.OR_R)]
                assert all(v >= 0 for v in vals)
                assert not any(np.isnan(vals))
            assert pc.OR_R(0, 42, 0, 0, p) > pc.gamma_R(42, 0, p)


def test_wages_lin_matched_reference():
    """S1 selections and allocations from the authors' R decision functions.

    Shared uniform draws replace rbinom, with exponential onset and fixed
    quarter-month spacing in onetitecdp. Weighted min-max regression replaces Iso.
    """
    rng = np.random.default_rng(22)
    for binary, delayed in [
        ([4, 3, 6, 9, 12, 0], [5, 4, 8, 15, 1, 2]),
        ([3, 3, 3, 18, 6, 0], [3, 4, 4, 13, 9, 0]),
        ([2, 15, 12, 3, 0, 0], [2, 16, 10, 3, 1, 0]),
    ]:
        z = rng.uniform(size=(30, 2))
        a = pc.pro_iso_trial(*P, uniforms=z.reshape(10, 3, 2))
        b = pc.run_delayed_trial(
            "TITE-PRO-ISO", *P, uniforms=z, arrivals=np.arange(1, 31) * 0.25
        )
        assert [a["selected_dose"], *a["allocations"]] == binary
        assert [b["selected_dose"], *b["allocations"]] == delayed


def test_relaxed_raw_opposition():
    # Clinician votes both ways, patient votes neither, both rates below target.
    d = pc.pro_cfo_next_dose(
        2, [3] * 3, [2, 0, 0], [0, 0, 3], escalation_rule="relaxed"
    )
    assert d.odds[0][0] > pc.gamma_L(3, 3, 0.25)
    assert d.odds[0][1] > pc.gamma_R(3, 3, 0.25)
    assert d.next_dose == 2 and not d.v_R


@pytest.mark.parametrize("name,endpoint", [("f-PRO-CFO", 1), ("f-aCFO", 0)])
@pytest.mark.parametrize("cohorts", [2, 3])
def test_delayed_lower_dose_elimination(name, endpoint, cohorts):
    # The first three events appear after escalation. They are first seen
    # at completion (two cohorts) or at the next cohort boundary (three cohorts).
    u = np.full((3 * cohorts, 2), 0.99)
    u[:3, endpoint] = 0.45
    t = pc.run_delayed_trial(
        name,
        [0.5, 0.6],
        [0.5, 0.6],
        n_cohorts=cohorts,
        uniforms=u,
        arrivals=np.repeat([0.0, 1.0 if endpoint else 0.1, 4.0][:cohorts], 3),
        suspend=False,
        trajectory=True,
    )
    first, *_, last = t["trajectory"]
    assert first["decision"].next_dose == last["dose"] == 2
    assert first["counts"][endpoint][0] == 0 and last["counts"][endpoint][0] == 3
    assert last["decision"].eliminated == {1, 2}
    assert t["selected_dose"] == 0 and t["stopped_early"] == (cohorts == 3)
    assert t["duration"] == max(last["time"], t["enrollment_times"][-1] + 2)
    assert t["duration"] >= t["decision_time"] == last["time"]


def test_scenario_regime_and_exceedance():
    assert pc.FIXED_SCENARIOS["S2"]["regime"] == "clinician-discordant"
    rows = [
        {"selected_dose": 0, "allocations": [3, n], "dlts_c": [0, 0], "dlts_p": [0, 0]}
        for n in (0, 3)
    ]
    out = pc.summarize_trials(rows, 2, 6, [0.0021, 0.0966], [0.1744, 0.6809], 0.2, 0.55)
    assert out["nonselection_pct"] == 100 and out["early_stop_pct"] == 50
    assert out["overdose_allocation"] == 0 and out["target_exceed_alloc_pct"] == 25
    assert out["mean_n"] == 4.5


def test_completed_noncurrent_dose_regression():
    # S1, rate 4, shape 2, replicate 100.
    rng = np.random.default_rng(np.random.SeedSequence(731904, spawn_key=(3, 30, 99)))
    u = pc.copula_uniforms(30, 0, rng)
    t = pc.run_delayed_trial(
        "f-PRO-CFO",
        *P,
        uniforms=u,
        arrivals=pc.generate_arrivals(30, 4, rng),
        kappa=2,
        trajectory=True,
    )
    last = t["trajectory"][-1]
    assert last["dose"] == 3
    assert not t["trajectory"][-2]["decision"].eliminated
    assert (t["dlts_p"][3], t["allocations"][3]) == (8, 13)
    assert betaincc(8.35, 5.65, 0.35) > 0.95
    assert last["decision"].eliminated == {4, 5}
    assert 0 < t["selected_dose"] < 4


def test_wprt_replay_and_patient_prior():
    from experiments.run_studies import walkthrough

    replay = walkthrough()
    history = replay["cohorts"]
    assert [row["dose"] for row in history] == [1, 2, 1, 2, 2]
    assert [row["next_dose"] for row in history] == [2, 1, 2, 1, 2]
    assert replay["selected_dose"] == 2
    for row in history:
        for odds in row["odds"]:
            side = "R" if row["dose"] == 1 else "L"
            assert odds["OR_" + side] > 0 and odds["gamma_" + side] > 0
    for post in replay["discordance"]:
        assert post["discordance_mean"] == pytest.approx(1.44 / 6.8)
    a, b = pc.iso_prior(0.55, patient=True, tite=True)
    assert a / (a + b) == pytest.approx(0.55)
    assert betainc(a, b, 0.825) == pytest.approx(0.90)


def test_wprt_matched_duration_and_allocations():
    from experiments.run_studies import job, simulate

    scenario = {
        "regime": "Both safe",
        "true_mtd": 2,
        "p_c": [0.05, 0.15],
        "p_p": [0.18, 0.35],
    }
    rows, _ = simulate(
        job(
            np.random.SeedSequence(77),
            "redesign",
            "W1",
            ("PRO-CFO", "f-PRO-CFO", "TITE-PRO-ISO"),
            12,
            scenario,
            N=15,
            phi_c=0.2,
            phi_p=0.55,
            window=3.0,
            rate=2.0,
            kappa=2.0,
        )
    )
    assert rows[0]["duration_reduction_pct"] == rows[0]["duration_reduction_mcse"] == 0
    for r in rows:
        assert r["completed_checks"] == 12 and r["elimination_violations"] == 0
        assert r["mean_n1"] + r["mean_n2"] == pytest.approx(r["mean_n"])
        assert r["d1_sel_pct"] + r["d2_sel_pct"] + r[
            "nonselection_pct"
        ] == pytest.approx(100)
        assert r["duration_reduction_pct"] == pytest.approx(
            100 * (1 - r["mean_duration"] / rows[0]["mean_duration"])
        )


@pytest.mark.parametrize("p", [0.05, 0.25, 0.55, 0.9])
@pytest.mark.parametrize("m", [0, 1, 6, 42])
def test_order_predictives(m, p):
    u = min(2 * p, 1)
    j = np.arange(m + 1)
    for mass, a, b, density in [
        (pc.U_order_below, 0, p, lambda x: 2 * x / p**2),
        (pc.U_order_above, p, u, lambda x: 2 * (u - x) / (u - p) ** 2),
    ]:
        values = mass(j, m, p)
        assert values.min() >= 0
        assert values.sum() == pytest.approx(1, abs=2e-13)
        for k in {0, m // 2, m}:
            ref = quad(
                lambda x, k=k, f=density: binom.pmf(k, m, x) * f(x), a, b, epsabs=1e-60
            )[0]
            assert values[k] == pytest.approx(ref, rel=1e-10, abs=1e-50)


def test_prior_cache_isolation():
    from pro_cfo.thresholds import comparison

    args = (0, 6, 0, 0, 0.25, True)
    cache = pc.CFOThresholdCache(0.25, 6)
    assert comparison(*args, cache) == comparison(*args)
    assert comparison(*args) != comparison(*args, prior_shape="uniform")
    with pytest.raises(ValueError, match="Cache mismatch"):
        comparison(*args, cache, "uniform")
    with pytest.raises(ValueError):
        pc.gamma_R(3, 0, 0.25, "bad")


@pytest.mark.parametrize("name", ["f-PRO-CFO", "f-aCFO"])
def test_delayed_screen_and_continuous_updates(name):
    times = np.arange(9) * 0.1
    u = np.full((9, 2), 0.99)

    def run():
        return pc.run_delayed_trial(
            name,
            [0.5] * 3,
            [0.5] * 3,
            n_cohorts=3,
            arrivals=times,
            uniforms=u,
            trajectory=True,
        )

    safe = run()
    single = name == "f-aCFO"
    expected = np.repeat([1, 2, 3], 3) if single else np.ones(9)
    np.testing.assert_array_equal(safe["doses"], expected)
    assert safe["blind_esc_p"] == single
    np.testing.assert_array_equal(safe["enrollment_times"], times)
    assert len(safe["trajectory"]) == 7
    # Failure at age .25, after both other patients were censored at .2 and .1.
    u[0, 0] = 1 - 0.5**0.25
    trial = run()
    first = trial["trajectory"][0]
    assert first["counts"][0][0] == pytest.approx(3)
    assert trial["dlts_c"][0] == 1
    if single:
        assert first["decision"].next_dose == 0
        assert first["decision"].eliminated == {1, 2, 3}
        assert trial["stopped_early"] and len(trial["doses"]) == 3
    else:
        assert first["decision"].next_dose == 1 and not first["decision"].eliminated
        assert len(trial["doses"]) == 9
    assert trial["duration"] >= trial["decision_time"]


def test_fractional_elimination_without_rounding():
    # With two observed DLTs, the imputed count crosses the cutoff below 2.5.
    for x in (2.1, 2.45):
        decision = _delayed_decision(
            1,
            np.array([3, 0]),
            [np.array([x, 0])],
            0.25,
            0.35,
            frozenset(),
            0.95,
            None,
            None,
            observed=[np.array([2, 0])],
        )
        stop = betaincc(0.25 + x, 3.75 - x, 0.25) >= 0.95
        assert stop == (x == 2.45)
        assert (decision.next_dose == 0) == stop
        assert decision.eliminated == ({1, 2} if stop else set())


@pytest.mark.parametrize("options", [{}, {"min_pro_frac": 0.5}])
def test_pro_maturity_gate_keeps_enrolling(options):
    arrivals = np.array([0, 0.1, 0.2, 0.2, 1.49, 1.5, 1.6, 1.7, 1.8])
    args = {
        "n_cohorts": 3,
        "T_p": 3.0,
        "arrivals": arrivals,
        "uniforms": np.full((9, 2), 0.99),
    }
    trial = pc.run_delayed_trial("f-PRO-CFO", *P, **args, **options)
    np.testing.assert_array_equal(trial["enrollment_times"], arrivals)
    # Only the first patient reaches half the window at 1.5. Dose 2
    # must then accumulate its own follow-up before opening dose 3.
    np.testing.assert_array_equal(trial["doses"], [1] * 5 + [2] * 4)
    assert not trial["blind_esc_p"]
    ungated = pc.run_delayed_trial("f-PRO-CFO", *P, min_pro_frac=0, **args)
    assert ungated["doses"][3] == 2 and ungated["blind_esc_p"]


def test_pro_maturity_gate_accepts_observed_patient_event():
    u = np.full((6, 2), 0.99)
    u[0, 1] = 0.01
    trial = pc.run_delayed_trial(
        "f-PRO-CFO",
        [0.5] * 2,
        [0.5] * 2,
        n_cohorts=2,
        arrivals=np.arange(6) * 0.1,
        uniforms=u,
    )
    assert trial["dlts_p"][0] == 1
    np.testing.assert_array_equal(trial["doses"], [1] * 5 + [2])
    assert not trial["blind_esc_p"]


@pytest.mark.parametrize("name", ["f-PRO-CFO", "f-aCFO"])
def test_continuous_guard_with_nondefault_cohort(name):
    u = np.full((12, 2), 0.99)
    times = np.arange(12, dtype=float)

    def run():
        return pc.run_delayed_trial(
            name,
            [0.5] * 3,
            [0.5] * 3,
            n_cohorts=3,
            cohort_size=4,
            arrivals=times,
            uniforms=u,
            trajectory=True,
        )

    np.testing.assert_array_equal(run()["doses"], np.repeat([1, 2, 3], 4))
    # Two observed failures favor de-escalation before four have enrolled.
    u[4:6, 0] = 0.01
    trial = run()
    assert trial["doses"][6] == 1
    assert not trial["trajectory"][2]["decision"].eliminated
