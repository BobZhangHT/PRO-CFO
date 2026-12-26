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
    assert pc.select_dt_mtd(m, c, p, mtd_selector="component_min") == 3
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


def test_wprt_matched_tite_window():
    from experiments import run_studies as studies

    methods = ("PRO-CFO", "f-PRO-CFO", "TITE-PRO-ISO", "TITE-PRO-ISO-1.5m")
    scenario = {
        "regime": "safe",
        "true_mtd": 2,
        "p_c": [0.01, 0.02],
        "p_p": [0.01, 0.02],
    }
    job = studies.job(
        np.random.SeedSequence(77),
        "redesign",
        "W1",
        methods,
        6,
        scenario,
        N=15,
        phi_c=0.2,
        phi_p=0.55,
        window=3.0,
        rate=2.0,
        kappa=2.0,
    )
    with patch.object(pc, "run_delayed_trial", wraps=pc.run_delayed_trial) as run:
        rows, pairs = studies.simulate(job)
    assert len(run.call_args_list) == 6 * len(methods)
    for i in range(0, len(run.call_args_list), len(methods)):
        calls = run.call_args_list[i : i + len(methods)]
        assert calls[-1].args[0] == calls[-2].args[0] == "TITE-PRO-ISO"
        assert calls[-1].kwargs["minwin"] == 1.5
        assert calls[-2].kwargs.get("minwin", 1.0) == 1.0
        for key in ("uniforms", "arrivals"):
            assert all(c.kwargs[key] is calls[0].kwargs[key] for c in calls)
    assert rows[-1]["design"] == methods[-1]
    assert rows[-1]["blind_esc_pct"] == 0
    assert rows[-1]["mean_n2"] > 0
    assert pairs[-1]["contrast"] == "f-PRO-CFO - TITE-PRO-ISO-1.5m"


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
    assert len(safe["trajectory"]) == (3 if single else 7)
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
    if name == "f-aCFO":
        np.testing.assert_array_equal(trial["doses"], np.repeat([1, 2, 2], 4))
        return
    assert trial["doses"][6] == 1
    assert not trial["trajectory"][2]["decision"].eliminated


def _published_runs():
    from functools import lru_cache

    streams = np.random.SeedSequence(731904).spawn(5)
    scenarios = [
        ([0.33, 0.45, 0.58, 0.70, 0.80], 1, [(63.8, 13.9, 37.0), (58.7, 18.9, 37.2)]),
        ([0.18, 0.33, 0.52, 0.60, 0.70], 2, [(61.2, 0.7, 30.6), (60.1, 1.6, 30.4)]),
        ([0.01, 0.02, 0.03, 0.33, 0.50], 4, [(70.4, 0, 24.1), (67.5, 0, 21.6)]),
        ([0.45, 0.55, 0.65, 0.75, 0.85], 0, [(50.1, 50.1, 46.2), (55.9, 55.9, 46.3)]),
    ]

    @lru_cache(None)
    def move(boin, k, m, x, banned):
        rule = pc.boin_next_dose if boin else pc.cfo_next_dose
        return rule(k, m, x, 0.33, eliminated=banned)

    @lru_cache(None)
    def select(boin, m, x):
        return pc.select_dt_mtd(
            m,
            x,
            phi_c=0.33,
            boin=boin,
            mtd_selector="posterior_prob" if boin else "cfo_isotonic",
        )

    for seed, (curve, target, paper) in zip(streams, scenarios):
        # Reuse exact public transitions across repeated discrete histories.
        counts = (
            (np.random.default_rng(seed).random((2000, 10, 3, 1)) < curve)
            .sum(2)
            .tolist()
        )
        for boin, ref in enumerate(paper):
            results = []
            for trial in counts:
                m, x, k = [0] * 5, [0] * 5, 1
                banned = frozenset()
                for cohort in trial:
                    m[k - 1] += 3
                    x[k - 1] += cohort[k - 1]
                    decision = move(boin, k, tuple(m), tuple(x), banned)
                    k, banned = decision.next_dose, decision.eliminated
                    if not k:
                        break
                choice = select(boin, tuple(m), tuple(x)) if k else 0
                results.append((choice == target, choice == 0, sum(x), sum(m)))
            hit, stop, y, n = np.array(results).T
            # Table 2 pools DLTs over enrolled patients. Use trial-level ratio influence.
            rate = y.sum() / n.sum()
            yield 100 * np.array([hit, stop, rate + (y - rate * n) / n.mean()]).T, ref
    yield _fang_batch(streams[-1]), (60.6, 35.8, 24.4, 33.9, 22.7, 20.5)


def _fang_batch(seed):
    """Vectorize pooled KM over trials, checking paths against the scalar simulator."""
    from functools import lru_cache

    rng = np.random.default_rng(seed)
    p = np.array([0.01, 0.07, 0.20, 0.35, 0.50, 0.65, 0.80])
    draws = rng.random((1000, 107))
    epochs = np.c_[np.zeros(len(draws)), draws[:, :35].cumsum(1)]
    uniforms = draws[:, 35:].reshape(-1, 36, 2)
    shape = np.log2(np.log1p(-p) / np.log1p(-p / 2))
    onset = np.full_like(epochs, np.inf)
    doses = np.zeros_like(epochs, int)
    current = np.ones(len(draws), int)
    result = np.zeros((len(draws), 6))

    @lru_cache(None)
    def review(k, m, x):
        return _delayed_decision(
            k, m, [x], 0.2, 0.35, frozenset(), 0.95, None, None, observed=None
        ).next_dose

    @lru_cache(None)
    def choose(m, x):
        return pc.select_dt_mtd(m, x, phi_c=0.2, mtd_selector="cfo_isotonic")

    for end in range(3, 37, 3):
        active = np.flatnonzero(current)
        k = current[active, None] - 1
        block = slice(end - 3, end)
        doses[active, block] = k + 1
        u = uniforms[active, block, 0]
        t = 3 * (np.log1p(-u) / np.log1p(-p[k])) ** (1 / shape[k])
        onset[active, block] = np.where(t <= 3, t, np.inf)
        age = (
            np.minimum(epochs[active, end, None] - epochs[active, :end], 3)
            if end < 36
            else np.full((len(active), end), 3.0)
        )
        time = np.minimum(age, onset[active, :end])
        event = onset[active, :end] <= age
        # Continuous event times. For each pending patient multiply hazard
        # complements at later failures to obtain S(T)/S(u).
        risk = (time[:, :, None] >= time[:, None, :]).sum(1)
        later = (time[:, None, :] > age[:, :, None] + 1e-5) & event[:, None, :]
        y = np.where(event, 1.0, 1 - np.prod(1 - later / risk[:, None, :], axis=2))
        assigned = doses[active, :end, None] == np.arange(1, 8)
        counts = assigned.sum(1).tolist()
        events = (assigned * y[:, :, None]).sum(1).tolist()
        for i, m, x in zip(active, counts, events, strict=True):
            if end < 36:
                current[i] = review(int(current[i]), tuple(m), tuple(x))
            if end == 36 or not current[i]:
                d = choose(tuple(m), tuple(x)) if current[i] else 0
                result[i] = [
                    100 * (d == 3),
                    100 * m[2] / 36,
                    100 * (d > 3),
                    100 * sum(m[3:]) / 36,
                    100 * np.isfinite(onset[i]).sum() / 36,
                    epochs[i, end - 1] + 3,
                ]
    for i in range(10):
        t = pc.run_delayed_trial(
            "f-aCFO",
            p,
            p,
            0.2,
            n_cohorts=12,
            T_c=3,
            T_p=3,
            arrivals=epochs[i],
            uniforms=uniforms[i],
            tte_para=0.5,
        )
        np.testing.assert_array_equal(t["doses"], doses[i, doses[i] > 0])
        assert result[i, 0] == 100 * (t["selected_dose"] == 3)
    return result


def test_published_paper_reproduction_jin_yin_2022_and_fang_2025():
    for sample, published in _published_runs():
        error = sample.std(0, ddof=1) / np.sqrt(len(sample))
        assert np.all(abs(sample.mean(0) - published) <= 3.5 * error), (
            sample.mean(0),
            published,
            error,
        )


_TARGETS = (0.2, 0.25, 0.3, 0.33, 0.35)


def _reference_selector(m, x, phi, boin):
    from scipy.optimize import isotonic_regression

    y, n = np.array(x), np.array(m)
    a, b = (1, 1) if boin else (phi, 1 - phi)
    unsafe = (n >= 3) & (1 - betainc(a + y, b + n - y, phi) > 0.95)
    idx = np.flatnonzero((n > 0) & ~np.maximum.accumulate(unsafe))
    if not idx.size:
        return 0
    if boin:
        a = b = 0.05
    mu = (a + y[idx]) / (a + b + n[idx])
    fit = isotonic_regression(mu, weights=(a + b + n[idx] + 1) / (mu * (1 - mu))).x
    return idx[np.argmin(abs(fit + 1e-10 * np.arange(1, len(idx) + 1) - phi))] + 1


def _check_selector(phi, boin):
    for m in [(3, 3, 3), (3, 6, 0), (6, 3, 9)]:
        for x in itertools.product(*(range(n + 1) for n in m)):
            assert pc.select_dt_mtd(
                m,
                x,
                phi_c=phi,
                boin=boin,
                mtd_selector="posterior_prob" if boin else "cfo_isotonic",
            ) == _reference_selector(m, x, phi, boin)


def test_cran_boin_exact_parity():
    for p in _TARGETS:
        lo, hi = 0.6 * p, 1.4 * p
        e = math.log((1 - lo) / (1 - p)) / math.log(p * (1 - lo) / (lo * (1 - p)))
        d = math.log((1 - p) / (1 - hi)) / math.log(hi * (1 - p) / (p * (1 - hi)))
        np.testing.assert_allclose(pc.boin_boundaries(p), (e, d), rtol=1e-14)
        for n in range(1, 43):
            cutoff = (
                round(d * n) + 1
                if abs(round(d * n) - d * n) < 1e-12
                else math.ceil(d * n)
            )
            for x in range(n + 1):
                ban = n >= 3 and 1 - betainc(x + 1, n - x + 1, p) > 0.95
                r = pc.boin_next_dose(2, [3, n, 0], [0, x, 0], p)
                assert r.next_dose == (
                    1 if ban or x >= cutoff else 3 if x <= math.floor(e * n) else 2
                )
                assert r.eliminated == ({2, 3} if ban else set())
        _check_selector(p, True)
    with patch.object(designs, "boin_boundaries", return_value=(0.2, 0.4)):
        assert pc.boin_next_dose(2, [3, 5, 0], [0, 2, 0]).next_dose == 2


def test_cran_cfo_exact_parity():
    import hashlib

    from pro_cfo.delayed import _acfo
    from pro_cfo.thresholds import _cran_pair

    # CFO.next.R: concatenate as.integer(t(All.OR.table(...) > optim.gamma.fn(...)$gamma))
    # in (m,n,L/R) order, excluding (0,0), then hash the ASCII 0/1 string.
    digests = [
        "43112989a509d08d15c7dfd360ddb2532961142b02f1413b91429298a224a18f",
        "a484adb15fb900b7661e08807644aecb8bf9887baa63db4f3cdfd30a35708c90",
        "9c0d804fe7f0df6334918cbb2c144fa5dc1960ab019471b87a6ccae852a7cb54",
        "9b32b7aaa15929928ab3cd7762d59730874758f6da7916ea3c5a20ff3f53d7d3",
        "e0448a62b61e5a087d3ef38fd909ae323442cffdc286d8ca0f0513aee302d348",
    ]
    sizes = (0, 3, 6, 9)
    for p, digest in zip(_TARGETS, digests, strict=True):
        votes = {}
        for m, n in itertools.product(sizes, repeat=2):
            if m + n:
                gl, gr, l, r = _cran_pair(m, n, p)
                votes[m, n, 0] = l > gl
                votes[m, n, 1] = r > gr
        bits = (
            np.concatenate([v.ravel() for v in votes.values()]).astype(int).astype("S1")
        )
        assert hashlib.sha256(bits.tobytes()).hexdigest() == digest
        unsafe = {
            (n, x): n >= 3 and 1 - betainc(p + x, 1 - p + n - x, p) >= 0.95
            for n in sizes
            for x in range(n + 1)
        }
        for a, b, c in itertools.product(sizes, sizes[1:], sizes):
            for x, y, z in np.ndindex(a + 1, b + 1, c + 1):
                ban = next(
                    (
                        i
                        for i, key in enumerate(((a, x), (b, y), (c, z)), 1)
                        if unsafe[key]
                    ),
                    4,
                )
                left = votes[a, b, 0][x, y]
                right = ban == 4 and votes[b, c, 1][y, z]
                expected = 1 if ban <= 2 else 2 + int(right) - int(left)
                result = pc.cfo_next_dose(2, [a, b, c], [x, y, z], p)
                assert result.next_dose == expected and result.eliminated == set(
                    range(ban, 4)
                )
        _check_selector(p, False)
    assert _acfo(1, [3, 0, 0], [0, 0, 0], 0.2, {2, 3}, 0.95, None).next_dose == 1
    # R aCFO.next includes dose 3 in the sum when dose 2 remains open.
    assert _acfo(1, [3, 6, 3], [1, 1, 3], 0.25, {3}, 0.95, None).next_dose == 1
    assert _acfo(1, [3, 6], [1, 1], 0.25, set(), 0.95, None).next_dose == 2
    np.testing.assert_allclose(
        pc.fractional_pro_counts([1, 1, 2, 2], [1, 3, 3, 0.5], [2, 2, 4, 4], 3),
        [1.5, 0.5],
    )
    np.testing.assert_array_equal(
        pc.fractional_pro_counts([1, 2], [1, 1], [2, 3], 3), [0, 0]
    )


def test_audit_fractional_and_clock():
    from experiments.run_studies import WPRT

    def stream(key, n, rate):
        rng = np.random.default_rng(np.random.SeedSequence(731904, spawn_key=key))
        return {
            "uniforms": pc.copula_uniforms(n, 0, rng),
            "arrivals": pc.generate_arrivals(n, rate, rng),
            "trajectory": True,
        }

    s = pc.FIXED_SCENARIOS["S3"]
    t = pc.run_delayed_trial(
        "f-PRO-CFO", s["p_c"], s["p_p"], kappa=0.5, **stream((3, 19, 32), 30, 4)
    )
    review = t["trajectory"][9]
    assert review["counts"][1][2] / 4 == 0.3500000000000001
    assert review["counts"][1][2] / 4 == pytest.approx(7 / 20)
    assert review["dose"] == review["decision"].next_dose == 3
    args = stream((4, 14, 13), 15, 0.5)
    t = pc.run_delayed_trial(
        "PRO-CFO", *WPRT[4][1:3], 0.2, 0.55, 5, T_c=3, T_p=3, kappa=2, **args
    )
    assert t["stopped_early"] and t["dlts_p"][0] == 3
    assert t["duration"] == t["decision_time"] == pytest.approx(5.34343797352)
    assert args["arrivals"][3] == pytest.approx(6.19006491)


def test_numerical_boundaries():
    assert pc.gamma_L(3, 3, 0.5) == 1
    assert (
        pc.pro_cfo_next_dose(2, [3, 3, 0], [1, 2, 0], [0, 0, 0], 0.5, 0.5).next_dose
        == 2
    )
    with pytest.raises(ValueError):
        designs._prior(0.8, 0.6, 0.4)
    assert pc.U_order_above(np.arange(4), 3, 0.99999999999999).sum() == pytest.approx(
        1, abs=1e-14
    )


def _wages_reference(z, curves, name):
    """Direct procdp/onetitecdp decision translation with shared event draws."""
    from scipy.optimize import brentq, isotonic_regression
    from scipy.special import betaincinv

    late = name == "TITE-PRO-ISO"
    b = 1 if late else 3
    targets = np.array([0.25, 0.35])
    prior = []
    for j, p in enumerate(targets):
        mult, q = (
            (1.5, 0.9) if j and name in ("PRO-ISO", "PRO-ISO-nostop") else (2, 0.95)
        )

        def objective(s, p=p, mult=mult, q=q):
            return betainc(p * s / (1 - p), s, mult * p) - q

        shape = brentq(objective, 0.0001, 100)
        prior.append((shape * p / (1 - p), shape))
    level = []
    cur = 0
    windows = np.array([1.0, 2.0])
    for end in range(b, 31, b):
        level.extend([cur] * b)
        risks = np.asarray(curves).T[level]
        tox = z[:end] < risks
        age = (end - np.arange(end))[:, None] * 0.25
        if late and end < 30:
            tox &= windows * np.log1p(-z[:end]) / np.log1p(-risks) <= age
            weights = np.where(tox, 1.0, np.minimum(age / windows, 1.0))
        else:
            weights = np.ones_like(tox, float)
        n = np.bincount(level)
        choice, moves = [], []
        for j, (p, (a, h)) in enumerate(zip(targets, prior)):
            y = np.bincount(level, weights=tox[:, j])
            w = np.bincount(level, weights=weights[:, j])
            if (
                name != "PRO-ISO-nostop"
                and 1 - betainc(a + y[0], h + w[0] - y[0], p) > 0.95
            ):
                if late and end < 30:
                    level.append(cur)
                return 0, np.bincount(level, minlength=5)
            if not late and len(n) < 5 and not y.any():
                choice.append(cur + 1)
                moves.append(cur + 1)
                continue
            med = (
                betaincinv(a + y, h + w - y, 0.5)
                if late
                else (a + y - 1 / 3) / (a + h + n - 2 / 3)
            )
            fit = isotonic_regression(med, weights=n).x
            loss = np.abs(fit - p)
            ties = np.flatnonzero(loss == loss.min())
            k = ties[0] if min(fit[ties]) > p else ties[-1]
            choice.append(k)
            eligible = not late or np.any(
                (np.array(level) == k) & ~tox[:, j] & (weights[:, j] >= 1 / windows[j])
            )
            moves.append(k + int(fit[k] < p and k + 1 == len(n) < 5 and eligible))
        cur = min(moves)
    return min(choice) + 1, np.bincount(level, minlength=5)


def test_wages_lin_pro_iso_and_tite_parity():
    for i, seed in enumerate(np.random.SeedSequence(22).spawn(100)):
        z = np.random.default_rng(seed).random((30, 2))
        s = pc.FIXED_SCENARIOS[f"S{i % 12 + 1}"]
        curves = s["p_c"], s["p_p"]
        for name in ("PRO-ISO", "PRO-ISO-text", "PRO-ISO-nostop", "TITE-PRO-ISO"):
            if name == "TITE-PRO-ISO":
                trial = pc.run_delayed_trial(
                    name, *curves, uniforms=z, arrivals=np.arange(1, 31) * 0.25
                )
            elif name == "PRO-ISO":
                trial = pc.pro_iso_trial(*curves, uniforms=z.reshape(10, 3, 2))
            else:
                trial = pc.run_binary_trial(name, *curves, uniforms=z.reshape(10, 3, 2))
            choice, alloc = _wages_reference(z, curves, name)
            assert trial["selected_dose"] == choice, (i, name)
            np.testing.assert_array_equal(trial["allocations"], alloc)


def test_asset_count_rounding_and_mcse():
    from experiments.build_paper_assets import fmt, fmt_mcse, mean

    assert fmt(mean([1 / 3, 2 / 3, 0.05])) == "0.4"
    assert fmt(-1.2249999999999999, 2) == "-1.23"
    assert fmt_mcse(0.000345) == "0.00035"
    assert fmt_mcse(0) == "0.00"


def test_matched_factorial_stream():
    from experiments.run_studies import ABL, job, simulate

    rows, pairs = simulate(job(np.random.SeedSequence(177), "ablations", "S3", ABL, 50))
    cells = {row["design"]: row for row in rows}
    by_name = {row["contrast"]: row for row in pairs}
    for a, b in [("PRO-CFO", "PRO-CFO-RateMin"), ("PRO-BOIN-PostProb", "PRO-BOIN")]:
        for key in ("mtd_alloc_pct", "od_alloc_pct", "mean_n", "early_stop_pct"):
            assert cells[a][key] == cells[b][key]
        assert by_name[a + " - " + b]["pcs_diff"] == pytest.approx(
            cells[a]["pcs"] - cells[b]["pcs"]
        )


def test_fractional_cran_cache():
    from pro_cfo.thresholds import _cran_odds, cran_comparison

    for p in _TARGETS:
        for x, y in [(0.0, 1.1), (1.4, 0.0), (1.5, 2.3)]:
            expected = _cran_odds(np.array([x]), 3, np.array([y]), 6, p)
            for side, value in enumerate(expected):
                assert cran_comparison(x, 3, y, 6, p, side)[0] == pytest.approx(
                    value.item(), rel=1e-13
                )


def test_cran_strict_final_and_inclusive_interim():
    tau = betaincc(3.25, 0.75, 0.25)
    assert pc.cfo_next_dose(1, [3, 0], [3, 0], tau_elim=tau).next_dose == 0
    assert (
        pc.select_dt_mtd([3, 0], [3, 0], mtd_selector="cfo_isotonic", tau_elim=tau) == 1
    )
    assert (
        pc.select_dt_mtd([3, 0], [3, 0], boin=True, tau_elim=betaincc(4, 1, 0.25)) == 1
    )
    assert pc.pro_boin_next_dose(1, [3, 0], [3, 0], [0, 0], tau_elim=tau).next_dose == 0


def test_fang_single_patient_cohorts():
    epochs = np.array([0.0, 0.25, 1.1, 1.4])
    t = pc.run_delayed_trial(
        "f-aCFO",
        *P,
        n_cohorts=4,
        cohort_size=1,
        arrivals=epochs,
        uniforms=np.full((4, 2), 0.99),
        trajectory=True,
    )
    np.testing.assert_allclose(
        [r["time"] for r in t["trajectory"]], [0.25, 1.1, 1.4, 3.4]
    )
