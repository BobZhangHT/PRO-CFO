"""ADEMP studies. Without a study selector, run all studies."""

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter_ns

for lib in ("OPENBLAS", "MKL", "OMP", "NUMEXPR"):
    os.environ[lib + "_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from scipy.special import betainc

import pro_cfo as pc
from pro_cfo.dgm import regime
from pro_cfo.metrics import target_exceed_mask
from pro_cfo.thresholds import comparison

OUT = ROOT / "results/tables"
SEED = 731904
MAIN = ("PRO-CFO", "PRO-BOIN", "PRO-ISO", "CFO", "BOIN")
ALL = MAIN[:3] + ("PRO-ISO-text", "PRO-ISO-nostop") + MAIN[3:]
DELAY = ("f-PRO-CFO", "PRO-CFO", "TITE-PRO-ISO", "f-aCFO")
ABL = (
    "PRO-CFO",
    "PRO-BOIN-PostProb",
    "PRO-BOIN",
    "PRO-CFO-UnifPrior",
    "PRO-CFO-LoadSel",
    "PRO-CFO-RateMin",
    "PRO-CFO-NoGuard",
    "PRO-CFO-Relaxed",
)
FIELDS = (
    "pcs",
    "mtd_alloc_pct",
    "od_sel_pct",
    "od_alloc_pct",
    "dlt_c_pct",
    "dlt_p_pct",
    "nonselection_pct",
    "early_stop_pct",
    "target_exceed_alloc_pct",
    "mean_n",
    "mean_duration",
    "blind_esc_pct",
)
STUDIES = ("fixed", "random", "sensitivity", "delayed", "redesign")
# Wages et al., PMC10238853, Table 2. Last two columns are external PCS.
WPRT = [
    ("Both safe", [0.05, 0.15], [0.18, 0.35], 2, 85.5, 53.0),
    ("CTCAE-binding", [0.20, 0.40], [0.18, 0.35], 1, 55.4, 50.2),
    ("Concordant", [0.10, 0.20], [0.35, 0.55], 2, 53.2, 16.0),
    ("PRO-binding", [0.08, 0.15], [0.50, 0.65], 1, 44.8, 43.2),
    ("PRO-overtoxic", [0.08, 0.15], [0.65, 0.75], 0, 55.2, 76.7),
    ("CTCAE-overtoxic", [0.40, 0.45], [0.25, 0.35], 0, 79.6, 76.6),
]
TARGETS = (0.20, 0.55)


OFFTARGET = [
    ("concordant", [0.08, 0.21, 0.38, 0.55, 0.72], [0.14, 0.30, 0.48, 0.65, 0.80], 2),
    (
        "PRO-discordant",
        [0.04, 0.11, 0.19, 0.31, 0.48],
        [0.16, 0.31, 0.49, 0.64, 0.78],
        2,
    ),
    ("high-dose", [0.03, 0.06, 0.13, 0.22, 0.44], [0.08, 0.14, 0.23, 0.31, 0.54], 4),
    ("concordant", [0.03, 0.09, 0.17, 0.33, 0.52], [0.10, 0.21, 0.36, 0.54, 0.72], 3),
    (
        "PRO-discordant",
        [0.04, 0.08, 0.14, 0.23, 0.40],
        [0.18, 0.37, 0.55, 0.70, 0.84],
        2,
    ),
    (
        "PRO-overtoxic",
        [0.06, 0.10, 0.15, 0.22, 0.32],
        [0.56, 0.66, 0.74, 0.82, 0.90],
        0,
    ),
]
OFFTARGET_SEED = 91837461


def save(name, data):
    dest = OUT / name
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        if name.endswith(".json"):
            json.dump(data, f, indent=2, allow_nan=False, default=lambda v: v.tolist())
        else:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)
    tmp.replace(dest)
    print(name, flush=True)


def verify_completed(t, targets, tau, *, design):
    # Independent check using the lower tail and completed binary outcomes.
    k = t["selected_dose"]
    iso = design in ("PRO-ISO", "PRO-ISO-text", "TITE-PRO-ISO")
    if iso:
        # TITE-PRO-ISO stops on dose 1 only, using its own endpoint priors.
        k = min(k, 1)
    n = t["allocations"][:k]
    for key, phi in zip(("dlts_c", "dlts_p"), targets):
        x = t[key][:k]
        if iso:
            a, b = pc.iso_prior(phi, patient=key == "dlts_p", tite=design != "PRO-ISO")
            violation = 1 - betainc(a + x, b + (n - x), phi) > tau
        elif design in ("CFO", "f-aCFO"):
            violation = (n >= 3) & (1 - betainc(phi + x, 1 - phi + (n - x), phi) > tau)
        elif design == "BOIN":
            violation = (n >= 3) & (1 - betainc(1 + x, 1 + n - x, phi) > tau)
        else:
            violation = (n >= 3) & (1 - betainc(phi + x, 1 - phi + (n - x), phi) >= tau)
        if np.any(violation):
            raise AssertionError(
                "Recommendation at or above completed elimination boundary"
            )
    if "duration" in t and t["duration"] < t["decision_time"]:
        raise AssertionError("Duration precedes decision")


def metrics(t, k, planned, exceed):
    a = t["allocations"]
    n = int(a.sum())
    d = t["selected_dose"]
    row = [
        100 * (d == k),
        100 * a[k - 1] / n if k else 0,
        100 * (d > k),
        100 * a[k:].sum() / n,
        100 * t["dlts_c"].sum() / n,
        100 * t["dlts_p"].sum() / n,
        100 * (d == 0),
        100 * (d == 0 and n < planned),
        100 * a[exceed].sum() / n,
        n,
    ]
    if "duration" in t:
        row.extend((t["duration"], 100 * t["blind_esc_p"]))
    return row


def stats(x, binary=True):
    mu = x.mean(0)
    se = x.std(0, ddof=1) / np.sqrt(len(x))
    if binary:
        idx = [0, 2, 6, 7]
        se[idx] = np.sqrt(mu[idx] * (100 - mu[idx]) / len(x))
    return {
        key: value
        for field, m, e in zip(FIELDS, mu, se)
        for key, value in [(field, m), (field.removesuffix("_pct") + "_mcse", e)]
    }


def simulate(job):
    seed, s, methods, meta, r = job
    n, b = meta["N"], meta["cohort_size"]
    delayed = "rate" in meta
    args = (s["p_c"], s["p_p"], meta["phi_c"], meta["phi_p"], n // b, b)
    exceed = target_exceed_mask(*args[:4])
    data = np.empty((r, len(methods), len(FIELDS) - 2 * int(not delayed)))
    case = meta["study"] == "redesign"
    if case:
        extra = np.empty((r, len(methods), 4))
    for i, child in enumerate(seed.spawn(r)):
        rng = np.random.default_rng(child)
        u = pc.copula_uniforms(n if delayed else (n // b, b), meta["rho"], rng)
        if delayed:
            times = pc.generate_arrivals(n, meta["rate"], rng)
        for j, name in enumerate(methods):
            try:
                matched = name == "TITE-PRO-ISO-1.5m"
                design = "TITE-PRO-ISO" if matched else name
                if delayed:
                    t = pc.run_delayed_trial(
                        design,
                        *args,
                        uniforms=u,
                        arrivals=times,
                        T_c=meta.get("window", 1.0),
                        T_p=meta.get("window", 2.0),
                        kappa=meta["kappa"],
                        rate=meta["rate"],
                        tite_post_stop_enrollment=False,
                        tau_elim=0.95,
                        rng=rng,
                        **({"minwin": 1.5} if matched else {}),
                    )
                else:
                    t = pc.run_binary_trial(
                        name,
                        *args,
                        uniforms=u,
                        tau_elim=0.95,
                    )
                if name != "PRO-ISO-nostop":
                    verify_completed(
                        t,
                        args[2:3] if name in ("CFO", "BOIN", "f-aCFO") else args[2:4],
                        0.95,
                        design=design,
                    )
                if case:
                    d = t["selected_dose"]
                    extra[i, j] = (100 * (d == 1), 100 * (d == 2), *t["allocations"])
                data[i, j] = metrics(t, s["true_mtd"], n, exceed)
            except Exception as exc:
                raise RuntimeError((name, meta, seed.entropy, child.spawn_key)) from exc
    if not np.isfinite(data).all():
        raise ValueError(meta)
    rows = [
        dict(**meta, design=name, n_trials=r, n_failed=0, **stats(data[:, j]))
        for j, name in enumerate(methods)
    ]
    if case:
        for j, row in enumerate(rows):
            row.update(
                overdose_sel_pct=row["od_sel_pct"], overdose_sel_mcse=row["od_sel_mcse"]
            )
            for h, key in enumerate(("d1_sel_pct", "d2_sel_pct", "mean_n1", "mean_n2")):
                v = extra[:, j, h]
                row[key] = v.mean()
                row[key.removesuffix("_pct") + "_mcse"] = v.std(
                    ddof=int(h >= 2)
                ) / np.sqrt(r)
            if delayed:
                # Delta method for a ratio of means, retaining within-trial covariance.
                ref = data[:, methods.index("PRO-CFO"), -2]
                dur = data[:, j, -2]
                ratio = dur.mean() / ref.mean()
                row["duration_reduction_pct"] = 100 * (1 - ratio)
                row["duration_reduction_mcse"] = (
                    100 * (dur - ratio * ref).std(ddof=1) / (ref.mean() * np.sqrt(r))
                )
    contrasts = []
    for row in rows:
        row.update(
            completed_checks=0 if row["design"] == "PRO-ISO-nostop" else r,
            elimination_violations=0,
        )
    base = 1 if case and delayed else 0
    comparisons = {
        "fixed": (1, 2, 3, 5),
        "ablations": range(1, len(methods)),
        "delayed": (1, 2, 3),
        "redesign": range(2, len(methods)) if delayed else (1, 2),
    }
    pairs = [(base, j) for j in comparisons.get(meta["study"], ())]
    if meta["study"] == "ablations":
        pairs.extend([(1, 2), (methods.index("PRO-CFO-RateMin"), 2)])
    for base, j in pairs:
        diff = data[:, base] - data[:, j]
        row = dict(
            **meta, contrast=methods[base] + " - " + methods[j], n_trials=r, n_failed=0
        )
        for col, field in enumerate(FIELDS if delayed else FIELDS[:-2]):
            key = field.removesuffix("_pct")
            row[key + "_diff"] = diff[:, col].mean()
            row[key + "_mcse"] = diff[:, col].std(ddof=1) / np.sqrt(r)
        contrasts.append(row)
    return rows, contrasts


def job(
    seed,
    study,
    label,
    methods,
    r,
    s=None,
    N=30,
    rho=0.0,
    cohort_size=3,
    phi_c=0.25,
    phi_p=0.35,
    **kw,
):
    if s is None:
        s = pc.FIXED_SCENARIOS[label]
    return (
        seed,
        s,
        methods,
        dict(
            study=study,
            scenario=label,
            regime=s["regime"] if "regime" in s else regime(s),
            true_mtd=s["true_mtd"],
            N=N,
            rho=rho,
            cohort_size=cohort_size,
            phi_c=phi_c,
            phi_p=phi_p,
            **kw,
        ),
        r,
    )


def batch(pool, jobs):
    rows, pairs = [], []
    for a, b in pool.map(simulate, jobs, chunksize=max(1, len(jobs) // 200)):
        rows.extend(a)
        pairs.extend(b)
    return rows, pairs


def random_study(pool, seed, count):
    jobs = []
    for delta, sub in zip((0.07, 0.10, 0.15), seed.spawn(3)):
        gen, trials = sub.spawn(2)
        rng = np.random.default_rng(gen)
        quota = {
            name: count // 3 + int(j < count % 3)
            for j, name in enumerate(
                ("concordant", "PRO-discordant", "clinician-discordant")
            )
        }
        streams = iter(trials.spawn(count))
        i = 0
        while i < count:
            for s in pc.generate_random_bivariate_scenarios(64, delta=delta, rng=rng):
                group = regime(s)
                if quota[group]:
                    quota[group] -= 1
                    i += 1
                    jobs.append(
                        job(
                            next(streams),
                            "random",
                            i,
                            MAIN,
                            5,
                            s,
                            delta=delta,
                            p_c=json.dumps(s["p_c"]),
                            p_p=json.dumps(s["p_p"]),
                            k_c=s["k_c"],
                            k_p=s["k_p"],
                        )
                    )
    curves, _ = batch(pool, jobs)
    save("random_curves.csv", curves)
    summary = []
    paired = []
    by_curve = {(row["delta"], row["scenario"], row["design"]): row for row in curves}
    for delta in (0.07, 0.10, 0.15):
        for name in MAIN[1:3]:
            parts = []
            for group in (*quota, "overall"):
                if group != "overall":
                    x = np.array(
                        [
                            [
                                row[f] - by_curve[delta, row["scenario"], name][f]
                                for f in FIELDS[:-2]
                            ]
                            for row in curves
                            if row["design"] == MAIN[0]
                            and row["delta"] == delta
                            and row["regime"] == group
                        ]
                    )
                    parts.append(x)
                    se = x.std(0, ddof=1) / np.sqrt(len(x))
                else:
                    x = np.vstack(parts)
                    se = np.sqrt(sum(len(p) * p.var(0, ddof=1) for p in parts)) / len(x)
                out = {
                    "delta": delta,
                    "contrast": MAIN[0] + " - " + name,
                    "regime": group,
                    "n_curves": len(x),
                    "n_trials": len(x) * 5,
                }
                for field, mean, err in zip(FIELDS, x.mean(0), se):
                    key = field.removesuffix("_pct")
                    out[key + "_diff"] = mean
                    out[key + "_mcse"] = err
                paired.append(out)
    save("random_paired_contrasts.csv", paired)
    for delta in (0.07, 0.10, 0.15):
        for name in MAIN:
            parts = []
            for group in (*quota, "overall"):
                if group != "overall":
                    x = np.array(
                        [
                            [row[f] for f in FIELDS[:-2]]
                            for row in curves
                            if row["delta"] == delta
                            and row["design"] == name
                            and row["regime"] == group
                        ]
                    )
                    parts.append(x)
                    est = stats(x, False)
                else:
                    # Fixed stratum counts. Weight each independent curve equally.
                    x = np.vstack(parts)
                    est = stats(x, False)
                    se = np.sqrt(sum(len(p) * p.var(0, ddof=1) for p in parts)) / len(x)
                    for k, v in zip(FIELDS, se):
                        est[k.removesuffix("_pct") + "_mcse"] = v
                summary.append(
                    dict(
                        delta=delta,
                        design=name,
                        regime=group,
                        n_curves=len(x),
                        n_trials=5 * len(x),
                        n_failed=0,
                        **est,
                    )
                )
    save("random_scenarios.csv", summary)


def walkthrough():
    """Condition each decision on the Figure 1 assignments, even after divergence."""
    history = [
        (1, [2, 0, 1, 0]),
        (2, [1, 1, 0, 1]),
        (1, [3, 0, 0, 0]),
        (2, [2, 1, 0, 0]),
        (2, [2, 0, 1, 0]),
    ]
    cells = np.zeros((2, 4), int)
    cohorts = []
    banned = frozenset()
    for i, (dose, counts) in enumerate(history, 1):
        cells[dose - 1] += counts
        m = cells.sum(1)
        xc, xp = cells[:, 1] + cells[:, 3], cells[:, 2] + cells[:, 3]
        decision = pc.pro_cfo_next_dose(dose, m, xc, xp, *TARGETS, eliminated=banned)
        odds = []
        for x, phi in zip((xc, xp), TARGETS):
            value, gamma = comparison(x[0], int(m[0]), x[1], int(m[1]), phi, dose == 1)
            odds.append(
                {
                    "OR_L": value if dose == 2 else None,
                    "OR_R": value if dose == 1 else None,
                    "gamma_L": gamma if dose == 2 else None,
                    "gamma_R": gamma if dose == 1 else None,
                }
            )
        banned = decision.eliminated
        cohorts.append(
            {
                "cohort": i,
                "dose": dose,
                "n_cells": counts,
                "next_dose": decision.next_dose,
                "eliminated": sorted(banned),
                "odds": odds,
                "cumulative_cells": cells.copy(),
            }
        )
    discordance = []
    for dose, counts in enumerate(cells, 1):
        post = pc.joint_dirichlet_posterior(counts, *TARGETS)
        discordance.append(
            {
                "dose": dose,
                "discordance_mean": post["discordance_mean"],
                "discordance_ci": post["discordance_ci"],
            }
        )
    return {
        "cohorts": cohorts,
        "selected_dose": pc.select_dt_mtd(m, xc, xp, *TARGETS, eliminated=banned),
        "discordance": discordance,
        "cell_order": ["00", "10", "01", "11"],
        "endpoint_order": ["CTCAE", "PRO"],
        "interpretation": "Conditional replay of published assignments. PRO-CFO recommends dose 1 after cohort 4. The published fifth cohort received dose 2. Final next_dose is hypothetical.",
    }


def redesign(pool, seed, r):
    delayed_methods = ("PRO-CFO", "f-PRO-CFO", "TITE-PRO-ISO", "TITE-PRO-ISO-1.5m")
    streams = iter(seed.spawn(18))
    jobs = []
    scenarios = {}
    for i, (label, c, p, k, _, _) in enumerate(WPRT, 1):
        key = f"W{i}"
        scenarios[key] = {"p_c": c, "p_p": p, "true_mtd": k, "regime": label}
        for methods, reps, settings in [
            (MAIN[:4], min(2000, r), {}),
            (
                delayed_methods,
                min(1000, r // 2),
                {"window": 3.0, "rate": 2.0, "inter_arrival": 0.5, "kappa": 2.0},
            ),
            (
                delayed_methods,
                min(1000, r // 2),
                {"window": 3.0, "rate": 0.5, "inter_arrival": 2.0, "kappa": 2.0},
            ),
        ]:
            jobs.append(
                job(
                    next(streams),
                    "redesign",
                    key,
                    methods,
                    reps,
                    scenarios[key],
                    N=15,
                    cohort_size=3,
                    phi_c=TARGETS[0],
                    phi_p=TARGETS[1],
                    **settings,
                )
            )
    rows, pairs = batch(pool, jobs)
    save(
        "trial_redesign.json",
        {
            "trial": "NCT04458402",
            "sources": [
                "https://clinicaltrials.gov/study/NCT04458402",
                "https://pmc.ncbi.nlm.nih.gov/articles/PMC10238853/",
                "https://pmc.ncbi.nlm.nih.gov/articles/PMC12365655/",
            ],
            "protocol": {
                "regimens": ["41.25 Gy in 15 fractions", "38 Gy in 10 fractions"],
                "start_dose": 1,
                "n_cohorts": 5,
                "cohort_size": 3,
                "N": 15,
                "endpoints": [
                    "CTCAE v5.0 acute grade >=3 GI/GU",
                    "PRO-CTCAE GI score >=4",
                ],
                "phi_c": TARGETS[0],
                "phi_p": TARGETS[1],
                "window_months": 3,
                "clinical_window": "During WPRT through three months after completion",
                "site": "University of Cincinnati Cancer Center",
            },
            "simulation": "Prospective simulation with independent endpoints. Delayed times measured from enrollment, exponential arrivals, Weibull shape 2. TITE-PRO-ISO uses the binary patient prior because twice the patient target exceeds one.",
            "scenarios": scenarios,
            "paired_contrasts": pairs,
            "immediate": [a for a in rows if "window" not in a],
            "delayed": [a for a in rows if "window" in a],
            "published_reference": {
                "PRO-CRMB": [a[4] for a in WPRT],
                "5+2 stepwise": [a[5] for a in WPRT],
            },
            "reference_note": "PMC10238853 Table 2 PCS (%) in W1-W6 order, external and unpaired.",
            "walkthrough": walkthrough(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (*STUDIES, "quick", "all"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = [k for k in STUDIES if getattr(args, k)]
    seeds = dict(zip(STUDIES, np.random.SeedSequence(SEED).spawn(len(STUDIES))))
    r = 200 if args.quick else 5000
    fixed = list(pc.FIXED_SCENARIOS)
    for study in STUDIES:
        if chosen and not args.all and study not in chosen:
            continue
        seed = seeds[study]
        start = perf_counter_ns()
        with ProcessPoolExecutor(args.workers) as pool:
            if study == "random":
                random_study(pool, seed, 100 if args.quick else 1000)
            elif study == "redesign":
                redesign(pool, seed, r)
            else:

                def grid(file, ids, methods, settings, reps=r, seed=seed, study=study):
                    jobs = [
                        job(seed.spawn(1)[0], study, label, methods, reps, **kw)
                        for kw in settings
                        for label in ids
                    ]
                    rows, pairs = batch(pool, jobs)
                    save(file + ".csv", rows)
                    if pairs:
                        save(study + "_paired_contrasts.csv", pairs)

                if study == "fixed":
                    grid("fixed_scenarios", fixed, ALL, [{}])
                elif study == "delayed":
                    grid(
                        "delayed_pro_study",
                        ["S1", "S3", "S5", "S6", "S11", "S12"],
                        DELAY,
                        [
                            {"rate": a, "kappa": k}
                            for a in (2.0, 4.0)
                            for k in (0.5, 1.0, 2.0)
                        ],
                        100 if args.quick else 2000,
                    )
                else:
                    ids = ["S1", "S3", "S5", "S6", "S8", "S12"]
                    grid(
                        "sensitivity_correlation",
                        ids,
                        MAIN[:4],
                        [{"rho": v} for v in (0.0, 0.3, 0.6)],
                    )
                    grid(
                        "sensitivity_samplesize",
                        ids + ["S11"],
                        MAIN[:4],
                        [{"N": v} for v in (18, 30, 42)],
                    )
                    grid("ablations", fixed, ABL, [{}], study="ablations")
                    jobs = [
                        job(
                            stream,
                            "offtarget",
                            f"O{i}",
                            MAIN[:4],
                            100 if args.quick else 2000,
                            {"regime": label, "p_c": c, "p_p": p, "true_mtd": k},
                            phi_c=0.25 if i <= 3 else 0.20,
                            phi_p=0.35 if i <= 3 else 0.40,
                            p_c=json.dumps(c),
                            p_p=json.dumps(p),
                            seed_root=OFFTARGET_SEED,
                        )
                        for i, (stream, (label, c, p, k)) in enumerate(
                            zip(
                                np.random.SeedSequence(OFFTARGET_SEED).spawn(6),
                                OFFTARGET,
                            ),
                            1,
                        )
                    ]
                    save("sensitivity_offtarget.csv", batch(pool, jobs)[0])
        print(
            f"{study}: {(perf_counter_ns() - start) / 1e9:.2f} s, 0 failures",
            flush=True,
        )


if __name__ == "__main__":
    main()
