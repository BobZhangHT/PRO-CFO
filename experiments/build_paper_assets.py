"""Build print assets exclusively from saved study summaries."""

import hashlib
import json
import re
import sys
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pro_cfo import FIXED_SCENARIOS

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1] / "results"
T = ROOT / "tables"
F = ROOT / "figures"
MAIN = ("PRO-CFO", "PRO-BOIN", "PRO-ISO", "CFO", "BOIN")
DELAY = ("f-PRO-CFO", "PRO-CFO", "TITE-PRO-ISO", "f-aCFO")
COLORS = {
    "PRO-CFO": "#3981bd",
    "PRO-BOIN": "#f5af54",
    "PRO-ISO": "#c58eb7",
    "CFO": "#c3cdd5",
    "f-PRO-CFO": "#2bb3a1",
    "TITE-PRO-ISO": "#c58eb7",
    "f-aCFO": "#c3cdd5",
}
INK = "#162d40"
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#87919b",
        "axes.linewidth": 0.65,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,
        "figure.dpi": 300,
        "text.color": "#172b3b",
        "axes.axisbelow": True,
    }
)


def dec(value):
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError(f"Nonfinite result {value}")
    # Recover count fractions only within floating summation noise.
    if not isinstance(value, Decimal) and abs(number) >= Decimal("1e-8"):
        r = Fraction(number).limit_denominator(100000)
        exact = Decimal(r.numerator) / r.denominator
        if abs(exact - number) < Decimal("1e-11"):
            return exact
    return number


def fmt(value, digits=1):
    unit = Decimal(1).scaleb(-digits)
    number = dec(value)
    # Repeating rational means may fall one Decimal ulp below a half unit.
    half = (number / unit).to_integral_value(rounding="ROUND_FLOOR") * unit + unit / 2
    if abs(number - half) < min(Decimal("1e-11"), unit * Decimal("1e-8")):
        number = half
    rounded = number.quantize(unit, rounding=ROUND_HALF_UP)
    return format(rounded or abs(rounded), "f")


def fmt_mcse(value, digits=2):
    if 0 < value < dec(".005"):
        digits = max(digits, 1 - dec(value).adjusted())
    return fmt(value, digits)


def latex_count(value):
    return f"{int(value):,}".replace(",", "{,}")


def mean(values):
    return sum(map(dec, values)) / len(values)


def mcse(errors):
    """Equal-weight mean of independent cells. Random cells are already stratified."""
    return sum(dec(x) ** 2 for x in errors).sqrt() / len(errors)


def reduction(value, reference):
    return 100 * (reference - value) / reference


HATCH = dict(
    zip(
        (*MAIN[:4], *[DELAY[i] for i in (0, 2, 3)]),
        ("", "///", "xx", "...", "\\\\", "++", "oo"),
        strict=True,
    )
)


def layout(h, rows=1):
    fig, axs = plt.subplots(rows, 2, figsize=(7.4, h))
    fig.subplots_adjust(
        left=0.072,
        right=0.982,
        bottom=0.18 if rows == 1 else 0.117,
        top=0.88 if rows == 1 else 0.93,
        wspace=0.23,
        hspace=0.75,
    )
    for ax in axs.flat:
        ax.yaxis.set_major_formatter(lambda x, pos: fmt(x, 0))
        ax.grid(axis="y", lw=0.65, color="#dfe6ec")
        ax.tick_params(pad=5)
    return fig, axs.ravel()


def bars(ax, title, groups, labels, names, metric, limit=None):
    ax.set_title(title)
    x = np.arange(len(groups))
    width = 0.19 if len(names) == 4 else 0.24
    for i, name in enumerate(names):
        vals = [float(mean(g.loc[g.design == name, metric])) for g in groups]
        if not np.isfinite(vals).all() or (limit and max(vals) > limit):
            raise ValueError((title, name, vals))
        ax.bar(
            x + (i - (len(names) - 1) / 2) * (width + 0.033),
            vals,
            width,
            label=name,
            color=COLORS[name],
            edgecolor=INK,
            lw=0.85,
            hatch=HATCH[name],
        )
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.55, len(x) - 0.45)
    ax.set_ylim(0, limit or ax.get_ylim()[1] * 1.05)


def legend(fig, ax, y):
    handles, labels = ax.get_legend_handles_labels()
    return fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.5, y),
        ncol=len(handles),
        frameon=False,
        handlelength=1.7,
        columnspacing=1.25,
        handleheight=1.25,
    )


def check(fig, legends):
    """Validate rendered text, bars, markers, legend keys and page margins."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []

    def add(name, b):
        if not fig.bbox.contains(*b.min) or not fig.bbox.contains(*b.max):
            raise ValueError(f"Outside page: {name}")
        for other, prev in boxes:
            if b.overlaps(prev):
                raise ValueError(f"Collision: {name} / {other}")
        boxes.append((name, b))

    for ax in fig.axes:
        for text in [
            ax.title,
            ax.xaxis.label,
            ax.yaxis.label,
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
            *ax.texts,
        ]:
            if not text.get_visible() or not text.get_text():
                continue
            if (
                text in ax.get_yticklabels()
                and not ax.get_ylim()[0] <= text.get_position()[1] <= ax.get_ylim()[1]
            ):
                continue
            if text.get_fontsize() < 10:
                raise ValueError("Undersized text")
            add(text.get_text(), text.get_window_extent(renderer))
        for rect in ax.patches:
            add(
                "bar",
                rect.get_window_extent(renderer).padded(
                    rect.get_linewidth() * fig.dpi / 144
                ),
            )
        for line in ax.lines:
            radius = (
                (line.get_markersize() + line.get_markeredgewidth()) * fig.dpi / 144
            )
            for x, y in line.get_transform().transform(line.get_xydata()):
                b = Bbox.from_extents(x - radius, y - radius, x + radius, y + radius)
                add(line.get_label(), b)
                if not ax.bbox.contains(*b.min) or not ax.bbox.contains(*b.max):
                    raise ValueError("Clipped marker")
                for other in ax.lines:
                    if other is line or other.get_linestyle() == "None":
                        continue
                    if (
                        other.get_path()
                        .transformed(other.get_transform())
                        .intersects_bbox(
                            b.padded(other.get_linewidth() * fig.dpi / 144),
                            filled=False,
                        )
                    ):
                        raise ValueError(f"Line crosses {line.get_label()}")
    for key in legends:
        for t in [*key.get_texts(), *key.get_lines(), *key.get_patches()]:
            add("legend", t.get_window_extent(renderer))


def export(fig, file, legends):
    check(fig, legends)
    fig.savefig(F / (file + ".pdf"))
    fig.savefig(F / (file + ".png"), dpi=300)
    with Image.open(F / (file + ".png")) as im:
        im.convert("L").save(F / (file + "_gray.png"), dpi=(300, 300))
    plt.close(fig)
    print(file, "passed layout checks")


def fixed(data):
    fig, (a, b) = layout(4.6)
    groups = [
        data[data.regime == v]
        for v in ("concordant", "PRO-discordant", "clinician-discordant", "overtoxic")
    ] + [data]
    labels = ["Both", "PRO", "Clin.", "None", "All"]
    bars(
        a,
        "A   Correct choice (%) \u2191",
        groups,
        labels,
        MAIN[:4],
        "pcs",
        100,
    )
    bars(
        b,
        "B   Overdose allocation (%) \u2193",
        groups[:3] + groups[-1:],
        labels[:3] + labels[-1:],
        MAIN[:4],
        "od_alloc_pct",
        None,
    )
    export(fig, "fig1_fixed_scenarios", [legend(fig, a, 0.043)])


def random_delayed(random, delay):
    fig, (a, b, c, d) = layout(7.6, 2)
    data = random[random.regime == "overall"]
    gaps = [0.07, 0.10, 0.15]
    for ax, metric, title in [
        (a, "pcs", "A   Correct selection (%) \u2191"),
        (b, "od_alloc_pct", "B   Overdose allocation (%) \u2193"),
    ]:
        bars(
            ax,
            title,
            [data[data.delta == gap] for gap in gaps],
            [rf"$\delta={fmt(gap, 2)}$" for gap in gaps],
            MAIN[:4],
            metric,
        )
    groups = [delay[delay.rate == v] for v in (2, 4)]
    labels = [r"$\lambda = 2$", r"$\lambda = 4$"]
    bars(
        c,
        "C   Correct choice (%) \u2191",
        groups,
        labels,
        DELAY,
        "pcs",
    )
    bars(
        d,
        "D   Duration (months) \u2193",
        groups,
        labels,
        DELAY,
        "mean_duration",
    )
    export(
        fig, "fig2_random_and_delayed", [legend(fig, a, 0.532), legend(fig, c, 0.04)]
    )


def redesign(data):
    fig, axes = layout(7.6, 2)
    for rate, (a, b), letters in zip(
        (2, 0.5), axes.reshape(2, 2), ("AB", "CD"), strict=True
    ):
        frame = data[data.rate == rate]
        groups = [frame[frame.scenario == w] for w in WPRT] + [frame]
        labels = [*WPRT, "Mean"]
        tag = rf"$\lambda={fmt(rate)}$"
        bars(
            a,
            letters[0] + "   Correct choice (%) \u2191   " + tag,
            groups,
            labels,
            DELAY[:3],
            "pcs",
            100,
        )
        bars(
            b,
            letters[1] + "   Months \u2193   " + tag,
            groups,
            labels,
            DELAY[:3],
            "mean_duration",
        )
    export(fig, "fig3_trial_redesign", [legend(fig, a, 0.038)])


ABLATIONS = (
    "PRO-CFO",
    "PRO-BOIN-PostProb",
    "PRO-BOIN",
    "PRO-CFO-UnifPrior",
    "PRO-CFO-LoadSel",
    "PRO-CFO-RateMin",
    "PRO-CFO-NoGuard",
    "PRO-CFO-Relaxed",
)
WPRT = tuple(f"W{i}" for i in range(1, 7))
IMMEDIATE = MAIN[:4]
MATCHED = "TITE-PRO-ISO-1.5m"
REDESIGN_DELAYED = ("PRO-CFO", "f-PRO-CFO", "TITE-PRO-ISO")
WORDS = ("One", "Two", "Three", "Four", "Five", "Six")


FIXED = (*MAIN[:3], "PRO-ISO-text", "PRO-ISO-nostop", *MAIN[3:])
METHOD = {
    "PRO-CFO": "ProCFO",
    "PRO-BOIN": "ProBOIN",
    "PRO-ISO": "ProISO",
    "PRO-ISO-text": "ProISOText",
    "PRO-ISO-nostop": "ProISONoStop",
    "CFO": "CFO",
    "BOIN": "BOIN",
    "f-PRO-CFO": "Fractional",
    "TITE-PRO-ISO": "TiteISO",
    "f-aCFO": "FractionalACFO",
    "PRO-BOIN-PostProb": "ProBOINPostProb",
    **{name: name.split("-")[-1] for name in ABLATIONS[3:]},
}
METRICS = {
    "pcs": "PCS",
    "mtd_alloc_pct": "TargetAlloc",
    "od_sel_pct": "ODSel",
    "od_alloc_pct": "ODAlloc",
    "target_exceed_alloc_pct": "ExceedAlloc",
    "nonselection_pct": "Nonselection",
    "early_stop_pct": "EarlyStop",
    "mean_n": "MeanN",
    "mean_duration": "Months",
    "blind_esc_pct": "BlindEsc",
    "dlt_c_pct": "DLTC",
    "dlt_p_pct": "DLTP",
    "d1_sel_pct": "DoseOneSel",
    "d2_sel_pct": "DoseTwoSel",
    "mean_n1": "MeanNOne",
    "mean_n2": "MeanNTwo",
    "duration_reduction_pct": "Reduction",
}
REGIME = {
    "concordant": "Concordant",
    "PRO-discordant": "Patient",
    "clinician-discordant": "Clinician",
    "overtoxic": "Toxic",
    "overall": "",
}
GAPS = {0.07: "GapSeven", 0.10: "GapTen", 0.15: "GapFifteen"}
RATES = {2: "RateTwo", 4: "RateFour"}
W_RATES = {2: "WPRTDelayed", 0.5: "WPRTProtocol"}
SCENARIO = dict(
    zip(
        FIXED_SCENARIOS,
        (
            "S" + w
            for w in (*WORDS, "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve")
        ),
        strict=True,
    )
)


def grid(frame, **levels):
    keys = list(levels)
    expected = pd.MultiIndex.from_product(levels.values(), names=keys)
    indexed = frame.set_index(keys, verify_integrity=True)
    if not indexed.index.sort_values().equals(expected.sort_values()):
        raise ValueError(
            f"Missing or unexpected cells for {keys}: {expected.difference(indexed.index)}"
        )
    return indexed.loc[expected].reset_index()


def redesign_frames(case):
    immediate, late = (pd.DataFrame(case[key]) for key in ("immediate", "delayed"))
    for frame in (immediate, late):
        if "od_sel_mcse" not in frame:
            frame["od_sel_mcse"] = frame["overdose_sel_mcse"]
    return (
        grid(immediate, scenario=WPRT, design=IMMEDIATE),
        grid(late, rate=W_RATES, scenario=WPRT, design=(*REDESIGN_DELAYED, MATCHED)),
    )


def odds_tex(value):
    if value is None:
        return "--"
    number = dec(value)
    if not number:
        return "0"
    exponent = number.adjusted()
    rounded = dec(fmt(number, 2 - exponent))
    exponent = rounded.adjusted()
    if exponent < -4 or exponent >= 3:
        mantissa = format(rounded.scaleb(-exponent).normalize(), "f")
        return rf"\ensuremath{{{mantissa}\times 10^{{{exponent}}}}}"
    return format(rounded.normalize(), "f")


def mcse_bound(errors):
    return format(
        dec(max(errors)).quantize(Decimal(".01"), rounding=ROUND_CEILING), "f"
    )


def redesign_tables(case, immediate, delayed):
    rows = []
    for frame, setting, methods in [
        (immediate, "Immediate", IMMEDIATE),
        *[
            (delayed[delayed.rate == rate], rf"$\lambda={fmt(rate)}$", DELAY[:3])
            for rate in W_RATES
        ],
    ]:
        for metric, unit in [
            ("pcs", "PCS"),
            ("od_alloc_pct", "OD"),
            ("mean_duration", "Months"),
        ]:
            if metric not in frame:
                continue
            for i, name in enumerate(methods):
                values = (
                    frame[frame.design == name]
                    .set_index("scenario")
                    .loc[list(WPRT), metric]
                )
                rows.append(
                    [
                        setting if i == 0 else "",
                        unit if i == 0 else "",
                        name,
                        *[fmt(v) for v in [*values, mean(values)]],
                    ]
                )
    for i, name in enumerate(("PRO-CRMB", "5+2 stepwise")):
        values = case["published_reference"][name]
        rows.append(
            [
                "Published" if not i else "",
                "PCS" if not i else "",
                name,
                *[fmt(v) for v in [*values, mean(values)]],
            ]
        )
    table(
        "redesign",
        "Prospective redesign of NCT04458402 ($N = 15$, immediate and three-month delayed outcomes).",
        ["Setting", "Metric", "Design", *WPRT, "Mean"],
        rows,
        r"OD denotes overdose allocation. Simulated MCSEs $\le "
        + mcse_bound(
            [
                g[k].max()
                for g in (immediate, delayed)
                for k in ("pcs_mcse", "od_alloc_mcse")
            ]
        )
        + r"$ pp and $\le "
        + mcse_bound(delayed.mean_duration_mcse)
        + r"$ months. Published PCS from \citet[Table~2]{wages2023wprt}.",
        font=r"\footnotesize",
    )

    replay = case["walkthrough"]
    rows = []
    for step in replay["cohorts"]:
        cells = ",".join(map(str, step["n_cells"]))
        removed = ",".join(map(str, step["eliminated"] or [])) or "--"
        move = step["next_dose"]
        for endpoint, odds in zip(("C", "P"), step["odds"], strict=True):
            values = [
                (odds or {}).get(key) for key in ("OR_L", "gamma_L", "OR_R", "gamma_R")
            ]
            rows.append(
                [
                    str(step["cohort"]) if endpoint == "C" else "",
                    str(step["dose"]) if endpoint == "C" else "",
                    f"$({cells})$" if endpoint == "C" else "",
                    endpoint,
                    *map(odds_tex, values),
                    removed if endpoint == "C" else "",
                    ("--" if move is None else str(move)) if endpoint == "C" else "",
                ]
            )
    differences = "".join(
        f"After cohort {prev['cohort']}, PRO-CFO recommends dose {prev['next_dose']} "
        f"and the published sequence uses dose {current['dose']}. "
        for prev, current in pairwise(replay["cohorts"])
        if prev["next_dose"] and prev["next_dose"] != current["dose"]
    )
    counts = [(c[0], c[2]) for c in replay["cohorts"][-1]["cumulative_cells"]]
    if len(set(counts)) != 1:
        raise ValueError("The clinician-negative counts differ between doses")
    summary = replay["discordance"][0]
    lower, upper = summary["discordance_ci"]
    table(
        "walkthrough",
        "PRO-CFO decisions on the simulated NCT04458402 trajectory in Wages et al. (2023, Figure 1).",
        [
            "Cohort",
            "Dose",
            "Counts",
            "Endpt.",
            r"$\mathrm{OR}_L$",
            r"$\gamma_L$",
            r"$\mathrm{OR}_R$",
            r"$\gamma_R$",
            "Elim.",
            "Next",
        ],
        rows,
        r"Counts are cohort increments in $(C,P)=(0,0),(1,0),(0,1),(1,1)$ order. Odds use cumulative data. "
        r"C and P denote clinician and patient events. Elim. lists excluded doses. Next gives the recommendation (hypothetical for the last cohort). Dashes mark unavailable entries. "
        + differences
        + rf"The final choice is dose {replay['selected_dose']}. At both doses the clinician-negative counts $(n_{{00}},n_{{01}})=({counts[0][0]},{counts[0][1]})$ give the same posterior mean for $\Pr(P=1\mid C=0)$, "
        + rf"{fmt(summary['discordance_mean'], 3)} (95\% credible interval {fmt(lower, 3)}--{fmt(upper, 3)}).",
        font=r"\footnotesize",
    )


def table(file, caption, header, rows, note, font=r"\small"):
    left = 3 if file == "redesign" else 1
    fmt = "l" * left + "r" * (len(header) - left)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering" + font,
        r"\caption{" + caption + "}",
        r"\label{tab:" + file + "}",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + fmt + r"@{}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    for i, row in enumerate(rows):
        if i and (
            (file in ("random", "delayed") and row[0] != rows[i - 1][0])
            or (file == "redesign" and row[0])
        ):
            lines.append(r"\addlinespace[3pt]")
        lines.append(" & ".join(row) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\par\smallskip\raggedright\footnotesize " + note,
            r"\end{table}",
            "",
        ]
    )
    (T / f"tab_{file}.tex").write_text("\n".join(lines), encoding="utf8")


def scenario_tables(fixed):
    """Keep existing labels for the two main-text scenario tables."""
    reps = int(fixed.n_trials.iloc[0])
    planned = int(fixed.N.iloc[0])
    scenarios = []
    performance = []
    errors = []
    for label, scenario in FIXED_SCENARIOS.items():
        frame = fixed[fixed.scenario == label].set_index("design").loc[list(MAIN)]
        if not frame.regime.eq(scenario["regime"]).all():
            raise ValueError(f"Wrong regime for {label}")
        curves = [
            "(" + ", ".join(fmt(v, 2).lstrip("0") for v in scenario[key]) + ")"
            for key in ("p_c", "p_p")
        ]
        scenarios.append(
            [
                label,
                scenario["regime"].capitalize().replace("Pro-", "PRO-"),
                *curves,
                str(scenario["true_mtd"] or "None"),
            ]
        )
        errors.extend((frame.pcs_mcse.max(), frame.od_alloc_mcse.max()))
        performance.append(
            [
                label,
                *[fmt(v) for key in ("pcs", "od_alloc_pct") for v in frame[key]],
            ]
        )

    def body(rows):
        return "".join(" & ".join(row) + r" \\" + "\n" for row in rows)

    s1 = (
        r"""\begin{table}[htbp]
\centering\footnotesize
\caption{True clinician (CTCAE) and patient (PRO-CTCAE) toxicity probabilities across twelve fixed scenarios ($\phi_C = 0.25$, $\phi_P = 0.35$).}
\label{tab:s1_scenarios}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llccc@{}}
\toprule
ID & Regime & $p^{(C)}$ (CTCAE) & $p^{(P)}$ (PRO-CTCAE) & True $k^*$ \\
\midrule
"""
        + body(scenarios)
        + r"""\bottomrule
\end{tabular*}
\par\smallskip\raggedright\footnotesize S1--S7 follow \citet{lee2020procrm}, \citet{andrillon2025titeprocrm}, and \citet{wages2025proiso}; S8--S12 test boundary and overtoxic regimes.
\end{table}
"""
    )
    s5 = (
        r"""\begin{table}[htbp]
\centering\scriptsize
\caption{Per-scenario correct choice and overdose allocation (\%) across twelve fixed scenarios ($R = @R@$, $N = @N@$).}
\label{tab:s5_per_scenario}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}
\toprule
 & \multicolumn{5}{c}{Correct Choice $\uparrow$ (\%)} & \multicolumn{5}{c}{Overdose Allocation $\downarrow$ (\%)} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Scen. & P-CFO & P-BOIN & P-ISO & CFO & BOIN & P-CFO & P-BOIN & P-ISO & CFO & BOIN \\
\midrule
"""
        + body(performance)
        + r"""\bottomrule
\end{tabular*}
\par\smallskip\raggedright\footnotesize P- denotes PRO-. In S11--S12, nonselection is correct. All MCSEs $\le @BOUND@$ pp.
\end{table}
"""
    )
    s5 = s5.replace("@BOUND@", mcse_bound(errors))
    s5 = s5.replace("@R@", latex_count(reps)).replace("@N@", fmt(planned, 0))
    (T / "tab_s1_scenarios.tex").write_text(s1, encoding="utf8")
    (T / "tab_s5_full_fixed.tex").write_text(s5, encoding="utf8")


def pair_stats(group):
    result = {}
    suffixes = {k.removesuffix("_pct"): v for k, v in METRICS.items()}
    for key in group:
        if not key.endswith("_diff") or group[key].isna().all():
            continue
        field = key.removesuffix("_diff")
        suffix = suffixes[field.removesuffix("_pct")]
        errors = group[field + "_mcse"]
        if group[key].isna().any() or errors.isna().any() or (errors < 0).any():
            raise ValueError(f"Invalid paired estimates for {field}")
        result[suffix] = mean(group[key]), mcse(errors)
    return result


def paired_note(frame, by):
    errors = [pair_stats(g)["PCS"][1] for _, g in frame.groupby([by, "contrast"])]
    return (
        r" Paired PCS Monte Carlo standard errors range from "
        + fmt(min(errors), 2)
        + " to "
        + fmt(max(errors), 2)
        + " percentage points."
    )


def paired_table(frame, delayed=False):
    rows = []
    for index, group in frame.groupby(
        ["rate", "contrast"] if delayed else "contrast", sort=False
    ):
        label = group.contrast.iloc[0].replace(" - ", r" $-$ ")
        row = [fmt(index[0], 0), label] if delayed else [label]
        stats = pair_stats(group)
        for metric in ("PCS", "ODAlloc", "Months") if delayed else ("PCS", "ODAlloc"):
            estimate, se = stats[metric]
            digits = 4 if metric == "Months" and abs(estimate) < dec(".05") else 2
            row.append(f"{fmt(estimate, digits)} ({fmt_mcse(se, digits)})")
        rows.append(row)
    table(
        "delayed_paired" if delayed else "paired",
        "Paired differences across six scenarios and three onset shapes per accrual rate."
        if delayed
        else "Paired differences across twelve fixed scenarios.",
        ([r"$\lambda$"] if delayed else [])
        + ["Contrast", "PCS", "OD alloc."]
        + (["Months"] if delayed else []),
        rows,
        r"Correct selection (PCS) and overdose allocation (OD alloc.) differ in percentage points. Parentheses give Monte Carlo standard errors from paired trials in independent simulation cells."
        + (r" $\lambda$ denotes patients per month." if delayed else ""),
        font=r"\footnotesize",
    )


def panel_table(file, caption, columns, panels, note, shared_header=None):
    """Use one grid, with a shared header or a separate header per panel."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\footnotesize",
        r"\caption{" + caption + "}",
        r"\label{tab:" + file.replace("_and_", "_") + "}",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + columns + r"@{}}",
        r"\toprule",
    ]
    if shared_header:
        lines.extend([" & ".join(shared_header) + r" \\", r"\midrule"])
    for i, (title, header, body) in enumerate(panels):
        if i:
            lines.append(r"\addlinespace[4pt]")
        lines.append(rf"\multicolumn{{{len(columns)}}}{{l}}{{\textit{{{title}}}}} \\")
        if header:
            lines.extend(
                [
                    r"\midrule",
                    " & ".join(r"\textbf{" + cell + "}" for cell in header) + r" \\",
                    r"\midrule",
                ]
            )
        for j, row in enumerate(body):
            if header and j and row[0] != body[j - 1][0]:
                lines.append(r"\addlinespace[3pt]")
            lines.append(" & ".join(row) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\par\smallskip\raggedright\footnotesize " + note,
            r"\end{table}",
            "",
        ]
    )
    (T / f"tab_{file}.tex").write_text("\n".join(lines), encoding="utf8")


def tables(fixed, random, delay, ablation, case, immediate, late, pairs):
    base = ["pcs", "mtd_alloc_pct", "od_sel_pct", "od_alloc_pct"]
    heads = [
        "Design",
        r"PCS $\uparrow$",
        r"Target $\uparrow$",
        r"OD sel. $\downarrow$",
        r"OD alloc. $\downarrow$",
    ]
    note = (
        r"Entries are percentages. PCS counts correct selection or correct nonselection. "
        r"Target is allocation to the dual target dose (zero when none exists). OD denotes overdose. "
    )

    def rows(frame, keys):
        return [
            [name, *[fmt(mean(g[k])) for k in keys]]
            for name, g in frame.groupby("design", sort=False)
        ]

    conditional = fixed[fixed.true_mtd > 0]
    targets = [
        fmt(mean(conditional.loc[conditional.design == name, "mtd_alloc_pct"]))
        for name in FIXED
    ]

    def with_stops(frame):
        stops = frame[frame.regime == "overtoxic"]
        body = rows(frame, base)
        for row in body:
            rates = stops.loc[stops.design == row[0], "early_stop_pct"]
            row.append(fmt(mean(rates)))
        return body

    fixed_rows = with_stops(fixed)
    table(
        "fixed",
        "Selection and allocation across twelve equally weighted scenarios.",
        [*heads, "Early stop"],
        fixed_rows,
        note
        + "Early stopping refers to S11 and S12. Across the ten scenarios with a target, target allocation in row order was "
        + ", ".join(targets)
        + r"\%. PRO-ISO uses the software prior, PRO-ISO-text the published prior, and PRO-ISO-nostop the software prior with dose-1 stopping disabled.",
        font=r"\footnotesize",
    )

    reps = f"{int(fixed.n_trials.iloc[0]):,}".replace(",", "{,}")
    bounds = [
        mcse(group[key + "_mcse"])
        for df in (fixed, ablation)
        for _, group in df.groupby("design")
        for key in ("pcs", "mtd_alloc", "od_sel", "od_alloc")
    ]
    bounds.extend(
        mcse(group.early_stop_mcse)
        for df in (fixed, ablation)
        for _, group in df[df.regime == "overtoxic"].groupby("design")
    )
    panel_table(
        "fixed_and_ablations",
        "Fixed-scenario operating characteristics and component ablations across twelve scenarios.",
        "lrrrrr",
        [
            (
                rf"Panel A: Twelve-scenario primary comparison ($R = {reps}$ matched replicates)",
                None,
                fixed_rows,
            ),
            (
                rf"Panel B: Factorial and single-component ablations (independent stream, $R = {reps}$)",
                None,
                with_stops(ablation),
            ),
        ],
        r"Section 3.1 defines the ablations. Percentages average S1--S12 (early stop, S11--S12). OD denotes overdose. All MCSEs $\le "
        + mcse_bound(bounds)
        + r"$ pp.",
        shared_header=[*heads, "Early stop"],
    )

    overall = random[random.regime == "overall"]
    strata = random[
        (random.delta == min(GAPS)) & (random.design == "PRO-CFO")
    ].set_index("regime")
    counts = "/".join(fmt(strata.at[k, "n_curves"], 0) for k in STRATA[:-1])
    trials = fmt(strata.at["overall", "n_trials"] / strata.at["overall", "n_curves"], 0)
    random_rows = [
        [fmt(gap, 2), *row]
        for gap, g in overall.groupby("delta")
        for row in rows(g[g.design.isin(IMMEDIATE)], [*base, "early_stop_pct"])
    ]
    table(
        "random",
        "Selection and allocation on random dose--toxicity curves.",
        [r"$\delta$", *heads],
        [row[:-1] for row in random_rows],
        note
        + rf"At each nominal adjacent probability gap $\delta$, the concordant, PRO-discordant and clinician-discordant strata contain {counts} curves, respectively, with {trials} matched trials per curve. "
        + r"PRO-CFO comparisons with PRO-BOIN and PRO-ISO use stratified curve means."
        + paired_note(pairs["Random"].query("regime == 'overall'"), "delta"),
        font=r"\footnotesize",
    )

    bounds = [
        overall.loc[overall.design.isin(IMMEDIATE), k + "_mcse"].max()
        for k in ("pcs", "mtd_alloc", "od_sel", "od_alloc", "early_stop")
    ]
    times = []
    delayed_rows = []
    for rate, g in delay.groupby("rate"):
        ref = mean(g.loc[g.design == "PRO-CFO", "mean_duration"])
        for name, group in g.groupby("design", sort=False):
            months = mean(group.mean_duration)
            times.append(mcse(group.mean_duration_mcse))
            bounds.extend(
                mcse(group[k + "_mcse"]) for k in ("pcs", "od_alloc", "blind_esc")
            )
            # Conservative delta-method bound by the triangle inequality.
            ref_error = mcse(g.loc[g.design == "PRO-CFO", "mean_duration_mcse"])
            if name != "PRO-CFO":
                bounds.append(100 * (times[-1] + months / ref * ref_error) / ref)
            delayed_rows.append(
                [
                    fmt(rate, 0),
                    name,
                    fmt(mean(group.pcs)),
                    fmt(mean(group.od_alloc_pct)),
                    fmt(months),
                    "Ref." if name == "PRO-CFO" else fmt(reduction(months, ref)),
                    fmt(mean(group.blind_esc_pct)),
                ]
            )
    table(
        "delayed",
        "Delayed outcomes across six scenarios and three Weibull shapes per rate.",
        [r"$\lambda$", "Design", "PCS", "OD alloc.", "Months", "Reduction", "Immature"],
        delayed_rows,
        r"Accrual $\lambda$ is in patients/month. PCS includes correct nonselection. OD denotes overdose. Duration includes follow-up. Reduction compares mean months with PRO-CFO, which waits between cohorts. Immature denotes trials that opened a higher dose before anyone at the current dose reached half the PRO window or reported a P-DLT. All outcomes except months are percentages."
        + rf" The f-PRO-CFO immature escalation rate was {fmt(mean(delay.loc[delay.design == 'f-PRO-CFO', 'blind_esc_pct']))}\% at both rates."
        + paired_note(pairs["Delayed"], "rate"),
        font=r"\footnotesize",
    )
    curves = int(strata.at["overall", "n_curves"])
    panel_table(
        "random_and_delayed",
        "Operating characteristics across random monotonic curves and delayed outcomes.",
        "llrrrrr",
        [
            (
                (
                    rf"Panel A: Random monotonic curves ({curves:,} curves per nominal gap "
                    rf"$\delta$, {trials} matched trials per curve)"
                ),
                [r"$\delta$", *heads, "Early stop"],
                random_rows,
            ),
            (
                (
                    r"Panel B: Continuous delayed outcomes (6 scenarios $\times$ 3 Weibull shapes "
                    r"per accrual rate $\lambda$)"
                ),
                [
                    r"$\lambda$",
                    "Design",
                    heads[1],
                    heads[4],
                    r"Months $\downarrow$",
                    r"Reduction $\uparrow$",
                    r"Immature $\downarrow$",
                ],
                delayed_rows,
            ),
        ],
        r"Immature is the \% of trials with $\ge 1$ escalation to an untried dose before anyone at the current dose reaches $T_P/2$ or reports a P-DLT. MCSEs $\le "
        + mcse_bound(bounds)
        + r"$ pp and $\le "
        + mcse_bound(times)
        + r"$ months.",
    )
    table(
        "ablations",
        "Allocation and final selection across twelve fixed scenarios.",
        heads,
        rows(ablation, base),
        note
        + r"PRO-BOIN-PostProb uses BOIN allocation with PRO-CFO elimination and posterior selection. UnifPrior changes threshold weights. LoadSel and RateMin change final selection. NoGuard drops the coherence check. Relaxed permits escalation with one supporting endpoint and no opposing vote.",
        font=r"\footnotesize",
    )
    paired_table(pairs["Fixed"])
    paired_table(pairs["Delayed"], True)
    redesign_tables(case, immediate, late)


def emit_pairs(macros, prefix, frame):
    for label, group in frame.groupby("contrast"):
        left, right = label.split(" - ")
        expected = (
            "f-PRO-CFO"
            if prefix.startswith(("Rate", "Delayed", "WPRTDelayed", "WPRTProtocol"))
            else "PRO-CFO"
        )
        if left != expected:
            raise ValueError(f"Unexpected contrast {label} for {prefix}")
        for metric, (value, error) in pair_stats(group).items():
            stem = prefix + "Vs" + METHOD[right] + metric
            macros[stem] = value
            macros[stem + "MCSE"] = error
            if stem + "Abs" in macros:
                macros[stem + "Abs"] = abs(value)


def emit(macros, prefix, frame, reference="PRO-CFO"):
    averages = {}
    for name, g in frame.groupby("design"):
        stem = prefix + METHOD[name]
        averages[name] = {}
        for field, suffix in METRICS.items():
            if field not in g:
                continue
            value = mean(g[field])
            averages[name][suffix] = value
            macros[stem + suffix] = value
            error = field.removesuffix("_pct") + "_mcse"
            if error in g:
                macros[stem + suffix + "MCSE"] = mcse(g[error])
        if "mean_duration" in g:
            ref = mean(frame.loc[frame.design == "PRO-CFO", "mean_duration"])
            macros[stem + "RatioReduction"] = reduction(averages[name]["Months"], ref)
    for method, values in averages.items():
        if method == reference:
            continue
        for suffix, value in values.items():
            stem = prefix + "Vs" + METHOD[method] + suffix
            diff = averages[reference][suffix] - value
            macros[stem] = diff
            macros[stem + "Abs"] = abs(diff)
            if value and suffix in ("ODAlloc", "ODSel", "Months"):
                macros[stem + "Reduction"] = reduction(
                    averages[reference][suffix], value
                )


def wins(macros, prefix, frame, reference="PRO-CFO"):
    """Compare scenario means before rounding. Ties do not count as wins."""
    for field, direction in (
        ("pcs", 1),
        ("mtd_alloc_pct", 1),
        ("od_alloc_pct", -1),
        ("od_sel_pct", -1),
        ("mean_duration", -1),
    ):
        if field not in frame:
            continue
        values = frame.groupby(["scenario", "design"])[field].agg(mean).unstack()
        for name in values.columns:
            others = values.columns.drop(name)
            best = (direction * values[others]).max(axis=1)
            macros[prefix + METHOD[name] + METRICS[field] + "Wins"] = int(
                (direction * values[name] > best).sum()
            )
        for name in values.columns.drop(reference):
            diff = direction * (values[reference] - values[name])
            stem = prefix + "Vs" + METHOD[name] + METRICS[field]
            macros[stem + "Wins"] = int((diff > 0).sum())
            macros[stem + "Ties"] = int((diff == 0).sum())
            macros[stem + "Losses"] = int((diff < 0).sum())


def ranges(macros, prefix, levels):
    for key in list(macros):
        if not key.startswith(levels[0]):
            continue
        suffix = key[len(levels[0]) :]
        if not all(level + suffix in macros for level in levels):
            continue
        values = [dec(macros[level + suffix]) for level in levels]
        if suffix.startswith(tuple(v for v in REGIME.values() if v)):
            continue
        if not suffix.endswith(
            (
                "PCS",
                "ODAlloc",
                "TargetAlloc",
                "ODSel",
                "EarlyStop",
                "Nonselection",
                "Months",
                "BlindEsc",
                "Reduction",
                "PCSMCSE",
                "ODAllocMCSE",
            )
        ):
            continue
        for tag, value in (
            ("Min", min(values)),
            ("Max", max(values)),
            ("Range", max(values) - min(values)),
        ):
            formatter = fmt_mcse if suffix.endswith("MCSE") else fmt
            macros[prefix + suffix + tag] = formatter(value, 2)


def paper_macros(
    fixed, random, delay, ablation, case, corr, size, off, immediate, late, pairs
):
    replay = case["walkthrough"]
    macros = {
        "FixedReps": int(fixed.n_trials.iloc[0]),
        "DelayedReps": int(delay.n_trials.iloc[0]),
        "CurvesPerGap": int(random.loc[random.regime == "overall", "n_curves"].iloc[0]),
        "WPRTReps": int(immediate.n_trials.iloc[0]),
        "WPRTDelayedReps": int(late.n_trials.iloc[0]),
        "WPRTProtocolReps": int(late.loc[late.rate == 0.5, "n_trials"].iloc[0]),
        "OffTargetReps": int(off.n_trials.iloc[0]),
        "WPRTSelectedDose": int(replay["selected_dose"]),
    }
    for prefix, data in [("Fixed", fixed), ("Ablation", ablation), ("OffTarget", off)]:
        emit(macros, prefix, data)
        wins(macros, prefix, data)
        emit(macros, prefix + "Conditional", data[data.true_mtd > 0])
        if prefix in pairs:
            paired = pairs[prefix]
            emit_pairs(macros, prefix, paired)
            emit_pairs(
                macros,
                prefix + "Conditional",
                paired[paired.scenario.isin(data.loc[data.true_mtd > 0, "scenario"])],
            )
            for scenario, g in paired.groupby("scenario"):
                emit_pairs(macros, prefix + SCENARIO[scenario], g)
    for regime, g in fixed.groupby("regime"):
        prefix = REGIME[regime]
        emit(macros, prefix, g)
        emit_pairs(
            macros, prefix, pairs["Fixed"][pairs["Fixed"].scenario.isin(g.scenario)]
        )
        if regime.endswith("discordant"):
            macros[prefix + "TargetGain"] = (
                macros[prefix + "ProCFOTargetAlloc"]
                - macros[prefix + "ProBOINTargetAlloc"]
            )
    for scenario, g in fixed.groupby("scenario"):
        emit(macros, SCENARIO[scenario], g)
    emit(macros, "HighDose", fixed[fixed.scenario.isin(["S3", "S4"])])
    for i, word in enumerate(WORDS, 1):
        emit(macros, "OffTarget" + word, off[off.scenario == f"O{i}"])
    for target, g in off.groupby("phi_c"):
        emit(macros, "OffTarget" + {0.25: "Standard", 0.20: "Alternative"}[target], g)

    for (gap, regime), g in random.groupby(["delta", "regime"]):
        prefix = GAPS[gap] + REGIME[regime]
        emit(macros, prefix, g)
        paired = pairs["Random"]
        emit_pairs(
            macros, prefix, paired[(paired.delta == gap) & (paired.regime == regime)]
        )
    for frame, column, labels, prefix in [
        (corr, "rho", {0: "RhoZero", 0.3: "RhoThree", 0.6: "RhoSix"}, "Correlation"),
        (size, "N", {18: "Small", 30: "Medium", 42: "Large"}, "SampleSize"),
    ]:
        emit(macros, prefix, frame)
        for value, g in frame.groupby(column):
            emit(macros, labels[value], g)
            for regime, sub in g.groupby("regime"):
                emit(macros, labels[value] + REGIME[regime], sub)
        ranges(macros, prefix, list(labels.values()))

    for rate, prefix in [(None, "Delayed"), *RATES.items()]:
        g = delay if rate is None else delay[delay.rate == rate]
        paired = pairs["Delayed"]
        if rate is not None:
            paired = paired[paired.rate == rate]
        emit(macros, prefix, g, "f-PRO-CFO")
        wins(macros, prefix, g, "f-PRO-CFO")
        emit_pairs(macros, prefix, paired)
        macros[prefix + "Reduction"] = macros[prefix + "FractionalRatioReduction"]
        if rate is not None:
            for (scenario, shape), cell in paired.groupby(["scenario", "kappa"]):
                emit_pairs(
                    macros,
                    prefix
                    + SCENARIO[scenario]
                    + {0.5: "Half", 1: "One", 2: "Two"}[shape],
                    cell,
                )

    for prefix, frame in [
        ("WPRT", immediate),
        *((name, late[late.rate == rate]) for rate, name in W_RATES.items()),
    ]:
        paired = pairs[prefix]
        if prefix != "WPRT":
            matched = frame.design == MATCHED
            stem = prefix + "VsTiteISOMatched"
            macros[prefix + "TiteISOMatchedBlindEsc"] = mean(
                frame.loc[matched, "blind_esc_pct"]
            )
            frame = frame[~matched]
            mask = paired.contrast == "f-PRO-CFO - " + MATCHED
            stats = pair_stats(paired[mask])
            macros[stem + "PCS"], macros[stem + "PCSMCSE"] = stats["PCS"]
            for metric in ("ODAlloc", "Months"):
                macros[stem + metric + "Abs"] = abs(stats[metric][0])
            paired = paired[~mask]
            for label, ids in (("Tolerable", WPRT[:4]), ("Toxic", WPRT[4:])):
                key = prefix + label + "VsTiteISOPCS"
                macros[key] = mean(paired.loc[paired.scenario.isin(ids), "pcs_diff"])
                if label == "Tolerable":
                    macros[key + "Abs"] = abs(macros[key])
        reference = "PRO-CFO" if prefix == "WPRT" else "f-PRO-CFO"
        emit(macros, prefix, frame, reference)
        wins(macros, prefix, frame, reference)
        emit_pairs(macros, prefix, paired)
        for scenario, word in zip(WPRT, WORDS, strict=True):
            emit(macros, prefix + word, frame[frame.scenario == scenario], reference)
            emit_pairs(macros, prefix + word, paired[paired.scenario == scenario])
    for name, alias in [("PRO-CRMB", "ProCRMB"), ("5+2 stepwise", "Stepwise")]:
        values = case["published_reference"][name]
        macros["WPRTPublished" + alias + "PCS"] = mean(values)
        for word, value in zip(WORDS, values, strict=True):
            macros["WPRTPublished" + word + alias + "PCS"] = value

    for dose in replay["discordance"]:
        for stat, value in zip(
            ("Mean", "Lower", "Upper"),
            (dose["discordance_mean"], *dose["discordance_ci"]),
            strict=True,
        ):
            macros["DSMBProCFO" + WORDS[dose["dose"] - 1] + stat] = fmt(value, 3)
    for step in replay["cohorts"]:
        stem = "WPRTCohort" + WORDS[step["cohort"] - 1]
        macros[stem + "Dose"] = step["dose"]
        macros[stem + "Next"] = step["next_dose"] or "--"
        for endpoint, odds in zip(("C", "P"), step["odds"], strict=True):
            for key, value in (odds or {}).items():
                if value is not None:
                    macros[stem + endpoint + key.replace("_", "")] = odds_tex(value)
    for field in ("PCS", "ODAlloc"):
        macros["Fixed" + field] = macros["OSProCFO" + field] = macros[
            "FixedProCFO" + field
        ]
    for method in ABLATIONS[1:]:
        name = METHOD[method]
        macros[name + "PCSLoss"] = macros["AblationVs" + name + "PCS"]
    macros["MinimumPCSLoss"] = macros["RateMinPCSLoss"]
    macros["RelaxedODIncrease"] = -macros["AblationVsRelaxedODAlloc"]
    macros["OrderPCSGain"] = fmt(macros["UnifPriorPCSLoss"], 2)
    macros["OrderODChange"] = fmt(macros["AblationVsUnifPriorODAlloc"], 2)
    ranges(macros, "Random", list(GAPS.values()))
    ranges(macros, "Delayed", list(RATES.values()))
    ranges(macros, "OffTarget", ["OffTarget" + word for word in WORDS])
    deficits = [-macros[g + "VsProISOPCS"] for g in GAPS.values()]
    macros["RandomPCSDeficitMin"] = fmt(min(deficits), 2)
    macros["RandomPCSDeficitMax"] = fmt(max(deficits), 2)
    macros["UnifPriorTargetLoss"] = fmt(macros["AblationVsUnifPriorTargetAlloc"], 2)
    macros["UnifPriorODReduction"] = fmt(macros["AblationVsUnifPriorODAlloc"], 2)
    gain, error = pair_stats(pairs["Selector"])["PCS"]
    macros["MatchedBOINSelectorGain"] = fmt(gain, 2)
    macros["MatchedBOINSelectorGainMCSE"] = error
    # Simple effects within each allocation rule and each final selector.
    cfo = macros["AblationVsRateMinPCS"]
    post = macros["AblationVsProBOINPostProbPCS"]
    rate, rate_error = pair_stats(pairs["Allocation"])["PCS"]
    macros["FactorialCFOSelectorGain"] = fmt(cfo, 2)
    macros["FactorialCFOSelectorGainMCSE"] = macros["AblationVsRateMinPCSMCSE"]
    macros["FactorialBOINAllocGain"] = fmt(rate, 2)
    macros["FactorialBOINAllocGainMCSE"] = rate_error
    macros["FactorialAvgSelectorPCS"] = fmt((cfo + gain) / 2, 2)
    macros["FactorialAvgAllocPCS"] = fmt((post + rate) / 2, 2)
    macros["FactorialInteractionPCS"] = fmt(cfo - gain, 2)
    # The archived contrasts omit RateMin vs PostProb. Use the supplied
    # interaction MCSE only for the matching production summary.
    archive = (T / "ablations_paired_contrasts.csv").read_text(encoding="utf8")
    if hashlib.sha256(archive.encode()).hexdigest() == (
        "cef37777eb8346e2739cbc76ef4b305d6b810ef5614c680b20490fbd111d7a1c"
    ):
        interaction_se = dec("0.14")
        macros["FactorialInteractionPCSMCSE"] = interaction_se
        # 4 Var((X+Y)/2) = 2 Var(X) + 2 Var(Y) - Var(X-Y).
        # Both endpoints of the rounding interval must agree at print precision.
        for effect, x, y in (
            ("Selector", macros["AblationVsRateMinPCSMCSE"], error),
            ("Alloc", macros["AblationVsProBOINPostProbPCSMCSE"], rate_error),
        ):
            limits = {
                fmt(((x**2 + y**2) / 2 - (interaction_se + delta) ** 2 / 4).sqrt(), 2)
                for delta in (dec("-.005"), dec(".005"))
            }
            if len(limits) != 1:
                raise ValueError("Insufficient precision for factorial MCSE")
            macros["FactorialAvg" + effect + "PCSMCSE"] = limits.pop()
    macros["FixedCaption"] = (
        "Fixed-scenario correct choice and overdose allocation by regime (Both includes S9; "
        "None omits separate overdose bars; All averages S1--S12)."
    )
    macros["DelayedCaption"] = (
        r"Correct choice and duration at accrual rate $\lambda$ (patients/month) average over S1, S3, S5, S6, S11 and S12 and three Weibull onset shapes. Correct choice includes nonselection in S11 and S12. PRO-CFO waits between cohorts. Duration includes final follow-up."
    )
    macros["RandomDelayedCaption"] = (
        r"Random-curve accuracy and overdose allocation by nominal gap $\delta$ (A--B) "
        r"and delayed-outcome accuracy and duration by accrual rate $\lambda$ in patients/month (C--D)."
    )
    macros["SensitivityCaption"] = (
        r"Panels A and B show correct selection and overdose allocation on random curves. The nominal probability gap $\delta$ separates the target from an adjacent dose before random variation. Panels C and D cover delayed outcomes. "
        + macros["DelayedCaption"]
    )
    macros["RedesignCaption"] = (
        r"Delayed NCT04458402 accuracy and duration under accelerated ($\lambda = 2.0$, A--B) "
        r"and protocol ($\lambda = 0.5$, C--D) monthly accrual rates."
    )

    def render(name, value):
        if not re.fullmatch("[A-Za-z]+", name):
            raise ValueError(f"Invalid LaTeX command {name}")
        if isinstance(value, str):
            return value
        if isinstance(value, int):
            return fmt(value, 0)
        digits = 2 if "Vs" in name or name.endswith("MCSE") else 1
        if (
            "Vs" in name
            and name.endswith(("Months", "MonthsMCSE"))
            and abs(macros[name.removesuffix("MCSE")]) < dec(".05")
        ):
            digits = 4
        if name.endswith("MCSE"):
            return fmt_mcse(value, digits)
        return fmt(value, digits)

    (T / "paper_macros.tex").write_text(
        "".join(
            rf"\newcommand{{\{name}}}{{{render(name, value)}}}" + "\n"
            for name, value in macros.items()
        ),
        encoding="utf8",
    )


def csv(name):
    return pd.read_csv(T / (name + ".csv"), float_precision="round_trip")


def read_pairs(reps):
    def checked(frame, reference, others, n, **levels):
        labels = [reference + " - " + other for other in others]
        result = grid(frame, **levels, contrast=labels)
        if ("n_failed" in result and result.n_failed.ne(0).any()) or (
            n is not None and result.n_trials.ne(n).any()
        ):
            raise ValueError(f"Inconsistent paired trials for {labels}")
        return result

    delayed_reps = 100 if reps == 200 else 2000
    abl = csv("ablations_paired_contrasts")
    selector = checked(
        abl[abl.contrast == "PRO-BOIN-PostProb - PRO-BOIN"],
        "PRO-BOIN-PostProb",
        ["PRO-BOIN"],
        reps,
        scenario=FIXED_SCENARIOS,
    )
    allocation = checked(
        abl[abl.contrast == "PRO-CFO-RateMin - PRO-BOIN"],
        "PRO-CFO-RateMin",
        ["PRO-BOIN"],
        reps,
        scenario=FIXED_SCENARIOS,
    )
    return {
        "Selector": selector,
        "Allocation": allocation,
        "Fixed": checked(
            csv("fixed_paired_contrasts"),
            MAIN[0],
            (*FIXED[1:4], "CFO"),
            reps,
            scenario=FIXED_SCENARIOS,
        ),
        "Ablation": checked(
            abl[abl.contrast.str.startswith("PRO-CFO - ")],
            MAIN[0],
            ABLATIONS[1:],
            reps,
            scenario=FIXED_SCENARIOS,
        ),
        "Random": checked(
            csv("random_paired_contrasts"),
            MAIN[0],
            MAIN[1:3],
            None,
            delta=GAPS,
            regime=STRATA,
        ),
        "Delayed": checked(
            csv("delayed_paired_contrasts"),
            DELAY[0],
            DELAY[1:],
            delayed_reps,
            **DELAY_GRID,
        ),
    }


STRATA = ("concordant", "PRO-discordant", "clinician-discordant", "overall")
DELAY_GRID = {
    "rate": RATES,
    "scenario": ["S1", "S3", "S5", "S6", "S11", "S12"],
    "kappa": [0.5, 1, 2],
}


def main():
    fixed_data = grid(csv("fixed_scenarios"), design=FIXED, scenario=FIXED_SCENARIOS)
    reps = int(fixed_data.n_trials.iloc[0])
    if reps not in (200, 5000):
        raise ValueError("Unknown replication count")
    delayed_reps = 100 if reps == 200 else 2000
    ablation = grid(csv("ablations"), design=ABLATIONS, scenario=FIXED_SCENARIOS)
    off = grid(
        csv("sensitivity_offtarget"),
        scenario=[f"O{i}" for i in range(1, 7)],
        design=IMMEDIATE,
    )
    delay = grid(csv("delayed_pro_study"), **DELAY_GRID, design=DELAY)
    scenarios = ["S1", "S3", "S5", "S6", "S8", "S12"]
    corr = grid(
        csv("sensitivity_correlation"),
        rho=[0, 0.3, 0.6],
        scenario=scenarios,
        design=IMMEDIATE,
    )
    size = grid(
        csv("sensitivity_samplesize"),
        N=[18, 30, 42],
        scenario=[*scenarios, "S11"],
        design=IMMEDIATE,
    )
    random = csv("random_scenarios")
    random = grid(
        random,
        delta=GAPS,
        regime=STRATA,
        design=MAIN if "BOIN" in random.design.values else IMMEDIATE,
    )
    case = json.loads((T / "trial_redesign.json").read_text(encoding="utf8"))
    immediate, late = redesign_frames(case)
    pairs = read_pairs(reps)
    raw = case["paired_contrasts"]
    pairs["WPRT"] = grid(
        pd.DataFrame([r for r in raw if r.get("rate") is None]),
        scenario=WPRT,
        contrast=["PRO-CFO - " + name for name in MAIN[1:3]],
    )
    for rate, prefix in W_RATES.items():
        pairs[prefix] = grid(
            pd.DataFrame([r for r in raw if r.get("rate") == rate]),
            scenario=WPRT,
            contrast=["f-PRO-CFO - TITE-PRO-ISO", "f-PRO-CFO - " + MATCHED],
        )
    for frame, n in [
        (fixed_data, reps),
        (ablation, reps),
        (corr, reps),
        (size, reps),
        (off, delayed_reps),
        (delay, delayed_reps),
        (immediate, min(reps, 2000)),
        (late, min(reps // 2, 1000)),
        (random, None),
        *[(g, None) for g in pairs.values()],
    ]:
        if n is not None and not frame.n_trials.eq(n).all():
            raise ValueError("Mixed quick and full study outputs")
        if "n_failed" in frame and frame.n_failed.ne(0).any():
            raise ValueError("Resolve failed trials before generating paper assets")
        if not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError("Nonfinite study summary")
    for prefix in ("WPRT", *W_RATES.values()):
        n = min(reps, 2000) if prefix == "WPRT" else min(reps // 2, 1000)
        if not pairs[prefix].n_trials.eq(n).all():
            raise ValueError("Mixed redesign outputs")
    curves = 100 if reps == 200 else 1000
    expected = dict(
        zip(STRATA, [curves // 3 + 1, curves // 3, curves // 3, curves], strict=True)
    )
    for frame in (random, pairs["Random"]):
        if (
            not frame.n_curves.eq(frame.regime.map(expected)).all()
            or not frame.n_trials.eq(5 * frame.n_curves).all()
        ):
            raise ValueError("Unexpected random-curve stratification")
    for frame in (delay, late):
        if (
            not frame.completed_checks.eq(frame.n_trials).all()
            or frame.elimination_violations.ne(0).any()
        ):
            raise ValueError("Missing or failed delayed safety checks")
        if frame.loc[frame.design == "f-PRO-CFO", "blind_esc_pct"].ne(0).any():
            raise ValueError("Immature escalation under gated f-PRO-CFO")
    if (
        fixed_data.loc[fixed_data.design == "PRO-ISO-nostop", "early_stop_pct"]
        .ne(0)
        .any()
    ):
        raise ValueError("Unexpected early stopping with dose-1 stopping disabled")
    F.mkdir(exist_ok=True)
    paper_macros(
        fixed_data,
        random,
        delay,
        ablation,
        case,
        corr,
        size,
        off,
        immediate,
        late,
        pairs,
    )
    # Keep the window sensitivity out of the main table and figure.
    late = late[late.design != MATCHED]
    scenario_tables(fixed_data)
    tables(fixed_data, random, delay, ablation, case, immediate, late, pairs)
    fixed(fixed_data)
    random_delayed(random, delay)
    redesign(late)
    for stale in ("tab_timing.tex", "timing_benchmark.json"):
        (T / stale).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
