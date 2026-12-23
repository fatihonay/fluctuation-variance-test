"""Figure 1: rejection rates when nu_s is equal and the noise levels differ.

python simulations/figure1.py              plot the stored results
python simulations/figure1.py --simulate   rerun the 32 conditions with 2000 replications
"""
import numpy as np

from simulate import (BATCH, NOISE_LABELS, ROOT, Condition, Stream, parse_arguments,
                      read_rows, run_conditions, write_rows)

import comparators
from fluctuation_test import fluctuation_test

NOISES = ("white", "ar1", "pink", "brown")
FLUCTUATIONS = ("amp", "rank1", "rank2", "rank3")
SNR_DIFFERENCES = (6, 10)
CONDITIONS = [Condition(100, noise, fluctuation, 0, -difference)
              for difference in SNR_DIFFERENCES for noise in NOISES
              for fluctuation in FLUCTUATIONS]


def simulate(condition, replications):
    """Number of rejections at the nominal 5% level for each method."""
    # Seeds and labels are those of the original runs
    data_stream = Stream(20261011, condition.key)
    residual_stream = Stream(20261225, f"RVBOOT|orig|{condition.key}")
    support, rejections = condition.support, {}
    for first in range(0, replications, BATCH):
        batch = range(first, min(first + BATCH, replications))
        X1, X2 = (condition.sample(c, batch, data_stream) for c in (0, 1))
        rng = data_stream.generator(99, 0, first // BATCH)
        weights = [comparators.bootstrap_weights(rng, X) for X in (X1, X2)]
        residual_rngs = [residual_stream.generator(c, first // BATCH) for c in (0, 1)]
        pvalues = {
            "proposed": [fluctuation_test(x1, x2, support).pvalue for x1, x2 in zip(X1, X2)],
            "trace": comparators.trace_index_test(X1, X2, support)[1],
            "presupport": comparators.presupport_test(X1, X2, support, *weights)[1],
            "peak_sd": comparators.peak_sd_test(X1, X2, support)[1],
            "peak_cv": comparators.peak_cv_test(X1, X2, support, *weights)[1],
            "correlation": comparators.correlation_test(X1, X2, support)[1],
            "residual_variance": comparators.residual_variance_test(
                X1, X2, support, *residual_rngs)[1],
            "factor_analysis": comparators.factor_analysis_test(X1, X2, support)[1],
        }
        for method, p in pvalues.items():  # an undefined test (NaN) counts as no rejection
            rejections[method] = rejections.get(method, 0) + int(np.sum(np.array(p) < 0.05))
    return [{"snr_difference_db": -condition.snr2_db, "noise": condition.noise,
             "fluctuation": condition.fluctuation, "method": method,
             "rejections": count, "replications": replications}
            for method, count in rejections.items()]


def plot(rows, path):
    from plot_style import (BLUE, GRAY, INK, PAGE_WIDTH, PRESUPPORT, PROPOSED, TRACE, save,
                            two_panels)
    methods = {
        "proposed": PROPOSED, "trace": TRACE, "presupport": PRESUPPORT,
        "peak_sd": ("Peak SD", "#eda100", "^"),
        "peak_cv": ("Peak CV", "#e87ba4", "v"),
        "correlation": ("Realization–mean corr.", "#008300", "P"),
        "residual_variance": ("Residual variance", "#4a3aa7", "X"),
        "factor_analysis": ("Factor analysis", "#e34948", "*"),
    }
    rate = {(r["snr_difference_db"], r["noise"], r["fluctuation"], r["method"]):
            100 * r["rejections"] / r["replications"] for r in rows}
    groups = [(difference, noise) for difference in SNR_DIFFERENCES for noise in NOISES]

    fig, (left, right) = two_panels(PAGE_WIDTH, 2.45, gridspec_kw={"wspace": 0.2})
    left.axhspan(3.5, 6.5, color=BLUE, alpha=0.08, lw=0, zorder=1)
    right.axhline(10, color=GRAY, lw=0.6, ls=(0, (1, 1.5)), zorder=2)
    right.text(7.48, 11, "10% criterion", ha="right", va="bottom", fontsize=6.5, color=GRAY)
    names = list(methods)
    for ax, shown, width in ((left, names[:3], 0.62), (right, names[3:], 0.7)):
        ax.axhline(5, color=GRAY, lw=0.7, zorder=2)
        for method, offset in zip(shown, np.linspace(-width / 2, width / 2, len(shown))):
            label, color, marker = methods[method]
            for i, group in enumerate(groups):
                x = i + offset + np.linspace(-0.045, 0.045, len(FLUCTUATIONS))
                y = [rate[(*group, fluctuation, method)] for fluctuation in FLUCTUATIONS]
                ax.scatter(x, y, s=32 if marker == "*" else 17, marker=marker, color=color,
                           edgecolor="white", linewidth=0.6, zorder=3,
                           label=label if i == 0 else None)
        ax.set_xticks(range(len(groups)), [NOISE_LABELS[noise] for _, noise in groups])
        ax.axvline(3.5, color=GRAY, lw=0.6, ls=(0, (2, 2)))
        for x, difference in zip((1.5, 5.5), SNR_DIFFERENCES):
            ax.text(x, 1.0, f"ΔSNR = {difference} dB", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color=GRAY, fontsize=7)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False,
                  handletextpad=0.3, ncol=3, columnspacing=0.9)
    left.set(ylim=(0, 9), ylabel="Type-I error (%)")
    right.set(ylim=(0, 104), ylabel="Rejection rate (%)")
    left.set_title("(a) Noise-corrected methods", loc="left", pad=12, color=INK)
    right.set_title("(b) Reference measures and factor analysis", loc="left", pad=12, color=INK)
    save(fig, path)


if __name__ == "__main__":
    arguments = parse_arguments("Figure 1", 2000)
    if arguments.simulate:
        results = run_conditions(simulate, CONDITIONS, arguments.replications,
                                 arguments.workers)
        write_rows(ROOT / "simulated" / "figure1.csv", results)
        plot(results, ROOT / "simulated" / "figure1.pdf")
    else:
        plot(read_rows(ROOT / "data" / "figure1.csv"), ROOT / "figures" / "figure1.pdf")
