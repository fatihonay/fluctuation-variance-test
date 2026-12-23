"""Figure 3: power at matched false-alarm rates for a twofold difference in nu_s.

python simulations/figure3.py              plot the stored results
python simulations/figure3.py --simulate   rerun the 30 configurations

For each configuration and method, the critical value of |statistic| is the 95% order
statistic of 10,000 null data sets. Independent sets of 5000 null and 5000 alternative data
sets give the achieved false-alarm rate and the power. --replications sets the size of the
last two sets; the calibration set is twice as large.
"""
import math

import numpy as np

from simulate import (BATCH, ROOT, Condition, Stream, parse_arguments, read_rows,
                      run_conditions, write_rows)

import comparators
from fluctuation_test import fluctuation_test

METHODS = ("proposed", "trace", "presupport")
POINTS = ((50, 0), (100, 0), (200, 0), (200, 6), (200, 10))  # N, SNR difference (dB)
CONDITIONS = [Condition(N, noise, fluctuation, 0, -difference, nu2=0.2)
              for N, difference in POINTS for noise in ("white", "ar1", "pink")
              for fluctuation in ("amp", "rank2")]
PIECE = 500  # bootstrap streams are defined per piece of 500 replications


def absolute_statistics(condition, name, replications):
    """|statistic| of each method, shape (methods, replications)."""
    stream = Stream(20261223, f"R4C4b|{name}|{condition.key}")  # as in the original runs
    support, batches = condition.support, []
    for first in range(0, replications, BATCH):
        batch = range(first, min(first + BATCH, replications))
        X1, X2 = (condition.sample(c, batch, stream) for c in (0, 1))
        piece = first // PIECE * PIECE
        rng = stream.generator(9, piece, (first - piece) // BATCH)
        weights = [comparators.bootstrap_weights(rng, X) for X in (X1, X2)]
        batches.append([
            [fluctuation_test(x1, x2, support).statistic for x1, x2 in zip(X1, X2)],
            comparators.trace_index_test(X1, X2, support)[0],
            comparators.presupport_test(X1, X2, support, *weights)[0]])
    statistics = np.abs(np.concatenate(batches, axis=1))
    return np.where(np.isfinite(statistics), statistics, -np.inf)  # undefined: no rejection


def simulate(alternative, replications):
    null = Condition(alternative.N, alternative.noise, alternative.fluctuation,
                     alternative.snr1_db, alternative.snr2_db)
    calibration = np.sort(absolute_statistics(null, "cal", 2 * replications), axis=1)
    critical = calibration[:, math.ceil(0.95 * 2 * replications) - 1, None]
    validation = absolute_statistics(null, "val", replications) > critical
    detection = absolute_statistics(alternative, "alt", replications) > critical
    return [{"N": alternative.N, "snr_difference_db": -alternative.snr2_db,
             "noise": alternative.noise, "fluctuation": alternative.fluctuation,
             "method": method, "critical_value": critical[i, 0],
             "false_alarm_rate": validation[i].mean(), "power": detection[i].mean(),
             "replications": replications} for i, method in enumerate(METHODS)]


def plot(rows, path):
    from plot_style import (COLUMN_WIDTH, GRAY, PRESUPPORT, PROPOSED, TRACE, panel_label, save,
                            two_panels)

    def mean_power(method, N, difference):
        """Average over the six noise and fluctuation models."""
        values = [r["power"] for r in rows if r["method"] == method and r["N"] == N
                  and r["snr_difference_db"] == difference]
        assert len(values) == 6
        return 100 * np.mean(values)

    fig, (left, right) = two_panels(COLUMN_WIDTH, 1.8, sharey=True,
                                    gridspec_kw={"wspace": 0.12})
    for method, (label, color, marker) in zip(METHODS, (PROPOSED, TRACE, PRESUPPORT)):
        style = dict(color=color, marker=marker, ms=3.2, lw=1.1, label=label, zorder=3)
        left.plot((50, 100, 200), [mean_power(method, N, 0) for N in (50, 100, 200)], **style)
        right.plot((0, 6, 10), [mean_power(method, 200, d) for d in (0, 6, 10)], **style)
    for ax in (left, right):
        ax.axhline(5, color=GRAY, lw=0.6, ls=(0, (2, 2)), zorder=1)
    left.set_xscale("log")
    left.set_xticks([50, 100, 200], ["50", "100", "200"])
    left.minorticks_off()
    left.set(xlim=(42, 235), xlabel="Realizations $N$ (equal SNR)", ylim=(0, 100),
             ylabel="Size-adjusted power (%)", yticks=[0, 25, 50, 75, 100])
    left.text(235, 6, "5%", ha="right", va="bottom", fontsize=6.5, color=GRAY)
    right.set(xlim=(-0.8, 10.8), xticks=[0, 6, 10], xlabel="SNR difference (dB), $N$ = 200")
    panel_label(left, "a")
    panel_label(right, "b")
    fig.legend(*right.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, handlelength=1.6,
               columnspacing=1.0, fontsize=6.5)
    save(fig, path)


if __name__ == "__main__":
    arguments = parse_arguments("Figure 3", 5000)
    if arguments.simulate:
        results = run_conditions(simulate, CONDITIONS, arguments.replications,
                                 arguments.workers)
        write_rows(ROOT / "simulated" / "figure3.csv", results)
        plot(results, ROOT / "simulated" / "figure3.pdf")
    else:
        plot(read_rows(ROOT / "data" / "figure3.csv"), ROOT / "figures" / "figure3.pdf")
