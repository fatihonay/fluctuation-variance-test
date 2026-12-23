"""Figure 2: bias of the fluctuation index and its variance relative to the CRB.

python simulations/figure2.py              plot the stored results
python simulations/figure2.py --simulate   rerun the 1056 bias and 108 variance conditions
"""
import numpy as np

from simulate import (BATCH, ROOT, T, Condition, Stream, parse_arguments, read_rows,
                      run_conditions, write_rows)

import comparators
from fluctuation_test import fluctuation_index

SIZES = (50, 100, 200)
BIAS_CONDITIONS = [Condition(N, noise, fluctuation, snr, m=m)
                   for m in (64, 128) for N in SIZES
                   for noise in ("white", "ar1", "pink", "brown")
                   for fluctuation in ("amp", "rank1", "rank2", "rank3")
                   for snr in range(-10, 11, 2)]
VARIANCE_CONDITIONS = [Condition(N, "white", "amp", snr, nu1=gain_variance, m=m)
                       for m in (64, 128) for N in SIZES
                       for gain_variance in (0.05, 0.1, 0.2) for snr in range(0, 11, 2)]


def simulate(condition, replications):
    """Summary of the index estimates for one population."""
    stream = Stream(20261011, condition.key)  # seed of the original runs
    nu, V = [], []
    for first in range(0, replications, BATCH):
        X = condition.sample(0, range(first, min(first + BATCH, replications)), stream)
        nu += [fluctuation_index(x, condition.support) for x in X]
        V += list(comparators.trace_index(X, condition.support)[0])
    nu, V = np.array(nu), np.array(V)
    nu, V = nu[np.isfinite(nu)], V[np.isfinite(V)]
    population = condition.populations[0]
    row = {"m": condition.m, "N": condition.N, "noise": condition.noise,
           "fluctuation": condition.fluctuation, "snr_db": condition.snr1_db,
           "nu_true": population.nu, "nu_mean": nu.mean(), "nu_variance": nu.var(ddof=1),
           "V_true": population.V, "V_mean": V.mean(), "crb": "", "replications": len(nu)}
    if condition.noise == "white" and condition.fluctuation == "amp":
        row["crb"] = cramer_rao_bound(population.mean, population.nu,
                                      population.noise_variance, condition.N)
    return [row]


def cramer_rao_bound(mu, gain_variance, noise_variance, N):
    """CRB for the gain variance in x ~ N(s, gain_variance s s' + noise_variance I).

    The waveform on the support, the gain variance and the noise variance are unknown.
    Entries follow from the Slepian-Bangs formula and the Sherman-Morrison inverse.
    """
    m, p = mu.size, mu @ mu
    total = noise_variance + gain_variance * p
    inverse = (np.eye(m) - gain_variance / total * np.outer(mu, mu)) / noise_variance
    J = np.empty((m + 2, m + 2))
    J[:m, :m] = inverse + gain_variance**2 * (np.outer(mu, mu) / total**2
                                              + inverse * p / total)
    J[:m, m] = J[m, :m] = gain_variance * mu * p / total**2
    J[:m, m + 1] = J[m + 1, :m] = gain_variance * mu / total**2
    J[m, m] = p**2 / (2 * total**2)
    J[m, m + 1] = J[m + 1, m] = p / (2 * total**2)
    J[m + 1, m + 1] = ((T - 1) / noise_variance**2 + 1 / total**2) / 2
    return np.linalg.inv(N * J)[m, m]


def plot(rows, path):
    from plot_style import (BLUE, COLUMN_WIDTH, GRAY, ORANGE, panel_label, save, two_panels)

    def by_snr(rows, value):
        """SNR levels and the list of values at each level."""
        levels = sorted({r["snr_db"] for r in rows})
        return levels, [[value(r) for r in rows if r["snr_db"] == level] for level in levels]

    def median_bias(N, index):
        selected = [r for r in rows if r["N"] == N and r["nu_true"] == 0.1]
        snr, values = by_snr(
            selected, lambda r: abs(r[f"{index}_mean"] / r[f"{index}_true"] - 1))
        return snr, 100 * np.median(values, axis=1)

    fig, (left, right) = two_panels(COLUMN_WIDTH, 1.9, gridspec_kw={
        "wspace": 0.45, "width_ratios": [1.35, 1]})
    left.axhspan(0, 5, color=BLUE, alpha=0.08, lw=0)
    for N, style, marker in ((50, ":", "o"), (100, "--", "s"), (200, "-", "D")):
        left.plot(*median_bias(N, "nu"), ls=style, marker=marker, ms=2.6, lw=1.0, color=BLUE,
                  label=rf"$\hat\nu_s$, $N$ = {N}")
    left.plot(*median_bias(100, "V"), ls="--", marker="s", ms=2.6, lw=0.9, color=ORANGE,
              label=r"$\hat V$, $N$ = 100")
    left.set(xlabel="SNR per realization (dB)", ylabel="Median |relative bias| (%)",
             ylim=(0, 15.8), yticks=[0, 5, 10, 15])
    left.legend(frameon=False, loc="upper right", handlelength=2.0, borderaxespad=0.1,
                labelspacing=0.25, fontsize=6.5)
    panel_label(left, "a")

    snr, ratios = by_snr([r for r in rows if r["crb"] != "" and r["snr_db"] >= 0],
                         lambda r: r["nu_variance"] / r["crb"])
    right.axhline(1, color=GRAY, lw=0.6)
    right.axhline(2, color=GRAY, lw=0.6, ls=(0, (2, 2)))
    right.fill_between(snr, np.min(ratios, axis=1), np.max(ratios, axis=1), color=BLUE,
                       alpha=0.15, lw=0)
    right.plot(snr, np.median(ratios, axis=1), marker="o", ms=2.6, lw=1.0, color=BLUE)
    right.text(10.3, 2.03, "var/CRB = 2", fontsize=6.5, color=GRAY, ha="right", va="bottom")
    right.set(xlabel="SNR per realization (dB)", ylabel=r"var$(\hat\nu_s)\,/\,$CRB",
              ylim=(0, 2.4))
    panel_label(right, "b")
    save(fig, path)


if __name__ == "__main__":
    arguments = parse_arguments("Figure 2", 2000)
    if arguments.simulate:
        conditions = list(dict.fromkeys(BIAS_CONDITIONS + VARIANCE_CONDITIONS))
        results = run_conditions(simulate, conditions, arguments.replications,
                                 arguments.workers)
        write_rows(ROOT / "simulated" / "figure2.csv", results)
        plot(results, ROOT / "simulated" / "figure2.pdf")
    else:
        plot(read_rows(ROOT / "data" / "figure2.csv"), ROOT / "figures" / "figure2.pdf")
