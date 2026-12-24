# Comparing Fluctuation Variance Across Populations

This repository provides the reference implementation and simulation scripts accompanying the following paper:

Fatih Onay and Oğuzhan Kurnaz, "A Noise-Level-Invariant Test for Comparing Fluctuation Variance Across Populations."

## Overview

Repeated recordings of a signal vary because the signal itself fluctuates and because of measurement noise. This code tests whether the fluctuation variance along the mean waveform differs between two populations whose noise levels may differ. The noise covariance is estimated from the recordings themselves, using covariance entries with at least one time point outside a known signal support.

`fluctuation_test.py` contains the complete method. The `simulations` folder reproduces the figures of the letter.

## Installation

Python 3.10 or later is required. The files are in the `github_release` folder. Run all commands from there:

```bash
cd github_release
pip install -r requirements.txt
```

The test needs only NumPy and SciPy. Matplotlib is used for the figures.

## Quick start

```python
from fluctuation_test import fluctuation_test

result = fluctuation_test(X1, X2, support=(96, 160), alpha=0.05)
print(result.nu1, result.nu2, result.pvalue)
```

`python example.py` runs a complete example on synthetic data.

## Inputs and outputs

| Name | Meaning |
|---|---|
| `X1`, `X2` | Real arrays of shape `(N1, T)` and `(N2, T)`, one realization per row |
| `support` | Signal support `(start, stop)`, zero-based, `stop` excluded |
| `alpha` | Two-sided nominal level |
| `nu1`, `nu2` | Estimated fluctuation indices |
| `contrast`, `standard_error` | Cross-product contrast and its jackknife standard error |
| `statistic`, `pvalue` | Ratio of the two and its two-sided normal p-value |
| `reject` | `True` if `pvalue < alpha` |




## Reproducing the figures

```bash
python simulations/figure1.py
python simulations/figure2.py
python simulations/figure3.py
```

Each command takes a few seconds. It redraws the figure in `figures` from the stored simulation summaries in `data`.

Add `--simulate` to repeat the Monte Carlo experiment with the original design and random seeds. This took about 2, 54 and 27 CPU hours for Figures 1, 2 and 3. Use `--workers 8` to run in parallel, or `--replications 50` for a shorter approximate run. Results are written to `simulated`, so the stored summaries are kept.

## What the results show

In Figure 1, the two populations have the same fluctuation index but different noise levels, so every reported difference is a false positive. At the nominal 5% level, the proposed test reported a difference in 0.35–5.45% of runs and was conservative under 1/f-type noise. The four reference measures, which do not correct for noise, reported one in 19–100% of runs. Figure 2 shows that the index estimate has a small median bias and, for a random gain in white noise, a variance close to the Cramér–Rao bound (ratio 0.91–1.10). Individual estimates can still vary widely at low SNR. In Figure 3, the threshold of each method was set to give 5% false alarms; independent runs gave 4.0–5.7% for the three methods shown. When the index of one population was doubled, the proposed test had the highest mean power at all five points. For rank-2 shape changes alone, the two comparison methods had slightly higher mean power. Power decreases with fewer realizations and larger SNR differences.

## Citation

If you use this method or its implementation in your research, please cite the accompanying paper.

F. Onay and O. Kurnaz, "A Noise-Level-Invariant Test for Comparing Fluctuation Variance Across Populations."
