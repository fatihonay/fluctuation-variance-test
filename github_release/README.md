# Comparing Fluctuation Variance Across Populations

This repository provides the reference implementation and simulation scripts accompanying the following paper:

Fatih Onay and Oğuzhan Kurnaz, "A Noise-Level-Invariant Test for Comparing Fluctuation Variance Across Populations."

## Overview

Repeated recordings of a signal vary because the signal itself fluctuates and because of measurement noise. This code tests whether the fluctuation variance along the mean waveform differs between two populations whose noise levels may differ. The noise covariance is estimated from the recordings themselves, using covariance entries with at least one time point outside a known signal support.

`fluctuation_test.py` contains the complete method. The `simulations` folder reproduces the figures of the letter.

## Installation

Python 3.10 or later is required. From the repository folder:

```bash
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

Index estimates can be negative and are not clipped. An undefined index is returned as NaN with a warning. The test result can still be used in that case because it does not depend on the index estimates. If the test itself is undefined, `statistic` and `pvalue` are NaN and `reject` is `None`.

## Assumptions

- Realizations are independent, and the two populations are independent.
- The mean waveform and its fluctuations are confined to a known contiguous support that is shorter than the record.
- The noise is stationary over the record. Its level and spectrum may differ between populations.
- Gaussian data are assumed for the exact zero null mean of the contrast and for the asymptotic normal reference.
- Each population needs at least 5 realizations. This is only the algebraic minimum: estimates vary widely and power is low when samples are small or noise is strong.

The index measures fluctuation along the mean waveform. For a random gain with unit mean, it equals the gain variance. Changes in shape or latency contribute only through their projection onto the mean.

Noise-level invariance means that the contrast has zero mean under the null hypothesis for any pair of noise levels. It does not guarantee the nominal false-positive rate in finite samples.

## Reproducing the figures

```bash
python simulations/figure1.py
python simulations/figure2.py
python simulations/figure3.py
```

Each command takes a few seconds. It redraws the figure in `figures` from the stored simulation summaries in `data`.

Add `--simulate` to repeat the Monte Carlo experiment with the original design and random seeds. This took about 2, 54 and 27 CPU hours for Figures 1, 2 and 3. Use `--workers 8` to run in parallel, or `--replications 50` for a shorter approximate run. Results are written to `simulated`, so the stored summaries are kept.

## Citation

If you use this method or its implementation in your research, please cite the accompanying paper.

F. Onay and O. Kurnaz, "A Noise-Level-Invariant Test for Comparing Fluctuation Variance Across Populations."
