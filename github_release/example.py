"""Compare two synthetic populations recorded at different noise levels."""
import numpy as np

from fluctuation_test import fluctuation_test

T, support = 256, (96, 160)
rng = np.random.default_rng(7)

# Common waveform, zero outside the support
time = np.linspace(-1, 1, support[1] - support[0])
waveform = np.zeros(T)
waveform[support[0]:support[1]] = np.exp(-8 * time**2) * np.cos(4 * time)


def population(n_realizations, gain_variance, noise_std):
    """Randomly scaled copies of the waveform in white noise."""
    gain = 1 + np.sqrt(gain_variance) * rng.standard_normal((n_realizations, 1))
    return gain * waveform + noise_std * rng.standard_normal((n_realizations, T))


# Population 2 fluctuates more and has twice the noise standard deviation
X1 = population(120, gain_variance=0.05, noise_std=0.3)
X2 = population(150, gain_variance=0.20, noise_std=0.6)

result = fluctuation_test(X1, X2, support=support, alpha=0.05)

print(f"Fluctuation index, population 1: {result.nu1:.3f}  (true value 0.05)")
print(f"Fluctuation index, population 2: {result.nu2:.3f}  (true value 0.20)")
print(f"Contrast:       {result.contrast:.4g}")
print(f"Standard error: {result.standard_error:.4g}")
print(f"z statistic:    {result.statistic:.3f}")
print(f"p-value:        {result.pvalue:.4g}")
print("Decision:       " + ("reject" if result.reject else "do not reject")
      + " equal fluctuation variance at the 5% level")
