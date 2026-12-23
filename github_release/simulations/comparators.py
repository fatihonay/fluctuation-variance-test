"""Comparison tests used in the letter.

Arrays have shape (replications, N, T). Every test returns (statistic, pvalue), one value
per replication. The reference measures do not correct for noise: that is what Fig. 1 shows.
"""
import numpy as np
from scipy import stats


# ------------------------------------------------------------ noise-corrected methods
def trace_index(X, support):
    """V = tr(C_v) / p with off-support noise correction, and its delta-method variance."""
    start, stop = support
    N, T = X.shape[-2:]
    m = stop - start
    mean = X.mean(axis=-2)
    D = X - mean[..., None, :]
    S = np.swapaxes(D, -1, -2) @ D / (N - 1)
    # tr(C_v) = sum_t weight[t] S[t, t]: ones on the support, minus m times the noise variance
    weight = np.full(T, -m / (T - m))
    weight[start:stop] = 1.0
    variances = np.diagonal(S, axis1=-2, axis2=-1)
    mu, SW = mean[..., start:stop], S[..., start:stop, start:stop]
    P = np.sum(mu**2, -1) - variances[..., start:stop].sum(-1) / N
    trace = variances @ weight
    gradient = (-2 * trace / P**2)[..., None] * mu
    variance = (2 * np.einsum("i,...ij,j->...", weight, S**2, weight) / ((N - 1) * P**2)
                + np.einsum("...i,...ij,...j->...", gradient, SW, gradient) / N)
    return trace / P, variance


def trace_index_test(X1, X2, support):
    (V1, variance1), (V2, variance2) = trace_index(X1, support), trace_index(X2, support)
    return _normal_test((V1 - V2) / np.sqrt(variance1 + variance2))


def presupport_test(X1, X2, support, weights1, weights2):
    """Trace index with noise variance from the samples before the support only."""
    start, stop = support

    def index(X, weights):
        N, m = X.shape[-2], stop - start
        energy, trace = _weighted_moments(X[..., start:stop], weights)
        noise = _weighted_moments(X[..., :start], weights)[1] / start
        return (trace - m * noise) / (energy - trace / N)

    return _bootstrap_test(index, X1, X2, weights1, weights2)


# ------------------------------------------------------------ reference measures
def peak_sd_test(X1, X2, support):
    """Brown-Forsythe-type Welch test on amplitudes at the peak of the sample mean."""
    return _welch_test(*(_deviation_from_median(_peak_amplitudes(X, support))
                         for X in (X1, X2)))


def peak_cv_test(X1, X2, support, weights1, weights2):
    """Coefficient of variation of the peak amplitude; peak latency fixed in the bootstrap."""
    def index(amplitudes, weights):
        N = amplitudes.shape[-1]
        first = _average(amplitudes, weights)
        second = _average(amplitudes**2, weights)
        return np.sqrt(np.maximum(second - first**2, 0) * N / (N - 1)) / np.abs(first)

    return _bootstrap_test(index, _peak_amplitudes(X1, support),
                           _peak_amplitudes(X2, support), weights1, weights2)


def correlation_test(X1, X2, support):
    """Welch test on Fisher-transformed correlations with the leave-one-out mean."""
    def scores(X):
        Y = X[..., slice(*support)]
        N = Y.shape[-2]
        others = (N * Y.mean(axis=-2, keepdims=True) - Y) / (N - 1)
        Y = Y - Y.mean(axis=-1, keepdims=True)
        others = others - others.mean(axis=-1, keepdims=True)
        r = np.sum(Y * others, -1) / np.sqrt(np.sum(Y**2, -1) * np.sum(others**2, -1))
        return np.arctanh(np.clip(r, -1 + 1e-12, 1 - 1e-12))

    return _welch_test(scores(X1), scores(X2))


def residual_variance_test(X1, X2, support, rng1, rng2, n_bootstrap=1000):
    """Bootstrap z-test on log residual variance normalized by the energy of the mean.

    Every resample recomputes the mean, the residuals and the normalization.
    """
    def log_ratio(Y, weights):
        energy, trace = _weighted_moments(Y, weights)
        return np.log(trace / energy)

    estimate, squared_error = [], []
    for X, rng in ((X1, rng1), (X2, rng2)):
        Y = X[..., slice(*support)]
        replicates = np.concatenate([  # five replications at a time to limit memory
            log_ratio(Y[i:i + 5], bootstrap_weights(rng, Y[i:i + 5], n_bootstrap))
            for i in range(0, len(Y), 5)])
        estimate.append(log_ratio(Y, _unit_weights(Y))[..., 0])
        squared_error.append(replicates.var(axis=-1, ddof=1))
    return _normal_test((estimate[0] - estimate[1]) / np.sqrt(sum(squared_error)))


def factor_analysis_test(X1, X2, support):
    """Brown-Forsythe-type Welch test on the scores of a one-factor model."""
    def scores(X):
        Y = X[..., slice(*support)]
        mean = Y.mean(axis=-2)
        Y = Y - mean[..., None, :]
        loading, uniqueness = _fit_one_factor(Y)
        a = loading / uniqueness
        factor = np.einsum("...nt,...t->...n", Y, a) / np.sum(loading * a, -1)[..., None]
        scaled = np.linalg.norm(loading, axis=-1)[..., None] * factor
        return _deviation_from_median(scaled) / np.linalg.norm(mean, axis=-1)[..., None]

    return _welch_test(scores(X1), scores(X2))


def _fit_one_factor(Y, max_iterations=500, tolerance=1e-8):
    """Maximum-likelihood loading and noise variances by EM, started at the first PC."""
    S = np.swapaxes(Y, -1, -2) @ Y / Y.shape[-2]
    variances = np.diagonal(S, axis1=-2, axis2=-1).copy()
    eigenvalues, eigenvectors = np.linalg.eigh(S)
    loading = eigenvectors[..., -1] * np.sqrt(np.maximum(eigenvalues[..., -1:], 1e-12))
    uniqueness = np.maximum(variances - loading**2, 0.1 * variances)
    for _ in range(max_iterations):
        a = loading / uniqueness
        beta = a / (1 + np.sum(loading * a, -1))[..., None]
        S_beta = np.einsum("...ij,...j->...i", S, beta)
        second_moment = 1 - np.sum(beta * loading, -1) + np.sum(beta * S_beta, -1)
        updated = S_beta / second_moment[..., None]
        uniqueness = np.maximum(variances - updated * S_beta, 1e-6 * variances)
        change = np.max(np.abs(updated - loading)) / np.max(np.abs(updated))
        loading = updated
        if change < tolerance:
            break
    return loading, uniqueness


# ------------------------------------------------------------ shared pieces
def bootstrap_weights(rng, X, n_bootstrap=200):
    """Multinomial resampling counts, shape (replications, n_bootstrap, N)."""
    N = X.shape[-2]
    return rng.multinomial(N, np.full(N, 1 / N), size=(len(X), n_bootstrap)).astype(float)


def _unit_weights(Y):
    return np.ones((len(Y), 1, Y.shape[1]))


def _average(y, weights):
    return np.einsum("...bn,...n->...b", weights, y) / y.shape[-1]


def _weighted_moments(Y, weights):
    """Energy of the mean and trace of the covariance for each set of resampling counts."""
    N = Y.shape[-2]
    energy = np.sum((weights @ Y / N)**2, axis=-1)
    trace = N * (_average(np.sum(Y**2, -1), weights) - energy) / (N - 1)
    return energy, trace


def _peak_amplitudes(X, support):
    Y = X[..., slice(*support)]
    peak = np.argmax(np.abs(Y.mean(axis=-2)), axis=-1)
    return np.take_along_axis(Y, peak[..., None, None], axis=-1)[..., 0]


def _deviation_from_median(y):
    return np.abs(y - np.median(y, axis=-1, keepdims=True))


def _welch_test(y1, y2):
    result = stats.ttest_ind(y1, y2, axis=-1, equal_var=False)
    return result.statistic, result.pvalue


def _normal_test(z):
    return z, 2 * stats.norm.sf(np.abs(z))


def _bootstrap_test(index, data1, data2, weights1, weights2):
    """z-test for a difference of indices with bootstrap standard errors."""
    unit = np.ones((len(data1), 1, 1))
    estimate1 = index(data1, np.broadcast_to(unit, (len(data1), 1, weights1.shape[-1])))
    estimate2 = index(data2, np.broadcast_to(unit, (len(data2), 1, weights2.shape[-1])))
    squared_error = (index(data1, weights1).var(axis=-1, ddof=1)
                     + index(data2, weights2).var(axis=-1, ddof=1))
    return _normal_test((estimate1 - estimate2)[..., 0] / np.sqrt(squared_error))
