"""Two-population test for equal fluctuation variance along the mean waveform.

Equation numbers refer to the letter "A Noise-Level-Invariant Test for Comparing
Fluctuation Variance Across Populations" (F. Onay and O. Kurnaz).
"""
import operator
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class FluctuationTestResult:
    """Output of `fluctuation_test`. Undefined quantities are NaN (`reject` is None)."""

    nu1: float             # fluctuation index of population 1, Eq. (7)
    nu2: float             # fluctuation index of population 2, Eq. (7)
    contrast: float        # cross-product contrast D, Eq. (8)
    standard_error: float  # null-restricted jackknife standard error of D, Eq. (9)
    statistic: float       # z = contrast / standard_error
    pvalue: float          # two-sided, standard normal reference
    reject: bool | None    # pvalue < alpha; None if the test is undefined


def fluctuation_test(X1, X2, support, alpha=0.05):
    """Test H0: nu_1 = nu_2 for two independent populations.

    Parameters
    ----------
    X1, X2 : array_like, shapes (N1, T) and (N2, T)
        Real-valued realizations in rows, at least 5 per population.
    support : (int, int)
        Known signal support [start, stop), zero-based and end-exclusive. It must
        leave at least one sample of the record outside.
    alpha : float
        Nominal two-sided level.

    Returns
    -------
    FluctuationTestResult

    Notes
    -----
    The indices and the test are computed separately. A NaN index does not affect
    the test, which does not use the ratios in Eq. (7). Negative estimates are kept.
    """
    X1, X2 = _check_data(X1, "X1", 5), _check_data(X2, "X2", 5)
    if X1.shape[1] != X2.shape[1]:
        raise ValueError("X1 and X2 must have the same number of samples T")
    start, stop = _check_support(support, X1.shape[1])
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")

    with np.errstate(all="ignore"):  # undefined values are detected below
        Q1, Q1_loo = _projected_fluctuation(X1, start, stop)
        Q2, Q2_loo = _projected_fluctuation(X2, start, stop)
        P1, P1_loo, PP1, PP1_loo = _signal_power(X1[:, start:stop])
        P2, P2_loo, PP2, PP2_loo = _signal_power(X2[:, start:stop])
        nu1 = _jackknife_index(Q1, Q1_loo, P1, P1_loo)
        nu2 = _jackknife_index(Q2, Q2_loo, P2, P2_loo)

        contrast = Q1 * PP2 - Q2 * PP1                       # Eq. (8)
        nu0 = 0.5 * (Q1 / PP1 + Q2 / PP2)                    # held fixed below
        variance = (PP2**2 * _jackknife_variance(Q1_loo - nu0 * PP1_loo)
                    + PP1**2 * _jackknife_variance(Q2_loo - nu0 * PP2_loo))  # Eq. (9)
        standard_error = np.sqrt(variance)
        statistic = contrast / standard_error

    for name, value in (("nu1", nu1), ("nu2", nu2)):
        if np.isnan(value):
            warnings.warn(f"{name} is undefined (zero or non-finite signal-power "
                          "estimate)", RuntimeWarning, stacklevel=2)
    if not (np.isfinite(statistic) and standard_error > 0):
        warnings.warn("the test is undefined (zero or non-finite signal-power estimate "
                      "or standard error)", RuntimeWarning, stacklevel=2)
        return FluctuationTestResult(nu1, nu2, float(contrast), float(standard_error),
                                     float("nan"), float("nan"), None)
    pvalue = 2 * norm.sf(abs(statistic))
    return FluctuationTestResult(nu1, nu2, float(contrast), float(standard_error),
                                 float(statistic), float(pvalue), bool(pvalue < alpha))


def fluctuation_index(X, support):
    """Bias-corrected fluctuation index of one population (N >= 4), Eq. (7)."""
    X = _check_data(X, "X", 4)
    start, stop = _check_support(support, X.shape[1])
    with np.errstate(all="ignore"):
        Q, Q_loo = _projected_fluctuation(X, start, stop)
        P, P_loo = _signal_power(X[:, start:stop])[:2]
        return _jackknife_index(Q, Q_loo, P, P_loo)


def _check_data(X, name, min_realizations):
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"{name} must have shape (realizations, samples)")
    if X.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be real-valued and numeric")
    if X.shape[0] < min_realizations:
        raise ValueError(f"{name} needs at least {min_realizations} realizations")
    if not np.isfinite(X).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return X.astype(float)


def _check_support(support, T):
    try:
        start, stop = (operator.index(edge) for edge in support)
    except (TypeError, ValueError):
        raise ValueError("support must be a pair of integers (start, stop)") from None
    if not 0 <= start < stop <= T:
        raise ValueError("support must satisfy 0 <= start < stop <= T")
    if stop - start == T:
        raise ValueError("support must leave samples outside to estimate the noise")
    return start, stop


def _jackknife_index(Q, Q_loo, P, P_loo):
    """Delete-1 jackknife bias correction of Q / P^2, Eq. (7); NaN if undefined."""
    N = Q_loo.size
    nu = N * Q / P**2 - (N - 1) * np.mean(Q_loo / P_loo**2)
    return float(nu) if np.isfinite(nu) else float("nan")


def _jackknife_variance(d_loo):
    N = d_loo.size
    return (N - 1) / N * np.sum((d_loo - d_loo.mean()) ** 2)


def _signal_power(Y):
    """U-statistics for p and p^2, Eq. (6), with all leave-one-out values.

    Removing realization i deletes one row and column of the Gram matrix, so the
    leave-one-out sums follow from the full-sample sums.
    """
    N = Y.shape[0]
    A = Y @ Y.T
    A -= np.diag(np.diag(A))
    r = A.sum(axis=1)
    t = r.sum()
    row_squares = (A**2).sum(axis=1)

    def p_squared(t, r_squares, A_squares, n):
        denominator = n * (n - 1.0) * (n - 2.0) * (n - 3.0)
        return (t**2 - 4 * r_squares + 2 * A_squares) / denominator

    t_loo = t - 2 * r
    r_squares_loo = (r**2).sum() - r**2 - 2 * A @ r + row_squares
    A_squares_loo = row_squares.sum() - 2 * row_squares
    P = t / (N * (N - 1.0))
    P_loo = t_loo / ((N - 1.0) * (N - 2.0))
    PP = p_squared(t, (r**2).sum(), row_squares.sum(), N)
    PP_loo = p_squared(t_loo, r_squares_loo, A_squares_loo, N - 1)
    return P, P_loo, PP, PP_loo


def _projected_fluctuation(X, start, stop):
    """Q*, Eq. (5), with all leave-one-out values.

    With d_i = x_i - mean, omitting realization i gives
        mean_(-i) = mean - d_i / (N - 1),    S_(-i) = a S - b d_i d_i',
    with a = (N-1)/(N-2) and b = N/((N-1)(N-2)). Expanding each term of Eq. (5) in
    this rank-one change yields every Q*_(-i) without recomputing covariances.
    """
    N, T = X.shape
    m = stop - start
    mean = X.mean(axis=0)
    D = X - mean
    S = D.T @ D / (N - 1)
    mu, DW, SW = mean[start:stop], D[:, start:stop], S[start:stop, start:stop]
    SxW = S[:, start:stop]
    inside = np.zeros(T, bool)
    inside[start:stop] = True

    # One pass over lags. off[l] is True if the pair (l, l + lag) is in Omega_lag.
    n_pairs = np.empty(m)  # |Omega_lag|, ordered pairs
    noise = np.empty(m)    # c_hat(lag), Eq. (2)
    kappa_S = 0.0          # kappa(S)
    kappa_Sd = np.zeros(N)  # the same bilinear form evaluated at S and d_i d_i'
    for lag in range(m):
        off = ~(inside[:T - lag] & inside[lag:])
        both = 1 if lag == 0 else 2  # (l, l + lag) and (l + lag, l)
        n_pairs[lag] = both * off.sum()
        noise[lag] = np.diagonal(S, lag)[off].mean()
        if lag == 0:
            product = (SxW**2).sum(axis=1)
            shifted = DW
        else:
            product = (SxW[:-lag, :-lag] * SxW[lag:, lag:]
                       + SxW[:-lag, lag:] * SxW[lag:, :-lag]).sum(axis=1)
            shifted = np.zeros_like(DW)
            shifted[:, :-lag] += DW[:, lag:]
            shifted[:, lag:] += DW[:, :-lag]
        kappa_S += 2 / n_pairs[lag] * both * product[off].sum()
        V = shifted @ SxW.T
        cross = D[:, lag:] * V[:, :T - lag]
        if lag > 0:
            cross = cross + D[:, :-lag] * V[:, lag:]
        kappa_Sd += 2 / n_pairs[lag] * cross[:, off].sum(axis=1)

    lags = np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
    Cv = SW - noise[lags]  # fluctuation covariance, Eq. (2)

    def corrected(quadratic, trace_CS, trace_S, trace_SS, kappa, n_realizations):
        n = n_realizations - 1
        alpha = n * (n + 1) / ((n - 1) * (n + 2))
        beta = -n / ((n - 1) * (n + 2))
        bias = alpha * trace_CS + beta * (trace_S**2 + trace_SS - kappa)
        return quadratic - bias / n_realizations  # Eq. (5)

    trace_CS, trace_S, trace_SS = np.sum(Cv * SW), np.trace(SW), np.sum(SW**2)
    Q = corrected(mu @ Cv @ mu, trace_CS, trace_S, trace_SS, kappa_S, N)

    a = (N - 1) / (N - 2)
    b = N / ((N - 1) * (N - 2))
    dd = _lag_products(DW, m)
    d_noise = (_lag_products(D, m) - dd) / n_pairs  # noise lags of d_i d_i'
    S_lags = np.bincount(lags.ravel(), SW.ravel(), minlength=m)
    U = mu - DW / (N - 1)  # leave-one-out means
    energy = np.sum(DW**2, axis=1)
    dSd = np.sum(DW @ SW * DW, axis=1)
    dCd = np.sum(DW @ Cv * DW, axis=1)
    noise_dd = np.sum(d_noise * dd, axis=1)

    quadratic = (a * np.sum(U @ Cv * U, axis=1)
                 - b * (np.sum(U * DW, axis=1)**2
                        - np.sum(d_noise * _lag_products(U, m), axis=1)))
    trace_CS_loo = (a**2 * trace_CS - a * b * (dCd + dSd - d_noise @ S_lags)
                    + b**2 * (energy**2 - noise_dd))
    trace_SS_loo = a**2 * trace_SS - 2 * a * b * dSd + b**2 * energy**2
    kappa_loo = a**2 * kappa_S - 2 * a * b * kappa_Sd + 2 * b**2 * noise_dd
    Q_loo = corrected(quadratic, trace_CS_loo, a * trace_S - b * energy, trace_SS_loo,
                      kappa_loo, N - 1)
    return Q, Q_loo


def _lag_products(Y, n_lags):
    """Row-wise sums of y_i y_j over the ordered pairs with |i - j| = lag."""
    columns = [np.sum(Y * Y, axis=1)]
    columns += [2 * np.sum(Y[:, :-lag] * Y[:, lag:], axis=1) for lag in range(1, n_lags)]
    return np.stack(columns, axis=1)
