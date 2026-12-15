"""Classes for several probability distributions (Gamma, Lognormal, Wald, Weibull)."""

from warnings import warn

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gamma as gamma_func
from scipy.stats import gamma, invgauss, lognorm, weibull_min


class Gamma():
    """
    Define a gamma distribution.

    This class represents a gamma distribution with a specified shape parameter.

    Parameters
    ----------
    shape : float, optional
        The shape parameter of the gamma distribution (default is 2).

    Attributes
    ----------
    shape : float
        The shape parameter of the gamma distribution.
    pdf : function
        The probability density function from `scipy.stats.gamma`.
    shift: int
        An integer by which to shift the distribution so that
        ``(p(0) <- p(shift), p(1) <- p(1 + shift), ..., p(D) <- p(D + shift)``). Default is 1

    Methods
    -------
    scale_to_mean(scale: float) -> float
        Compute the mean of the distribution given a scale parameter.
    mean_to_scale(mean: float) -> float
        Compute the scale parameter of the distribution given a mean.
    """

    def __init__(self, shape=2):
        self.shape = shape
        self.pdf = gamma.pdf
        self.shift = 1

    def scale_to_mean(self, scale: float) -> float:
        """
        Compute the mean associated with a given scale and shape parameters.

        Parameters
        ----------
        scale : float
            The scale parameter of the distribution.

        Returns
        -------
        float
            The calculated mean value.
        """
        return scale * self.shape

    def mean_to_scale(self, mean: float) -> float:
        """
        Compute the scale associated with a given mean and shape.

        Parameters
        ----------
        mean : float
            The mean value of the distribution.

        Returns
        -------
        float
            The calculated scale parameter.
        """
        return mean / self.shape


class Lognormal():
    """
    Define a Lognormal distribution.

    Parameters
    ----------
    shape : float
        The shape parameter of the lognormal distribution.

    Attributes
    ----------
    shape : float
        The shape parameter of the distribution.
    pdf : function
        The probability density function from `scipy.stats.lognorm`.
    shift: int
        An integer by which to shift the distribution so that
        ``(p(0) <- p(shift), p(1) <- p(1 + shift), ..., p(D) <- p(D + shift)``). Default is 1

    Methods
    -------
    scale_to_mean(scale: float) -> float
        Compute the mean of the distribution given a scale parameter.
    mean_to_scale(mean: float) -> float
        Compute the scale parameter of the distribution given a mean.
    """

    def __init__(self, shape):
        self.shape = shape
        self.pdf = lognorm.pdf
        self.shift = 1

    def scale_to_mean(self, scale: float) -> float:
        """
        Compute the mean associated with a given scale and shape parameters.

        Parameters
        ----------
        scale : float
            The scale parameter of the distribution.

        Returns
        -------
        float
            The calculated mean value.
        """
        return scale * np.exp(self.shape**2 / 2)

    def mean_to_scale(self, mean: float) -> float:
        """
        Compute the scale associated with a given mean and shape.

        Parameters
        ----------
        mean : float
            The mean value of the distribution.

        Returns
        -------
        float
            The calculated scale parameter.
        """
        return mean / np.exp(self.shape**2 / 2)

class Wald():
    """
    Define a Wald distribution (aka inverse Gaussian).

    Parameters
    ----------
    shape : float
        The shape parameter of the Wald distribution.

    Attributes
    ----------
    shape : float
        The shape parameter of the distribution.
    pdf : function
        The probability density function from `scipy.stats.invgauss`.
    shift: int
        An integer by which to shift the distribution so that
        ``(p(0) <- p(shift), p(1) <- p(1 + shift), ..., p(D) <- p(D + shift)``). Default is 1

    Methods
    -------
    scale_to_mean(scale: float) -> float
        Compute the mean of the distribution given a scale parameter.
    mean_to_scale(mean: float) -> float
        Compute the scale parameter of the distribution given a mean.
    """

    def __init__(self, shape):
        self.shape = shape
        self.pdf = invgauss.pdf
        self.shift = 1

    def scale_to_mean(self, scale: float) -> float:
        """
        Compute the mean associated with a given scale and shape parameters.

        Parameters
        ----------
        scale : float
            The scale parameter of the distribution.

        Returns
        -------
        float
            The calculated mean value.
        """
        return scale * self.shape

    def mean_to_scale(self, mean: float) -> float:
        """
        Compute the scale associated with a given mean and shape.

        Parameters
        ----------
        mean : float
            The mean value of the distribution.

        Returns
        -------
        float
            The calculated scale parameter.
        """
        return mean / self.shape

class Weibull():
    """
    Define a Weibull distribution.

    Parameters
    ----------
    shape : float
        The shape parameter of the Wald distribution.

    Attributes
    ----------
    shape : float
        The shape parameter of the distribution.
    pdf : function
        The probability density function from `scipy.stats.weibull_min`.
    shift: int
        An integer by which to shift the distribution so that
        ``(p(0) <- p(shift), p(1) <- p(1 + shift), ..., p(D) <- p(D + shift)``). Default is 0

    Methods
    -------
    scale_to_mean(scale: float) -> float
        Compute the mean of the distribution given a scale parameter.
    mean_to_scale(mean: float) -> float
        Compute the scale parameter of the distribution given a mean.
    """

    def __init__(self, shape):
        self.shape = shape
        self.pdf = weibull_min.pdf
        self.gamma_func = gamma_func
        self.shift = 0

    def scale_to_mean(self, scale: float) -> float:
        """
        Compute the mean associated with a given scale and shape parameters.

        Parameters
        ----------
        scale : float
            The scale parameter of the distribution.

        Returns
        -------
        float
            The calculated mean value.
        """
        return scale * self.gamma_func(1 + 1 / self.shape)

    def mean_to_scale(self, mean: float) -> float:
        """
        Compute the scale associated with a given mean and shape.

        Parameters
        ----------
        mean : float
            The mean value of the distribution.

        Returns
        -------
        float
            The calculated scale parameter.
        """
        return mean / self.gamma_func(1 + 1 / self.shape)


# Ways in which the minimum stage duration (the location) enters a stage pmf
LOCATION_MODES = ("truncate", "renormalize")
# Ways in which the M step updates the stage scales
SCALE_UPDATES = ("mean", "exact")


def renormalize_pmf(pmf: np.ndarray) -> np.ndarray:
    """
    Rescale each column of a stage-duration pmf so that it sums to 1.

    This turns the truncated pmf (durations shorter than the location set to zero) into the
    renormalized pmf ``g(d) * 1[d >= location] / (1 - c)``, where ``c`` is the probability mass
    of the durations below the location. Only a pmf that sums to 1 gives a valid likelihood.
    Columns that sum to zero (for example when the location is longer than the longest trial)
    are returned as zeros.

    Parameters
    ----------
    pmf : np.ndarray
        2D array (max_duration, n_stages), one stage-duration pmf per column.

    Returns
    -------
    np.ndarray
        Array of the same shape and dtype in which every non-zero column sums to 1.
    """
    totals = pmf.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(totals > 0, pmf / totals, 0)
    return out.astype(pmf.dtype, copy=False)


def check_location_mode(location_mode: str) -> str:
    """
    Check that a location mode is known and return it.

    Parameters
    ----------
    location_mode : str
        One of ``LOCATION_MODES`` (``"truncate"`` or ``"renormalize"``).

    Returns
    -------
    str
        The checked location mode.

    Raises
    ------
    ValueError
        If ``location_mode`` is not one of ``LOCATION_MODES``.
    """
    if location_mode not in LOCATION_MODES:
        raise ValueError(
            f"location_mode must be one of {LOCATION_MODES}, got {location_mode!r}."
        )
    return location_mode


def check_scale_update(scale_update: str) -> str:
    """
    Check that a scale update rule is known and return it.

    Parameters
    ----------
    scale_update : str
        One of ``SCALE_UPDATES`` (``"mean"`` or ``"exact"``).

    Returns
    -------
    str
        The checked rule.

    Raises
    ------
    ValueError
        If ``scale_update`` is not one of ``SCALE_UPDATES``.
    """
    if scale_update not in SCALE_UPDATES:
        raise ValueError(
            f"scale_update must be one of {SCALE_UPDATES}, got {scale_update!r}."
        )
    return scale_update


def pmf_mean(pmf: np.ndarray) -> float:
    """
    Return the mean of a pmf on the grid 0, 1, ..., len(pmf) - 1 after normalizing it.

    Parameters
    ----------
    pmf : np.ndarray
        1D array of non-negative probabilities (it does not need to sum to 1).

    Returns
    -------
    float
        The mean, or nan if the pmf sums to zero.
    """
    total = pmf.sum()
    if total <= 0:
        return np.nan
    return float(np.arange(len(pmf)) @ pmf / total)


def scale_for_mean(pmf_of_scale, target: float, scale_bounds: tuple) -> float:
    """
    Find the scale at which a discretized stage pmf has a given mean (moment matching).

    This is the exact M step for the scale of a gamma stage distribution with fixed shape
    (issue #336). The duration is the sufficient statistic of the scale, so the expected
    complete-data log-likelihood is maximal where the mean of the pmf that is actually used
    equals the expected mean duration. The mean increases with the scale, so the root is
    unique. It is found with Brent's method on the log of the scale.

    Parameters
    ----------
    pmf_of_scale : callable
        Function that returns the 1D pmf for a given scale. It must be the pmf whose
        normalization constant enters the log-likelihood (see ``EventModel.scale_update``).
    target : float
        The expected mean duration of the stage, in samples.
    scale_bounds : tuple
        Lower and upper bound for the scale. If the target lies outside the means that these
        bounds give, the nearest bound is returned with a ``RuntimeWarning``.

    Returns
    -------
    float
        The scale that matches the mean.
    """
    def gap(log_scale):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            return pmf_mean(pmf_of_scale(np.exp(log_scale))) - target

    low, high = _finite_log_bounds(gap, scale_bounds)
    for log_scale, reachable, side in ((low, gap(low) < 0, "shortest"),
                                       (high, gap(high) > 0, "longest")):
        if not reachable:
            warn(f"The expected stage duration ({target:.3g} samples) is beyond the {side} "
                 "mean the stage distribution can reach (for example right at the minimum "
                 "duration). The scale is set to its bound.", RuntimeWarning, stacklevel=2)
            return float(np.exp(log_scale))
    return float(np.exp(brentq(gap, low, high, xtol=1e-12, rtol=1e-14)))


def _finite_log_bounds(fun, scale_bounds: tuple) -> tuple:
    """Log scale bounds, with the lower one raised to where ``fun`` becomes finite.

    At very small scales the discretized pmf can underflow to zero everywhere on its support
    (it is then all zeros or nan). Bisection on the log scale finds the smallest scale at which
    ``fun`` is finite, so that the 1-D searches only see finite values.
    """
    low, high = np.log(scale_bounds[0]), np.log(scale_bounds[1])
    if np.isfinite(fun(low)) or not np.isfinite(fun(high)):
        return low, high
    finite = high
    while finite - low > 1e-12:
        mid = (low + finite) / 2
        if np.isfinite(fun(mid)):
            finite = mid
        else:
            low = mid
    return finite, high


def scale_for_histogram(
    pmf_of_scale, histogram: np.ndarray, scale_bounds: tuple, start: float | None = None
) -> float:
    """
    Find the scale that maximizes the expected log-pmf of a stage-duration histogram.

    This is the exact M step for the scale of any stage distribution with one free scale.
    It maximizes ``sum_d histogram[d] * log(pmf[d])`` over the scale, with a bounded 1-D search
    on the log of the scale. Use it for families in which the duration is not the sufficient
    statistic of the scale (for example the lognormal, Wald and Weibull), where matching the
    mean is not the maximizer.

    Parameters
    ----------
    pmf_of_scale : callable
        Function that returns the 1D pmf (as used in the likelihood) for a given scale.
    histogram : np.ndarray
        Expected number of trials in which the stage lasted d samples, for d = 0, 1, ...
        (the soft counts from the E step). Must not be longer than the pmf.
    scale_bounds : tuple
        Lower and upper bound for the scale.
    start : float, optional
        A candidate scale (for example the one from the mean rule). It is returned if it gives
        a higher value than the search, which guards against a local optimum. Default is None.

    Returns
    -------
    float
        The scale with the highest expected log-pmf.
    """
    used = histogram > 0

    def neg_expected_log_pmf(log_scale):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            pmf = pmf_of_scale(np.exp(log_scale))[: len(histogram)]
            value = np.sum(histogram[used] * np.log(pmf[used]))
        return -value if np.isfinite(value) else np.inf

    res = minimize_scalar(
        neg_expected_log_pmf,
        bounds=_finite_log_bounds(neg_expected_log_pmf, scale_bounds),
        method="bounded",
        options={"xatol": 1e-10},
    )
    best = float(np.exp(res.x))
    if start is not None and np.isfinite(start) and start > 0:
        if neg_expected_log_pmf(np.log(start)) < neg_expected_log_pmf(res.x):
            best = float(start)
    return best
