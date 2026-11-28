"""Classes for several probability distributions (Gamma, Lognormal, Wald, Weibull)."""

import numpy as np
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
