"""Vector autoregressive (VAR) noise model and whitened evidence for HMP.

Current hmp treats the noise in the principal components as white: independent from sample
to sample and between components. Real EEG noise is neither. This module models the noise as
one VAR process of fixed order ``p`` across all components, shared by all participants:

    eps(t) = sum_{k=1..p} A_k eps(t - k) + u(t),    u(t) ~ N(0, Sigma), independent over t.

Given the event times, the data are signal plus noise. Applying the prediction-error filter of
the VAR to the data gives the whitened data ``e(t)`` (the scaled innovations), and applying it
to one event gives the whitened template ``D_l``. The log-likelihood of a trial given the event
times then splits into a noise-only part ``log p0`` and one term per event,

    omega' h(t) - 0.5 omega' E(t) omega,   h(t) = sum_l D_l' e(t + l),   E(t) = sum_l D_l' D_l,

with both sums over the samples of the whitened event that fall inside the trial (the
trial-end truncation). This is hmp's evidence computed on whitened data. With ``p = 0`` and
``Sigma = I / ||template||**2`` it is exactly the evidence of current hmp. A whitened event is
``len(template) + p`` samples long, so two events closer than that overlap after whitening.
The filter needs ``p`` samples before each trial, so the data must be prepared with a pre-trial
history (``history`` in ``BaseData.crop_reject_epochs``) of at least ``p`` samples.

The noise model starts from a least-squares VAR fitted on the trial data with the history,
ignoring the signal (``VARNoise.fit``). See ``PatternData`` for the data layout.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from hmp.overlap import cross_terms
from hmp.patterndata import PatternData


def default_order(sfreq: float) -> int:
    """
    Return the default VAR order: 200 ms of samples (20 at 100 Hz).

    Parameters
    ----------
    sfreq : float
        Sampling frequency in Hz.

    Returns
    -------
    int
        Number of lags.
    """
    return int(np.rint(0.2 * sfreq))


def lag_moments(series: np.ndarray, starts: np.ndarray, ends: np.ndarray, history: int,
                order: int) -> tuple[np.ndarray, int]:
    """
    Sum the lagged second moments of the trials, using the history for the first lags.

    For every trial sample ``t`` (after the history) the stacked vector
    ``z(t) = (y(t), y(t-1), ..., y(t-p))`` is formed, and ``sum_n sum_t z(t) z(t)'`` is returned
    with the number of samples. The lags before the first trial sample come from the history.

    Parameters
    ----------
    series : np.ndarray
        2D array (n_samples, n_components), trials stacked as in ``PatternData.series``.
    starts, ends : np.ndarray
        First and last row of each trial in ``series`` (inclusive).
    history : int
        Number of history samples at the start of each trial.
    order : int
        VAR order ``p``, at most ``history``.

    Returns
    -------
    moments : np.ndarray
        2D array ((p + 1) n_components, (p + 1) n_components).
    n_samples : int
        Number of trial samples that entered the sums.
    """
    n_comp = series.shape[1]
    moments = np.zeros(((order + 1) * n_comp, (order + 1) * n_comp))
    n_samples = 0
    for start, end in zip(starts, ends):
        y = np.asarray(series[start : end + 1], dtype=np.float64)
        n_trial = len(y) - history
        stacked = np.concatenate(
            [y[history - k : history - k + n_trial] for k in range(order + 1)], axis=1
        )
        moments += stacked.T @ stacked
        n_samples += n_trial
    return moments, n_samples


def least_squares_var(moments: np.ndarray, n_samples: int, n_comp: int):
    """
    Return the closed-form least-squares VAR from lagged second moments.

    With ``S00``, ``S01`` and ``S11`` the blocks of the moments (current sample, current
    sample with its lags, lags), the coefficients are ``[A_1 .. A_p] = S01 S11^-1`` and the
    innovation covariance is ``(S00 - A S01') / n_samples``. This maximizes the conditional
    Gaussian log-likelihood of the VAR for the given moments.

    Parameters
    ----------
    moments : np.ndarray
        2D array ((p + 1) n_comp, (p + 1) n_comp) as from ``lag_moments``.
    n_samples : int
        Number of samples in the moments.
    n_comp : int
        Number of components.

    Returns
    -------
    coefs : np.ndarray
        3D array (p, n_comp, n_comp), the lag matrices ``A_1 .. A_p``.
    sigma : np.ndarray
        2D array (n_comp, n_comp), the innovation covariance.
    """
    order = moments.shape[0] // n_comp - 1
    s00 = moments[:n_comp, :n_comp]
    s01 = moments[:n_comp, n_comp:]
    s11 = moments[n_comp:, n_comp:]
    if order == 0:
        return np.zeros((0, n_comp, n_comp)), s00 / n_samples
    stacked = np.linalg.solve(s11, s01.T).T
    sigma = (s00 - stacked @ s01.T) / n_samples
    sigma = 0.5 * (sigma + sigma.T)
    coefs = np.stack([stacked[:, k * n_comp : (k + 1) * n_comp] for k in range(order)])
    return coefs, sigma


def inverse_sqrt(matrix: np.ndarray) -> np.ndarray:
    """
    Return the symmetric inverse square root of a positive definite matrix.

    Parameters
    ----------
    matrix : np.ndarray
        Symmetric positive definite 2D array.

    Returns
    -------
    np.ndarray
        ``matrix ** (-1/2)``, symmetric.
    """
    eigval, eigvec = np.linalg.eigh(matrix)
    return (eigvec / np.sqrt(eigval)) @ eigvec.T


@dataclass
class VARNoise:
    """
    VAR noise model of fixed order, shared by all trials and participants.

    Parameters
    ----------
    order : int, optional
        Number of lags ``p``. It stays fixed for the whole fit. Default is None, which uses
        200 ms of samples (20 at 100 Hz) when the model is fitted.
    coefs : np.ndarray, optional
        3D array (p, n_comp, n_comp) of lag matrices. Set by ``fit``. Default is None.
    sigma : np.ndarray, optional
        2D array (n_comp, n_comp), innovation covariance. Set by ``fit``. Default is None.

    Notes
    -----
    Use it when the noise in the components is correlated over time or between components,
    which is the case for real EEG. The data need a pre-trial history of at least ``order``
    samples. Whitening costs about ``(len(template) + order) * n_comp**2`` operations per
    sample, once per fit. Because a whitened event is ``len(template) + order`` samples long,
    events closer than that overlap after whitening, and the forward-backward step needs the
    overlap terms to keep the likelihood exact.
    """

    order: int | None = None
    coefs: np.ndarray | None = None
    sigma: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def is_fitted(self) -> bool:
        """Whether coefficients and covariance are set."""
        return self.coefs is not None and self.sigma is not None

    def fit(self, pattern_data: PatternData) -> "VARNoise":
        """
        Fit the starting VAR by least squares on the trial data, ignoring the signal.

        All trial samples (after the history) enter, with their first lags taken from the
        history. The order is the one of the model (or the default) and is not re-chosen.

        Parameters
        ----------
        pattern_data : PatternData
            Data with a pre-trial history (``series``) of at least ``order`` samples.

        Returns
        -------
        VARNoise
            The fitted noise model (``self``).

        Raises
        ------
        ValueError
            If the data hold no series or a history shorter than the order.
        """
        order = default_order(pattern_data.sfreq) if self.order is None else int(self.order)
        _check_history(pattern_data, order)
        starts, ends = pattern_data.series_bounds()
        moments, n_samples = lag_moments(pattern_data.series, starts, ends,
                                         pattern_data.history, order)
        self.order = order
        self.coefs, self.sigma = least_squares_var(moments, n_samples,
                                                   pattern_data.series.shape[1])
        self.info = {"n_samples": n_samples, "start": "least squares on the trial data"}
        return self

    def whitened_template(self, template: np.ndarray) -> np.ndarray:
        """
        Return the whitened template ``D_l = Sigma^-1/2 (b_l I - sum_k b_(l-k) A_k)``.

        The template is first scaled to unit norm (``b``), so the topographies are in units of
        the data.

        Parameters
        ----------
        template : np.ndarray
            1D array, the event pattern on the sample grid.

        Returns
        -------
        np.ndarray
            3D array (len(template) + order, n_comp, n_comp).
        """
        self._check_fitted()
        b = np.asarray(template, dtype=np.float64) / np.linalg.norm(template)
        width, n_comp = len(b), self.sigma.shape[0]
        sigma_isqrt = inverse_sqrt(self.sigma)
        padded = np.r_[b, np.zeros(self.order)]
        whitened = np.zeros((width + self.order, n_comp, n_comp))
        for lag in range(width + self.order):
            filt = padded[lag] * np.eye(n_comp)
            for k in range(1, self.order + 1):
                if 0 <= lag - k < width:
                    filt = filt - b[lag - k] * self.coefs[k - 1]
            whitened[lag] = sigma_isqrt @ filt
        return whitened

    def cross_terms(self, template: np.ndarray) -> np.ndarray:
        """
        Return the overlap matrices of two whitened events (see ``hmp.overlap.cross_terms``).

        The result is cached until the coefficients change.

        Parameters
        ----------
        template : np.ndarray
            1D array, the event pattern on the sample grid.

        Returns
        -------
        np.ndarray
            4D array (len_event + 1, len_event, n_comp, n_comp).
        """
        key = (np.asarray(template, float).tobytes(), self.coefs.tobytes(), self.sigma.tobytes())
        if self._cache.get("key") != key:
            self._cache["key"] = key
            self._cache["cross"] = cross_terms(self.whitened_template(template))
        return self._cache["cross"]

    def innovations(self, series: np.ndarray, history: int) -> np.ndarray:
        """
        Return the whitened data ``e(t) = Sigma^-1/2 (y(t) - sum_k A_k y(t-k))`` of one trial.

        Parameters
        ----------
        series : np.ndarray
            2D array (history + n_trial_samples, n_comp), one trial with its history.
        history : int
            Number of history samples at the start, at least ``order``.

        Returns
        -------
        np.ndarray
            2D array (n_trial_samples, n_comp), one row per trial sample.
        """
        self._check_fitted()
        y = np.asarray(series, dtype=np.float64)
        resid = y[history:].copy()
        for k in range(1, self.order + 1):
            resid -= y[history - k : len(y) - k] @ self.coefs[k - 1].T
        return resid @ inverse_sqrt(self.sigma).T

    def log_p0(self, pattern_data: PatternData) -> np.ndarray:
        """
        Return the noise-only log-likelihood of each trial, given its history.

        ``log p0 = -0.5 sum_t ||e(t)||^2 - T/2 log det(2 pi Sigma)``, the conditional Gaussian
        log-likelihood of the trial samples if there were no events. The full log-likelihood of
        a trial is this value plus hmp's log-likelihood of the whitened evidence.

        Parameters
        ----------
        pattern_data : PatternData
            Data with a pre-trial history of at least ``order`` samples.

        Returns
        -------
        np.ndarray
            1D array, one value per trial.
        """
        self._check_fitted()
        _check_history(pattern_data, self.order)
        starts, ends = pattern_data.series_bounds()
        n_comp = self.sigma.shape[0]
        logdet = np.linalg.slogdet(self.sigma)[1] + n_comp * np.log(2 * np.pi)
        out = np.zeros(len(starts))
        for trial, (start, end) in enumerate(zip(starts, ends)):
            e = self.innovations(pattern_data.series[start : end + 1], pattern_data.history)
            out[trial] = -0.5 * np.sum(e**2) - 0.5 * len(e) * logdet
        return out

    def whiten(self, pattern_data: PatternData) -> PatternData:
        """
        Return a copy of the data with the whitened evidence in place of the cross-correlation.

        In the copy, ``cross_corr[t]`` holds ``h(t) = sum_l D_l' e(t + l)`` for every possible
        event position, ``observed[t]`` the number of whitened-template samples inside the
        trial (``min(len(template) + order, T - t)``), and ``self_terms[a]`` the cumulative sums
        ``sum_(l < a) D_l' D_l``, so that ``E(t) = self_terms[observed[t]]``. ``EventModel``
        then uses ``omega' h - 0.5 omega' E omega`` as the evidence of an event, and the exact
        topography update ``omega = (sum gamma E)^-1 sum gamma h``.

        Parameters
        ----------
        pattern_data : PatternData
            Data with a pre-trial history of at least ``order`` samples.

        Returns
        -------
        PatternData
            Whitened copy that also keeps the original series and a reference to this model.
        """
        self._check_fitted()
        _check_history(pattern_data, self.order)
        whitened = self.whitened_template(pattern_data.template)
        len_event, n_comp = whitened.shape[0], whitened.shape[1]
        starts, ends = pattern_data.series_bounds()
        evidence = np.zeros((int(pattern_data.durations.values.sum()), n_comp))
        observed = np.zeros(len(evidence), dtype=np.int64)
        for trial, (start, end) in enumerate(zip(starts, ends)):
            e = self.innovations(pattern_data.series[start : end + 1], pattern_data.history)
            n_pos = int(pattern_data.durations.values[trial])
            padded = np.vstack([e, np.zeros((len_event - 1, n_comp))])
            h = np.zeros((n_pos, n_comp))
            for lag in range(len_event):
                h += padded[lag : lag + n_pos] @ whitened[lag]
            rows = slice(pattern_data.starts[trial], pattern_data.ends[trial] + 1)
            evidence[rows] = h
            observed[rows] = np.minimum(len_event, len(e) - np.arange(n_pos))
        dtd = np.einsum("lcj,lck->ljk", whitened, whitened)
        self_terms = np.concatenate([np.zeros((1, n_comp, n_comp)), np.cumsum(dtd, axis=0)])
        return replace(pattern_data, cross_corr=evidence, observed=observed,
                       self_terms=self_terms, noise=self)

    def _check_fitted(self):
        if not self.is_fitted:
            raise ValueError("The noise model is not fitted yet, call VARNoise.fit first.")


def _check_history(pattern_data: PatternData, order: int):
    """Raise a clear error if the data cannot provide ``order`` samples of filter history."""
    if pattern_data.series is None:
        raise ValueError("The noise model needs the component series with a pre-trial "
                         "history. Use `history` in BaseData.crop_reject_epochs.")
    if pattern_data.history < order:
        raise ValueError(f"The VAR order ({order}) is larger than the pre-trial history "
                         f"({pattern_data.history} samples). Keep a longer history or use a "
                         "smaller order.")
