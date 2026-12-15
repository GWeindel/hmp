"""Builds the data to be used in HMP model estimation."""
from dataclasses import dataclass
from typing import Callable
from warnings import warn

import numpy as np
import xarray as xr
from numpy.typing import DTypeLike
from scipy.signal import correlate

from hmp.basedata import BaseData, _check_basedata
from hmp.patterns import HalfSine, Pattern


@dataclass
class PatternData:
    """
    A class building trial data and its associated properties to use in the estimations.

    Attributes
    ----------
    durations : xr.DataArray
        Durations of each trial with corresponding trial coordinates.
    starts : np.ndarray
        Array of start indices for each trial (usually stimulus onsets position in samples).
    ends : np.ndarray
        Array of end indices for each trial (usually response onsets position in samples)
    sfreq : float
        Sampling frequency of the data.
    pattern : np.ndarray
        Values for the pattern used for the cross-correlation.
    cross_corr : np.ndarray
        Cross-correlation values between the data and a given pattern.
    """

    durations: xr.DataArray
    starts: np.ndarray
    ends: np.ndarray
    sfreq: float
    pattern: Pattern
    template: np.ndarray
    cross_corr: np.ndarray
    history: int = 0
    """Number of pre-trial samples kept in ``series`` before the first possible event of each
    trial. Default is 0."""
    series: np.ndarray | None = None
    """The component time series of every trial, stacked over trials, or None (default). Only
    kept when a pre-trial history is requested, for a noise model. Trial ``n`` has
    ``history + durations[n] + len(template) - 1`` samples: ``history`` samples of filter
    history, then every sample that an event window can cover. An event at position ``t`` of the
    trial covers ``series[history + t : history + t + len(template)]``, so that ``cross_corr[t]``
    equals that window times ``template``. See ``series_bounds``."""
    observed: np.ndarray | None = None
    """Only for whitened data (``hmp.noise.VARNoise.whiten``), else None. For every row of
    ``cross_corr``, the number of samples of the whitened event that fall inside the trial."""
    self_terms: np.ndarray | None = None
    """Only for whitened data, else None. 3D array (len_event + 1, n_comp, n_comp) with the
    cumulative sums of ``D_l' D_l``, so that the self term of an event at a row with
    ``observed == a`` is ``self_terms[a]``."""
    noise: object | None = None
    """Only for whitened data, else None. The noise model that whitened the data."""

    @classmethod
    def from_basedata(cls,
                    base_data: xr.DataArray | BaseData,
                    pattern: Pattern | None = None,
                    dtype: DTypeLike | None = None):
        """
        Create a PatternData instance from preprocessed data and a given pattern.

        Parameters
        ----------
        base_data : BaseData or xr.DataArray
            BaseData object or xarray DataArray containing the preprocessed data.
        pattern : Pattern
            The pattern to use for cross-correlation computation. Default is
            half sine with 50 ms width.
        dtype: np.DTypeLike
            Precision, use np.float32 or np.int64. By default inherits from data.

        Returns
        -------
        PatternData
            An instance of PatternData with computed durations, cross-correlation, and metadata.
        """
        data = _check_basedata(base_data)
        if dtype is None:
            dtype = base_data.data.dtype

        if data.sfreq > 1000:
            raise NotImplementedError('Cannot use sfreq > 1000Hz')

        offset_start = int(np.rint(data.offset_start * data.sfreq))
        offset_end = int(np.rint(data.offset_end * data.sfreq))

        # Crosscorrelating data and pattern
        if pattern is None:
            pattern = HalfSine()

        # Downsample and normalize the template
        template = _adjust_template(data.sfreq, pattern)

        # Equation 1 in 2024 paper
        cross_corr, durations = cross_correlation(data.values, template,
                                       offset_start, offset_end)
        cross_corr = cross_corr.astype(dtype)

        # Component time series with pre-trial history, for a noise model
        history = int(np.rint(data.attrs.get("history", 0) * data.sfreq))
        series = None
        if history > 0:
            series = trial_series(data.values, durations, offset_start, history,
                                  len(template)).astype(dtype)

        # Formatting durations with metadata, starts and ends
        boundaries = durations.cumsum().astype(int)
        # boundaries = boundaries[np.r_[True, np.diff(boundaries) > 1]]
        starts = np.roll(boundaries, 1)
        starts[0] = 0
        ends = boundaries - 1

        # Preserves indexing:
        duplicate_coords = data.isel(component=0, sample=0).drop_vars(['component','sample'])
        durations = xr.DataArray(
            durations,
            coords=duplicate_coords.coords,
            dims=duplicate_coords.dims,
        )
        durations = durations.dropna('trial')
        durations.attrs["sfreq"] = data.sfreq
        return cls(durations=durations, starts=starts, ends=ends,
                    cross_corr=cross_corr, pattern=pattern, template=template,
                    sfreq=data.sfreq, history=history, series=series)

    def series_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the first and last row of each trial in ``series``.

        Returns
        -------
        tuple of np.ndarray
            Start and end indices (inclusive) of each trial in ``series``.

        Raises
        ------
        ValueError
            If the object holds no series (no pre-trial history was kept).
        """
        if self.series is None:
            raise ValueError("No series stored. Keep a pre-trial history with the `history` "
                             "argument of BaseData.crop_reject_epochs.")
        lengths = self.history + self.durations.values.astype(int) + len(self.template) - 1
        ends = np.cumsum(lengths) - 1
        return ends - lengths + 1, ends


    def select_coord(self,
                    value: object,
                    variable: str,
                    method: Callable[[xr.DataArray, object], xr.DataArray] = np.equal,
                    copy: bool = True
                   ):
        """Select a subset from patterndata using the specified coordinate(s).

        The function selects trials where `method(data[variable], value)` is True.
        You can either use functions returning booleans or a custom function
        using lambda, e.g. `method=lambda x, v: ~x.isin(v)`

        Parameters
        ----------
        value : str | num
            Value to test with method().
        variable : str
            coordinate present in data that is used for condition selection
        method : callable
            You can use callable resulting in a boolean,
            e.g. 'np.equal', `np.greater` or lambda s, v: s.str.contains(v)
            Method also allows for 'contains' that selects trial in which value
            appears in variable (e.g. 'comp' in 'incompatible' and 'compatible')
        copy : bool
            Whether to return a copy (True, Default) or overwrite the current object (False)

        Returns
        -------
        data : PatternData
            Subset of the provided PatternData object.
        """
        indices = np.where(method(self.durations[variable], value).values)[0]
        selected = select_indices(indices, self)
        if not copy:
            self.durations = selected.durations
            self.starts = selected.starts
            self.ends = selected.ends
            self.cross_corr = selected.cross_corr
            self.series = selected.series
            self.observed = selected.observed
            return self
        return selected

def _adjust_template(sfreq, pattern):
    template = pattern.template
    tstep = int(np.rint(1000/sfreq))
    if isinstance(pattern, HalfSine):
        # Ensure closest symmetry
        offset = ((pattern.width - 1) // 2) % tstep
    else:
        # ideal in most other cases?
        offset = tstep // 2
    template = template[offset::tstep]
    template = template / np.sum(template**2)
    if len(template) < 3:
        raise ValueError("Cannot use pattern with only two data points")
    return template

def trial_series(
        data: np.ndarray,
        durations: np.ndarray,
        offset_start: int,
        history: int,
        width: int,
    ) -> np.ndarray:
    """Cut the component series of each trial, with its pre-trial history.

    The cross-correlation in ``cross_correlation`` centers the template on each trial sample
    (scipy's "same" mode), so the window of an event at trial position ``t`` starts
    ``width // 2`` samples before ``t``. For trial ``n`` this function keeps the ``history``
    samples before the window of the first position, and every sample that a window can
    cover, ``history + durations[n] + width - 1`` samples in total.

    Parameters
    ----------
    data : np.ndarray
        3D array (n_samples, n_components, n_trials), nan outside the kept part of each epoch.
    durations : np.ndarray
        Number of possible event positions of each trial (as from ``cross_correlation``).
    offset_start : int
        Number of kept samples before time 0 (history plus padding).
    history : int
        Number of history samples to keep.
    width : int
        Number of samples of the template.

    Returns
    -------
    np.ndarray
        2D array (sum of the trial lengths, n_components), the trials stacked in order.

    Raises
    ------
    ValueError
        If an epoch does not hold enough samples before or after the trial.
    """
    half = width // 2
    first = offset_start - half - history  # index of the first history sample
    if first < 0:
        raise ValueError(
            f"Not enough samples before the trials for a history of {history} samples. Use "
            f"offsets[0] of at least {half} samples (half the template) in "
            "BaseData.crop_reject_epochs, the history is kept in front of it."
        )
    series = []
    for trial in range(data.shape[2]):
        mask = ~np.isnan(data[:, 0, trial])
        dur = int(durations[trial])
        if not mask.any() or dur == 0:
            continue
        kept = data[mask, :, trial]
        stop = first + history + dur + width - 1
        if stop > len(kept):
            raise ValueError(
                f"Not enough samples after a trial: the template needs {width - 1 - half} "
                "samples after the response. Increase offsets[1] in "
                "BaseData.crop_reject_epochs."
            )
        series.append(kept[first:stop])
    return np.vstack(series)

def cross_correlation(
        data: np.ndarray,
        template: np.ndarray,
        offset_start: int,
        offset_end: int
    ) -> tuple[np.ndarray, np.ndarray]:
    """Compute the cross-correlation between the data and a given pattern.

    This function calculates the correlation of each sample and the next
    x samples (depending on sampling frequency and event size) with a given pattern.
    It uses the "same" mode of the scipy.signal.correlate function which is OK if
    baseline + offset end, if not it's not the worst strategy assuming centered signal

    Parameters
    ----------
    data : np.ndarray
        2D ndarray with shape (n_samples, n_components).
    template : np.ndarray
        1D array representing the pattern to correlate with.
    offset_start: int
        Samples before duration start in the data, used to pad before crosscorrelation
    offset_end: int
        Samples after duration end in the data, used to pad before crosscorrelation

    Returns
    -------
    crossc: np.ndarray
        A 2D ndarray with shape (n_samples * n_trials, n_components) where each cell
        contains the correlation value of the component time serie with the given pattern.
    """
    n_samples, n_dims, n_trials = data.shape
    durations = np.zeros(n_trials, int)
    crossc = np.zeros([n_samples*n_trials, n_dims])*np.nan

    # the window of position t starts width // 2 samples before t (scipy "same" mode), so the
    # trial needs width // 2 samples before it and (width - 1) // 2 after it
    min_start, min_end = len(template) // 2, (len(template) - 1) // 2
    if offset_start < min_start or offset_end < min_end:
        warn("Data was not padded, distortion in the crosscorrelation at the edge of the trials "
             "is likely. Use the offsets argument in basedata with offsets of at least "
             f"{min_start} samples before and {min_end} samples after the trials given "
             "sampling frequency")

    for trial in range(n_trials):
        # Identify nan (samples outside of duration)
        mask = ~np.isnan(data[:, 0, trial])
        # Check for empty trials
        if sum(mask)>0:
            trial_data = np.zeros((sum(mask),n_dims))
            for dim in range(n_dims):
                # Cross correlation uses same mode, open to discussion see docstrings
                trial_data[:, dim] = correlate(
                    data[mask, dim, trial],
                    template,
                    mode="same",
                    method="direct",#Expect short template, no FFT
                )

            # Remove offsets used for crosscorrelation
            trial_data[:offset_start, :] = np.nan
            if offset_end > 0:
                trial_data[-offset_end:, :] = np.nan
            trial_data = trial_data[~np.isnan(trial_data[:,0]), :]
            # compute sequence durations based on number of samples
            t_position = sum(durations[:trial])
            t_duration = len(trial_data)
            crossc[t_position:t_position+t_duration] = trial_data
            durations[trial] = t_duration

    crossc = crossc[~np.isnan(crossc[:,0])]
    return crossc, durations

def select_indices(
        indices: np.ndarray,
        pattern_data: PatternData,
    ) -> PatternData:
    """Select a subset of trials from a PatternData object using trial indices.

    This function subsets the trial metadata and reconstructs the corresponding
    cross-correlation matrix so that sample indices remain contiguous after
    selection. Start and end sample positions are recomputed based on the
    durations of the retained trials.

    Parameters
    ----------
    indices : np.ndarray
        Integer indices of the trials to retain.
    pattern_data : PatternData
        PatternData object from which trials are selected.

    Returns
    -------
    PatternData
        A new PatternData object containing only the selected trials, with
        updated durations, starts, ends, and cross-correlation values.
    """
    trials = pattern_data.durations.trial
    named_idx = trials[indices]
    new_dur_sel = pattern_data.durations.sel(trial = named_idx)
    ends = np.cumsum(new_dur_sel.values)
    starts = np.roll(ends, 1)
    starts[0] = 0
    ends -= 1
    selected_cross_corr = np.vstack(
        [pattern_data.cross_corr[pattern_data.starts[i]:pattern_data.ends[i]+1, :] for i in indices]
    )
    selected_observed = None
    if pattern_data.observed is not None:
        selected_observed = np.concatenate(
            [pattern_data.observed[pattern_data.starts[i]:pattern_data.ends[i]+1] for i in indices]
        )
    selected_series = None
    if pattern_data.series is not None:
        s_starts, s_ends = pattern_data.series_bounds()
        selected_series = np.vstack(
            [pattern_data.series[s_starts[i]:s_ends[i] + 1, :] for i in indices]
        )
    selected_pattern_data = PatternData(new_dur_sel,
                                             starts = starts,
                                             ends = ends,
                                             sfreq = pattern_data.sfreq,
                                             pattern = pattern_data.pattern,
                                             template = pattern_data.template,
                                             cross_corr = selected_cross_corr,
                                             history = pattern_data.history,
                                             series = selected_series,
                                             observed = selected_observed,
                                             self_terms = pattern_data.self_terms,
                                             noise = pattern_data.noise)
    return selected_pattern_data
