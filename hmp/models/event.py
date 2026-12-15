"""Definition of ``EventModel`` class.

The ``EventModel`` class is the base model for estimating
hidden multivariate pattern models.
"""

import multiprocessing as mp
from copy import deepcopy
from itertools import product
from typing import Any
from warnings import warn

import numpy as np
import xarray as xr

from hmp.basedata import BaseData
from hmp.distributions import (
    Gamma,
    check_location_mode,
    check_scale_update,
    renormalize_pmf,
    scale_for_histogram,
    scale_for_mean,
)
from hmp.estimators.base import BaseEstimator
from hmp.estimators.em import EMEstimator, worker_estim_probs
from hmp.models.base import BaseModel
from hmp.noise import (
    VARNoise,
    expected_moments,
    least_squares_var,
    project_covariance,
    sigma_floor,
    template_tables,
)
from hmp.overlap import (
    STATE_LIMIT,
    STATE_WARNING,
    count_states,
    forward_backward,
    max_pair_order,
    overlap_tables,
    sample_event_times,
)
from hmp.patterndata import PatternData, select_indices
from hmp.patterns import Pattern


class EventModel(BaseModel):
    """
    A model for estimating HMP events.

    Parameters
    ----------
    n_events : int
        The number of HMP events to estimate.
    pattern :
        The pattern and properties to use for cross-correlation. Default is
        half sine with 50 ms width.
    location : int | np.ndarray, optional
        How many milliseconds should be censored in the EM() step of model fitting.
        Default is width of the pattern template, which by defaul is 50 ms.
        Shorter values than the width of a pattern allow overlap of neighboring events
        but might result in the same event being duplicated in several events.
        Larger values will prevent duplication at the risk of missing neighboring events.
        If array, should be length n_events+1, setting location for each event.
    fixed_time_pars : list, optional
        List of time parameters to fix during estimation.
        If None, all time parameters are estimated.
    fixed_channel_pars : list, optional
        List of channel parameters to fix during estimation.
        If None, all channel parameters are estimated.
    grouping_dict : dict, optional
        Dictionary defining groups for grouping modeling. Keys are group names,
        and values are lists of groups. If grouping_dict is provided, a channel_map
        and/or a time_map is also required, and vice versa.
        If one group, use a dict with the name in the metadata and a list of the
        levels in the same order as the rows of the maps. E.g., {'cue': ['SP', 'AC']}
        If multiple gropus need to be crossed, specify them as separate entries in
        the dictionary. E.g., {'cue': ['SP', 'AC',], 'resp': ['left', 'right']}.
        These are crossed by repeating the first condition as many times as there are
        levels in the second condition. E.g., SP-left, SP-right, AC-left, AC-right.
        Default is {}.
    channel_map : ndarray, optional
        2D ndarray (n_groups * n_events) indicating which channel contributions
        are shared between groups. Default is None.
    time_map : ndarray, optional
        2D ndarray (n_groups * n_stages) indicating which time parameters are
        shared between groups. Default is None.
    tolerance : float, optional
        Convergence tolerance for the expectation maximization algorithm. Default is 1e-4.
    max_iteration : int, optional
        Maximum number of iterations for the expectation maximization algorithm. Default is 1e3.
    min_iteration : int, optional
        Minimum number of iterations for the expectation maximization algorithm. Default is 1.
    starting_points : int, optional
        Number of random starting points to use for initialization. Default is 1.
    max_duration : float, optional
        Maximum mean distance between events, used when generating random starting points.
        Default is None.
    distribution : str
        Probability distribution for the by-trial onset of stages can be
        one of 'gamma','lognormal','wald', or 'weibull'
    location_mode : str, optional
        How the location (the minimum duration of a stage) enters the stage-duration pmf.
        ``"truncate"`` (default, unchanged from earlier versions) sets the probability of
        durations shorter than the location to zero and keeps the other probabilities as they
        are. The pmf of a stage with a location then sums to less than 1.
        ``"renormalize"`` also sets these probabilities to zero and then rescales the pmf so that
        it sums to 1. Use it when the log-likelihood is compared between models with different
        numbers of events (for example in leave-one-out cross-validation). The truncated pmf
        adds ``log(1 - c)`` to the log-likelihood for every stage with a location in every
        trial, with ``c`` the probability mass below the location. This penalty grows with
        the number of events and with shorter stages, so it favors models with fewer events.
        Only stages with a location above zero are affected (by default all stages except the
        first and the last). The cost is the same as for ``"truncate"``.
    scale_update : str, optional
        How the M step updates the stage scales. ``"mean"`` (default, unchanged from earlier
        versions) converts the expected mean duration of each stage to a scale with
        ``distribution.mean_to_scale``. That is the maximizer for a continuous distribution
        without a location, but not for the discretized pmf that the model uses, so the
        log-likelihood can drop during EM (issue #336). ``"exact"`` chooses the scale that
        maximizes the expected log-likelihood of the pmf that is actually used (with its
        discretization, location and ``location_mode``). For the gamma distribution this is
        moment matching: the scale at which the mean of the pmf equals the expected mean
        duration, found with a 1-D root finder. For the other families it is a 1-D numerical
        maximization of the expected log-pmf over the full stage-duration histogram from the
        E step, which costs one correlation per stage and trial in the E step. With
        ``"exact"`` every EM step can only increase the log-likelihood, so a tight
        ``tolerance`` is safe. The default starting topographies are then stored in float64
        instead of float32, because float32 rounding alone can lower the log-likelihood near
        convergence.
    noise : hmp.noise.VARNoise, optional
        Noise model (a VAR of fixed order across components, see ``hmp.noise``). If given, the
        data are whitened with it, the evidence of each event and the overlap of whitened
        events enter the likelihood exactly, and the noise model is updated from the trials
        (``noise_rounds``). The data need a pre-trial history of at least the VAR order (see
        ``history`` in ``BaseData.crop_reject_epochs``). If the noise model is not fitted yet,
        its starting values come from least squares on the trial data. A fit then costs about
        ``noise_rounds + 1`` times a fit with a fixed noise model, and each E step more than
        in current hmp (see ``hmp.overlap`` for the number of states). Default is None
        (white noise, as in earlier versions).
    noise_rounds : int, optional
        Number of noise updates after the first EM fit. Each round computes the expected
        second moments of the residual from the event posteriors and pair counts, takes the
        exact least-squares VAR (same order), and refits the event parameters with EM. Each
        round is an exact maximization step, so the full log-likelihood cannot drop. A drop
        larger than round-off is counted in ``noise_log["n_assert_fired"]`` (expected 0).
        If round-off makes the innovation covariance singular, its eigenvalues below a fixed
        floor (``hmp.noise.sigma_floor`` of the starting covariance) are raised to the floor,
        and the number raised per round is in ``noise_log["n_sigma_raised"]``. Use 0 to keep
        the noise model fixed (for example one fitted on the pre-trial history with
        ``VARNoise.fit(source="history")``). Default is 3.

        What the fit reports with noise rounds: ``noise_log["F"]`` holds the full
        log-likelihood after the first EM fit and after every round, and
        ``noise_log["em_iterations"]`` the number of EM iterations of each of these fits. The
        attributes ``traces``, ``estimation_result.n_iterations`` and
        ``estimation_result.converged`` describe only the last EM refit. With several
        ``starting_points``, the best start is chosen on the likelihood of the first EM fit
        (under the starting noise model), and only that start gets the noise rounds, so
        ``estimation_result.diagnostics["lkhs"]`` then holds only the last refit.
    """

    # test hook: keep only overlap pairs up to this many events apart (None = all, the exact model)
    _max_pair_order = None

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        n_events: int,
        pattern: Pattern = None,
        location: float | np.ndarray = None,
        fixed_time_pars: list = [],
        fixed_channel_pars: list = [],
        channel_map: np.ndarray = None,
        time_map: np.ndarray = None,
        grouping_dict: dict = {},
        tolerance: float = 1e-4,
        max_iteration: int = 1e3,
        min_iteration: int = 1,
        starting_points: int = 1,
        max_duration: float = None,
        distribution: Any = None,
        location_mode: str = "truncate",
        scale_update: str = "mean",
        noise: Any = None,
        noise_rounds: int = 3,
    ):
        assert np.issubdtype(type(n_events), np.integer), (
            f"An integer for the number of expected transition events"
            f" is expected, got {type(n_events).__name__} instead"
        )
        if grouping_dict != {} or channel_map is not None or time_map is not None:
            assert isinstance(grouping_dict, dict), "groups have to be specified as a dictionary"
            assert grouping_dict != {}, (
                "If time_map or channel_map is provided,a grouping_dict is required."
            )
            assert channel_map is not None or time_map is not None, (
                "If grouping_dict is provided, time_map or channel_map is required."
            )
            assert n_events == (time_map.shape[-1] - 1) or n_events == channel_map.shape[-1], (
                "n_events, time_map and channel_map must indicate same number of max events"
            )

            # already add group names
            group_names = []
            group_mods = []
            for group, mod in grouping_dict.items():
                group_names.append(group)
                group_mods.append(mod)
            group_mods = list(product(*group_mods))
            group_mods = np.array(group_mods, dtype=object)
            self.group_labels = (str(group_names), group_mods)
        else:
            self.group_labels = ("group all", np.array([[""]], dtype=object))

        super().__init__(pattern, distribution)
        self.n_events = n_events
        self._set_locations(location)
        self.n_dims = None
        self.fixed_time_pars = fixed_time_pars
        self.fixed_channel_pars = fixed_channel_pars
        self.tolerance = tolerance
        self.max_iteration = max_iteration
        self.min_iteration = min_iteration
        self.starting_points = starting_points
        self.max_duration = max_duration
        self.grouping_dict = grouping_dict
        self.time_map = np.zeros((1, self.n_events + 1)) if time_map is None else time_map
        self.channel_map = np.zeros((1, self.n_events)) if channel_map is None else channel_map
        self.location_mode = check_location_mode(location_mode)
        self.scale_update = check_scale_update(scale_update)
        # counts of the topography update of the overlap model: "joint", "sweep", "kept"
        self.overlap_diagnostics = {}
        self.noise = deepcopy(noise)
        self.noise_rounds = int(noise_rounds)
        self.noise_log = {}

    def _set_locations(self, location):
        """Set minimum distance between successive events."""
        # array, must be array of length n_events + 1
        if location is not None and isinstance(location, np.ndarray) and len(location) > 0:
            assert len(location) == self.n_events + 1, (
                "If location is np:array, should have length n_events + 1."
            )
            self.locations = location
        else:
            self.locations = np.zeros(self.n_events + 1, dtype=int)
            if self.n_events > 1:
                self.locations[1:-1] = self.pattern.width if location is None else location

        if self.n_events > 1 and any(self.locations[1:-1] < np.round(self.pattern.width)):
            warn(
                "For n_event > 1, locations must be greater or equal than pattern.width"
            f" but received locations ({self.locations}) is smaller than ({self.pattern.width})."
            )

    def _format_parameters(  # noqa: PLR0912, PLR0915
        self, channel_pars, time_pars, groups, n_groups, durations, sfreq
    ):

        # Formatting parameters
        if isinstance(time_pars, (xr.DataArray, xr.Dataset)):
            time_pars = time_pars.dropna(dim="stage").values
        elif isinstance(time_pars, np.ndarray):
            time_pars = time_pars.copy()
        if isinstance(channel_pars, (xr.DataArray, xr.Dataset)):
            channel_pars = channel_pars.dropna(dim="event").values
        elif isinstance(channel_pars, np.ndarray):
            channel_pars = channel_pars.copy()

        if time_pars is None:
            # If no time parameters starting points are provided generate standard ones
            # Or random ones if starting_points > 1
            time_pars = (
                np.zeros((n_groups, self.n_events + 1, 2)) * np.nan
            )  # by default nan for missing stages
            for cur_group in range(n_groups):
                time_group = np.where(self.time_map[cur_group, :] >= 0)[0]
                n_stage_group = len(time_group)
                # by default starting point is to split the average duration in equal bins
                time_pars[cur_group, time_group, :] = np.tile(
                    [
                        self.distribution.shape,
                        self.distribution.mean_to_scale(
                            np.mean(durations.values[groups == cur_group]) / (n_stage_group)
                        ),
                    ],
                    (n_stage_group, 1),
                )

            initial_p = time_pars
            time_pars = [initial_p]

            # deal with multiple random starting pionts
            if self.starting_points > 1:
                if self.max_duration is None:
                    self.max_duration = durations.mean()
                for _ in np.arange(self.starting_points):
                    proposal_p = (
                        np.zeros((n_groups, self.n_events + 1, 2)) * np.nan
                    )  # by default nan for missing stages
                    for cur_group in range(n_groups):
                        time_group = np.where(self.time_map[cur_group, :] >= 0)[0]
                        n_stage_group = len(time_group)
                        proposal_p[cur_group, time_group, :] = self.gen_random_stages(
                            n_stage_group - 1, sfreq
                        )
                        proposal_p[cur_group, self.fixed_time_pars, :] = initial_p[
                            0, self.fixed_time_pars
                        ]
                    time_pars.append(proposal_p)
                time_pars = np.array(time_pars)

        elif time_pars.ndim < 4:
            # if 3 dims, and first dim is empty, might be groups
            # or starting points. Add groups to make sure and wrap
            # again for starting points.
            time_pars = np.squeeze(time_pars)
            if time_pars.ndim == 2:
                time_pars = np.array([np.tile(time_pars, (n_groups, 1, 1))])
            else:
                time_pars = np.array([time_pars])

            # set params missing stages to nan to make it obvious in the results
            if (self.time_map < 0).any():
                for c in range(n_groups):
                    time_pars[0, c, np.where(self.time_map[c, :] < 0)[0], :] = np.nan

        if channel_pars is None:
            # By defaults c_pars are initiated to 0
            # float64 with the exact update: float32 rounding of the topographies alone
            # can lower the log-likelihood by about 1e-7 (relative) near convergence
            dtype = np.float64 if self.scale_update == "exact" else np.float32
            channel_pars = np.zeros((n_groups, self.n_events, self.n_dims), dtype=dtype)

        if channel_pars.ndim < 4:
            if channel_pars.ndim == 2:
                channel_pars = np.tile(channel_pars, (n_groups, 1, 1))

            if (self.channel_map < 0).any():  # set missing c_pars to nan
                for cur_group in range(n_groups):
                    channel_pars[cur_group, np.where(self.channel_map[cur_group, :] < 0)[0], :] = (
                        np.nan
                    )

            initial_m = channel_pars
            channel_pars = np.tile(initial_m, (self.starting_points, 1, 1, 1))

        return channel_pars, time_pars

    def fit(  # noqa: PLR0913, PLR0917
        self,
        data: BaseData | PatternData,
        channel_pars: np.ndarray = None,
        time_pars: np.ndarray = None,
        verbose: bool = True,
        cpus: int = 1,
        estimator: BaseEstimator = None,
    ):
        """
        Fit HMP for a single n_events model.

        Parameters
        ----------
        data : Data to fit the model on. One of two options:
            1. data from BasePreprocessor or xr.DataArray containing preprocessed data.
            2. PatternData object.
            In case of option 1, data is cross-correlated with the pattern in self.pattern.
        channel_pars : ndarray, optional
            3D ndarray (n_groups * n_events * n_channels) or
            4D (starting_points * n_groups * n_events * n_channels)
            initial conditions for event channel contributions. Default is None.
        time_pars : ndarray, optional
            3D ndarray (n_groups * n_stages * 2) or 4D (starting_points * n_groups * n_stages * 2)
            initial conditions for time distribution parameters. Default is None.
        verbose : bool, optional
            If True, displays output useful for debugging. Default is True.
        cpus : int, optional
            Number of cores to use in multiprocessing functions. Default is 1.
        estimator : BaseEstimator, optional
            Estimation method used to optimize the parameters. Defaults to
            :class:`~hmp.estimators.em.EMEstimator` built from the tolerance and
            iteration limits given to the model.

        Returns
        -------
        EstimationResult
            The full result of the estimation, also stored on the model as
            ``estimation_result``. Fitted parameters remain available through
            the usual attributes, so callers may ignore this return value.
        """
        pattern_data = self._instantiate_data_pattern(data)
        if self.noise is not None:
            if not self.noise.is_fitted:
                self.noise.fit(pattern_data)
            pattern_data = self.noise.whiten(pattern_data)
        self.n_dims = pattern_data.cross_corr.shape[1]
        self._check_whitened_overlap(pattern_data, verbose)
        self.overlap_diagnostics = {}
        n_groups, groups, self.group_labels = self.group_constructor(
            pattern_data.durations, verbose
        )

        channel_pars, time_pars = self._format_parameters(
            channel_pars, time_pars, groups, n_groups, pattern_data.durations, pattern_data.sfreq
        )

        if verbose:
            if time_pars is None:
                print(
                    f"Estimating {self.n_events} events model with {self.starting_points} "
                    "starting point(s)"
                )
            else:
                print(f"Estimating {self.n_events} events model")

        if estimator is None:
            estimator = EMEstimator(
                tolerance=self.tolerance,
                max_iteration=self.max_iteration,
                min_iteration=self.min_iteration,
            )

        result = estimator.fit(self, pattern_data, channel_pars, time_pars, groups, cpus)
        if self.noise is not None and self.noise_rounds > 0:
            result = self._update_noise(pattern_data, result, groups, estimator, cpus)

        self._fitted = True
        self.estimation_result = result
        self.lkhs = result.likelihood
        self.channel_pars = result.channel_pars
        self.time_pars = result.time_pars
        # Iteration traces are specific to iterative estimators; a sampler has none.
        self.traces = result.diagnostics.get("traces")
        self.traces_group = result.diagnostics.get("traces_group")
        self.time_pars_dev = result.diagnostics.get("time_pars_dev")
        self.group = groups
        return result

    def transform(self, data: Any, cpus: int = 1) -> tuple[np.ndarray, xr.DataArray]:
        """
        Transform the trial data using the fitted model.

        Parameters
        ----------
        data : Data to fit the model on. One of two options:
            1. data from BasePreprocessor or xr.DataArray containing preprocessed data.
            2. PatternData object.
            In case of option 1, data is cross-correlated with the pattern in self.pattern.
        cpus : int, nr of cpus to use

        Returns
        -------
        likelihoods : list
            List of log-likelihoods for each submodel (number of events). Without a noise model
            this is hmp's log-likelihood ratio against noise only. With a noise model it is the
            full log-likelihood F (the ratio plus the noise-only part ``log p0``), because the
            noise-only part then depends on the fitted noise model and has to be included when
            models or leave-one-out folds with different noise models are compared.
        xr_eventprobs : xr.DataArray
            Concatenated event probability arrays for all submodels, indexed by number of events.
        """
        pattern_data = self._instantiate_data_pattern(data)
        noise_only = 0.0
        if self.noise is not None:
            pattern_data = self.noise.whiten(pattern_data)
            noise_only = float(self.noise.log_p0(pattern_data).sum())

        _, groups, _ = self.group_constructor(pattern_data.durations)
        likelihoods, xreventprobs = self._estim_probs_groups(
            pattern_data, self.channel_pars, self.time_pars, groups, cpus=cpus
        )

        return [likelihoods.sum() + noise_only], xreventprobs

    def event_probabilities(
        self,
        pattern_data: PatternData,
        channel_pars: np.ndarray,
        time_pars: np.ndarray,
        groups: np.ndarray = None,
        cpus: int = 1,
        pool: mp.Pool = None,
    ) -> xr.DataArray:
        """
        Event probabilities for an arbitrary set of parameters.

        Unlike :meth:`transform`, this does not require the model to be fitted and does
        not read the fitted parameters, so it can be evaluated at any point in parameter
        space. Sampling-based estimators use it to obtain the by-trial event
        probabilities implied by each posterior draw.

        Parameters
        ----------
        pattern_data : PatternData
            Preprocessed data cross-correlated with the pattern of the model.
        channel_pars : np.ndarray
            3D ndarray (n_groups * n_events * n_channels) of channel contributions.
        time_pars : np.ndarray
            3D ndarray (n_groups * n_stages * 2) of time distribution parameters.
        groups : np.ndarray, optional
            Array indicating the groups for grouping modeling. Default is None, in which
            case groups are derived from the durations.
        cpus : int, optional
            Number of cores to use in multiprocessing functions. Default is 1.
        pool : mp.Pool, optional
            Multiprocessing pool to use for parallelization. Default is None.

        Returns
        -------
        xr.DataArray
            Probabilities with dimensions ("trial", "sample", "event"). The summed,
            per-group and per-trial log-likelihoods are attached as the ``likelihood``,
            ``group_lkh`` and ``trial_lkh`` attributes.
        """
        if groups is None:
            _, groups, _ = self.group_constructor(pattern_data.durations)
        _, eventprobs = self._estim_probs_groups(
            pattern_data, channel_pars, time_pars, groups, cpus=cpus, pool=pool
        )
        return eventprobs

    def log_likelihood(  # noqa: PLR0913, PLR0917
        self,
        pattern_data: PatternData,
        channel_pars: np.ndarray,
        time_pars: np.ndarray,
        groups: np.ndarray = None,
        cpus: int = 1,
        per_trial: bool = False,
    ) -> float | np.ndarray:
        """
        Log-likelihood of the data under the given parameters.

        This is the model's contract with an estimator: everything an estimation method
        needs in order to score a set of parameters, without reaching into the model's
        internals.

        Parameters
        ----------
        pattern_data : PatternData
            Preprocessed data cross-correlated with the pattern of the model.
        channel_pars : np.ndarray
            3D ndarray (n_groups * n_events * n_channels) of channel contributions.
        time_pars : np.ndarray
            3D ndarray (n_groups * n_stages * 2) of time distribution parameters.
        groups : np.ndarray, optional
            Array indicating the groups for grouping modeling. Default is None, in which
            case groups are derived from the durations.
        cpus : int, optional
            Number of cores to use in multiprocessing functions. Default is 1.
        per_trial : bool, optional
            If True, return the log-likelihood of each trial rather than their sum.
            Pointwise values are required for model comparison such as LOO or WAIC,
            which is how sampling-based fits compare numbers of events.

        Returns
        -------
        float or np.ndarray
            Summed log-likelihood, or a 1D array of length n_trials if ``per_trial``.
        """
        eventprobs = self.event_probabilities(
            pattern_data, channel_pars, time_pars, groups, cpus=cpus
        )
        return eventprobs.trial_lkh if per_trial else eventprobs.likelihood

    @property
    def xrtraces(self):
        """
        Returns the traces of the log-likelihood for each EM iteration as an xarray DataArray.

        Returns
        -------
        xr.DataArray
            An xarray DataArray with dimensions ("em_iteration", "group") containing
            the log-likelihood traces.
        """
        self._check_fitted("get traces")
        return xr.DataArray(
            self.traces_group,
            dims=("em_iteration", "group"),
            name="traces",
            coords={
                "em_iteration": range(self.traces_group.shape[0]),
                "group": range(self.traces_group.shape[1]),
            },
        )

    @property
    def xrlikelihoods(self):
        """
        Returns the log-likelihoods as an xarray DataArray.

        Returns
        -------
        xr.DataArray
            An xarray DataArray containing the log-likelihood values.
        """
        self._check_fitted("get likelihoods")
        return xr.DataArray(self.lkhs, name="loglikelihood")

    @property
    def xrtime_pars_dev(self):
        """
        Returns the time parameter for each EM iteration as an xarray DataArray.

        Returns
        -------
        xr.DataArray
            An xarray DataArray with dimensions ("em_iteration", "group", "stage", "time_pars")
            containing the time parameter deviations.
        """
        self._check_fitted("get dev time pars")
        return xr.DataArray(
            self.time_pars_dev,
            dims=("em_iteration", "group", "stage", "time_pars"),
            name="time_pars_dev",
            coords=[
                range(self.time_pars_dev.shape[0]),
                range(self.time_pars_dev.shape[1]),
                range(self.n_events + 1),
                ["shape", "scale"],
            ],
        )

    @property
    def xrtime_pars(self):
        """
        Returns the time parameters as an xarray DataArray.

        Returns
        -------
        xr.DataArray
            An xarray DataArray with dimensions ("group", "stage", "parameter") containing the time
            parameters.
        """
        self._check_fitted("get xrtime_pars")
        return xr.DataArray(
            self.time_pars,
            dims=("group", "stage", "parameter"),
            name="time_pars",
            coords={
                "group": range(self.time_pars.shape[0]),
                "stage": range(self.n_events + 1),
                "parameter": ["shape", "scale"],
            },
        )

    @property
    def xrchannel_pars(self):
        """
        Returns the channel parameters as an xarray DataArray.

        Returns
        -------
        xr.DataArray
            An xarray DataArray with dimensions ("group", "event", "channel") containing the channel
            parameters.
        """
        self._check_fitted("get xrchannel_pars")
        return xr.DataArray(
            self.channel_pars,
            dims=("group", "event", "channel"),
            name="channel_pars",
            coords={
                "group": range(self.channel_pars.shape[0]),
                "event": range(self.n_events),
                "channel": range(self.n_dims),
            },
        )

    def get_channel_time_parameters_expectation(
        self,
        pattern_data: PatternData,
        eventprobs: np.ndarray,
        subset_epochs: list[int] = None,
        stage_hist: np.ndarray = None,
        pair_counts: np.ndarray = None,
        current_channel_pars: np.ndarray = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute the channel and time parameters using the expectation step.

        Parameters
        ----------
        pattern_data : PatternData
            Preprocessed data cross-correlated with the pattern of the model
        eventprobs : np.ndarray
            A 3D array of shape (n_trials, max_duration, n_events) containing the event
            probabilities.
        subset_epochs : list[int], optional
            A list of trial indices to consider for the computation. If None, all trials are used.
        stage_hist : np.ndarray, optional
            2D array (max_duration, n_stages) with the expected stage-duration histograms of the
            trials in ``subset_epochs``, from the E step. Only used by ``scale_update="exact"``
            for non-gamma distributions. Default is None.
        pair_counts : np.ndarray, optional
            Expected pair counts from the E step of the overlap model (whitened data), see
            ``hmp.overlap.forward_backward_reference``. With them the topographies are updated
            jointly with all overlap terms. Default is None.
        current_channel_pars : np.ndarray, optional
            2D array (n_events, n_dims), the topographies of the E step. Used by the overlap
            model to keep them if the update would lower the expected log-likelihood.
            Default is None.

        Returns
        -------
        channel_pars : np.ndarray
            A 2D array of shape (n_events, n_dims) with the estimated channel parameters.
        time_pars : np.ndarray
            A 2D array of shape (n_stages, 2) with the estimated time parameters (shape and scale).
        """
        # Channel contribution from Expectation, Eq 11 from 2024 paper
        max_dur = int(np.max(pattern_data.durations.values[subset_epochs]))
        # padded (n_sub, max_dur, n_dims) data for this subset, sized like eventprobs
        data = np.zeros(
            (len(subset_epochs), max_dur, self.n_dims), dtype=pattern_data.cross_corr.dtype
        )
        for trial_idx, trial in enumerate(subset_epochs):
            start, end = pattern_data.starts[trial], pattern_data.ends[trial]
            data[trial_idx, : end - start + 1, :] = pattern_data.cross_corr[start : end + 1, :]

        ep = eventprobs[subset_epochs]  # (n_sub, max_dur, n_events)
        # mean over trials of sum over samples: (n_events, n_dims)
        channel_pars = np.einsum("tse,tsc->ec", ep, data).astype(np.float64) / len(subset_epochs)
        if pattern_data.self_terms is not None and pair_counts is not None and ep.shape[2] > 1:
            channel_pars, status = joint_topographies(pattern_data, ep, subset_epochs,
                                                      pair_counts, current_channel_pars)
            self.overlap_diagnostics[status] = self.overlap_diagnostics.get(status, 0) + 1
        elif pattern_data.self_terms is not None:
            channel_pars = whitened_topographies(pattern_data, ep, subset_epochs,
                                                 current_channel_pars)
        if self.scale_update == "exact":
            time_pars = self.exact_scale_parameters(
                pattern_data, eventprobs, subset_epochs, stage_hist
            )
            return channel_pars, time_pars

        # Time parameters from Expectation Eq 10 from 2024 paper
        # calc averagepos here as mean_d can be group dependent, whereas scale_parameters() assumes
        # it's general
        event_times_mean = np.concatenate(
            [
                np.arange(np.max(pattern_data.durations.values[subset_epochs]))
                @ eventprobs[subset_epochs].mean(axis=0),
                [np.mean(pattern_data.durations.values[subset_epochs]) - 1],
            ]
        )
        time_pars = self.scale_parameters(averagepos=event_times_mean)
        return channel_pars, time_pars

    def gen_random_stages(self, n_events: int, sfreq) -> np.ndarray:
        """
        Compute random stage durations.

        Generates random stage durations between 0 and the mean reaction time (RT) by iteratively
        drawing samples from a uniform distribution. The last stage duration is computed as
        1 minus the cumulative duration of previous stages.
        The stages are then scaled to the mean RT.

        Parameters
        ----------
        n_events : int
            The number of events to generate random durations for.

        Returns
        -------
        np.ndarray
            A 2D array where each row contains the shape and scale parameters for a stage.
        """
        rnd_durations = np.zeros(n_events + 1)
        while any(rnd_durations < max(self._time_to_samples(self.locations, sfreq))):
            rnd_events = np.random.default_rng().integers(
                low=0, high=self.max_duration, size=n_events
            )  # n_events between 0 and mean_d
            rnd_events = np.sort(rnd_events)
            rnd_durations = np.hstack((rnd_events, self.max_duration)) - np.hstack(
                (0, rnd_events)
            )  # associated durations
        random_stages = np.array(
            [[self.distribution.shape, self.distribution.mean_to_scale(x)] for x in rnd_durations]
        )
        return random_stages

    def scale_parameters(self, averagepos: np.ndarray) -> np.ndarray:
        """
        Scale parameters from the average position of events.

        This method is used during the re-estimation step in the EM procedure.
        It computes the likeliest location of events from `eventprobs` and calculates
        the scale parameters as the average distance between consecutive events.

        Parameters
        ----------
        averagepos : np.ndarray
            A 1D array containing the average positions of events.

        Returns
        -------
        np.ndarray
            A 2D array where each row contains the shape and scale parameters
            for the corresponding event distribution.
        """
        params = np.zeros((len(averagepos), 2), dtype=np.float32)
        params[:, 0] = self.distribution.shape
        params[:, 1] = np.diff(averagepos, prepend=0)
        params[:, 1] = self.distribution.mean_to_scale(params[:, 1])
        return params

    def exact_scale_parameters(
        self,
        pattern_data: PatternData,
        eventprobs: np.ndarray,
        subset_epochs: np.ndarray,
        stage_hist: np.ndarray = None,
    ) -> np.ndarray:
        """
        Update the stage scales with the exact M step (``scale_update="exact"``, issue #336).

        Each scale maximizes the expected complete-data log-likelihood of its stage under the
        pmf that the model actually uses (discretized, with location and ``location_mode``).
        For the gamma distribution this is moment matching: the scale is chosen so that the
        mean of the pmf equals the expected mean duration from ``eventprobs``. With
        ``location_mode="truncate"`` the truncated pmf is not renormalized, so its normalizing
        constant is the one of the pmf without location, and that pmf is matched. For other
        families the scale maximizes the expected log-pmf over the stage-duration histogram
        ``stage_hist``. Without it, these families fall back to the ``"mean"`` rule.

        Parameters
        ----------
        pattern_data : PatternData
            Preprocessed data cross-correlated with the pattern of the model.
        eventprobs : np.ndarray
            A 3D array of shape (n_trials, max_duration, n_events) containing the event
            probabilities.
        subset_epochs : np.ndarray
            Indices of the trials to use.
        stage_hist : np.ndarray, optional
            2D array (max_duration, n_stages), expected stage-duration histograms of these
            trials. Default is None.

        Returns
        -------
        np.ndarray
            A 2D array (n_stages, 2) with the shape and the new scale of each stage.
        """
        durations = pattern_data.durations.values[subset_epochs]
        max_dur = int(np.max(durations))
        event_times_mean = np.concatenate(
            [
                np.arange(max_dur) @ eventprobs[subset_epochs].mean(axis=0),
                [np.mean(durations) - 1],
            ]
        )
        stage_means = np.diff(event_times_mean, prepend=0)
        n_stages = len(stage_means)
        shape = self.distribution.shape
        bounds = (1e-3, 10.0 * max_dur)
        locations = self._time_to_samples(self.locations, pattern_data.sfreq)[:n_stages]
        params = np.zeros((n_stages, 2))
        params[:, 0] = shape
        for stage in range(n_stages):
            mean_rule = float(self.distribution.mean_to_scale(stage_means[stage]))
            if isinstance(self.distribution, Gamma):
                if self.location_mode == "renormalize" and locations[stage] > 0:
                    def pmf_of_scale(scale, stage=stage):
                        return self._single_stage_pmf(
                            stage, scale, n_stages, max_dur, pattern_data.sfreq
                        )
                else:
                    def pmf_of_scale(scale):
                        return self.distribution_pdf(shape, scale, max_dur)
                params[stage, 1] = scale_for_mean(pmf_of_scale, stage_means[stage], bounds)
            elif stage_hist is not None:
                def pmf_of_scale(scale, stage=stage):
                    return self._single_stage_pmf(
                        stage, scale, n_stages, max_dur, pattern_data.sfreq
                    )
                params[stage, 1] = scale_for_histogram(
                    pmf_of_scale, stage_hist[:, stage], bounds, start=mean_rule
                )
            else:
                params[stage, 1] = mean_rule
        return params

    def _single_stage_pmf(self, stage, scale, n_stages, max_duration, sfreq):
        """Pmf of one stage exactly as ``location_pdf`` builds it, for a given scale."""
        time_pars = np.tile([self.distribution.shape, scale], (n_stages, 1))
        return self.location_pdf(time_pars, max_duration, n_stages, sfreq, np.float64)[:, stage]

    def full_log_likelihood(self, pattern_data, channel_pars, time_pars, groups=None, cpus=1):  # noqa: PLR0913, PLR0917
        """
        Return the full log-likelihood F of whitened data, including the noise-only part.

        hmp's likelihood is a ratio against noise only. With a noise model the noise-only part
        ``log p0`` depends on the noise parameters, so F = ratio + log p0 is the criterion
        that the noise update increases and that is comparable between noise models.

        Parameters
        ----------
        pattern_data : PatternData
            Whitened data.
        channel_pars, time_pars : np.ndarray
            3D arrays (n_groups, ...) of parameters, as in ``event_probabilities``.
        groups : np.ndarray, optional
            Group of each trial. Default is None.
        cpus : int, optional
            Number of cores. Default is 1.

        Returns
        -------
        float
            The full log-likelihood, summed over trials.
        """
        ratio = self.log_likelihood(pattern_data, channel_pars, time_pars, groups, cpus=cpus)
        return float(ratio + pattern_data.noise.log_p0(pattern_data).sum())

    def _update_noise(self, pattern_data, result, groups, estimator, cpus):  # noqa: PLR0913, PLR0917
        """Outer noise rounds: exact least-squares VAR from the trials, then an EM refit."""
        order = self.noise.order
        tables = template_tables(pattern_data.template, order)
        channel_pars, time_pars = result.channel_pars, result.time_pars
        full = self.full_log_likelihood(pattern_data, channel_pars, time_pars, groups, cpus)
        log = {"F": [full], "F_after_noise": [], "n_assert_fired": 0,
               "em_iterations": [int(result.n_iterations)], "n_sigma_raised": []}
        # one floor for all rounds, so the projection does not change from round to round
        floor = sigma_floor(self.noise.sigma)
        for _ in range(self.noise_rounds):
            moments, n_samples = self._residual_moments(pattern_data, channel_pars, time_pars,
                                                        groups, tables, cpus)
            coefs, sigma = least_squares_var(moments, n_samples, pattern_data.cross_corr.shape[1])
            sigma, n_raised = project_covariance(sigma, floor)
            log["n_sigma_raised"].append(n_raised)
            noise = VARNoise(order=order, coefs=coefs, sigma=sigma,
                             info={"source": "least squares on the trials"})
            pattern_data = noise.whiten(pattern_data)
            after = self.full_log_likelihood(pattern_data, channel_pars, time_pars, groups, cpus)
            log["F_after_noise"].append(after)
            # exact ECM block: a drop beyond round-off would be a bug, count it
            log["n_assert_fired"] += int(after < full - 1e-9 * abs(full))
            result = estimator.fit(self, pattern_data, channel_pars[None], time_pars[None],
                                   groups, cpus)
            channel_pars, time_pars = result.channel_pars, result.time_pars
            full = self.full_log_likelihood(pattern_data, channel_pars, time_pars, groups, cpus)
            log["F"].append(full)
            log["em_iterations"].append(int(result.n_iterations))
            self.noise = noise
        self.noise_log = log
        return result

    def _residual_moments(self, pattern_data, channel_pars, time_pars, groups, tables, cpus):  # noqa: PLR0913, PLR0917
        """Sum the expected residual moments over the groups (each with its own parameters)."""
        probs = self.event_probabilities(pattern_data, channel_pars, time_pars, groups,
                                         cpus=cpus)
        pairs = probs.attrs.get("pair_counts", {})
        moments, n_samples = 0.0, 0
        for cur_group in np.unique(groups):
            trials = np.where(groups == cur_group)[0]
            events = self.channel_map[cur_group, :] >= 0
            sub = select_indices(trials, pattern_data)
            part, count = expected_moments(
                sub, probs.values[np.ix_(trials, np.arange(probs.shape[1]), events)],
                channel_pars[cur_group, events], pairs.get(cur_group), self.noise.order, tables)
            moments, n_samples = moments + part, n_samples + count
        return moments, n_samples

    def sample_event_times(self, data: Any, n_draws: int = 100, seed: int | None = None):
        """
        Draw the event times of every trial from the fitted model (backward sampling).

        The draws follow the joint distribution of all event times of a trial given its data,
        its response time and the fitted parameters, including the overlap of whitened events
        when a noise model is used. Use them for the uncertainty of any per-trial quantity, for
        example the duration of a stage in a trial or its correlation with the response time.
        Marginal event probabilities (``transform``) cannot give that, because consecutive
        events are not independent. This is sampling of event times given the fitted
        parameters, not a Bayesian posterior of the parameters: the uncertainty of the
        parameters themselves is not included.

        Parameters
        ----------
        data : PatternData or BaseData
            The data, prepared as for ``transform``.
        n_draws : int, optional
            Number of draws per trial. Default is 100.
        seed : int, optional
            Seed of the random generator. Default is None.

        Returns
        -------
        xr.DataArray
            Drawn start sample of every event, dimensions ("trial", "draw", "event"), with the
            trial coordinates of the data. ``hmp.overlap.stage_durations`` turns them into
            stage durations.
        """
        self._check_fitted("sample event times")
        pattern_data = self._instantiate_data_pattern(data)
        if self.noise is not None:
            pattern_data = self.noise.whiten(pattern_data)
        _, groups, _ = self.group_constructor(pattern_data.durations)
        rng = np.random.default_rng(seed)
        out = np.zeros((len(pattern_data.starts), n_draws, self.n_events), int)
        for cur_group in np.unique(groups):
            trials = np.where(groups == cur_group)[0]
            events = self.channel_map[cur_group, :] >= 0
            channel_pars = np.asarray(self.channel_pars[cur_group, events], float)
            time_pars = self.time_pars[cur_group, self.time_map[cur_group, :] >= 0]
            starts, ends = pattern_data.starts[trials], pattern_data.ends[trials]
            n_pos = ends - starts + 1
            max_dur = int(n_pos.max())
            log_ev = np.zeros((len(trials), max_dur, len(channel_pars)))
            for row, (start, end) in enumerate(zip(starts, ends)):
                rows = slice(start, end + 1)
                if pattern_data.self_terms is None:
                    cc = np.asarray(pattern_data.cross_corr[rows], float)
                    log_ev[row, : end - start + 1] = (
                        cc @ channel_pars.T - 0.5 * np.sum(channel_pars**2, axis=1))
                else:
                    log_ev[row, : end - start + 1] = whitened_log_evidence(
                        pattern_data.cross_corr[rows], pattern_data.observed[rows],
                        pattern_data.self_terms, channel_pars)
            pmf = self.location_pdf(time_pars, max_dur, len(time_pars), pattern_data.sfreq,
                                    np.float64)
            if pattern_data.self_terms is None:
                xs, len_event = {}, len(pattern_data.template)
            else:
                cross = pattern_data.noise.cross_terms(pattern_data.template)
                xs = overlap_tables(cross, channel_pars, self._max_pair_order)
                len_event = pattern_data.self_terms.shape[0] - 1
            drawn = sample_event_times(log_ev, n_pos, [pmf[:, j] for j in range(len(time_pars))],
                                       xs, len(pattern_data.template), len_event, n_draws, rng)
            out[np.ix_(trials, np.arange(n_draws), np.where(events)[0])] = drawn
        return xr.DataArray(out, dims=("trial", "draw", "event"),
                            coords={"trial": pattern_data.durations.trial.values,
                                    "draw": np.arange(n_draws),
                                    "event": np.arange(self.n_events)})

    def _check_whitened_overlap(self, pattern_data, verbose=False):
        """Report the size of the overlap model, and warn or refuse if it is too large."""
        if pattern_data.self_terms is None or self.n_events < 2:
            return
        len_event = pattern_data.self_terms.shape[0] - 1
        width = len(pattern_data.template)
        min_gap = max(int(np.min(self._time_to_samples(self.locations,
                                                       pattern_data.sfreq)[1:-1])), 1)
        n_states = count_states(min_gap, width, len_event - width)
        order = max_pair_order(min_gap, len_event)
        if verbose:
            print(f"Overlap model: whitened events last {len_event} samples, events up to "
                  f"{order} apart can overlap, {n_states} states per time point.")
        advice = ("Use a smaller VAR order or a larger location (minimum distance between "
                  "events) to reduce it.")
        if n_states > STATE_LIMIT:
            raise ValueError(f"The overlap model needs {n_states} states per time point (limit "
                             f"{STATE_LIMIT}). " + advice)
        if n_states > STATE_WARNING:
            warn(f"The overlap model needs {n_states} states per time point, which is slow. "
                 + advice, stacklevel=3)
        if min_gap < width:
            warn(f"The location ({min_gap} samples) is shorter than the pattern ({width} "
                 "samples). The likelihood stays valid with the overlap terms, but patterns "
                 "can overlap in the data and the state count grows.", stacklevel=3)

    def _needs_stage_histograms(self):
        """Whether the E step has to return stage-duration histograms."""
        return self.scale_update == "exact" and not isinstance(self.distribution, Gamma)

    @staticmethod
    def stage_duration_histograms(
        forward: np.ndarray, eventprobs: np.ndarray, pmf: np.ndarray, durations: np.ndarray
    ) -> np.ndarray:
        """
        Compute the expected stage-duration histograms from one forward-backward pass.

        For a stage between events j-1 and j, the joint posterior of the two event times is
        ``forward[t', j-1] * pmf[t - t', j] * w[t, j]`` with ``w = eventprobs / pred`` and
        ``pred`` the forward value of event j before its evidence. Summing it over all pairs at
        distance d gives ``c_j(d) = pmf[d, j] * sum_t' forward[t', j-1] * w[t' + d, j]``, one
        correlation per stage and trial. The first and last stage only need the marginals of
        the first and last event.

        Parameters
        ----------
        forward : np.ndarray
            3D array (max_duration, n_trials, n_events), forward values including the evidence.
        eventprobs : np.ndarray
            3D array (max_duration, n_trials, n_events), posterior probability of each event
            start, normalized per trial and event.
        pmf : np.ndarray
            2D array (max_duration, n_stages), stage-duration pmfs used in the pass.
        durations : np.ndarray
            Number of possible event start samples of each trial.

        Returns
        -------
        np.ndarray
            2D array (max_duration, n_stages): expected number of trials in which each stage
            lasted d samples, summed over the trials.
        """
        max_duration, n_trials, n_events = forward.shape
        hist = np.zeros((max_duration, n_events + 1))
        for trial in range(n_trials):
            dur = durations[trial]
            probs = eventprobs[:dur, trial, :].astype(np.float64)
            fwd = forward[:dur, trial, :].astype(np.float64)
            hist[:dur, 0] += probs[:, 0]
            hist[:dur, -1] += probs[::-1, -1]
            for event in range(1, n_events):
                pred = np.convolve(fwd[:, event - 1], pmf[:dur, event])[:dur]
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = np.where(pred > 0, probs[:, event] / pred, 0)
                corr = np.convolve(w, fwd[::-1, event - 1])[dur - 1 :]
                hist[:dur, event] += pmf[:dur, event] * corr
        return hist

    def estim_probs(
        self,
        pattern_data: PatternData,
        channel_pars: np.ndarray,
        time_pars: np.ndarray,
        subset_epochs: list[int] | None = None,
        max_duration: int | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """
        Estimate probabilities for events and compute the log-likelihood.

        Parameters
        ----------
        pattern_data : PatternData
            Preprocessed data cross-correlated with the pattern of the model
        channel_pars : np.ndarray
            A 2D array of shape (n_events, n_channels) or a 3D array of shape
            (iteration, n_events, n_channels) containing initial conditions for
            channel contributions to events.
        time_pars : np.ndarray
            A 2D array of shape (n_stages, n_parameters) or a 3D array of shape
            (iteration, n_stages, n_parameters) containing initial conditions for
            the distribution parameters.
        subset_epochs : list[int] or None, optional
            A list of trial indices to consider for the computation. If None, all trials
            are used. Default is None.

        Returns
        -------
        loglikelihood : float
            The summed log probabilities.
        eventprobs : np.ndarray
            A 3D array of shape (n_trials, max_samples, n_events) containing the probabilities
            for each event.
        trial_loglikelihood : np.ndarray
            A 1D array of length n_trials with the log probability of each trial, before
            summing. Needed for pointwise model comparison such as LOO/WAIC.
        stats : dict
            Extra E-step statistics, summed over the trials. Contains ``"stage_hist"``
            (max_samples, n_stages), the expected stage-duration histograms, when the M step
            needs them (``scale_update="exact"`` with a non-gamma distribution). Empty otherwise.
        """
        n_events = channel_pars.shape[0]
        n_stages = n_events + 1
        if subset_epochs is not None:
            if len(subset_epochs) == len(pattern_data.starts):  # boolean indices
                subset_epochs = np.where(subset_epochs)[0]
        n_trials = len(subset_epochs)
        starts = pattern_data.starts[subset_epochs]
        ends = pattern_data.ends[subset_epochs]
        durations = ends - starts + 1
        cross_corr = np.vstack([pattern_data.cross_corr[s : e + 1] for s, e in zip(starts, ends)])
        dtype = pattern_data.cross_corr.dtype
        if max_duration is None:
            max_duration = np.max(durations)
        if pattern_data.self_terms is not None and n_events >= 2:
            return self._estim_probs_overlap(
                pattern_data, channel_pars, time_pars, starts, ends, int(max_duration)
            )
        if pattern_data.self_terms is None:
            gains = np.zeros((cross_corr.shape[0], n_events), dtype=dtype)
            for i in range(cross_corr.shape[1]):
                # computes the gains, i.e. congruence between the pattern shape
                # and the data given the magnitudes of the sensors
                gains = (
                    gains
                    + cross_corr[:, i][np.newaxis].T * channel_pars[:, i]
                    - channel_pars[:, i] ** 2 / 2
                )
        else:
            # whitened evidence (noise model): omega' h(t) - 0.5 omega' E(t) omega
            observed = np.concatenate([pattern_data.observed[s : e + 1]
                                       for s, e in zip(starts, ends)])
            gains = whitened_log_evidence(cross_corr, observed, pattern_data.self_terms,
                                          channel_pars)
        gains = np.exp(gains)
        probs = np.zeros([max_duration, n_trials, n_events], dtype=dtype)  # prob per trial
        probs_b = np.zeros(
            [max_duration, n_trials, n_events], dtype=dtype
        )  # Sample and state reversed

        trial_slice = np.cumsum(durations)
        for trial in np.arange(n_trials):
            # Following assigns gain per trial to variable probs
            probs[: durations[trial], trial, :] = gains[
                trial_slice[trial] - durations[trial] : trial_slice[trial], :
            ]
            # Same but sample and events are reversed, this allows to compute
            # fwd and bwd in the same way in the following steps
            probs_b[: durations[trial], trial, :] = probs[: durations[trial], trial, :][::-1, ::-1]

        pmf = self.location_pdf(time_pars, max_duration, n_stages, pattern_data.sfreq, dtype)
        pmf_b = pmf[:, ::-1]  # Stage reversed gamma pmf, same order as prob_b

        forward = np.zeros((max_duration, n_trials, n_events), dtype=dtype)
        backward = np.zeros((max_duration, n_trials, n_events), dtype=dtype)
        # Computing forward and backward helper variable
        #  when stage = 0:
        forward[:, :, 0] = (
            np.tile(pmf[:, 0][np.newaxis].T, (1, n_trials)) * probs[:, :, 0]
        )  # first stage transition is p(B) * p(d)
        backward[:, :, 0] = np.tile(
            pmf_b[:, 0][np.newaxis].T, (1, n_trials)
        )  # Reversed gamma (i.e. last stage) without probs as last event ends at time T

        for event in np.arange(
            1, n_events
        ):  # Following stage transitions integrate previous transitions
            add_b = backward[:, :, event - 1] * probs_b[:, :, event - 1]  # Next stage in back
            for trial in np.arange(n_trials):
                # convolution between gamma * gains at previous event and event
                forward[:, trial, event] = np.convolve(forward[:, trial, event - 1], pmf[:, event])[
                    :max_duration
                ]
                # same but backwards
                backward[:, trial, event] = np.convolve(add_b[:, trial], pmf_b[:, event])[
                    :max_duration
                ]
            forward[:, :, event] = forward[:, :, event] * probs[:, :, event]
        # re-arranging backward to the expected variable
        backward = backward[:, :, ::-1]  # undoes stage inversion
        for trial in np.arange(n_trials):  # Undoes sample inversion
            backward[: durations[trial], trial, :] = backward[: durations[trial], trial, :][::-1]
        eventprobs = forward * backward
        eventprobs = np.clip(eventprobs, 0, None)  # floating point precision error
        trial_likelihood = np.log(
            eventprobs[:, :, 0].sum(axis=0)
        )  # sum over max_samples to avoid 0s in log
        likelihood = np.sum(trial_likelihood)
        eventprobs = eventprobs / eventprobs.sum(axis=0)
        eventprobs[np.isnan(eventprobs)] = 0
        stats = {}
        if self._needs_stage_histograms():
            stats["stage_hist"] = self.stage_duration_histograms(
                forward, eventprobs, pmf, durations
            )
        eventprobs = eventprobs.transpose((1, 0, 2))
        return [likelihood, eventprobs, trial_likelihood, stats]

    def _estim_probs_overlap(  # noqa: PLR0913, PLR0917
        self, pattern_data, channel_pars, time_pars, starts, ends, max_duration
    ):
        """Estimate probabilities with a noise model, including every overlapping pair.

        This is the E step of the overlap model (issue #262): the exact-state forward-backward
        of ``hmp.overlap``, with the whitened evidence of each event and the overlap factor of
        every pair of events closer than one whitened event. Returns the same list as
        ``estim_probs``, with the stage-duration histograms (``"stage_hist"``) and the expected
        pair counts (``"pair_counts"``, see ``hmp.overlap.forward_backward_reference``) in the
        statistics.
        """
        if pattern_data.noise is None:
            raise ValueError("Whitened data need the noise model that whitened them.")
        n_events = channel_pars.shape[0]
        durations = ends - starts + 1
        channel_pars = np.asarray(channel_pars, dtype=np.float64)
        log_ev = np.zeros((len(starts), max_duration, n_events))
        for row, (start, end) in enumerate(zip(starts, ends)):
            log_ev[row, : end - start + 1] = whitened_log_evidence(
                pattern_data.cross_corr[start : end + 1], pattern_data.observed[start : end + 1],
                pattern_data.self_terms, channel_pars)
        pmf = self.location_pdf(time_pars, max_duration, n_events + 1, pattern_data.sfreq,
                                np.float64)
        cross = pattern_data.noise.cross_terms(pattern_data.template)
        xs = overlap_tables(cross, channel_pars, self._max_pair_order)
        res = forward_backward(log_ev, durations, [pmf[:, j] for j in range(n_events + 1)], xs,
                               len(pattern_data.template), pattern_data.self_terms.shape[0] - 1)
        stats = {"stage_hist": res["hist"].T, "pair_counts": res["pairs"]}
        return [float(np.sum(res["ll"])), res["gamma"], res["ll"], stats]

    def chunked_estim_probs(
        self,
        pattern_data,
        channel_pars,
        time_pars,
        subset_epochs=None,
        cpus=1,
        pool=None,
    ):
        """Chunk estim_probs across trial-chunks and reassemble.

        Returns [likelihood, eventprobs, trial_likelihood, stats]

        Parameters
        ----------
        pattern_data, channel_pars, time_pars, subset_epochs :
            Passed through to estim_probs.
        cpus : int
            Number of trial-chunks to split into. cpus=1 reproduces the single call exactly
            (one chunk == the whole subset).
        pool : multiprocessing.Pool or None
            If given and cpus > 1, chunks run via pool.starmap. If None, chunks run serially
            in-process
        """
        # estim_probs accepts a boolean mask of full length; normalize to indices
        # here so chunk slicing and reassembly both work on positional indices.
        if subset_epochs is None:
            subset_epochs = np.arange(len(pattern_data.starts))
        if cpus <= 1 or pool is None:
            return self.estim_probs(
                pattern_data, channel_pars, time_pars, subset_epochs=subset_epochs
            )

        subset_epochs = np.asarray(subset_epochs)
        if subset_epochs.dtype == bool:
            subset_epochs = np.where(subset_epochs)[0]

        n_trials = len(subset_epochs)
        n_events = channel_pars.shape[0]
        full_max_dur = int(np.max(pattern_data.durations.values[subset_epochs]))

        # split trials into disjoint chunks
        chunks = [c for c in np.array_split(subset_epochs, cpus) if len(c) > 0]

        # run estim_probs per chunk
        if pool is not None:
            results = pool.starmap(
                worker_estim_probs,
                [(channel_pars, time_pars, c, full_max_dur) for c in chunks],
            )
        else:
            results = [
                self.estim_probs(
                    pattern_data,
                    channel_pars,
                    time_pars,
                    subset_epochs=chunk,
                    max_duration=full_max_dur,
                )
                for chunk in chunks
            ]

        # reassemble
        # likelihood: sum over trials, so chunk log-likelihoods add exactly.
        likelihood = float(np.sum([r[0] for r in results]))

        # eventprobs: each chunk is (chunk_trials, full_max_dur, n_events)
        eventprobs = np.zeros((n_trials, full_max_dur, n_events), dtype=results[0][1].dtype)
        trial_likelihood = np.empty(n_trials, dtype=results[0][2].dtype)

        row = 0
        for _, chunk_ep, chunk_tll, _ in results:
            c_trials = chunk_ep.shape[0]
            c_dur = chunk_ep.shape[1]
            eventprobs[row : row + c_trials, :c_dur, :] = chunk_ep
            trial_likelihood[row : row + c_trials] = chunk_tll
            row += c_trials

        # extra E-step statistics are sums over trials, so chunk values add up
        stats = {key: sum(r[3][key] for r in results) for key in results[0][3]}
        return [likelihood, eventprobs, trial_likelihood, stats]

    def _estim_probs_groups(
        self,
        pattern_data: PatternData,
        channel_pars: np.ndarray,
        time_pars: np.ndarray,
        groups: np.ndarray,
        cpus: int = 1,
        pool: mp.Pool = None,
    ) -> tuple[np.ndarray, xr.DataArray]:
        """
        Estimate probability groups for grouping models.

        This method computes the log-likelihood and event probabilities for each group
        in the grouping model, using the provided channel and time parameters.

        Parameters
        ----------
        pattern_data : PatternData
            Preprocessed data cross-correlated with the pattern of the model
        channel_pars : np.ndarray
            A 3D array of shape (groups, n_events, n_channels) containing
            initial channel contributions to events.
        time_pars : np.ndarray
            A 3D array of shape (n_groups, n_stages, n_parameters) containing
            initial distribution parameters.
        groups : np.ndarray
            An array indicating the groups for grouping modeling.
        cpus : int, optional
            Number of cores to use in multiprocessing functions. Default is 1.
        pool : mp.Pool, optional
            Multiprocessing pool to use for parallelization. Default is None.

        Returns
        -------
        loglikelihood : np.ndarray
            A 1D array of log-likelihood values for each group.
        all_xreventprobs : xr.DataArray
            An xarray DataArray containing event probabilities with dimensions
            ("trial", "sample", "event").
        """
        data_groups = np.unique(groups)
        likes_events_group = []

        for cur_group in data_groups:
            channel_pars_group = channel_pars[
                cur_group, self.channel_map[cur_group, :] >= 0, :
            ]  # select existing magnitudes
            # select existing params
            time_pars_group = time_pars[cur_group, self.time_map[cur_group, :] >= 0, :]
            likes_events_group.append(
                self.chunked_estim_probs(
                    pattern_data,
                    channel_pars_group,
                    time_pars_group,
                    subset_epochs=(groups == cur_group),
                    cpus=cpus,
                    pool=pool,
                )
            )

        likelihood = np.array([x[0] for x in likes_events_group])

        # Per-trial log-likelihood, scattered back into the original trial order
        trial_likelihood = np.zeros(len(pattern_data.durations))
        for cur_group in data_groups:
            trial_likelihood[groups == cur_group] = likes_events_group[cur_group][2]

        # all_xreventprobs must have same order as pattern_data because
        # subset_epochs is used later on eventprobs!
        all_xreventprobs = xr.DataArray(
            np.zeros(
                (len(pattern_data.durations), np.max(pattern_data.durations.values), self.n_events)
            ),
            dims=("trial", "sample", "event"),
            coords=pattern_data.durations.coords,
        )
        all_xreventprobs = all_xreventprobs.assign_coords(
            group=("trial", groups),
            event=("event", np.arange(self.n_events)),
            sample=("sample", range(np.max(pattern_data.durations.values))),
        )
        for cur_group in data_groups:
            all_xreventprobs.data[
                np.ix_(
                    groups == cur_group,
                    range(likes_events_group[cur_group][1].shape[1]),
                    self.channel_map[cur_group, :] >= 0,
                )
            ] = likes_events_group[cur_group][1]

        all_xreventprobs.attrs["sfreq"] = pattern_data.sfreq
        all_xreventprobs.attrs["event_width"] = len(pattern_data.template)
        all_xreventprobs.attrs["likelihood"] = np.sum(np.array(likelihood))
        all_xreventprobs.attrs["group_lkh"] = np.array(likelihood)
        all_xreventprobs.attrs["trial_lkh"] = trial_likelihood
        all_xreventprobs.attrs["group_labels"] = self.group_labels
        # extra E-step statistics, per group (stage histograms, pair counts)
        for key in likes_events_group[data_groups[0]][3]:
            all_xreventprobs.attrs[key] = {
                cur_group: likes_events_group[cur_group][3][key] for cur_group in data_groups
            }

        return [likelihood.sum(), all_xreventprobs]

    def location_pdf(
        self, time_pars: np.ndarray, max_duration: int, n_stages: int, sfreq: float, dtype: Any
    ) -> np.ndarray:
        """
        Compute pmf with locations enforced.

        Parameters
        ----------
        time_pars : np.ndarray
            A 2D array of shape (n_stages, n_parameters) containing current estimates for
            the distribution parameters.
        max_duration: int
            The maximum trial length (in samples).
        n_stages: int
            The number of intervals (number of events + 1).
        sfreq: float
            The sampling frequency of the data.
        dtype: Any
            The desired ``dtype`` of the return array

        Returns
        -------
        pmf : np.ndarray
            The probability mass function of dimension (max_duration, n_stages) censored
            appropriately based on the location parameter specified for the model.
        """
        pmf = np.zeros([max_duration, n_stages], dtype=dtype)  # Gamma pmf for each stage scale
        locations_samples = self._time_to_samples(self.locations, sfreq)
        for stage in range(n_stages):
            pmf[:, stage] = np.concatenate(
                (
                    np.repeat(0, locations_samples[stage]),
                    self.distribution_pdf(time_pars[stage, 0], time_pars[stage, 1], max_duration)[
                        locations_samples[stage] :
                    ],
                )
            )
        if self.location_mode == "renormalize":
            cut = locations_samples > 0  # stages without a location already sum to 1
            pmf[:, cut] = renormalize_pmf(pmf[:, cut])
        return pmf

    def distribution_pdf(self, shape: float, scale: float, max_duration: int) -> np.ndarray:
        """
        Return a discretized probability density function (PDF) for a provided scipy distribution.

        This method computes the PDF using the given shape and scale parameters over a range
        from 0 to `max_duration`, and normalizes it to ensure the probabilities sum to 1.

        Parameters
        ----------
        shape : float
            The shape parameter of the distribution.
        scale : float
            The scale parameter of the distribution.
        max_duration : int
            The maximum duration (range) for which the PDF is computed.

        Returns
        -------
        np.ndarray
            A 1D array representing the probability mass function for the distribution
            with the given shape and scale parameters, normalized to sum to 1.
        """
        shift = self.distribution.shift
        p = self.distribution.pdf(np.arange(max_duration), shape, scale=scale)
        p[:shift] = 0  # PR-270
        p = p / np.sum(p)
        p[np.isnan(p)] = 0  # remove potential nans
        return p

    def group_constructor(  # noqa: PLR0912
        self, durations: xr.DataArray, verbose: bool = False
    ) -> tuple[int, np.ndarray, dict]:
        """
        Adapt the model to groups by constructing group mappings and validating provided maps.

        Parameters
        ----------
        durations : xr.DataArray
            By-trial durations as obtained with PatternData.durations, which include
            condition information
        verbose : bool, optional
            If True, prints detailed information about the group construction process.
            Default is False.

        Returns
        -------
        n_groups : int
            The number of unique groups.
        groups : np.ndarray
            An array indicating the group assignment for each trial.
        glabels : dict
            A dictionary containing group names and their corresponding modalities.
        """
        ## if no groups, directly return
        if len(self.grouping_dict.keys()) == 0:
            return (
                1,
                np.zeros(len(durations.values), dtype=np.int8),
                ("group all", np.array([[""]], dtype=object)),
            )

        # collect group names, groups, and trial coding
        group_names = []
        group_mods = []
        group_trials = []
        for group, mod in self.grouping_dict.items():
            group_names.append(group)
            group_mods.append(mod)
            group_trials.append(durations.coords[group])
            if verbose:
                print('group "' + group_names[-1] + '" analyzed, with groups:', group_mods[-1])

        group_mods = list(product(*group_mods))
        group_mods = np.array(group_mods, dtype=object)
        n_groups = len(group_mods)

        # build group array with digit indicating the combined groups
        if n_groups > 1:
            group_trials = np.vstack(group_trials).T
            groups = np.zeros((group_trials.shape[0])) * np.nan
            if verbose:
                print("\nCoded as follows: ")
            for i, mod in enumerate(group_mods):
                assert len(np.where((group_trials == mod).all(axis=1))[0]) > 0, (
                    f"Group {mod} does not occur in the data."
                )
                groups[np.where((group_trials == mod).all(axis=1))] = i
                if verbose:
                    print(str(i) + ": " + str(mod))
        else:  # in case dict provided but only one group
            groups = np.zeros(len(durations.values))
        groups = np.int8(groups)
        glabels = (str(group_names), group_mods)

        # check maps
        n_groups_channel = 0 if self.channel_map is None else self.channel_map.shape[0]
        n_groups_time = 0 if self.time_map is None else self.time_map.shape[0]
        # either both maps should have the same number of groups, or 0
        if n_groups_channel > 0 and n_groups_time > 0:
            assert n_groups_channel == n_groups_time, (
                "Channel and time parameter maps have to indicate the same number of groups."
            )
            # make sure nr of events correspond per row
            for cur_group in range(n_groups):
                assert sum(self.channel_map[cur_group, :] >= 0) + 1 == sum(
                    self.time_map[cur_group, :] >= 0
                ), "Nr of events in channel map and time map do not correspond on row " + str(
                    cur_group
                )
        elif n_groups_channel == 0:
            assert not (self.time_map < 0).any(), (
                "If negative time parameter are provided, channel map is required."
            )
            self.channel_map = np.zeros((n_groups, self.time_map.shape[1] - 1), dtype=int)
        else:  # n_groups_time == 0
            self.time_map = np.zeros((n_groups, self.channel_map.shape[1] + 1), dtype=int)
            if (self.channel_map < 0).any():
                for cur_group in range(n_groups):
                    self.time_map[cur_group, np.where(self.channel_map[cur_group, :] < 0)[0]] = -1
                    self.time_map[
                        cur_group, np.where(self.channel_map[cur_group, :] < 0)[0] + 1
                    ] = 1

        # at this point, all should indicate the same number of groups
        assert n_groups == self.channel_map.shape[0] == self.time_map.shape[0], (
            "number of unique groups should correspond to number of rows in map(s)"
        )

        if verbose:
            print("\nChannel map:")
            for cnt in range(n_groups):
                print(str(cnt) + ": ", self.channel_map[cnt, :])

            print("\nTime map:")
            for cnt in range(n_groups):
                print(str(cnt) + ": ", self.time_map[cnt, :])

        return n_groups, groups, glabels


def whitened_log_evidence(
    evidence: np.ndarray, observed: np.ndarray, self_terms: np.ndarray, channel_pars: np.ndarray
) -> np.ndarray:
    """
    Compute the log-evidence of every event at every sample for whitened data.

    This is the per-event term of the log-likelihood with a noise model,
    ``omega_i' h(t) - 0.5 omega_i' E(t) omega_i``, with ``E(t) = self_terms[observed[t]]``.
    It replaces hmp's ``omega' x(t) - 0.5 omega' omega`` (white noise).

    Parameters
    ----------
    evidence : np.ndarray
        2D array (n_samples, n_comp), whitened evidence ``h``.
    observed : np.ndarray
        1D integer array (n_samples,), number of whitened-event samples inside the trial.
    self_terms : np.ndarray
        3D array (len_event + 1, n_comp, n_comp), cumulative sums of ``D_l' D_l``.
    channel_pars : np.ndarray
        2D array (n_events, n_comp), the topographies.

    Returns
    -------
    np.ndarray
        2D array (n_samples, n_events).
    """
    quad = np.einsum("ic,lcd,id->li", channel_pars, self_terms, channel_pars)
    return evidence @ channel_pars.T - 0.5 * quad[observed]


def whitened_topographies(
    pattern_data: PatternData,
    eventprobs: np.ndarray,
    subset_epochs: np.ndarray,
    current: np.ndarray | None = None,
) -> np.ndarray:
    """
    Update the topographies for whitened data (exact M step, no overlap terms).

    Maximizes ``sum_t gamma_i(t) [omega_i' h(t) - 0.5 omega_i' E(t) omega_i]`` for each event,
    which gives ``omega_i = (sum gamma_i E)^-1 sum gamma_i h``. With white noise ``E`` is the
    identity and this is hmp's average of the evidence.

    Parameters
    ----------
    pattern_data : PatternData
        Whitened data (see ``hmp.noise.VARNoise.whiten``).
    eventprobs : np.ndarray
        3D array (n_trials, max_duration, n_events), event probabilities of the trials in
        ``subset_epochs`` (in that order).
    subset_epochs : np.ndarray
        Indices of the trials.
    current : np.ndarray, optional
        2D array (n_events, n_comp), the current topographies. An event without posterior mass
        (for example under a starting point that makes every trial impossible) has no
        information, so it keeps its current topography (zeros if ``current`` is None).

    Returns
    -------
    np.ndarray
        2D array (n_events, n_comp).
    """
    num, den = _whitened_sums(pattern_data, eventprobs, subset_epochs)
    omega = np.zeros(num.shape) if current is None else np.array(current, dtype=np.float64)
    for i in range(len(num)):
        try:
            omega[i] = np.linalg.solve(den[i], num[i])
        except np.linalg.LinAlgError:
            continue
    return omega


def _whitened_sums(pattern_data, eventprobs, subset_epochs):
    """Return the expected evidence (sum gamma h) and self terms (sum gamma E) per event."""
    n_events = eventprobs.shape[2]
    n_comp = pattern_data.cross_corr.shape[1]
    len_event = pattern_data.self_terms.shape[0] - 1
    num = np.zeros((n_events, n_comp))
    weights = np.zeros((n_events, len_event + 1))
    for row, trial in enumerate(subset_epochs):
        start, end = pattern_data.starts[trial], pattern_data.ends[trial]
        probs = eventprobs[row, : end - start + 1].astype(np.float64)
        num += probs.T @ pattern_data.cross_corr[start : end + 1]
        observed = pattern_data.observed[start : end + 1]
        for event in range(n_events):
            weights[event] += np.bincount(observed, weights=probs[:, event],
                                          minlength=len_event + 1)
    den = np.einsum("ia,acd->icd", weights, pattern_data.self_terms)
    return num, den


def joint_topographies(
    pattern_data: PatternData,
    eventprobs: np.ndarray,
    subset_epochs: np.ndarray,
    pair_counts: np.ndarray,
    current: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """
    Update all topographies jointly, with the overlap terms of every pair order.

    The topography part of the expected complete-data log-likelihood is
    ``sum_i [omega_i' num_i - 0.5 omega_i' den_i omega_i] - sum_pairs omega_k' Gbar omega_l``,
    with ``num_i = sum gamma_i h``, ``den_i = sum gamma_i E`` and ``Gbar`` the overlap matrices
    weighted by the expected pair counts. This is a joint quadratic in all topographies. Its
    matrix is block banded (one band per pair order). See ``solve_topographies``.

    Parameters
    ----------
    pattern_data : PatternData
        Whitened data (see ``hmp.noise.VARNoise.whiten``).
    eventprobs : np.ndarray
        3D array (n_trials, max_duration, n_events) for the trials in ``subset_epochs``.
    subset_epochs : np.ndarray
        Indices of the trials.
    pair_counts : np.ndarray
        Expected pair counts of these trials, ``pair_counts[order, k, d, a]``.
    current : np.ndarray, optional
        2D array (n_events, n_comp), the topographies of the E step. Default is None.

    Returns
    -------
    channel_pars : np.ndarray
        2D array (n_events, n_comp), the new topographies.
    status : str
        How they were found, see ``solve_topographies``.
    """
    num, den = _whitened_sums(pattern_data, eventprobs, subset_epochs)
    cross = pattern_data.noise.cross_terms(pattern_data.template)
    n_events = len(num)
    gbar = {order: np.stack([np.einsum("da,adce->ce", pair_counts[order, k], cross)
                             for k in range(n_events - order)])
            for order in range(1, n_events)}
    return solve_topographies(num, den, gbar, current)


def topography_objective(omega, num, den, gbar):
    """
    Return the topography part of the expected complete-data log-likelihood.

    Parameters
    ----------
    omega : np.ndarray
        2D array (n_events, n_comp).
    num, den : np.ndarray
        Expected evidence (n_events, n_comp) and self terms (n_events, n_comp, n_comp).
    gbar : dict
        ``{order: array (n_events - order, n_comp, n_comp)}``, expected overlap matrices of the
        pairs ``(k, k + order)``.

    Returns
    -------
    float
        ``sum_i [omega_i' num_i - 0.5 omega_i' den_i omega_i] - sum_pairs omega_k' Gbar omega_l``.
    """
    value = float(np.sum(omega * num) - 0.5 * np.einsum("ic,icd,id->", omega, den, omega))
    for order, mats in gbar.items():
        for k in range(len(mats)):
            value -= float(omega[k] @ mats[k] @ omega[k + order])
    return value


def solve_topographies(num, den, gbar, current=None):
    """
    Maximize the topography part of the expected log-likelihood (overlap model).

    If the joint matrix (diagonal blocks ``den_i``, off-diagonal blocks the expected overlap
    matrices) is positive definite, the joint linear solve gives the exact maximizer. Otherwise
    the objective is not jointly concave, and one Gauss-Seidel sweep of exact block maximizers
    is used instead, starting from ``current``. In both cases the new topographies are kept
    only if the objective does not drop below its value at ``current``.

    Parameters
    ----------
    num, den, gbar :
        As in ``topography_objective``.
    current : np.ndarray, optional
        2D array (n_events, n_comp), the topographies of the E step. Default is None (no
        acceptance check, and the sweep starts from zero).

    Returns
    -------
    omega : np.ndarray
        2D array (n_events, n_comp).
    status : str
        ``"joint"`` (joint solve), ``"sweep"`` (Gauss-Seidel sweep) or ``"kept"`` (the update
        would have lowered the objective, ``current`` is returned).
    """
    n_events, n_comp = num.shape
    hess = np.zeros((n_events * n_comp, n_events * n_comp))
    for i in range(n_events):
        hess[i * n_comp : (i + 1) * n_comp, i * n_comp : (i + 1) * n_comp] = den[i]
    for order, mats in gbar.items():
        for k, mat in enumerate(mats):
            rows = slice(k * n_comp, (k + 1) * n_comp)
            cols = slice((k + order) * n_comp, (k + order + 1) * n_comp)
            hess[rows, cols] = mat
            hess[cols, rows] = mat.T
    start = np.zeros((n_events, n_comp)) if current is None else np.asarray(current, float)
    try:
        np.linalg.cholesky(hess)
        omega = np.linalg.solve(hess, num.ravel()).reshape(n_events, n_comp)
        status = "joint"
    except np.linalg.LinAlgError:
        omega = start.copy()
        for i in range(n_events):
            rhs = num[i].copy()
            for order, mats in gbar.items():
                if i >= order:
                    rhs -= mats[i - order].T @ omega[i - order]
                if i + order <= n_events - 1:
                    rhs -= mats[i] @ omega[i + order]
            try:
                omega[i] = np.linalg.solve(den[i], rhs)
            except np.linalg.LinAlgError:
                # No information on this event (for example no posterior mass): keep it.
                omega[i] = start[i]
        status = "sweep"
    if current is not None:
        q_new = topography_objective(omega, num, den, gbar)
        q_old = topography_objective(start, num, den, gbar)
        if not np.isfinite(q_new) or q_new < q_old - 1e-9 * max(1.0, abs(q_old)):
            return start.copy(), "kept"
    return omega, status
