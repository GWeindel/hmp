"""Leave-one out cross-validation class.

Class
-------
LOOCV


"""

import copy
import itertools
import multiprocessing as mp
from collections.abc import Callable
from warnings import warn

import numpy as np
import xarray as xr

import hmp
from hmp.basedata import BaseData
from hmp.models.base import BaseModel
from hmp.models.cumulative import CumulativeMethod
from hmp.models.eliminative import EliminativeMethod
from hmp.models.event import EventModel
from hmp.patterndata import PatternData
from hmp.patterns import Pattern
from hmp.projectors import Custom, Identity


class LOOCV():
    """LOOCV class. Can be initialized with a (fitted) model or a self-defined function.

    Performs leave-one-out cross validation using either the provided HMP model or
    user-defined function to calculate the initial fit. It will perform loocv by
    leaving out one subject or recording, applying the provided model or function to the
    data to compute a fit, and computing the likelihood of the data from the left out
    subject/recording with the estimated parameters. This is repeated for all subjects/recordings.

    If a self-defined function is used, it must accept data (see fit(..) below) as its
    first argument. Additional arguments can be provided through named func_kwargs.
    The function is required to return a (list of) fitted model(s); for all provided
    models the likelihood of the left out subject/recording will be calculated.

    The reason for using a function instead of a model is if a sequence of operations
    needs to be performed for each subject/recording (e.g., fitting multiple models in sequence).

    With an ``EventModel`` that has a noise model (``noise``), every fold fits the whole model
    on the training data, including the noise model, which therefore uses the training
    subjects/recordings only. The held-out value of a fold is then the full log-likelihood
    of the left-out data (see ``EventModel.transform``), and the attribute
    ``full_likelihood`` of the result is True.

    Parameters
    ----------
    model : BaseModel | Callable
        either a (fitted) HMP model or a self-defined function to be applied to
        provided data. If function, must accept data as its first argument and
        return a (list of) fitted model(s). See explanation above.
    dimension : Str
        dimension to perform LOOCV over, either 'subject' or 'recording'
        Default = 'subject'.
    function_kwargs : dict, optional
        additional arguments to pass on to self-defined function.
        Default = None.
    informed : bool, optional
        Toggle for informed LOOCV using parameters of fitted model. This incduces leak across folds
        and thus an incorrect LOOCV, see info message. Requires fitted model.
        Not possible for function or CumulativeMethods, as params
        cannot be provided (unless through function_params).
        Default = False.
    pattern : hmp.patterns.Pattern
        The pattern and properties to use for cross-correlation. This can be used
        when providing a function as model in combination with preprocessed data.
        If model or PatternData is provided, Pattern in model or PatternData takes
        precedence in fit.
    pca_cv: bool, optional
        Whether PCA has to be applied to each fold separately, and weights
        used for left-out participant. Only way to do proper independent
        LOOCV. Requires un-projected BaseData object, with cropping and rejecting
        epochs already applied. LOOCV will call BaseData.pca_and_variance(**pca_kwargs).
        Default = False
    pca_kwargs : dict, optional/required if unprojected base_data is passed during fit
        arguments to be passed to BaseData.pca_and_variance(), n_comp is required.
        Default = None.
    """

    def __init__(#noqa: PLR0912
        self,
        model: BaseModel | Callable,
        dimension: str = 'subject',
        function_kwargs: dict = None,
        informed: bool = False,
        pattern: Pattern = None,
        pca_cv: bool = True,
        pca_kwargs : dict = None,
    ):
        self.model = model
        self.dimension = dimension
        self.function_kwargs = function_kwargs
        self.informed = informed
        self.pca_cv = pca_cv
        self.pca_kwargs = pca_kwargs

        #instance of an hmp model
        if isinstance(model, BaseModel):
            self.model_class = type(model)

            if informed:
                if not self.model._fitted:
                    raise ValueError(
                        "For informed estimation, a fitted HMP model is required."
                    )
                warn(
                    """
                    'informed=True' requests a fast approximate LOOCV procedure.

                    The informed procedure is generally not a statistically valid LOOCV
                    implementation because an initial model fit is used to inform both the
                    left-out participant and the remaining participants.

                    As a result, the fits are not independent and information leakage may
                    occur. This is only acceptable if the initial model fit is based on
                    external information, such as prior literature or an independent task.

                    While computationally efficient, the results should be interpreted as an
                    approximation to proper LOOCV rather than a fully unbiased estimate of
                    out-of-sample performance.
                    """,
                    UserWarning,
                    stacklevel=2,
                )


                if self.model_class is CumulativeMethod and informed:
                    raise ValueError(
                        "'informed=True' is not supported when using CumulativeMethod. "
                    )

        #assume it's a function that will return a fitted hmp model
        elif callable(model):
            if informed:
                raise ValueError(
                    "'informed=True' is not supported when using Function. "
                )
            self.model_class = "function"
        else:
            raise TypeError(
                "model must be a BaseModel or function."
            )

        if pattern is None: #no pattern given
            if self.model_class != "function":
                self.pattern = self.model.pattern
            else:
                self.pattern = None
        elif self.model_class != "function":
            if not np.array_equal(pattern.template, self.model.pattern.template):
                warn(
                    "The pattern provided for LOOCV differs from the pattern used to fit "
                    "the model. The model's pattern will be used and the supplied pattern "
                    "will be ignored.",
                    UserWarning,
                    stacklevel=2,
                )
            self.pattern = self.model.pattern
        else:
            self.pattern = pattern

        if self.pca_cv and informed:
            warn(
                "Cannot recompute PCA and use an informed LOOCV. "
                "Turning PCA computation off"
            )
            self.pca_cv = False

    def fit( #noqa PLR0912
        self,
        data: BaseData | PatternData,
        cpus_cv: int = 1,
        cpus_model: int = 1,
        verbose: bool = True):
        """Calculate LOOCV.

        Rotates over all modalities from the requested dimension.
        First fits models on data without the given modalities and
        then calculates the loglikelihood on the left out modalities.

        Parameters
        ----------
        data : Data to fit the model on. Two options:
            1. BaseData object
            2. PatternData object
            In case of option 1, data is cross-correlated with the pattern in self.pattern.
            If using a 'function' for LOOCV (see init), it is recommended to provide PatternData
            or pattern to reduce RAM requirements.
        cpus_cv : int, optional
            Nr of cpus to use for cross validation. Defaul = 1.
            We recommend using 1 CPU for CV on a laptop or normal PC.
            Only use multiple CPUs if you have *a lot* of memory available.
        cpus_model : int, optional
            Nr of cpus to use for model fitting if cpus_cv == 1,
            otherwise only as single cpu can be used for model
            fitting. cpus_cv takes precedence. Default = 1.
        verbose: bool, optional
            Default = True
        """
        # Only one parallel loop, cv takes precedence:
        if cpus_cv > 1:
            cpus_model = 1

        # Prep data
        data = self._prepare_data(data)

        #if Eliminative/Cumulative, set max_events based on all data
        if self.model_class in [EliminativeMethod, CumulativeMethod]:
            if self.model.max_events is None:
                self.model.max_events = \
                    self.model._compute_max_events(data, self.model.location)

        # Get subjects/recording here to be able to split for multithreading
        if isinstance(data, PatternData):
            self.dimension_idx = np.unique(data.durations[self.dimension].values)
        elif isinstance(data, BaseData):
            self.dimension_idx = np.unique(data.data[self.dimension].values)

        # Step 1, fit models on n-1 subjects for all folds
        if verbose:
            print("Fitting models for n-1 subjects for all folds.")
        modelfits = self._fit_models(data, cpus_cv, cpus_model, verbose)


        # if multiple modelfits are returned per subject, rearrange data so
        # each item of all_modelfits will contain one modelfit for each subject.
        # So for eliminative, all_modelfits[0] will have all n-event subject
        # models.
        if isinstance(modelfits[0], list): #from a function or informed elim
            all_modelfits = []
            for est_idx in range(len(modelfits[0])):
                #each modelfit can also be eliminative or cumulative
                if isinstance(modelfits[0][est_idx], EliminativeMethod):
                    for est_idx2 in range(modelfits[0][est_idx].max_events):
                        all_modelfits.append([modelfit[est_idx].submodels[est_idx2+1]\
                            for modelfit in modelfits])
                elif isinstance(modelfits[0][est_idx], CumulativeMethod):
                    all_modelfits.append([modelfit[est_idx].submodels[-1] for\
                        modelfit in modelfits])
                elif isinstance(modelfits[0][est_idx], EventModel):
                    all_modelfits.append([modelfit[est_idx] for modelfit in modelfits])
        elif isinstance(modelfits[0], EliminativeMethod):
            all_modelfits = []
            for est_idx in range(modelfits[0].min_events, modelfits[0].max_events + 1):
                all_modelfits.append([modelfit.submodels[est_idx] for modelfit in modelfits])
        elif isinstance(modelfits[0], CumulativeMethod):
            all_modelfits = [[modelfit.submodels[-1] for modelfit in modelfits]]
        elif isinstance(modelfits[0], EventModel):
            all_modelfits = [modelfits]

        # Step 2, get loglikelihood from left out subjects
        all_likelihoods = self._get_likelihoods(data, all_modelfits, cpus_cv,
                                                cpus_model, verbose)

        #In case of eliminative, we can concat likelihoods and modelfits
        if self.model_class is EliminativeMethod:
            all_likelihoods = xr.concat(all_likelihoods, dim="n_event")
            all_likelihoods.attrs['n_event'] = np.zeros(all_likelihoods.data.shape).astype(int)
            for ev in range(all_likelihoods.data.shape[0]):
                all_likelihoods.attrs['n_event'][ev,:] =\
                    [modelfit.n_events for modelfit in all_modelfits[ev].data[0,:]]
            all_modelfits = xr.concat(all_modelfits, dim="n_event")
            all_modelfits.attrs['n_event'] = all_likelihoods.attrs['n_event']
        elif len(all_likelihoods) == 1:
            all_likelihoods = all_likelihoods[0]
        if len(all_modelfits) == 1:
            all_modelfits = all_modelfits[0]

        return all_likelihoods, all_modelfits


    def loocv_modelfit( #noqa PLR0912
        self, data, dim, cpus_model=1, verbose=True):
        """Apply LOOCV estimation.

        LOOCV estimation using either the provided model or function,
        while leaving out subject or recording 'dimension'.

        Parameters
        ----------
        data : Data to fit the model on. One of two options:
            1. BaseData
            2. PatternData object.
            In case of option 1, data is cross-correlated with the pattern in self.model.pattern.
            If using a 'function' for LOOCV (see init), it is recommended to provide PatternData
            or pattern to reduce RAM requirements.
        dim : str
            name of the dimension (of subject or recording) to leave out
        cpus_model : int
            nr of cpus to use for model estimation (nr of cpus for cross validation specified
            above)
        verbose : bool

        Returns
        -------
        hmp model
            fitted hmp_model(s) on n-1 subjects/recordings
        """
        if verbose:
            print(f"\tEstimating model for all {self.dimension}s except {dim}")

        # Extract data without left-out dim
        data = data.select_coord(variable=self.dimension, value=dim,
                    method=lambda dim, variable: ~dim.isin(variable))
        if isinstance(data, BaseData) and _is_unprojected(data):
                data.pca_and_variance(**self.pca_kwargs)

        # Fit model on data
        if self.model_class == "function":
            fitted_model = self.model(data, **self.function_kwargs)
        elif not self.informed: #same for Event and Eliminative
            fitted_model = copy.deepcopy(self.model)
            fitted_model.fit(data=data, cpus=cpus_model, verbose= False)
        elif self.model_class is EventModel: #use prev params
            fitted_model = copy.deepcopy(self.model)
            fitted_model.fit(data=data, channel_pars=fitted_model.channel_pars,\
                 time_pars=fitted_model.time_pars, cpus=cpus_model, verbose= False)
        elif self.model_class is EliminativeMethod:
        #use prev params per model
            fitted_model = []
            for n_events in range(1, self.model.max_events + 1):
                fitted_model.append(copy.deepcopy(self.model.submodels[n_events]))
                fitted_model[-1].fit(data=data, \
                    channel_pars=fitted_model[-1].channel_pars, \
                    time_pars=fitted_model[-1].time_pars, cpus=cpus_model, \
                    verbose= False)

        #if pca_cv, attach pca weights to each model
        if self.pca_cv:
            if isinstance(fitted_model, hmp.models.EventModel):
                fitted_model.pca_weights = data.projector.weights
            elif isinstance(fitted_model, hmp.models.CumulativeMethod):
                fitted_model.submodels[-1].pca_weights = data.projector.weights
            elif isinstance(fitted_model, hmp.models.EliminativeMethod):
                for est_idx in range(fitted_model.max_events):
                    fitted_model.submodels[est_idx+1].pca_weights = data.projector.weights
            elif isinstance(fitted_model, list): #from a function or informed elim
                for est_idx in range(len(fitted_model)):
                    #each fitte can also be eliminative or cumulative
                    if isinstance(fitted_model[est_idx], hmp.models.EliminativeMethod):
                        for est_idx2 in range(fitted_model[est_idx].max_events):
                            fitted_model[est_idx].submodels[est_idx2+1].pca_weights =\
                                data.projector.weights
                    elif isinstance(fitted_model[est_idx], hmp.models.CumulativeMethod):
                        fitted_model[est_idx].submodels[-1].pca_weights = data.projector.weights
                    elif isinstance(fitted_model[est_idx], hmp.models.EventModel):
                        fitted_model[est_idx].pca_weights = data.projector.weights

        return fitted_model


    def loocv_loglikelihood(self, data, dim, modelfit, cpus_model=1, verbose=False):
        """Compute the log-likelihood of the fit.

        Calculate loglikelihood of fit on dim using parameters from modelfit,
        either using single model or level based model.

        Parameters
        ----------
        data : Data to fit the model on. One of two options:
            1. BaseData
            2. PatternData object.
            In case of option 1, data is cross-correlated with the pattern in self.model.pattern.
            If using a 'function' for LOOCV (see init), it is recommended to provide PatternData
            or pattern to reduce RAM requirements.
        dim : str
            name of the dimension (subject or recording) to compute likelihood
        modelfit : xarray.Dataset
            modelfit that has parameters to apply.
        cpus_model : int
            Number of cpus to use to fit the models.
        verbose : bool

        Returns
        -------
        likelihood : float
            likelihood computed for the left-out dim
        """
        if verbose:
            print(f"\tCalculating likelihood for {self.dimension} {dim}")

        # Extract data of left-out dim
        data = data.select_coord(variable=self.dimension, value=dim)

        if isinstance(data, BaseData) and _is_unprojected(data): #pca_cv
            whiten = self.pca_kwargs.get('whiten', True)
            common_variance = self.pca_kwargs.get('common_variance', True)
            standardize_recording = self.pca_kwargs.get('standardize_recording', True)
            data.project(Custom(weights=modelfit.pca_weights))
            data.apply_variance_ops(whiten=whiten, common_variance=common_variance,
                                    standardize_recording=standardize_recording)

        # Calculate loglikelihood of model applied on data of participant
        likelihood, _ = modelfit.transform(data, cpus=cpus_model)

        if len(likelihood) == 1:
            return likelihood[0]
        else:
            return likelihood

    def _prepare_data(self, data):
        if isinstance(data, BaseData) and _is_unprojected(data): #PCA not applied
            if self.pca_kwargs is None:
                raise ValueError(
                    "pca_kwargs must be provided whenever PCA needs to be applied"
                )

            if "n_comp" not in self.pca_kwargs:
                raise ValueError(
                    "pca_kwargs must contain 'n_comp' when pca_cv=True."
                )
            data = copy.deepcopy(data)

        if self.pca_cv:
            if not (
                isinstance(data, BaseData)
                and _is_unprojected(data)
            ):
                raise ValueError(
                    "If PCA cross-validation is enabled, data must be provided as "
                    "a non-projected BaseData instance."
                )
        elif isinstance(data, BaseData) and _is_unprojected(data):
            #warn and apply pca
            warn(
                "Non-projected BaseData provided but PCA cross validation not requested. "
                "Continuing by performing PCA on all data, NOT in folds.",
                UserWarning,
                stacklevel=2,
            )
            data.pca_and_variance(**self.pca_kwargs)

        if isinstance(data, BaseData) and \
            not _is_unprojected(data):
            if self.pattern is not None:
                data = PatternData.from_basedata(data, self.pattern)
            else:
                warn(
                    "'function' provided for LOOCV without PatternData or Pattern.\n"
                    "While this is possible, it roughly doubles RAM usage. When\n"
                    "using a function, it is recommended to provide PatternData or pattern.",
                    UserWarning,
                    stacklevel=2,
                )

        return data

    def _fit_models(self, data, cpus_cv, cpus_model, verbose):
        modelfits = []
        if cpus_cv == 1:  # not mp at cv level
            for dim in self.dimension_idx:
                modelfits.append(
                    self.loocv_modelfit(
                        data,
                        dim,
                        cpus_model=cpus_model,
                        verbose=verbose))
        else:  # mp at cv level
            with mp.Pool(processes=cpus_cv) as pool:
                modelfits = pool.starmap(
                    self.loocv_modelfit,
                    zip(
                        itertools.repeat(data),
                        self.dimension_idx,
                        itertools.repeat(1), #cpus_model has to be 1
                        itertools.repeat(verbose)
                    )
                )
        return modelfits

    def _get_likelihoods(self, data, all_modelfits, cpus_cv, cpus_model, verbose):
        all_likelihoods = []
        for est, modelfits in enumerate(all_modelfits):
            if verbose:
                print("Calculating likelihoods.")

            loocv = []
            if cpus_cv == 1:  # no mp for cross validation
                for didx, dim in enumerate(self.dimension_idx):
                    loocv.append(
                        self.loocv_loglikelihood(
                            data,
                            dim,
                            modelfits[didx],
                            cpus_model=cpus_model,
                            verbose=verbose
                        )
                    )
            else:  # mp
                with mp.Pool(processes=cpus_cv) as pool:
                    loocv = pool.starmap(
                        self.loocv_loglikelihood,
                        zip(
                            itertools.repeat(data),
                            self.dimension_idx,
                            modelfits,
                            itertools.repeat(1), #cpus
                            itertools.repeat(verbose),
                        )
                    )

            #format results
            likelihoods = xr.DataArray(
                np.expand_dims(np.array(loocv).astype(np.float64), axis=0),
                dims=("n_event", self.dimension),
                coords={"n_event": np.array([modelfits[0].n_events]),
                    self.dimension: self.dimension_idx},
                name="loo_likelihood"
            )
            likelihoods.attrs['model_class'] = self.model_class
            likelihoods.attrs['base_model'] = self.model
            likelihoods.attrs['dimension'] = self.dimension
            # with a noise model the held-out values are full log-likelihoods (with log p0),
            # each fold whitening the left-out data with its own noise model
            likelihoods.attrs['full_likelihood'] = all(
                getattr(modelfit, "noise", None) is not None for modelfit in modelfits)
            likelihoods.attrs['n_events'] = np.array([modelfit.n_events for modelfit in modelfits])
            if not np.all(likelihoods.n_events==likelihoods.n_events[0]):
                likelihoods['n_event'] = 'variable'
            likelihoods.attrs['informed'] = self.informed

            modelfits_xr = likelihoods.copy()
            modelfits_xr.data = np.expand_dims(np.array(modelfits), axis=0)
            all_modelfits[est] = modelfits_xr
            all_likelihoods.append(likelihoods)

        return all_likelihoods

def get_average_fit_eventprobs(modelfits, data: PatternData):
    """
    Return average modelfit(s) and eventprobs from list of fitted models.

    Parameters
    ----------
    modelfits : xr.DataArray
        output from LOOCV.fit(..), can be a 1d array or a 2d array. In the
        latter case, an average is provided for every row. If there are
        modelfits with different numbers of events in a row, the average
        per event number is returned.
    data : PatternData
        Data to transform given average modelfit.
    """
    all_averages = []
    for row in modelfits:
        rowsqueezed = np.squeeze(row)
        ev_nrs = np.unique(rowsqueezed.n_events)
        all_averages_row = []
        for ev_nr in ev_nrs:
            subrow = rowsqueezed[rowsqueezed.n_events==ev_nr]
            average_modelfit = copy.deepcopy(subrow[0].item())
            if len(subrow) > 1:
                for subject in subrow[1:]:
                    average_modelfit.time_pars += subject.item().time_pars
                    average_modelfit.channel_pars += subject.item().channel_pars
                average_modelfit.time_pars /= len(subrow)
                average_modelfit.channel_pars /= len(subrow)
            all_averages_row.append(average_modelfit)
        if len(all_averages_row) == 1:
            all_averages_row = all_averages_row[0]
        all_averages.append(all_averages_row)

    all_eventprobs = []
    if isinstance(all_averages[0], list):
        all_eventprobs_row = []
        for row in all_averages:
            for average in row:
                _, eventprobs = average.transform(data)
                all_eventprobs_row.append(eventprobs)
            all_eventprobs.append(all_eventprobs_row)
    else:
        for average in all_averages:
            _, eventprobs = average.transform(data)
            all_eventprobs.append(eventprobs)

    return all_averages, all_eventprobs

def _is_unprojected(data):
    return (
        not hasattr(data, "projector")
        or isinstance(data.projector, Identity)
    )


SELECTION_TESTS = ("wilcoxon", "sign", "t-test")


def select_n_events(loocv_likelihoods: xr.DataArray, test: str = "wilcoxon",
                    alpha: float = 0.05) -> tuple[int, list]:
    """
    Choose the number of events from leave-one-out log-likelihoods with a forward rule.

    Start at the smallest number of events. For each left-out subject (or recording) take the
    held-out gain of one more event, ``F_test(I + 1) - F_test(I)``, and move to ``I + 1`` if a
    one-sided test of these gains is significant at ``alpha``. Stop at the first step that is
    not. ``test="wilcoxon"`` is the one-sided Wilcoxon signed-rank test on the gains, which
    worked best in our simulations with the noise model.
    ``"sign"`` is the one-sided sign test (binomial test on the number of positive gains) and
    ``"t-test"`` the one-sided one-sample t-test. The folds share most of their training data,
    so the gains are not independent and the p-values are a heuristic, not exact error rates.
    With a noise model the held-out values should be full log-likelihoods (see ``LOOCV``).

    Parameters
    ----------
    loocv_likelihoods : xr.DataArray
        Held-out log-likelihoods with dimensions ("n_event", subject or recording), as returned
        by ``LOOCV.fit`` for an ``EliminativeMethod`` or concatenated over ``n_event``.
    test : str, optional
        One of ``SELECTION_TESTS``. Default is ``"wilcoxon"``.
    alpha : float, optional
        Significance level of each step. Default is 0.05.

    Returns
    -------
    n_events : int
        The selected number of events.
    steps : list of dict
        One entry per tested step, with ``from``, ``to``, ``n_positive`` (number of positive
        gains), ``median_gain``, ``test``, ``p_value`` and ``accepted``.

    Raises
    ------
    ValueError
        If ``test`` is not known or the data have no "n_event" dimension.
    """
    if test not in SELECTION_TESTS:
        raise ValueError(f"test must be one of {SELECTION_TESTS}, got {test!r}.")
    if "n_event" not in loocv_likelihoods.dims:
        raise ValueError("loocv_likelihoods needs an 'n_event' dimension.")
    data = loocv_likelihoods.dropna("n_event", how="all").sortby("n_event")
    candidates = [int(x) for x in data.n_event.values]
    current, steps = candidates[0], []
    for nxt in candidates[1:]:
        gains = np.asarray(data.sel(n_event=nxt).values - data.sel(n_event=current).values,
                           float)
        p_value = _one_sided_p(gains, test)
        accepted = bool(p_value < alpha)
        steps.append({"from": current, "to": nxt, "n_positive": int(np.sum(gains > 0)),
                      "median_gain": float(np.median(gains)), "test": test,
                      "p_value": float(p_value), "accepted": accepted})
        if not accepted:
            break
        current = nxt
    return current, steps


def _one_sided_p(gains, test):
    """One-sided p-value that the gains are positive (nan gains count as losses)."""
    from scipy import stats  # noqa: PLC0415

    gains = np.where(np.isfinite(gains), gains, -np.inf)
    if test == "sign":
        return float(stats.binomtest(int(np.sum(gains > 0)), len(gains), 0.5,
                                     alternative="greater").pvalue)
    if not np.all(np.isfinite(gains)) or np.all(gains == 0):
        return 1.0
    if test == "wilcoxon":
        return float(stats.wilcoxon(gains, alternative="greater").pvalue)
    if np.std(gains) == 0:
        return 0.0 if gains[0] > 0 else 1.0
    return float(stats.ttest_1samp(gains, 0.0, alternative="greater").pvalue)
