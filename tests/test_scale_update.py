"""Tests for the exact M step of the stage scales (``scale_update="exact"``, issue #336)."""

import itertools

import numpy as np
import pytest
import xarray as xr

from hmp.distributions import (
    SCALE_UPDATES,
    Gamma,
    Lognormal,
    Wald,
    Weibull,
    check_scale_update,
    pmf_mean,
    scale_for_histogram,
    scale_for_mean,
)
from hmp.models import CumulativeMethod, EliminativeMethod, EventModel
from hmp.patterndata import PatternData, _adjust_template
from hmp.patterns import HalfSine

SFREQ = 100


def toy_pattern_data(n_trials=6, n_dims=2, seed=0, min_dur=40, max_dur=70, signal=None):
    """Small PatternData with random cross-correlation values (float64)."""
    rng = np.random.default_rng(seed)
    durs = rng.integers(min_dur, max_dur, n_trials)
    ends = np.cumsum(durs) - 1
    cross_corr = rng.standard_normal((durs.sum(), n_dims))
    if signal is not None:  # add one bump per event at random but ordered times
        starts = ends - durs + 1
        for start, dur in zip(starts, durs):
            times = np.sort(rng.choice(np.arange(2, dur - 2), len(signal), replace=False))
            for t, mag in zip(times, signal):
                cross_corr[start + t] += mag
    durations = xr.DataArray(durs, dims="trial", coords={"trial": np.arange(n_trials)},
                             attrs={"sfreq": SFREQ})
    pattern = HalfSine(width=50)
    return PatternData(durations=durations, starts=ends - durs + 1, ends=ends,
                       cross_corr=cross_corr, pattern=pattern,
                       template=_adjust_template(SFREQ, pattern), sfreq=SFREQ)


def brute_force(model, pdata, channel_pars, time_pars):
    """Enumerate all event-time configurations: log-likelihoods, marginals and histograms."""
    n_events = channel_pars.shape[0]
    durs = pdata.durations.values
    max_dur = int(durs.max())
    pmf = model.location_pdf(time_pars, max_dur, n_events + 1, SFREQ, np.float64)
    lls, hist = [], np.zeros((max_dur, n_events + 1))
    gammas = np.zeros((len(durs), max_dur, n_events))
    for trial, (start, dur) in enumerate(zip(pdata.starts, durs)):
        cc = pdata.cross_corr[start : start + dur]
        gains = np.exp(cc @ channel_pars.T - 0.5 * np.sum(channel_pars**2, axis=1))
        total, joint = 0.0, []
        for times in itertools.product(range(dur), repeat=n_events):
            stages = np.diff(np.r_[0, times, dur - 1])
            if np.any(stages < 0):
                continue
            prob = np.prod(pmf[stages, np.arange(n_events + 1)])
            prob *= np.prod(gains[list(times), np.arange(n_events)])
            if prob > 0:
                joint.append((times, stages, prob))
                total += prob
        lls.append(np.log(total))
        for times, stages, prob in joint:
            hist[stages, np.arange(n_events + 1)] += prob / total
            gammas[trial, list(times), np.arange(n_events)] += prob / total
    return np.array(lls), gammas, hist


def all_trials(pdata):
    """Boolean mask that selects every trial."""
    return np.ones(len(pdata.starts), dtype=bool)  # boolean mask selects every trial


def test_check_scale_update():
    """Known rules pass, anything else raises, the default is unchanged."""
    for rule in SCALE_UPDATES:
        assert check_scale_update(rule) == rule
    with pytest.raises(ValueError, match="scale_update"):
        check_scale_update("moment")
    with pytest.raises(ValueError):
        EventModel(n_events=2, scale_update="moment")
    assert EventModel(n_events=2).scale_update == "mean"
    elim = EliminativeMethod(scale_update="exact")
    assert elim.get_event_model(2, 1).scale_update == "exact"
    assert CumulativeMethod(scale_update="exact").scale_update == "exact"


@pytest.mark.parametrize("location_mode", ["truncate", "renormalize"])
@pytest.mark.parametrize("n_events", [1, 2, 3])
def test_stage_histograms_brute_force(location_mode, n_events):
    """Histograms from the forward pass and w = eventprobs / pred equal full enumeration."""
    pdata = toy_pattern_data(n_trials=3, min_dur=9, max_dur=14, seed=n_events)
    model = EventModel(n_events=n_events, location=20, location_mode=location_mode,
                       distribution=Lognormal(shape=0.5), scale_update="exact")
    rng = np.random.default_rng(1)
    channel_pars = rng.standard_normal((n_events, 2))
    time_pars = np.column_stack([np.full(n_events + 1, 0.5), rng.uniform(2, 5, n_events + 1)])
    lkh, eventprobs, trial_lkh, stats = model.estim_probs(
        pdata, channel_pars, time_pars, subset_epochs=all_trials(pdata))
    lls, gammas, hist = brute_force(model, pdata, channel_pars, time_pars)
    assert np.allclose(trial_lkh, lls, atol=1e-12, rtol=0)
    assert np.allclose(eventprobs, gammas, atol=1e-12, rtol=0)
    assert np.allclose(stats["stage_hist"], hist, atol=1e-12, rtol=0)
    # every stage has exactly one duration per trial
    assert np.allclose(stats["stage_hist"].sum(axis=0), len(pdata.starts))


def test_histogram_mean_matches_event_times():
    """The mean of each histogram equals the difference of the expected event times."""
    pdata = toy_pattern_data(seed=4)
    model = EventModel(n_events=3, location=60, location_mode="renormalize",
                       distribution=Weibull(shape=1.5), scale_update="exact")
    channel_pars = np.random.default_rng(2).standard_normal((3, 2))
    time_pars = np.array([[1.5, 10.0], [1.5, 6.0], [1.5, 8.0], [1.5, 10.0]])
    _, eventprobs, _, stats = model.estim_probs(
        pdata, channel_pars, time_pars, subset_epochs=all_trials(pdata))
    times = np.arange(eventprobs.shape[1]) @ eventprobs.mean(axis=0)
    expected = np.diff(np.r_[0, times, pdata.durations.values.mean() - 1])
    means = np.arange(len(stats["stage_hist"])) @ stats["stage_hist"] / len(pdata.starts)
    assert np.allclose(means, expected, atol=1e-10, rtol=0)


def expected_log_pmf(model, stage, scale, hist, n_stages, max_dur):
    """Return the expected log-pmf of one stage, sum_d hist[d] log pmf[d]."""
    pmf = model._single_stage_pmf(stage, scale, n_stages, max_dur, SFREQ)
    used = hist > 0
    return np.sum(hist[used] * np.log(pmf[used]))


@pytest.mark.parametrize("location_mode", ["truncate", "renormalize"])
@pytest.mark.parametrize("distribution", [Gamma(), Gamma(shape=3), Lognormal(shape=0.6),
                                          Wald(shape=4.0), Weibull(shape=2.0)])
def test_exact_update_is_stationary(location_mode, distribution, monkeypatch):
    """At the new scale the gradient of the expected log-pmf is zero, and it is a maximum."""
    pdata = toy_pattern_data(seed=5)
    n_events = 3
    model = EventModel(n_events=n_events, location=60, location_mode=location_mode,
                       distribution=distribution, scale_update="exact")
    model.n_dims = 2
    channel_pars = np.random.default_rng(3).standard_normal((n_events, 2))
    shape = distribution.shape
    time_pars = np.array([[shape, distribution.mean_to_scale(m)] for m in (15, 8, 12, 15)])
    # the gamma update only needs the means, ask for the histograms anyway to check it
    monkeypatch.setattr(model, "_needs_stage_histograms", lambda: True)
    _, eventprobs, _, stats = model.estim_probs(
        pdata, channel_pars, time_pars, subset_epochs=all_trials(pdata))
    hist = stats["stage_hist"]
    trials = np.arange(len(pdata.starts))
    _, new_pars = model.get_channel_time_parameters_expectation(
        pdata, eventprobs, trials, stage_hist=hist)
    max_dur = int(pdata.durations.max())
    for stage in range(n_events + 1):
        scale = new_pars[stage, 1]

        def q_log(log_s, stage=stage):
            return expected_log_pmf(model, stage, np.exp(log_s), hist[:, stage], n_events + 1,
                                    max_dur)

        step = 1e-5
        grad = (q_log(np.log(scale) + step) - q_log(np.log(scale) - step)) / (2 * step)
        assert abs(grad) < 1e-5 * len(trials), (stage, grad)
        for factor in (0.9, 0.99, 1.01, 1.1):
            assert q_log(np.log(scale)) >= q_log(np.log(scale * factor))


def test_scale_for_mean_and_histogram_helpers():
    """Moment matching hits the target mean, and bounds are returned outside the range."""
    grid = np.arange(200)

    def pmf_of_scale(scale):
        p = grid * np.exp(-grid / scale)
        return p / p.sum()

    scale = scale_for_mean(pmf_of_scale, 37.25, (1e-3, 2000))
    assert np.isclose(pmf_mean(pmf_of_scale(scale)), 37.25, atol=1e-9)
    # below the reachable means: the smallest scale at which the pmf does not underflow
    with pytest.warns(RuntimeWarning, match="shortest mean"):
        low = scale_for_mean(pmf_of_scale, -1, (1e-3, 2000))
    assert 1e-3 < low < 0.01 and np.isfinite(pmf_mean(pmf_of_scale(low)))
    with pytest.warns(RuntimeWarning, match="longest mean"):
        assert np.isclose(scale_for_mean(pmf_of_scale, 500, (1e-3, 2000)), 2000)
    assert np.isnan(pmf_mean(np.zeros(3)))
    hist = pmf_of_scale(12.0) * 50
    assert np.isclose(scale_for_histogram(pmf_of_scale, hist, (1e-3, 2000)), 12.0, rtol=1e-6)
    # a better start value is kept
    assert scale_for_histogram(pmf_of_scale, hist, (20, 2000), start=12.0) == 12.0


@pytest.mark.parametrize("location_mode", ["truncate", "renormalize"])
@pytest.mark.parametrize("distribution", [Gamma(), Lognormal(shape=0.6)])
def test_exact_em_never_decreases(location_mode, distribution):
    """With the exact update the log-likelihood never drops during EM, even at a tight tolerance."""
    pdata = toy_pattern_data(n_trials=12, seed=7, min_dur=50, max_dur=90,
                             signal=[np.array([3.0, 0.0]), np.array([0.0, 3.0])])
    model = EventModel(n_events=2, location=60, location_mode=location_mode,
                       distribution=distribution, scale_update="exact", tolerance=1e-12,
                       max_iteration=200)
    model.fit(pdata, verbose=False)
    traces = model.traces.ravel()
    assert len(traces) > 10
    assert np.all(np.diff(traces) >= -1e-12 * np.abs(traces[:-1])), np.diff(traces).min()
    assert model.time_pars.dtype == np.float64
    assert model.channel_pars.dtype == np.float64
