"""Tests for the sampling of event times given the parameters (forward-backward sampling)."""

import warnings

import numpy as np
import pytest
from scipy import stats
from test_overlap import brute_force, toy

from hmp import overlap
from hmp.models import EventModel
from hmp.models.event import whitened_log_evidence


def inputs(wdata, omega, model, time_pars):
    """Log-evidence, positions and pmfs of the toy data for the sampler."""
    n_events = omega.shape[0]
    n_max = int(wdata.durations.max())
    logev = np.zeros((len(wdata.starts), n_max, n_events))
    for n, (s, e) in enumerate(zip(wdata.starts, wdata.ends)):
        logev[n, : e - s + 1] = whitened_log_evidence(wdata.cross_corr[s : e + 1],
                                                      wdata.observed[s : e + 1],
                                                      wdata.self_terms, omega)
    pmf = model.location_pdf(time_pars, n_max, n_events + 1, wdata.sfreq, np.float64)
    return logev, wdata.durations.values, [pmf[:, j] for j in range(n_events + 1)]


def chi_square_p(draws, cfg, prob):
    """Pearson chi-square p-value of drawn configurations against their exact probabilities."""
    index = {tuple(c): i for i, c in enumerate(cfg)}
    counts = np.zeros(len(cfg))
    for d in draws:
        counts[index[tuple(d)]] += 1  # a configuration with zero probability raises a KeyError
    expected = prob * len(draws)
    big = expected >= 5
    obs = np.r_[counts[big], counts[~big].sum()]
    exp = np.r_[expected[big], expected[~big].sum()]
    keep = exp > 0
    return stats.chisquare(obs[keep], exp[keep] * obs[keep].sum() / exp[keep].sum()).pvalue


CASES = [  # VAR order, events, seed, trial lengths, location (ms)
    (10, 3, 11, (34, 40), 60),
    (20, 4, 12, (34, 38), 60),
    (6, 3, 13, (22, 26), 30),
]


@pytest.mark.parametrize(("order", "n_events", "seed", "lengths", "location"), CASES)
def test_draws_follow_brute_force(order, n_events, seed, lengths, location):  # noqa: PLR0913, PLR0917
    """Drawn configurations follow the brute-force posterior, the model without overlap does not."""
    wdata, noise, omega = toy(order, n_events, seed, lengths, amp=3.0)
    model = EventModel(n_events=n_events, location=location, location_mode="renormalize")
    mean = wdata.durations.values.mean() / (n_events + 1)
    time_pars = np.array([[2, mean / 2]] * (n_events + 1))
    logev, n_pos, pmfs = inputs(wdata, omega, model, time_pars)
    brute_force(wdata, noise, omega, pmfs)
    xs = overlap.overlap_tables(noise.cross_terms(wdata.template), omega)
    len_event = len(wdata.template) + order
    rng = np.random.default_rng(seed)
    draws = overlap.sample_event_times(logev, n_pos, pmfs, xs, len(wdata.template), len_event,
                                       n_draws=4000, rng=rng)
    wrong = overlap.sample_event_times(logev, n_pos, pmfs, {}, len(wdata.template), len_event,
                                       n_draws=4000, rng=rng)
    p_right, p_wrong = [], []
    for n, (cfg, w, _, _) in enumerate(brute_force.post):
        p_right.append(chi_square_p(draws[n], cfg, w))
        p_wrong.append(chi_square_p(wrong[n], cfg, w))
    n_trials = len(p_right)
    assert min(p_right) * n_trials > 0.01, p_right  # Bonferroni over trials
    assert min(p_wrong) * n_trials < 0.01, p_wrong  # negative control: overlap terms left out
    assert np.all(np.diff(draws, axis=2) > 0)
    durations = overlap.stage_durations(draws, n_pos)
    assert np.all(durations.sum(axis=2) == (n_pos - 1)[:, None])


def test_model_sampling_matches_marginals():
    """EventModel.sample_event_times agrees with the event probabilities, also without noise."""
    wdata, _, _ = toy(4, 2, 21, (60, 80), n_trials=8, amp=3.0)
    for noise in (None, "var"):
        kwargs = {} if noise is None else {"noise": overlap_noise(), "noise_rounds": 1}
        model = EventModel(n_events=2, location=60, max_iteration=20, **kwargs)
        data = wdata if noise is not None else plain(wdata)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(data, verbose=False)
        _, probs = model.transform(data)
        times = model.sample_event_times(data, n_draws=3000, seed=1)
        assert times.dims == ("trial", "draw", "event")
        pos = np.arange(probs.shape[1])
        for event in range(2):
            mean = probs.values[:, :, event] @ pos
            sd = np.sqrt(probs.values[:, :, event] @ pos**2 - mean**2)
            z = (times.values[:, :, event].mean(1) - mean) / (sd / np.sqrt(3000))
            assert np.all(np.abs(z) < 5), z
    with pytest.raises(ValueError, match="fitted"):
        EventModel(n_events=2).sample_event_times(wdata)


def overlap_noise():
    """Return a VAR noise model of order 4 (fitted by the model)."""
    from hmp.noise import VARNoise  # noqa: PLC0415

    return VARNoise(order=4)


def plain(wdata):
    """Return the same trials without whitening (hmp's evidence from the series)."""
    from hmp.patterndata import PatternData  # noqa: PLC0415

    starts, ends = wdata.series_bounds()
    width = len(wdata.template)
    cc = np.vstack([np.lib.stride_tricks.sliding_window_view(
        wdata.series[s + wdata.history : e + 1], width, axis=0) @ wdata.template
        for s, e in zip(starts, ends)])
    return PatternData(wdata.durations, wdata.starts, wdata.ends, wdata.sfreq, wdata.pattern,
                       wdata.template, cc, history=wdata.history, series=wdata.series)
