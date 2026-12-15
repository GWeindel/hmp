"""Tests for the VAR noise model and the whitened evidence (``hmp.noise``)."""

import warnings

import numpy as np
import pytest
import xarray as xr
from scipy.stats import multivariate_normal

from hmp.models import EventModel
from hmp.models.event import whitened_topographies
from hmp.noise import (
    VARNoise,
    default_order,
    lag_moments,
    least_squares_var,
    project_covariance,
    sigma_floor,
)
from hmp.patterndata import PatternData, _adjust_template, select_indices
from hmp.patterns import HalfSine

SFREQ = 100
HISTORY = 6


def var_series(rng, coefs, sigma, n):
    """One VAR series of length n (after a burn-in)."""
    order, n_comp = coefs.shape[0], sigma.shape[0]
    chol = np.linalg.cholesky(sigma)
    x = np.zeros((n + 200, n_comp))
    for t in range(n + 200):
        x[t] = chol @ rng.standard_normal(n_comp)
        for k in range(1, min(order, t) + 1):
            x[t] += coefs[k - 1] @ x[t - k]
    return x[200:]


def toy_data(n_trials=8, seed=0, mags=None, coefs=None, min_dur=30, max_dur=50):
    """PatternData with series and history, VAR(2) noise and optional events at random times."""
    rng = np.random.default_rng(seed)
    pattern = HalfSine(width=50)
    template = _adjust_template(SFREQ, pattern)
    width = len(template)
    b = template / np.linalg.norm(template)
    if coefs is None:
        coefs = np.array([[[0.5, 0.1], [0.0, 0.3]], [[-0.2, 0.0], [0.05, 0.1]]])
    sigma = np.array([[1.0, 0.3], [0.3, 0.8]])
    durs = rng.integers(min_dur, max_dur, n_trials)
    series, cross_corr, times = [], [], []
    for dur in durs:
        y = var_series(rng, coefs, sigma, HISTORY + dur + width - 1)
        t_ev = []
        if mags is not None:
            t_ev = np.sort(rng.choice(np.arange(dur), len(mags), replace=False))
            for t0, mag in zip(t_ev, mags):
                y[HISTORY + t0 : HISTORY + t0 + width] += np.outer(b, mag)
        windows = np.lib.stride_tricks.sliding_window_view(y[HISTORY:], width, axis=0)
        series.append(y)
        cross_corr.append(windows @ template)
        times.append(t_ev)
    ends = np.cumsum(durs) - 1
    durations = xr.DataArray(durs, dims="trial", coords={"trial": np.arange(n_trials)},
                             attrs={"sfreq": SFREQ})
    pdata = PatternData(durations=durations, starts=ends - durs + 1, ends=ends, sfreq=SFREQ,
                        pattern=pattern, template=template, cross_corr=np.vstack(cross_corr),
                        history=HISTORY, series=np.vstack(series))
    return pdata, times


def white(order, scale, n_comp=2):
    """A VAR with no lags (white noise) and covariance scale * I."""
    return VARNoise(order=order, coefs=np.zeros((order, n_comp, n_comp)),
                    sigma=scale * np.eye(n_comp))


def test_default_order_and_errors():
    """200 ms of lags by default, clear errors without history or fit."""
    assert default_order(100) == 20 and default_order(250) == 50
    pdata, _ = toy_data()
    with pytest.raises(ValueError, match="history"):
        VARNoise(order=HISTORY + 1).fit(pdata)
    no_series = PatternData(pdata.durations, pdata.starts, pdata.ends, pdata.sfreq,
                            pdata.pattern, pdata.template, pdata.cross_corr)
    with pytest.raises(ValueError, match="series"):
        VARNoise(order=2).fit(no_series)
    with pytest.raises(ValueError, match="not fitted"):
        VARNoise(order=2).whiten(pdata)
    assert not VARNoise().is_fitted


def test_reduces_to_current_evidence():
    """p = 0: Sigma = I gives the unit-norm evidence, Sigma = I / ||t||^2 gives hmp's exactly."""
    pdata, _ = toy_data(mags=[np.array([2.0, 0.0]), np.array([0.0, 2.0])])
    tnorm = np.linalg.norm(pdata.template)
    unit = white(0, 1.0).whiten(pdata)
    assert np.allclose(unit.cross_corr, pdata.cross_corr / tnorm, atol=1e-12)
    assert np.allclose(unit.self_terms[unit.observed], np.eye(2), atol=1e-12)
    same = white(0, tnorm**-2).whiten(pdata)
    assert np.allclose(same.cross_corr, pdata.cross_corr * tnorm, atol=1e-12)
    # the event log-evidence (and so every fit) is hmp's, with omega scaled by 1 / ||t||
    omega = np.array([[1.5, -0.3], [0.2, 1.1]])
    model = EventModel(n_events=2)
    time_pars = np.array([[2, 6.0], [2, 6.0], [2, 6.0]])
    mask = np.ones(len(pdata.starts), dtype=bool)
    ref = model.estim_probs(pdata, omega, time_pars, subset_epochs=mask)
    new = model.estim_probs(same, omega / tnorm, time_pars, subset_epochs=mask)
    assert np.allclose(new[2], ref[2], atol=1e-10, rtol=0)
    assert np.allclose(new[1], ref[1], atol=1e-12)
    fit_ref = EventModel(n_events=2, scale_update="exact")
    fit_new = EventModel(n_events=2, scale_update="exact")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lkh_ref, _ = fit_ref.fit_transform(pdata, verbose=False)
        lkh_new, _ = fit_new.fit_transform(same, verbose=False)
    assert np.isclose(lkh_ref[0], lkh_new[0], rtol=1e-9)
    assert np.allclose(fit_ref.channel_pars, fit_new.channel_pars * tnorm, rtol=1e-6)


def test_whitened_template_filters_an_event():
    """Filtering one noise-free event gives D_l omega, the whitened template times omega."""
    pdata, _ = toy_data(n_trials=1)
    noise = VARNoise(order=2).fit(pdata)
    width = len(pdata.template)
    b = pdata.template / np.linalg.norm(pdata.template)
    omega = np.array([1.0, -2.0])
    y = np.zeros((HISTORY + 30, 2))
    y[HISTORY + 4 : HISTORY + 4 + width] = np.outer(b, omega)
    e = noise.innovations(y, HISTORY)
    whitened = noise.whitened_template(pdata.template)
    expected = np.zeros_like(e)
    expected[4 : 4 + len(whitened)] = whitened @ omega
    assert np.allclose(e, expected, atol=1e-12)


def test_log_likelihood_identity_with_trial_end():
    """log N(innovations of y - s) = log p0 + omega' h - 0.5 omega' E omega, also at the end."""
    pdata, _ = toy_data(n_trials=3, seed=2)
    noise = VARNoise(order=3).fit(pdata)
    wdata = noise.whiten(pdata)
    starts, ends = pdata.series_bounds()
    b = pdata.template / np.linalg.norm(pdata.template)
    width = len(b)
    omega = np.array([0.7, -1.2])
    log_p0 = noise.log_p0(pdata)
    sigma = noise.sigma
    for trial in range(3):
        y = pdata.series[starts[trial] : ends[trial] + 1]
        n_pos = int(pdata.durations.values[trial])
        for t0 in (0, n_pos // 2, n_pos - 5, n_pos - 1):  # the last ones are cut by the end
            s = np.zeros_like(y)
            s[HISTORY + t0 : HISTORY + t0 + width] = np.outer(b, omega)
            resid = (y - s)[HISTORY:].copy()
            for k in range(1, noise.order + 1):
                resid -= (y - s)[HISTORY - k : len(y) - k] @ noise.coefs[k - 1].T
            direct = multivariate_normal(np.zeros(2), sigma).logpdf(resid).sum()
            row = pdata.starts[trial] + t0
            h, a = wdata.cross_corr[row], wdata.observed[row]
            split = log_p0[trial] + omega @ h - 0.5 * omega @ wdata.self_terms[a] @ omega
            assert np.isclose(direct, split, rtol=1e-12, atol=1e-9)
        assert wdata.observed[pdata.ends[trial]] == width  # last position keeps the template


def test_least_squares_var():
    """Least squares equals a direct regression on the lagged data and recovers a known VAR."""
    coefs = np.array([[[0.5, 0.1], [0.0, 0.3]], [[-0.2, 0.0], [0.05, 0.1]]])
    pdata, _ = toy_data(n_trials=40, seed=3, coefs=coefs, min_dur=150, max_dur=200)
    noise = VARNoise(order=2).fit(pdata)
    starts, ends = pdata.series_bounds()
    rows, targets = [], []
    for start, end in zip(starts, ends):
        y = pdata.series[start : end + 1]
        for t in range(HISTORY, len(y)):
            rows.append(np.r_[y[t - 1], y[t - 2]])
            targets.append(y[t])
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(targets), rcond=None)
    assert np.allclose(np.concatenate(list(noise.coefs), axis=1), sol.T, atol=1e-10)
    resid = np.array(targets) - np.array(rows) @ sol
    assert np.allclose(noise.sigma, resid.T @ resid / len(resid), atol=1e-10)
    assert np.allclose(noise.coefs, coefs, atol=0.05)
    moments, n = lag_moments(pdata.series, starts, ends, HISTORY, 0)
    coefs0, sigma0 = least_squares_var(moments, n, 2)
    assert coefs0.shape == (0, 2, 2) and np.allclose(sigma0, moments / n)


def test_whitened_fit_and_subsets():
    """A fit on whitened data runs, and subsets keep the evidence tables."""
    mags = [np.array([3.0, 0.0]), np.array([0.0, 3.0])]
    pdata, _ = toy_data(n_trials=12, seed=4, mags=mags, min_dur=40, max_dur=70)
    wdata = VARNoise(order=4).fit(pdata).whiten(pdata)
    assert wdata.noise is not None and wdata.cross_corr.dtype == np.float64
    model = EventModel(n_events=2, location=30, scale_update="exact")
    with pytest.warns(UserWarning, match="shorter than the pattern"):
        lkh, probs = model.fit_transform(wdata, verbose=False)
    assert np.isfinite(lkh[0]) and np.allclose(probs.sum("sample"), 1)
    sub = select_indices(np.array([3, 1]), wdata)
    for new, old in enumerate([3, 1]):
        rows_new = slice(sub.starts[new], sub.ends[new] + 1)
        rows_old = slice(wdata.starts[old], wdata.ends[old] + 1)
        assert np.array_equal(sub.observed[rows_new], wdata.observed[rows_old])
        assert np.array_equal(sub.cross_corr[rows_new], wdata.cross_corr[rows_old])
    assert sub.self_terms is wdata.self_terms and sub.noise is wdata.noise


def test_whitened_topographies_without_posterior_mass():
    """An event without posterior mass keeps its topography instead of failing (one-event fits)."""
    mags = [np.array([3.0, 0.0])]
    pdata, _ = toy_data(n_trials=6, seed=5, mags=mags, min_dur=40, max_dur=70)
    wdata = VARNoise(order=4).fit(pdata).whiten(pdata)
    trials = np.arange(len(wdata.starts))
    max_dur = int(np.max(wdata.durations.values))
    probs = np.zeros((len(trials), max_dur, 1))
    current = np.array([[0.5, -0.2]])
    assert np.array_equal(whitened_topographies(wdata, probs, trials, current), current)
    assert np.array_equal(whitened_topographies(wdata, probs, trials), np.zeros((1, 2)))
    probs[:, 10, 0] = 1.0
    omega = whitened_topographies(wdata, probs, trials, current)
    assert np.all(np.isfinite(omega)) and not np.array_equal(omega, current)


def test_project_covariance():
    """Small or negative eigenvalues are raised to the floor, a good covariance is unchanged."""
    rng = np.random.default_rng(2)
    vecs = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    sigma = (vecs * np.array([2.0, 1.0, -1e-12])) @ vecs.T
    floor = sigma_floor(sigma)
    projected, n_raised = project_covariance(sigma, floor)
    assert n_raised == 1
    assert np.isclose(np.linalg.eigvalsh(projected)[0], floor)
    assert np.allclose(np.linalg.eigvalsh(projected)[1:], [1.0, 2.0])
    good = (vecs * np.array([2.0, 1.0, 0.5])) @ vecs.T
    same, n_raised = project_covariance(good, sigma_floor(good))
    assert n_raised == 0 and same is good


def test_singular_noise_fit_is_refused():
    """Data with fewer independent dimensions than components give a clear error."""
    mags = [np.array([3.0, 0.0])]
    for make in ("copy", "lag"):
        pdata, _ = toy_data(n_trials=6, seed=6, mags=mags, min_dur=40, max_dur=70)
        if make == "copy":  # the lagged moments are singular
            pdata.series[:, 1] = pdata.series[:, 0]
        else:  # the second component is the first one, one sample later
            pdata.series[1:, 1] = pdata.series[:-1, 0]
        with pytest.raises(ValueError, match="cannot be fitted"):
            VARNoise(order=1).fit(pdata)
