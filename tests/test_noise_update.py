"""Tests for the noise update from the trials (exact least-squares step on expected moments)."""

import warnings

import numpy as np
import pytest
from test_overlap import configurations, toy

from hmp import overlap
from hmp.models import EventModel
from hmp.models.event import whitened_log_evidence
from hmp.noise import VARNoise, expected_moments, least_squares_var, template_tables
from hmp.patterndata import select_indices


def edge_pmfs(n_max, n_events):
    """Stage pmfs that put the first event near the trial start and the last near the end."""
    first = np.zeros(n_max)
    first[:3] = [0.5, 0.3, 0.2]
    last = np.zeros(n_max)
    last[:3] = [0.4, 0.35, 0.25]
    gaps = np.arange(n_max)
    inner = np.where(gaps >= 6, np.exp(-(gaps - 6) / 4.0), 0.0)
    return [first] + [inner / inner.sum()] * (n_events - 1) + [last]


def posterior(wdata, noise, omega, pmfs):
    """Return the forward-backward output and the brute-force configuration weights."""
    n_events = omega.shape[0]
    n_max = int(wdata.durations.max())
    logev = np.zeros((len(wdata.starts), n_max, n_events))
    for n, (s, e) in enumerate(zip(wdata.starts, wdata.ends)):
        logev[n, : e - s + 1] = whitened_log_evidence(wdata.cross_corr[s : e + 1],
                                                      wdata.observed[s : e + 1],
                                                      wdata.self_terms, omega)
    xs = overlap.overlap_tables(noise.cross_terms(wdata.template), omega)
    res = overlap.forward_backward(logev, wdata.durations.values, pmfs, xs,
                                   len(wdata.template), wdata.self_terms.shape[0] - 1)
    weights = []
    for n in range(len(wdata.starts)):
        cfg, log_prior = configurations(pmfs, n_events, int(wdata.durations.values[n]))
        v = log_prior + logev[n][cfg, np.arange(n_events)].sum(1)
        for order in range(1, n_events):
            for k in range(n_events - order):
                dist = cfg[:, k + order] - cfg[:, k]
                n_obs = np.minimum(wdata.self_terms.shape[0] - 1,
                                   wdata.durations.values[n] + len(wdata.template) - 1 - cfg[:, k])
                near = dist < xs[order][k].shape[1]
                v[near] -= xs[order][k][n_obs[near], dist[near]]
        w = np.exp(v - v.max())
        weights.append((cfg, w / w.sum()))
    return res, weights


def brute_moments(wdata, omega, weights, order):
    """Sum over configurations of w * sum_t z z', with z the lagged residual (no signal before)."""
    b = wdata.template / np.linalg.norm(wdata.template)
    width = len(b)
    starts, ends = wdata.series_bounds()
    total, count = 0.0, 0
    for n, (cfg, w) in enumerate(weights):
        y = wdata.series[starts[n] : ends[n] + 1]
        n_trial = len(y) - wdata.history
        for times, wi in zip(cfg, w):
            s = np.zeros_like(y)
            for j, t in enumerate(times):
                s[wdata.history + t : wdata.history + t + width] += np.outer(b, omega[j])
            r = y - s
            z = np.concatenate([r[wdata.history - k : wdata.history - k + n_trial]
                                for k in range(order + 1)], axis=1)
            total = total + wi * (z.T @ z)
        count += n_trial
    return total, count


@pytest.mark.parametrize(("order", "lengths"), [(6, (24, 30)), (10, (8, 10))])
def test_moments_equal_brute_force(order, lengths):
    """S00, S01, S11 equal brute force, with events on both trial edges and short trials."""
    wdata, noise, omega = toy(order, 3 if lengths[0] > 20 else 1, 61 + order, lengths)
    n_max = int(wdata.durations.max())
    pmfs = edge_pmfs(n_max, omega.shape[0])
    res, weights = posterior(wdata, noise, omega, pmfs)
    pairs = res["pairs"] if omega.shape[0] > 1 else None
    moments, count = expected_moments(wdata, res["gamma"], omega, pairs, order)
    brute, brute_count = brute_moments(wdata, omega, weights, order)
    assert count == brute_count
    assert np.allclose(moments, brute, rtol=1e-11, atol=1e-10 * np.abs(brute).max())
    if lengths[0] < 20:
        assert np.all(wdata.durations.values + len(wdata.template) - 1 < order + 1)


def expected_noise_ll(coefs, sigma, moments, count):
    """Return the expected log-likelihood of the VAR from the moments."""
    n_comp = sigma.shape[0]
    stack = np.concatenate([np.eye(n_comp)] + [-c for c in coefs], axis=1)
    resid = stack @ moments @ stack.T
    logdet = np.linalg.slogdet(sigma)[1]
    return -0.5 * np.trace(np.linalg.solve(sigma, resid)) - 0.5 * count * (
        logdet + n_comp * np.log(2 * np.pi))


def test_least_squares_step_is_the_maximum():
    """For fixed posteriors the least-squares VAR maximizes the expected log-likelihood."""
    wdata, noise, omega = toy(6, 3, 71, (28, 34))
    pmfs = edge_pmfs(int(wdata.durations.max()), 3)
    res, weights = posterior(wdata, noise, omega, pmfs)
    moments, count = expected_moments(wdata, res["gamma"], omega, res["pairs"], 6)
    coefs, sigma = least_squares_var(moments, count, 2)
    best = expected_noise_ll(coefs, sigma, moments, count)
    # the moment formula is the brute-force expected log-likelihood
    b = wdata.template / np.linalg.norm(wdata.template)
    starts, ends = wdata.series_bounds()
    trial_noise = VARNoise(order=6, coefs=coefs, sigma=sigma)
    direct = 0.0
    for n, (cfg, w) in enumerate(weights):
        y = wdata.series[starts[n] : ends[n] + 1]
        for times, wi in zip(cfg, w):
            s = np.zeros_like(y)
            for j, t in enumerate(times):
                s[wdata.history + t : wdata.history + t + len(b)] += np.outer(b, omega[j])
            e = trial_noise.innovations(y - s, wdata.history)
            direct += wi * (-0.5 * np.sum(e**2) - 0.5 * len(e) * (
                np.linalg.slogdet(sigma)[1] + 2 * np.log(2 * np.pi)))
    assert np.isclose(direct, best, rtol=1e-12)
    rng = np.random.default_rng(0)
    for _ in range(100):
        other = coefs + rng.normal(0, 0.01, coefs.shape)
        shift = rng.normal(0, 0.02, (2, 2))
        other_sigma = sigma + 0.5 * (shift + shift.T) * np.abs(sigma).max()
        if np.linalg.eigvalsh(other_sigma).min() > 0:
            assert expected_noise_ll(other, other_sigma, moments, count) < best
    c1, c2 = template_tables(wdata.template, 6)
    assert c1.shape == (7, 7, 12) and c2.shape == (7, 7, 11, 12)


@pytest.mark.parametrize("seed", [81, 82, 83])
def test_full_fit_never_lowers_f(seed):
    """Full fits with noise rounds: F never drops, the assertion never fires."""
    wdata, _, _ = toy(6, 2, seed, (60, 90), n_trials=12, amp=3.0)
    model = EventModel(n_events=2, location=60, location_mode="renormalize",
                       scale_update="exact", tolerance=1e-10, max_iteration=100,
                       noise=VARNoise(order=6), noise_rounds=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(wdata, verbose=False)
    log = model.noise_log
    assert len(log["F"]) == 4 and log["n_assert_fired"] == 0
    assert log["n_sigma_raised"] == [0, 0, 0]  # well-conditioned noise, no projection
    assert np.all(np.diff(log["F"]) >= -1e-9 * np.abs(log["F"][:-1]))
    assert np.all(np.array(log["F_after_noise"]) >= np.array(log["F"][:-1]) - 1e-9)
    traces = model.traces.ravel()
    assert np.all(np.diff(traces) >= -1e-10 * np.abs(traces[:-1]))
    # transform whitens with the final noise model and gives the fitted likelihood
    lkh, _ = model.transform(wdata)
    final = model.full_log_likelihood(model.noise.whiten(wdata), model.channel_pars,
                                      model.time_pars, np.zeros(len(wdata.starts), int))
    assert np.isclose(lkh[0], final)  # with a noise model transform returns F
    assert np.isclose(final, log["F"][-1])


def test_history_noise_option():
    """A VAR fitted on the history only, kept fixed with noise_rounds=0."""
    wdata, _, _ = toy(4, 2, 91, (50, 70), n_trials=10)
    fixed = VARNoise(order=3).fit(wdata, source="history")
    starts, _ = wdata.series_bounds()
    rows, targets = [], []
    for start in starts:
        h = wdata.series[start : start + wdata.history]
        for t in range(3, wdata.history):
            rows.append(np.r_[h[t - 1], h[t - 2], h[t - 3]])
            targets.append(h[t])
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(targets), rcond=None)
    assert np.allclose(np.concatenate(list(fixed.coefs), axis=1), sol.T, atol=1e-10)
    model = EventModel(n_events=2, location=60, noise=fixed, noise_rounds=0, max_iteration=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(wdata, verbose=False)
    assert np.array_equal(model.noise.coefs, fixed.coefs) and model.noise_log == {}
    with pytest.raises(ValueError, match="source"):
        VARNoise(order=3).fit(wdata, source="baseline")
    with pytest.raises(ValueError, match="more history"):
        VARNoise(order=wdata.history).fit(wdata, source="history")
    sub = select_indices(np.arange(3), wdata)
    assert VARNoise(order=3).fit(sub, source="history").info["source"] == "history"
