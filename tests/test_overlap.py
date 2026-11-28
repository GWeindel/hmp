"""Tests for the exact forward-backward with overlapping whitened events (``hmp.overlap``).

The brute force sums over every event configuration with positive prior probability. Its
likelihood comes directly from the innovations of the data minus the signal, so it uses neither
the whitened template, the overlap matrices, the state set nor the pair counts.
"""

import warnings

import numpy as np
import pytest
import xarray as xr

from hmp import overlap
from hmp.models import EventModel
from hmp.noise import VARNoise
from hmp.patterndata import PatternData, _adjust_template
from hmp.patterns import HalfSine

SFREQ = 100


def stable_var(order, n_comp, rng):
    """Random stable VAR coefficients and innovation covariance."""
    for _ in range(1000):
        coefs = rng.normal(0, 0.35 / np.sqrt(order * n_comp), (order, n_comp, n_comp))
        coefs[0] += 0.5 * np.eye(n_comp)
        comp = np.zeros((order * n_comp, order * n_comp))
        comp[:n_comp] = np.concatenate(list(coefs), axis=1)
        comp[n_comp:, :-n_comp] = np.eye((order - 1) * n_comp)
        if np.max(np.abs(np.linalg.eigvals(comp))) < 0.95:
            break
    q = rng.standard_normal((n_comp, n_comp))
    return coefs, q @ q.T / n_comp + 0.5 * np.eye(n_comp)


def toy(order, n_events, seed, lengths, n_trials=3, n_comp=2, amp=2.0):
    """Whitened toy data with VAR noise and events, plus the true noise model."""
    rng = np.random.default_rng(seed)
    coefs, sigma = stable_var(order, n_comp, rng)
    noise = VARNoise(order=order, coefs=coefs, sigma=sigma)
    pattern = HalfSine(width=50)
    template = _adjust_template(SFREQ, pattern)
    width = len(template)
    b = template / np.linalg.norm(template)
    history = max(12, order + 2)
    omega = rng.standard_normal((n_events, n_comp))
    omega *= amp / np.linalg.norm(omega, axis=1, keepdims=True)
    chol = np.linalg.cholesky(sigma)
    series, durs = [], []
    for _ in range(n_trials):
        n_samples = int(rng.integers(*lengths))
        x = np.zeros((history + n_samples + 200, n_comp))
        for t in range(len(x)):
            x[t] = chol @ rng.standard_normal(n_comp)
            for k in range(1, min(order, t) + 1):
                x[t] += coefs[k - 1] @ x[t - k]
        x = x[200:]
        n_pos = n_samples - width + 1
        times = np.sort(rng.choice(np.arange(n_pos), n_events, replace=False))
        for j in range(n_events):
            x[history + times[j] : history + times[j] + width] += np.outer(b, omega[j])
        series.append(x)
        durs.append(n_pos)
    durs = np.array(durs)
    ends = np.cumsum(durs) - 1
    durations = xr.DataArray(durs, dims="trial", coords={"trial": np.arange(n_trials)},
                             attrs={"sfreq": SFREQ})
    pdata = PatternData(durations, ends - durs + 1, ends, SFREQ, pattern, template,
                        np.zeros((durs.sum(), n_comp)), history=history, series=np.vstack(series))
    return noise.whiten(pdata), noise, 0.9 * omega


def configurations(pmfs, n_events, n_pos):
    """All event times with positive prior probability, and their log prior."""
    out, logs = [], []

    def grow(k, times, acc):
        if k == n_events:
            last = n_pos - 1 - times[-1]
            if pmfs[n_events][last] > 0:
                out.append(tuple(times))
                logs.append(acc + np.log(pmfs[n_events][last]))
            return
        prev = times[-1] if times else None
        for t in range(0 if prev is None else prev + 1, n_pos):
            gap = t if prev is None else t - prev
            if pmfs[k][gap] > 0:
                grow(k + 1, [*times, t], acc + np.log(pmfs[k][gap]))

    grow(0, [], 0.0)
    return np.array(out, int).reshape(-1, n_events), np.array(logs)


def brute_force(wdata, noise, omega, pmfs):
    """Log-likelihood ratios, event probabilities, stage histograms and pair counts."""
    n_events, n_comp = omega.shape
    width = len(wdata.template)
    len_event = width + noise.order
    b = wdata.template / np.linalg.norm(wdata.template)
    starts, ends = wdata.series_bounds()
    n_max = int(wdata.durations.max())
    lls, gamma = [], np.zeros((len(starts), n_max, n_events))
    hist = np.zeros((n_events + 1, n_max))
    pairs = np.zeros((n_events, max(n_events - 1, 1), len_event, len_event + 1))
    for n, (start, end) in enumerate(zip(starts, ends)):
        y = wdata.series[start : end + 1]
        n_pos = int(wdata.durations.values[n])
        n_samples = len(y) - wdata.history
        e0 = noise.innovations(y, wdata.history)
        filtered = np.zeros((n_events, n_pos, n_samples, n_comp))
        for j in range(n_events):
            for t in range(n_pos):
                z = np.zeros_like(y)
                z[wdata.history + t : wdata.history + t + width] = np.outer(b, omega[j])
                filtered[j, t] = noise.innovations(z, wdata.history)
        cfg, log_prior = configurations(pmfs, n_events, n_pos)
        signal = sum(filtered[j, cfg[:, j]] for j in range(n_events))
        v = log_prior - 0.5 * np.sum((e0[None] - signal) ** 2, (1, 2)) + 0.5 * np.sum(e0**2)
        ll = v.max() + np.log(np.exp(v - v.max()).sum())
        w = np.exp(v - ll)
        lls.append(ll)
        for j in range(n_events):
            np.add.at(gamma[n, :, j], cfg[:, j], w)
        stages = np.concatenate([cfg[:, :1], np.diff(cfg, axis=1), n_pos - 1 - cfg[:, -1:]], 1)
        for k in range(n_events + 1):
            np.add.at(hist[k], stages[:, k], w)
        for order in range(1, n_events):
            for k in range(n_events - order):
                dist = cfg[:, k + order] - cfg[:, k]
                n_obs = np.minimum(len_event, n_samples - cfg[:, k])
                use = dist < len_event
                np.add.at(pairs[order, k], (dist[use], n_obs[use]), w[use])
    return np.array(lls), gamma, hist, pairs


CASES = [  # label, VAR order, events, seed, trial lengths, location (ms)
    ("K1", 6, 3, 1, (30, 36), 60),
    ("K2", 10, 4, 2, (34, 40), 60),
    ("K3", 15, 4, 3, (36, 42), 60),
    ("K4", 20, 5, 4, (34, 38), 60),
    ("L5_106_states", 20, 4, 6, (30, 34), 50),
    ("L_below_W", 6, 4, 7, (22, 26), 30),
]


@pytest.mark.parametrize(("label", "order", "n_events", "seed", "lengths", "location"), CASES)
def test_forward_backward_equals_brute_force(label, order, n_events, seed, lengths, location):  # noqa: PLR0913, PLR0917
    """Likelihoods, event probabilities, stage histograms and pair counts equal brute force."""
    wdata, noise, omega = toy(order, n_events, seed, lengths)
    model = EventModel(n_events=n_events, location=location, location_mode="renormalize")
    max_dur = int(wdata.durations.max())
    mean = wdata.durations.values.mean() / (n_events + 1)
    time_pars = np.array([[2, mean / 2]] * (n_events + 1))
    pmf = model.location_pdf(time_pars, max_dur, n_events + 1, SFREQ, np.float64)
    pmfs = [pmf[:, j] for j in range(n_events + 1)]
    mask = np.ones(len(wdata.starts), dtype=bool)
    _, eventprobs, trial_ll, stats = model.estim_probs(wdata, omega, time_pars, subset_epochs=mask)
    ll, gamma, hist, pairs = brute_force(wdata, noise, omega, pmfs)
    assert np.allclose(trial_ll, ll, atol=1e-11, rtol=0)
    assert np.allclose(eventprobs, gamma, atol=1e-12)
    assert np.allclose(stats["stage_hist"].T, hist, atol=1e-12)
    assert np.allclose(stats["pair_counts"], pairs, atol=1e-12)
    len_event = len(wdata.template) + order
    top = overlap.max_pair_order(int(np.ceil(location * SFREQ / 1000)), len_event)
    assert pairs[min(top, n_events - 1)].sum() > 0, label  # the highest order really occurs


def test_dropping_pairs_changes_the_likelihood_only_when_they_can_overlap():
    """Orders above K change nothing, leaving out an order that can overlap changes the result."""
    wdata, _, omega = toy(15, 5, 13, (70, 90), n_trials=4)  # L = 6, len_event = 20: K = 3
    time_pars = np.array([[2, 6.0]] * 6)
    mask = np.ones(len(wdata.starts), dtype=bool)

    def run(max_order):
        model = EventModel(n_events=5, location=60, location_mode="renormalize")
        model._max_pair_order = max_order
        return model.estim_probs(wdata, omega, time_pars, subset_epochs=mask)

    full = run(None)
    assert np.allclose(run(3)[2], full[2], atol=1e-12)
    assert np.allclose(run(4)[1], full[1], atol=1e-12)
    assert np.abs(run(2)[2] - full[2]).max() > 1e-8


def test_state_counts():
    """43 states for L = 6, W = 5, p = 20 and 106 for L = 5, one of them three gaps deep."""
    assert overlap.count_states(6, 5, 20) == 43
    assert overlap.count_states(5, 5, 20) == 106
    pmfs = [np.ones(40)] + [np.r_[np.zeros(6), np.ones(34)]] * 4 + [np.ones(40)]
    states = overlap.ExactStates(pmfs, 25, 40)
    assert [t for t in states.states if len(t) >= 3] == [(6, 6, 6)]
    assert states.order == 4 and overlap.max_pair_order(6, 25) == 4
    assert overlap.count_states(6, 5, 0) == 1  # no overlap: only the state "far"
    with pytest.raises(ValueError, match="same sample"):
        overlap.ExactStates([np.ones(10), np.ones(10), np.ones(10)], 8, 10)


def test_kernel_equals_reference():
    """The loop kernel (compiled when numba is installed) equals the numpy reference."""
    rng = np.random.default_rng(0)
    for n_events, order, gap in [(2, 10, 6), (4, 10, 6), (3, 6, 3)]:
        len_event = 5 + order
        n_pos = rng.integers(25, 35, 3)
        n_max = int(n_pos.max())
        logev = rng.normal(0, 1.5, (3, n_max, n_events))
        d = np.arange(n_max)
        outer = d * np.exp(-d / 8.0)
        inner = np.where(d >= gap, d * np.exp(-d / 4.0), 0)
        pmfs = [outer / outer.sum()] + [inner / inner.sum()] * (n_events - 1) + \
            [outer / outer.sum()]
        xs = {o: [rng.normal(0, 0.3, (len_event + 1, len_event)) for _ in range(n_events - o)]
              for o in range(1, n_events)}
        ref = overlap.forward_backward(logev, n_pos, pmfs, xs, 5, len_event, use_kernel=False)
        ker = overlap.forward_backward(logev, n_pos, pmfs, xs, 5, len_event, use_kernel=True)
        for key in ("ll", "gamma", "hist", "pairs"):
            assert np.allclose(ref[key], ker[key], atol=1e-12, rtol=0), key
        no_post = overlap.forward_backward(logev, n_pos, pmfs, xs, 5, len_event,
                                           posteriors=False, use_kernel=False)
        assert np.allclose(no_post["ll"], ref["ll"]) and "gamma" not in no_post


def test_white_noise_reduces_to_current_hmp():
    """With order 0 the exact path reproduces current hmp (no whitened event can overlap)."""
    wdata, _, _ = toy(2, 3, 21, (40, 60), n_trials=5)
    pdata = PatternData(wdata.durations, wdata.starts, wdata.ends, SFREQ, wdata.pattern,
                        wdata.template, np.zeros_like(wdata.cross_corr), history=wdata.history,
                        series=wdata.series)
    starts, ends = pdata.series_bounds()
    width = len(pdata.template)
    pdata.cross_corr = np.vstack([
        np.lib.stride_tricks.sliding_window_view(
            pdata.series[s + pdata.history : e + 1], width, axis=0) @ pdata.template
        for s, e in zip(starts, ends)])
    tnorm = np.linalg.norm(pdata.template)
    white = VARNoise(order=0, coefs=np.zeros((0, 2, 2)), sigma=np.eye(2) / tnorm**2)
    same = white.whiten(pdata)
    omega = np.array([[1.0, 0.5], [-0.8, 1.2], [0.3, -1.4]])
    time_pars = np.array([[2, 5.0]] * 4)
    mask = np.ones(len(pdata.starts), dtype=bool)
    model = EventModel(n_events=3)
    ref = model.estim_probs(pdata, omega, time_pars, subset_epochs=mask)
    new = model.estim_probs(same, omega / tnorm, time_pars, subset_epochs=mask)
    assert np.allclose(new[2], ref[2], atol=1e-10, rtol=0)
    assert np.allclose(new[1], ref[1], atol=1e-12)


def test_state_count_report(monkeypatch, capsys):
    """The fit reports the state count, warns when it is large and refuses beyond the limit."""
    wdata, _, _ = toy(10, 2, 31, (60, 80), n_trials=6)
    model = EventModel(n_events=2, location=60, max_iteration=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(wdata, verbose=True)
    assert "4 states per time point" in capsys.readouterr().out
    with pytest.warns(UserWarning, match="shorter than the pattern"):
        EventModel(n_events=2, location=30, max_iteration=2).fit(wdata, verbose=False)
    monkeypatch.setattr("hmp.models.event.STATE_WARNING", 2)
    with pytest.warns(UserWarning, match="slow"):
        EventModel(n_events=2, location=60, max_iteration=2).fit(wdata, verbose=False)
    monkeypatch.setattr("hmp.models.event.STATE_LIMIT", 3)
    with pytest.raises(ValueError, match="smaller VAR order"):
        EventModel(n_events=2, location=60).fit(wdata, verbose=False)
