"""Tests for the renormalized stage-duration pmf (``location_mode="renormalize"``)."""

import numpy as np
import pytest
import xarray as xr
from scipy.stats import gamma

from hmp.distributions import LOCATION_MODES, check_location_mode, renormalize_pmf
from hmp.models import CumulativeMethod, EliminativeMethod, EventModel
from hmp.patterndata import PatternData, _adjust_template
from hmp.patterns import HalfSine

SFREQ = 100


def toy_pattern_data(n_trials=6, n_dims=2, seed=0, min_dur=40, max_dur=70):
    """Small PatternData with random cross-correlation values (float64)."""
    rng = np.random.default_rng(seed)
    durs = rng.integers(min_dur, max_dur, n_trials)
    ends = np.cumsum(durs) - 1
    durations = xr.DataArray(durs, dims="trial", coords={"trial": np.arange(n_trials)},
                             attrs={"sfreq": SFREQ})
    pattern = HalfSine(width=50)
    template = _adjust_template(SFREQ, pattern)
    return PatternData(durations=durations, starts=ends - durs + 1, ends=ends,
                       cross_corr=rng.standard_normal((durs.sum(), n_dims)),
                       pattern=pattern, template=template, sfreq=SFREQ)


def gamma_grid(scale, n, shape=2):
    """Discretized gamma on 0..n-1, normalized over the grid (hmp's base pmf)."""
    p = gamma.pdf(np.arange(n), shape, scale=scale)
    p[0] = 0
    return p / p.sum()


def test_check_location_mode():
    """Known modes pass, anything else raises a ValueError."""
    for mode in LOCATION_MODES:
        assert check_location_mode(mode) == mode
    with pytest.raises(ValueError, match="location_mode"):
        check_location_mode("shifted")
    with pytest.raises(ValueError):
        EventModel(n_events=2, location_mode="renorm")
    with pytest.raises(ValueError):
        CumulativeMethod(location_mode="renorm")
    with pytest.raises(ValueError):
        EliminativeMethod(location_mode="renorm")


def test_default_unchanged():
    """The default stays the truncated pmf, which sums to less than 1 for interior stages."""
    model = EventModel(n_events=3)
    assert model.location_mode == "truncate"
    time_pars = np.array([[2, 10.0], [2, 4.0], [2, 6.0], [2, 10.0]])
    pmf = model.location_pdf(time_pars, 80, 4, SFREQ, np.float64)
    sums = pmf.sum(axis=0)
    assert np.allclose(sums[[0, -1]], 1)
    assert np.all(sums[1:-1] < 1)


def test_renormalized_pmf_formula():
    """Renormalized interior stages equal g(d) 1[d >= L] / (1 - c), outer stages are unchanged."""
    n, location_ms = 80, 60
    loc = int(np.ceil(location_ms * SFREQ / 1000))
    time_pars = np.array([[2, 10.0], [2, 4.0], [2, 6.0], [2, 10.0]])
    trunc = EventModel(n_events=3, location=location_ms)
    renorm = EventModel(n_events=3, location=location_ms, location_mode="renormalize")
    p_t = trunc.location_pdf(time_pars, n, 4, SFREQ, np.float64)
    p_r = renorm.location_pdf(time_pars, n, 4, SFREQ, np.float64)
    assert np.allclose(p_r.sum(axis=0), 1, atol=1e-12, rtol=0)
    assert np.array_equal(p_r[:, [0, -1]], p_t[:, [0, -1]])
    for stage in (1, 2):
        g = gamma_grid(time_pars[stage, 1], n)
        expected = np.where(np.arange(n) >= loc, g, 0)
        expected /= expected.sum()
        assert np.allclose(p_r[:, stage], expected, atol=1e-14, rtol=0)
        assert np.all(p_r[:loc, stage] == 0)


def test_renormalize_pmf_zero_column():
    """A column that sums to zero stays zero (no division by zero)."""
    pmf = np.array([[0.0, 0.2], [0.0, 0.3]])
    out = renormalize_pmf(pmf)
    assert np.array_equal(out[:, 0], [0, 0])
    assert np.allclose(out[:, 1], [0.4, 0.6])
    assert out.dtype == pmf.dtype


def test_truncation_penalty_flat_evidence():
    """With flat evidence the two modes differ by exactly -sum_j log(1 - c_j) per trial.

    With all channel parameters at zero every event-time configuration has the same evidence,
    so each trial likelihood is the sum of the stage pmf products. Renormalizing multiplies every
    product by prod_j 1 / (1 - c_j), with c_j the mass that the truncation removed in stage j.
    """
    pdata = toy_pattern_data()
    n_events = 3
    time_pars = np.array([[2, 8.0], [2, 3.0], [2, 5.0], [2, 8.0]])
    channel_pars = np.zeros((n_events, pdata.cross_corr.shape[1]))
    trials = np.ones(len(pdata.starts), dtype=bool)  # a boolean mask selects all trials
    out = {}
    for mode in LOCATION_MODES:
        model = EventModel(n_events=n_events, location=60, location_mode=mode)
        out[mode] = model.estim_probs(pdata, channel_pars, time_pars, subset_epochs=trials)
    max_dur = int(pdata.durations.values.max())
    pmf_t = EventModel(n_events=n_events, location=60).location_pdf(
        time_pars, max_dur, n_events + 1, SFREQ, np.float64)
    penalty = -np.sum(np.log(pmf_t.sum(axis=0)[1:-1]))
    diff = out["renormalize"][2] - out["truncate"][2]
    assert np.allclose(diff, penalty, atol=1e-10, rtol=0)
    assert np.isclose(out["renormalize"][0] - out["truncate"][0], trials.sum() * penalty)
    # event probabilities are the same, the factor is the same for every configuration
    assert np.allclose(out["renormalize"][1], out["truncate"][1], atol=1e-12)


def test_renormalize_fit_and_methods():
    """A renormalized fit runs, and the estimation methods pass the mode to their models."""
    pdata = toy_pattern_data(n_trials=8, seed=3)
    model = EventModel(n_events=2, location_mode="renormalize")
    lkh, probs = model.fit_transform(pdata, verbose=False)
    assert np.isfinite(lkh[0])
    assert np.allclose(probs.sum("sample"), 1)
    elim = EliminativeMethod(location_mode="renormalize")
    assert elim.get_event_model(2, 1).location_mode == "renormalize"
    cum = CumulativeMethod(location_mode="renormalize", max_events=2)
    cum.fit(pdata, verbose=False)
    assert all(sub.location_mode == "renormalize" for sub in cum.submodels)
