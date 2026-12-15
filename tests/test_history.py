"""Tests for the pre-trial history kept for a noise model (``history`` in BaseData)."""

import warnings

import numpy as np
import pytest
from test_io import init_data

import hmp
from hmp.models import EventModel
from hmp.patterndata import PatternData, cross_correlation, select_indices

OFFSETS = (0.05, 0.05)
HISTORY = 0.1


def epochs():
    """Epoched test data (two recordings, 200 ms baseline)."""
    _, _, epoch_data, _, _, _ = init_data()
    return epoch_data


def base(epoch_data, history=0.0, include_history=True, offsets=OFFSETS):
    """Crop, project and z-score the test data, with an optional history."""
    bd = hmp.basedata.from_io(epoch_data)
    bd.crop_reject_epochs(duration_id="response_time", offsets=offsets, history=history,
                          verbose=False)
    bd.project(hmp.projectors.PCA(n_comp=3, verbose=False))
    bd.apply_variance_ops(include_history=include_history)
    return bd


def test_default_has_no_history():
    """Without history nothing changes: no attribute, no series."""
    bd = base(epochs())
    assert "history" not in bd.data.attrs
    pdata = PatternData.from_basedata(bd)
    assert pdata.history == 0 and pdata.series is None
    with pytest.raises(ValueError, match="history"):
        pdata.series_bounds()
    with pytest.raises(ValueError, match="positive"):
        hmp.basedata.from_io(epochs()).crop_reject_epochs(history=-0.1, verbose=False)


def test_history_series_layout():
    """The series holds the history, then every sample an event window can cover."""
    epoch_data = epochs()
    bd = base(epoch_data, history=HISTORY)
    pdata = PatternData.from_basedata(bd)
    sfreq = pdata.sfreq
    n_hist = int(np.rint(HISTORY * sfreq))
    width = len(pdata.template)
    assert pdata.history == n_hist
    # durations do not depend on the history
    plain = PatternData.from_basedata(base(epoch_data))
    assert np.array_equal(pdata.durations.values, plain.durations.values)
    s_starts, s_ends = pdata.series_bounds()
    assert np.array_equal(s_ends - s_starts + 1, n_hist + pdata.durations.values + width - 1)
    assert s_ends[-1] + 1 == len(pdata.series)
    for trial in range(len(pdata.starts)):
        y = pdata.series[s_starts[trial] : s_ends[trial] + 1]
        cc = pdata.cross_corr[pdata.starts[trial] : pdata.ends[trial] + 1]
        windows = np.lib.stride_tricks.sliding_window_view(y[n_hist:], width, axis=0)
        assert np.allclose(windows @ pdata.template, cc, atol=1e-10)
        # the history is the projected data just before the first event window
        kept = bd.data.isel(trial=trial).dropna("sample")
        first = -(width // 2) - n_hist
        expected = kept.sel(sample=slice(first, first + n_hist - 1)).values
        assert np.allclose(y[:n_hist], expected)


def test_history_in_variance_ops():
    """Z-scoring uses the history and the trial together, or the trial only."""
    epoch_data = epochs()
    together = base(epoch_data, history=HISTORY)
    assert np.allclose(together.data.std(["trial", "sample"], skipna=True), 1)
    trial_only = base(epoch_data, history=HISTORY, include_history=False)
    first_kept = -int(np.rint(OFFSETS[0] * trial_only.data.sfreq))
    reference = trial_only.data.where(trial_only.data.sample >= first_kept)
    assert np.allclose(reference.std(["trial", "sample"], skipna=True), 1)
    assert not np.allclose(trial_only.data.std(["trial", "sample"], skipna=True), 1)


def test_history_subsets_and_fit():
    """Selecting trials keeps the matching series, and fits work as before."""
    pdata = PatternData.from_basedata(base(epochs(), history=HISTORY))
    sub = select_indices(np.array([2, 0]), pdata)
    s_starts, s_ends = pdata.series_bounds()
    sub_starts, sub_ends = sub.series_bounds()
    for new, old in enumerate([2, 0]):
        assert np.array_equal(sub.series[sub_starts[new] : sub_ends[new] + 1],
                              pdata.series[s_starts[old] : s_ends[old] + 1])
    sel = pdata.select_coord("a", "subject", copy=False)
    assert sel.series_bounds()[1][-1] + 1 == len(sel.series)
    lkh, _ = EventModel(n_events=3).fit_transform(pdata, verbose=False)
    assert np.isfinite(lkh[0])


def test_history_errors():
    """Too little padding around the trials gives a clear error."""
    epoch_data = epochs()
    with pytest.warns(UserWarning, match="half the pattern width"):
        bd = base(epoch_data, history=HISTORY, offsets=(0, 0.05))
    with pytest.raises(ValueError, match="before the trials"):
        PatternData.from_basedata(bd)
    with pytest.warns(UserWarning, match="half the pattern width"):
        bd = base(epoch_data, history=HISTORY, offsets=(0.05, 0))
    with pytest.raises(ValueError, match="after a trial"):
        PatternData.from_basedata(bd)


def test_padding_warning_matches_trial_series():
    """The padding warning asks for width // 2 samples before and (width - 1) // 2 after."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((40, 2, 3))
    data[30:, :, :] = np.nan
    for width in (5, 6):
        template = np.hanning(width + 2)[1:-1]
        before, after = width // 2, (width - 1) // 2
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cross_correlation(data, template, before, after)  # enough padding, no warning
        for start, end in ((before - 1, after), (before, after - 1)):
            with pytest.warns(UserWarning, match="not padded"):
                cross_correlation(data, template, start, end)


def test_infinite_max_duration_is_no_limit():
    """max_duration=np.inf behaves like the default (no upper limit)."""
    kept = []
    for max_duration in (None, np.inf):
        bd = hmp.basedata.from_io(epochs())
        bd.crop_reject_epochs(duration_id="response_time", offsets=OFFSETS,
                              max_duration=max_duration, verbose=False)
        kept.append((bd.max_duration, bd.data.sizes))
    assert np.isfinite(kept[1][0]) and kept[0] == kept[1]
