"""Tests for the forward selection rule on leave-one-out gains (one-sided Wilcoxon by default)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import xarray as xr  # noqa: E402
from scipy import stats  # noqa: E402

from hmp.crossvalidation.loo import select_n_events  # noqa: E402
from hmp.visu import plot_loocv  # noqa: E402


def loo_values(gains_by_step, n_subjects=12, seed=0):
    """Held-out log-likelihoods (n_event, subject) with the given mean gain per step."""
    rng = np.random.default_rng(seed)
    rows = [rng.normal(-1000, 5, n_subjects)]
    for gain in gains_by_step:
        rows.append(rows[-1] + gain + rng.normal(0, 1, n_subjects))
    n_events = np.arange(1, len(rows) + 1)
    return xr.DataArray(np.array(rows), dims=("n_event", "subject"),
                        coords={"n_event": n_events, "subject": np.arange(n_subjects)})


def test_wilcoxon_forward_rule():
    """Real gains are accepted, the first step with a loss stops the rule."""
    values = loo_values([3.0, 2.0, -0.5, 5.0])
    n_events, steps = select_n_events(values)
    assert n_events == 3 and len(steps) == 3 and not steps[-1]["accepted"]
    gains = values.sel(n_event=4).values - values.sel(n_event=3).values
    assert np.isclose(steps[-1]["p_value"], stats.wilcoxon(gains, alternative="greater").pvalue)
    assert steps[0]["test"] == "wilcoxon" and steps[0]["n_positive"] == 12


@pytest.mark.parametrize("test", ["sign", "t-test"])
def test_other_tests(test):
    """The sign test and the t-test give the same choice on clear data."""
    n_events, steps = select_n_events(loo_values([3.0, -0.5]), test=test)
    assert n_events == 2 and steps[0]["test"] == test


def test_edge_cases():
    """Unknown tests and missing dimensions raise, no gain at all is never accepted."""
    values = loo_values([3.0])
    with pytest.raises(ValueError, match="test"):
        select_n_events(values, test="mcnemar")
    with pytest.raises(ValueError, match="n_event"):
        select_n_events(values.rename(n_event="k"))
    flat = values.copy()
    flat[1] = flat[0]
    for test in ("wilcoxon", "t-test", "sign"):
        assert select_n_events(flat, test=test)[0] == 1
    bad = values.copy()
    bad[1, 0] = np.nan
    assert select_n_events(bad)[1][0]["p_value"] == 1.0


def test_plot_with_wilcoxon():
    """The leave-one-out plot accepts the Wilcoxon test."""
    plot_loocv(loo_values([3.0, 1.0]), pvals=True, test="wilcoxon")
