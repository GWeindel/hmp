"""Tests of the hallucination metric (_null_pars)
"""

from hmp.hallucination_metric.metric import _null_pars

import numpy as np
import pytest
from types import SimpleNamespace


@pytest.fixture
def substitution_model():
    # shape: (n_channels, n_events, n_params), all ones
    return SimpleNamespace(channel_pars=np.ones((3, 4, 5)))


def test_single_zeros(substitution_model):
    out = _null_pars(substitution_model, ev=1, mode="single")

    assert np.all(out[:, 1, :] == 0)
    #every other event is untouched
    assert np.all(out[:, [0, 2, 3], :] == 1)


def test_cumulative_zeros(substitution_model):
    out = _null_pars(substitution_model, ev=2, mode="cumulative")

    assert np.all(out[:, 2:, :] == 0)
    #earlier events are untouched
    assert np.all(out[:, :2, :] == 1)


def test_invalid_mode(substitution_model):
    with pytest.raises(ValueError, match="mode must be 'single' or 'cumulative'"):
        _null_pars(substitution_model, ev=0, mode="banana")
