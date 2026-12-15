"""Tests for the full log-likelihood with a noise model and its use in leave-one-out."""

import copy
import warnings

import numpy as np
from test_overlap import toy

from hmp.crossvalidation.loo import LOOCV
from hmp.models import EventModel
from hmp.noise import VARNoise


def subject_data(seed=101):
    """Whitened toy data of 12 trials from three subjects."""
    wdata, _, _ = toy(4, 2, seed, (60, 80), n_trials=12, amp=3.0)
    wdata.durations = wdata.durations.assign_coords(
        subject=("trial", np.repeat(["s1", "s2", "s3"], 4)))
    return wdata


def noise_model():
    """Return a small overlap model with a VAR noise model of order 4 and one noise round."""
    return EventModel(n_events=2, location=60, location_mode="renormalize", scale_update="exact",
                      noise=VARNoise(order=4), noise_rounds=1, max_iteration=30)


def test_transform_returns_full_likelihood():
    """With a noise model transform gives F = ratio + log p0, without one the ratio."""
    wdata = subject_data()
    model = noise_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(wdata, verbose=False)
    lkh, _ = model.transform(wdata)
    whitened = model.noise.whiten(wdata)
    groups = np.zeros(len(wdata.starts), int)
    ratio = model.log_likelihood(whitened, model.channel_pars, model.time_pars, groups)
    assert np.isclose(lkh[0], ratio + model.noise.log_p0(wdata).sum())
    assert np.isclose(lkh[0], model.noise_log["F"][-1])
    plain = copy.deepcopy(model)
    plain.noise = None
    assert np.isclose(plain.transform(whitened)[0][0], ratio)


def test_loocv_uses_full_likelihood_and_training_noise():
    """Each fold fits its noise model on the training subjects, the held-out value is F."""
    wdata = subject_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loo = LOOCV(noise_model(), dimension="subject", pca_cv=False)
        likelihoods, fits = loo.fit(wdata, verbose=False)
        assert likelihoods.attrs["full_likelihood"]
        # fold s2 by hand: fit on s1 and s3, full log-likelihood of s2
        train = wdata.select_coord(variable="subject", value="s2",
                                   method=lambda dim, value: ~dim.isin(value))
        test = wdata.select_coord(variable="subject", value="s2")
        manual = noise_model()
        manual.fit(train, verbose=False)
    fold = fits.sel(subject="s2").item()
    assert np.allclose(fold.noise.coefs, manual.noise.coefs)
    assert np.isclose(likelihoods.sel(subject="s2").item(), manual.transform(test)[0][0])
    others = [fits.sel(subject=s).item().noise.coefs for s in ("s1", "s3")]
    assert not any(np.allclose(fold.noise.coefs, c) for c in others)
    assert np.all(np.isfinite(likelihoods.values))
