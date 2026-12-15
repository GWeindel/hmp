"""Fit the tutorial data with and without the VAR noise model and compare the stage durations.

This example uses the first five participants of the SAT experiment that the tutorials use.
It downloads them to ``sample_data/eeg`` (about 180 MB) unless they are already there.

    python fit_noise_model.py [data folder] [output figure]

What it does:
1. Reads the epochs at 100 Hz and keeps 200 ms of pre-trial data as filter history for the
   noise model (``history=0.2``). The epochs start 250 ms before the stimulus, which is enough
   for the history plus the 30 ms of padding.
2. Fits a 4-event model as in current hmp (white noise, truncated stage distributions).
3. Fits the same number of events with the noise model: renormalized stage distributions with
   a minimum distance of 60 ms, the exact scale update, a VAR of order 10 (100 ms at 100 Hz)
   updated from the trials in 3 rounds, and the exact overlap model. The order is shorter than
   the default of 200 ms because these data are low-pass filtered at 35 Hz. Above 35 Hz there is
   almost no power left, and a long VAR then whitens with very large coefficients.
   With the noise model the fit has more local optima, so it uses 10 starting points
   (``N_STARTS``). A single start can end in a clearly worse solution on these data. The random
   starts are not seeded, so a run can still end in the worse solution now and then (1 of 7
   runs in our tests). The better solution ends with a full log-likelihood near -205,569.
4. Prints and plots the mean stage durations of both fits side by side.

On these data the overlap model has only 4 states per time point, so the whole example takes
about a minute on a laptop, with or without numba (``pip install "hmp[fast]"``).
"""

import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import hmp  # noqa: E402
from hmp.models import EventModel  # noqa: E402
from hmp.noise import VARNoise  # noqa: E402

N_EVENTS = 4
N_STARTS = 10  # starting points of the fit with the noise model
BASE = ("https://files.osf.io/v1/resources/29tgr/providers/github/results/replication/"
        "SAT_data/processed_500Hz_{:04d}_epo.fif")


def get_files(folder):
    """Download the five participants if needed and return the file names."""
    os.makedirs(folder, exist_ok=True)
    files = [os.path.join(folder, f"S{i}_epo.fif") for i in range(1, 6)]
    for i, path in enumerate(files, start=1):
        if not os.path.exists(path):
            import requests  # noqa: PLC0415

            with open(path, "wb") as fh:
                fh.write(requests.get(BASE.format(i), timeout=600).content)
    return files


def stage_means(model, data):
    """Return the mean duration of every stage in ms, from the expected event times."""
    _, probs = model.transform(data)
    times = np.einsum("tse,s->te", np.nan_to_num(probs.values), np.arange(probs.shape[1]))
    n_pos = np.asarray(data.durations.values, float)
    stages = np.diff(np.c_[np.zeros(len(times)), times, n_pos - 1], axis=1)
    return stages.mean(axis=0) * 1000 / data.sfreq


def main(folder="sample_data/eeg", figure="stage_durations.png"):
    """Fit both models and compare their stage durations."""
    epoch_data, _ = hmp.io.read_mne_epochs(get_files(folder), montage="biosemi64",
                                           preprocessing_kwargs={"sfreq": 100}, verbose=False)
    epoch_data["RT"] /= 1000  # seconds
    epoch_data *= 1e-6  # volts
    base = hmp.basedata.from_io(epoch_data)
    base.crop_reject_epochs(duration_id="RT", offsets=0.03, min_duration=0.2, max_duration=2,
                            reject_amplitude=1e-4, history=0.2, verbose=False)
    base.project(hmp.projectors.PCA(n_comp=10, verbose=False))
    base.apply_variance_ops()
    data = hmp.patterndata.PatternData.from_basedata(base)
    print(f"{len(data.starts)} trials, {data.history} history samples per trial")

    current = EventModel(n_events=N_EVENTS)
    noise = EventModel(n_events=N_EVENTS, location=60, location_mode="renormalize",
                       scale_update="exact", noise=VARNoise(order=10), noise_rounds=3,
                       starting_points=N_STARTS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        current.fit(data, verbose=False)
        noise.fit(data, verbose=True)
    print("Full log-likelihood after each noise round:", np.round(noise.noise_log["F"], 1))

    means = {"current hmp": stage_means(current, data), "noise model": stage_means(noise, data)}
    print("Mean stage durations (ms):")
    for name, values in means.items():
        print(f"  {name:12s}", np.round(values, 1))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    stages = np.arange(1, N_EVENTS + 2)
    for offset, (name, values) in zip((-0.12, 0.12), means.items()):
        ax.plot(stages + offset, values, "o", label=name)  # stages are discrete: no lines
    ax.set_xticks(stages, [f"stage {s}" for s in stages])
    ax.set_ylabel("Mean duration (ms)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure, dpi=150)
    print("Figure saved to", figure)


if __name__ == "__main__":
    main(*sys.argv[1:])
