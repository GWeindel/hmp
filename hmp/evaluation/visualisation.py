import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import linear_sum_assignment

from .metrics import _null_pars


def plot_update_factor(df, value="update_diff", ylabel=None):
    """
    Boxplot, per event, of a probability-update measure across trials.

    Parameters
    ----------
    df : pd.DataFrame
        Output of `event_update` for a single model (a single `n_events`).
        Needs the columns "trial", "event" and `value`.
    value : str, default "update_diff"
        Column of `df` to plot (e.g. "update_diff", or a log-transformed ratio).
    ylabel : {"log", None}, default None
        If "log", the y-axis label indicates a log-scale quantity; otherwise it indicates the raw difference.

    Returns
    -------
    Axes of the figure
    """

    _, ax = plt.subplots(figsize=(7, 3.5))

    #One column per event, one row per trial
    wide = df.pivot(index="trial", columns="event", values=value)  # (trial, event)

    #Drop NaN before plotting
    ax.boxplot([wide[e].dropna() for e in wide.columns], positions=wide.columns, widths=0.5)

    ax.axhline(0, ls="--", c="grey")
    ax.set_xlabel("Event")
    if ylabel == "log":
        ax.set_ylabel("update factor\nlog(p_full - p_null at peak)")
    else:
        ax.set_ylabel("update factor\n(p_full - p_null at peak)")

    return ax


def null_event_probs(model, pdata, mode="single", cpus=1):
    """
    Compute the event probabilities of the fitted model and, for each event, of the corresponding null model.

    Parameters
    ----------
    model : fitted model
    pdata : EEG data
    mode : {"single", "cumulative"}, default "single"
    cpus : int, default 1
        Number of CPUs.

    Returns
    -------
    full : xarray.DataArray
        Event probabilities of the fitted model, dims (trial, sample, event).
    null : np.ndarray
        Array of shape (trial, sample, event). For each event `ev`,
        `null[:, :, ev]` is the probability of `ev` under the null model in which `ev` has been removed.
    """

    # time parameter
    tp = np.asarray(model.time_pars)
    #Event proba under the full model
    full = model.event_probabilities(pdata, np.asarray(model.channel_pars), tp, cpus=cpus)
    # Probability of each event at every sample, for every trial
    full = full.transpose("trial", "sample", "event")

    null = np.zeros(full.shape)
    nb_events = full.shape[2]
    for ev in range(nb_events):
        #Event proba under the null model
        n = model.event_probabilities(pdata, _null_pars(model, ev, mode), tp, cpus=cpus)
        #Keep only the probability of the event that was just removed
        null[:, :, ev] = n.transpose("trial", "sample", "event").values[:, :, ev]

    return full, null


def plot_full_vs_null(model, pdata, trials=None, n_trials=5, mode="single", seed=0, cpus=1):
    """
    Plot the event probabilities of the fitted model (solid) against those of the null model (dashed), with one subplot per trial.

    The dashed line of event e is the probability of e when its own channel contribution is set to zero.

    Parameters
    ----------
    model : fitted model
    pdata : EEG data
    trials : array-like of int, optional
        Indices of the trials to plot. If None, `n_trials` trials are drawn at random.
    n_trials : int, default 5
        Number of randomly selected trials (used only if `trials` is None).
    mode : {"single", "cumulative"}, default "single"
    seed : int, default 0
        Seed of the random trial selection, for reproducibility.
    cpus : int, default 1
        Number of CPUs.

    Returns
    -------
    The figure
    """
    # calculate proba
    full, null = null_event_probs(model, pdata, mode, cpus)

    pf = full.values
    nb_events = pf.shape[2]
    sfreq = full.attrs["sfreq"]

    # select the trial to plot
    if trials is None:
        trials = np.random.default_rng(seed).choice(pf.shape[0], min(n_trials, pf.shape[0]), replace=False)

    # one color per event
    colors = plt.cm.rainbow(np.linspace(0, 1, nb_events))
    # convert to millisececonds
    t = np.arange(pf.shape[1]) * 1000 / sfreq

    # one subplot for each trial
    fig, ax = plt.subplots(len(trials), 1, sharex=True, figsize=(9, 1.8 * len(trials)), squeeze=False)
    ax = ax[:, 0]
    # plot each event for each trial
    for a, tr in zip(ax, trials):
        for ev in range(nb_events):
            # full model
            a.plot(t, pf[tr, :, ev], color=colors[ev], label=f"Event {ev + 1}")
            # null model
            a.plot(t, null[tr, :, ev], ls="--", color=colors[ev])
            # mark the peak proba
            pk = pf[tr, :, ev].argmax()
            a.plot(t[pk], pf[tr, pk, ev], "o", color=colors[ev], markersize=4)

        a.set_ylabel(f"trial {tr}\nP(event)")
    ax[-1].set_xlabel("Time (ms)")
    ax[0].legend(ncol=nb_events, fontsize=7, loc="upper right")
    ax[0].set_title("solid = full model, dashed = event zeroed (null)")
    fig.tight_layout()
    return fig


def match_to_truth(d, positions, n_true):
    """
    Match each fitted event to a true (simulated) event, based on how close their peaks are.

    Parameters
    ----------
    d : pd.DataFrame
    positions : array-like, shape (trial, n_true)
        True event positions from the simulation.
    n_true : int
        Number of true events.

    Returns
    -------
    dict
        Maps each fitted event (column label of `d`) to its new label:
        - 1 to `n_true` if it is matched to the corresponding true event;
        - `n_true` + 1, `n_true` + 2, ... for the extra fitted events,
            ordered by median peak position.
    """

    # reshape datas
    peaks = d.pivot(index="trial", columns="event", values="peak")

    # convert position into array
    pos = np.asarray(positions)  # (trial, true event)

    # calculate the matching costs, the median absolute difference between every fitted event and every true event
    cost = np.median(np.abs(peaks.to_numpy()[:, :, None] - pos[:, None, :]), axis=0)
    # find optimal assignment
    fitted, true = linear_sum_assignment(cost)  # one fitted event per true event

    # label the fitted events with the number of their true event
    columns = {peaks.columns[f]: t + 1 for f, t in zip(fitted, true)}
    # extras events get their own column
    extras = peaks.drop(columns=list(columns)).median().sort_values().index
    columns.update({e: n_true + 1 + k for k, e in enumerate(extras)})
    return columns


def plot_update_boxes(d, rates, n_true, title):
    """
    Plot the update boxplots (difference and log-ratio) on pooled trials,
    with red shading proportional to the share of events flagged as hallucinated.

    Parameters
    ----------
    d : pd.DataFrame
    rates : pd.DataFrame
        Indexed by event label, with columns "sum" (number of flagged events),
        "count" (number of events) and "mean" (share flagged).
    n_true : int
        Number of true events; labels above it are shown as "extra".
    title : str
        Title of both figures.

    Returns
    -------
    Two figures.
    """
    #log10 of the ratio
    d_log = d.assign(log10_ratio=np.log10(d.update_ratio).replace([-np.inf, np.inf], np.nan))

    ax_diff = plot_update_factor(d)
    ax_log = plot_update_factor(d_log, value="log10_ratio", ylabel="log")
    ax_log.set_ylabel("log10(p_full / p_null)")

    #event name (true/extra) and number of flagged events
    labels = [f"{f'extra {c - n_true}' if c > n_true else f'true {c}'}\nflagged {int(r['sum'])}/{int(r['count'])}"
              for c, r in rates.iterrows()]

    for ax in (ax_diff, ax_log):
        for c, r in rates.iterrows():
            #highlight flagged events in red
            ax.axvspan(c - 0.4, c + 0.4, color="tab:red", alpha=0.3 * r["mean"])
        ax.set_xticks(list(rates.index))
        ax.set_xticklabels(labels)
        ax.set_xlabel("Fitted event, matched to the true events")
        ax.set_title(title)
        ax.figure.tight_layout()
    plt.show()

