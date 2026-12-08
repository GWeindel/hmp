import numpy as np
import pandas as pd


def _null_pars(model, ev, mode):
    """
    Build the channel parameters of the "null" model, i.e. the fitted model
    in which the EEG contribution of one or more events has been removed.

    Parameters
    ----------
    model : fitted model
    ev : int index of the event to remove
    mode: {"single", "cumulative"}
        - "single": remove only envent "ev".
        - "cumulative": remove event "ev" and all subsequent events.

    Returns
    -------
    np.array
        Copy of the channel parameters with the selected events set to 0

    """
    null_ch = np.array(model.channel_pars, copy=True)
    if mode == "single":
        #set the channel contribution of the given event to 0
        null_ch[:, ev, :] = 0
    elif mode == "cumulative":
        #set the channel contribution starting from the given event until the last to 0
        null_ch[:, ev:, :] = 0
    else:
        raise ValueError("mode must be 'single' or 'cumulative'")
    return null_ch


def event_update(model, pdata, mode="single", eps=1e-12, cpus=1):
    """
    Compare event probabilities from the full (fitted) model with those of a
    null model in which the EEG channel contribution of some events is removed.

    Parameters
    ----------
    model : fitted model
    pdata : EEG data
    mode : {"single", "cumulative"}, default "single"
        - "single": remove only event e.
        - "cumulative": remove event e and all later events.
    eps : float, default 1e-12
        Lower bound to avoid division by zero.
    cpus : int, default 1
        Number of CPUs used to compute the probabilities.

    Returns
    -------
    pd.DataFrame
        One row per (event, trial), with columns:
        - n_events:     total number of events in the model
        - event:        event number
        - trial:        trial index
        - peak:         sample of the most likely onset in the fitted model
        - p_full:       p(event at peak) under the fitted model
        - p_null:       p(event at peak) under the null model
        - update_ratio: p_full / p_null (~1 => the EEG did not move the probability)
        - update_rel:   relative change, (p_full - p_null) / p_null
        - update_diff:  absolute difference, p_full - p_null
        - lkh_gain:     trial log-likelihood of the fitted model minus the null model

    """
    ch, tp = np.asarray(model.channel_pars), np.asarray(model.time_pars)  # (group, event, channel)

    n_events = ch.shape[1]

    #Event probabilities under the full model
    full = model.event_probabilities(pdata, ch, tp, cpus=cpus)
    # Probabilities of each event at every sample, for every trial
    pf = full.transpose("trial", "sample", "event").values
    # log-likelihood of each trial under the full model
    lk_full = np.asarray(full.attrs["trial_lkh"], dtype=float)

    n_trials = pf.shape[0]
    trial_indices = np.arange(n_trials)

    result = []
    # Build one null model per event and compare it with the full model
    for ev in range(n_events):
        null_ch = _null_pars(model, ev, mode)

        #Event probabilities under the null model
        null = model.event_probabilities(pdata, null_ch, tp, cpus=cpus)
        # Probabilities of each event at every sample, for every trial
        pn = null.transpose("trial", "sample", "event").values
        # log-likelihood of each trial under the null model
        lk_null = np.asarray(null.attrs["trial_lkh"], dtype=float)

        #For each trial, find the sample where event "ev" is the most probable
        event_probs = pf[:, :, ev]
        peak = event_probs.argmax(1)

        # extract probability at the peak
        p_full, p_null = pf[trial_indices, peak, ev], pn[trial_indices, peak, ev]

        proba_diff = p_full - p_null
        proba_ratio = p_full / np.maximum(p_null, eps)
        relative_diff = proba_diff / np.maximum(p_null, eps)
        likelihood_gain = lk_full - lk_null

        event_result = pd.DataFrame({
            "n_events": n_events,
            "event": ev + 1,
            "trial": trial_indices,
            "peak": peak,
            "p_full": p_full,
            "p_null": p_null,
            "update_ratio": proba_ratio,
            "update_rel": relative_diff,
            "update_diff": proba_diff,
            "lkh_gain": likelihood_gain
        })
        result.append(event_result)

    # concatenate every thing into a dataframe, replace infinite value with NaN (when log-likelihood calculation failed)
    return pd.concat(result, ignore_index=True).replace([np.inf, -np.inf], np.nan)


def update_summary(df):
    """
    Summarize the probability updates across trials, separately for each number of events and each event.

    Parameters
    ----------
    df : pd.DataFrame
        Output of `event_update`.

    Returns
    -------
    pd.DataFrame
        One row per (n_events, event), with columns:
        - ratio_median:    median of update_ratio
        - diff_median:     median of update_diff
        - lkh_gain_mean:   mean log-likelihood gain
    """

    return df.groupby(["n_events", "event"]).agg(
        ratio_median=("update_ratio", "median"),
        diff_median=("update_diff", "median"),
        lkh_gain_mean=("lkh_gain", "mean"),
    ).reset_index()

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

def flag_hallucinations(df, update_factor_frac=0.25, min_update_factor=0.002):
    """
    Flag events whose probability update is small, which suggests the event is "hallucinated".

    An event is flagged when its median probability update (`diff_median`) is
    below a threshold, defined as a fraction of the median update of the other
    events of the same model, and never lower than a fixed minimum.

    Parameters
    ----------
    df : pd.DataFrame
        Output of `update_summary` (needs "n_events" and "diff_median").
    update_factor_frac : float, default 0.25
        Fraction of the reference update (median of the other events in the same model) used as relative threshold.
    min_update_factor : float, default 0.002
        Minimum absolute threshold on the update.

    Returns
    -------
    pd.DataFrame
        Copy of `df` with two new columns:
        - "diff_median_ref": median of `diff_median` over the other events of the same model (current event excluded)
        - "hallucinated":    True if the event is flagged as hallucinated
    """
    out = df.copy()

    #median of other events in the same group (excluding current event)
    out["diff_median_ref"] = (
        out.groupby("n_events")["diff_median"]
        .transform(lambda s: [s.drop(i).median() for i in s.index])
    )

    #threshold floored by an absolute minimum
    threshold = np.fmax(update_factor_frac * out["diff_median_ref"], min_update_factor)

    #flag event whose update is below the threshold
    out["hallucinated"] = out["diff_median"] < threshold
    return out