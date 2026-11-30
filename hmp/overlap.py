"""Exact forward-backward with overlapping whitened events (issue #262).

With a noise model (``hmp.noise``) an event of ``width`` samples becomes a whitened event of
``len_event = width + order`` samples. Two events closer than that overlap after whitening,
and the log-likelihood of a trial gets one extra term per overlapping pair,
``-omega_i' G(a, d) omega_j``, with ``d`` the distance of the two events and ``a`` the number of
samples of the earlier whitened event that fall inside the trial. The likelihood is a valid
density only if every pair that can overlap is in the forward-backward step.

Events ``k`` apart are at least ``k * min_gap`` samples apart, so pairs up to
``K = ceil(len_event / min_gap) - 1`` apart can overlap. The state of an event holds its most
recent gaps for as long as their running sum stays at most ``len_event - 1 - min_gap``. Any
older event is at least ``len_event`` samples away from every later event, so all histories that
differ only in such events have the same future and merge into one state ("far"). This is
exact. The first-order model (adjacent pairs only) and hmp's model (no overlap) are special
cases. Positions are counted from the trial end, so the trial-end truncation is the same for
every trial.

Two implementations give the same numbers: ``forward_backward_reference`` (numpy, kept for
tests and as the fallback) and ``forward_backward_kernel`` (loops, compiled with numba when it
is installed, plain Python otherwise). ``forward_backward`` picks the compiled kernel if numba is
available and the reference otherwise.
"""

import numpy as np

try:  # numba is optional, the numpy reference is the fallback
    from numba import njit

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # noqa: ARG001 (same signature as numba.njit)
        """Return the function unchanged (numba is not installed)."""
        if args and callable(args[0]):
            return args[0]
        return lambda func: func

# State counts above which a fit warns, and above which it refuses to run
STATE_WARNING = 1000
STATE_LIMIT = 20000


def cross_terms(whitened: np.ndarray) -> np.ndarray:
    """
    Return the overlap matrices ``G[a, d] = sum_(l=d..a-1) D_l' D_(l-d)`` of two whitened events.

    ``G[a, d]`` couples an earlier event with ``a`` observed samples to a later event ``d``
    samples after it. It is zero for ``d >= a``.

    Parameters
    ----------
    whitened : np.ndarray
        3D array (len_event, n_comp, n_comp), the whitened template ``D``.

    Returns
    -------
    np.ndarray
        4D array (len_event + 1, len_event, n_comp, n_comp).
    """
    len_event, n_comp = whitened.shape[0], whitened.shape[1]
    out = np.zeros((len_event + 1, len_event, n_comp, n_comp))
    for dist in range(len_event):
        acc = np.zeros((n_comp, n_comp))
        for n_obs in range(1, len_event + 1):
            lag = n_obs - 1
            if lag >= dist:
                acc = acc + whitened[lag].T @ whitened[lag - dist]
            out[n_obs, dist] = acc
    return out


def overlap_tables(cross: np.ndarray, channel_pars: np.ndarray, max_order: int | None = None):
    """
    Return the overlap exponents ``x[a, d] = omega_i' G[a, d] omega_j`` of every pair order.

    Parameters
    ----------
    cross : np.ndarray
        Output of ``cross_terms``.
    channel_pars : np.ndarray
        2D array (n_events, n_comp), the topographies.
    max_order : int, optional
        Keep only pairs up to this many events apart (for tests). Default is None (all pairs).

    Returns
    -------
    dict
        ``{order: [x for the pairs (k, k + order), k = 0 .. n_events - 1 - order]}``.
    """
    n_events = len(channel_pars)
    top = n_events - 1 if max_order is None else min(n_events - 1, max_order)
    return {
        order: [np.einsum("c,adce,e->ad", channel_pars[k - order], cross, channel_pars[k])
                for k in range(order, n_events)]
        for order in range(1, top + 1)
    }


def _get_x(xs, order, event):
    """Overlap table of the pair (event - order, event), or None."""
    if xs is None or order not in xs:
        return None
    k = event - order
    if k < 0 or k >= len(xs[order]):
        return None
    return xs[order][k]


def max_pair_order(min_gap: int, len_event: int) -> int:
    """
    Return the largest number of events apart that two overlapping events can be.

    Parameters
    ----------
    min_gap : int
        Smallest interior gap with positive probability, in samples.
    len_event : int
        Length of a whitened event, in samples.

    Returns
    -------
    int
        ``ceil(len_event / min_gap) - 1``.
    """
    return int(np.ceil(len_event / min_gap)) - 1


class ExactStates:
    """
    Exact state set of the forward-backward step with overlapping events.

    A state is the tuple of the most recent gaps of an event (newest first) as long as their
    running sum stays at most ``len_event - 1 - min_gap``. The empty tuple is the state "far".

    Parameters
    ----------
    pmfs : list of np.ndarray
        Stage-duration pmfs, one per stage (the interior ones define the possible gaps).
    len_event : int
        Length of a whitened event, in samples.
    n_pos : int, optional
        Number of positions of the longest trial. Gaps that do not fit are left out.
    short_gaps : list of int, optional
        Short gaps to use instead of the ones derived from the pmfs.
    min_gap : int, optional
        Smallest interior gap to use instead of the one derived from the pmfs.

    Attributes
    ----------
    states : list of tuple
        The states, sorted by the number of gaps, with "far" (the empty tuple) last.
    n_states : int
        Number of states per time point.
    far : int
        Index of the state "far".
    short_gaps : list of int
        Gaps that can lead to an overlap with an earlier event than the previous one.
    distances : list of np.ndarray
        For each state, the distances (0, g_1, g_1 + g_2, ...) of its events to the newest one.
    target : np.ndarray
        2D array (n_short_gaps, n_states), the state after a short gap from each state.
    order : int
        Largest pair order that the states can hold.
    """

    def __init__(self, pmfs, len_event, n_pos=None, short_gaps=None, min_gap=None):  # noqa: PLR0913, PLR0917
        n_events = len(pmfs) - 1
        n_pos = n_pos if n_pos is not None else min(len(p) for p in pmfs)
        support = np.zeros(len_event, bool)
        for k in range(1, n_events):
            q = np.asarray(pmfs[k], float)[:len_event]
            support[: len(q)] |= q > 0
        if min_gap is None:
            min_gap = int(np.argmax(support)) if support.any() else len_event
        if n_events >= 2 and min_gap < 1 and support.any():
            raise ValueError("Two events at the same sample (gap 0) are not supported.")
        max_short = len_event - 1 - min_gap
        if short_gaps is None:
            short_gaps = [g for g in range(max(min_gap, 1), max_short + 1)
                          if g < len_event and support[g]] if n_events >= 2 else []
        short_gaps = [int(g) for g in short_gaps if g < n_pos]
        self.len_event, self.min_gap, self.max_short = len_event, min_gap, max_short
        self.short_gaps = short_gaps
        states = []

        def grow(prefix, total):
            for gap in sorted(short_gaps):
                if total + gap <= max_short:
                    longer = prefix + (gap,)
                    states.append(longer)
                    grow(longer, total + gap)

        grow((), 0)
        states.sort(key=lambda t: (len(t), t))
        states.append(())
        self.states = states
        self.n_states = len(states)
        self.far = self.n_states - 1
        index = {t: i for i, t in enumerate(states)}
        self.distances = [np.r_[0, np.cumsum(t)].astype(int) for t in states]
        self.depth = np.array([len(t) for t in states], int)
        self.order = int(self.depth.max()) + 1 if self.n_states > 1 else 1
        target = np.zeros((len(short_gaps), self.n_states), int)
        for ig, gap in enumerate(short_gaps):
            for s, state in enumerate(states):
                new = (gap,) + state
                while sum(new) > max_short:
                    new = new[:-1]
                target[ig, s] = index[new]
        self.target = target
        newest = np.array([t[0] if t else -1 for t in states], int)
        # target columns per short gap (a short state's newest gap is its first entry)
        self.target_cols = [np.where(newest == g)[0] for g in short_gaps]
        self.merge = []
        for ig in range(len(short_gaps)):
            mat = np.zeros((self.n_states, len(self.target_cols[ig])))
            col = {t: c for c, t in enumerate(self.target_cols[ig])}
            for s in range(self.n_states):
                mat[s, col[target[ig, s]]] = 1.0
            self.merge.append(mat)


def count_states(min_gap: int, width: int, order: int) -> int:
    """
    Return the number of states per time point when every gap of at least ``min_gap`` is possible.

    Parameters
    ----------
    min_gap : int
        Minimum distance between two events, in samples.
    width : int
        Template length, in samples.
    order : int
        VAR order of the noise model.

    Returns
    -------
    int
        Number of states (43 for ``min_gap=6, width=5, order=20``).
    """
    len_event = width + order
    n = len_event + 5
    flat = np.ones(n)
    interior = np.r_[np.zeros(min_gap), np.ones(n - min_gap)]
    return ExactStates([flat] + [interior] * 3 + [flat], len_event, n_pos=n).n_states


def _transition_tables(pmfs, xs, n_pos, width, len_event, states):  # noqa: PLR0913, PLR0917
    """Transition pieces for the reference, per interior transition into event j = 1..I-1.

    far[j] (n_pos, n_pos): [u', u] = p_j(d) f1(a(u'), d), d = u' - u >= 0 not a short gap.
    short[j] (n_short, n_states, n_pos): factor of source s at position v + g into target v.
    """
    n_events = len(pmfs) - 1
    gaps, n_states = states.short_gaps, states.n_states
    n_obs = np.minimum(len_event, width + np.arange(n_pos + 2 * len_event + 2))
    dist = np.arange(n_pos)[:, None] - np.arange(n_pos)[None, :]
    upos = np.arange(n_pos)[:, None].repeat(n_pos, 1)
    dclip = np.clip(dist, 0, n_pos - 1)
    is_short = np.zeros(n_pos + len_event + 2, bool)
    if gaps:
        is_short[np.array(gaps)] = True
    pos = np.arange(n_pos)
    far, short = [None], [None]
    for event in range(1, n_events):
        prob = np.zeros(n_pos + len_event + 2)
        q = np.asarray(pmfs[event], float)[:n_pos]
        prob[: len(q)] = q
        x1 = _get_x(xs, 1, event)
        if x1 is None:
            x1 = np.zeros((len_event + 1, len_event))
        with np.errstate(over="ignore"):
            f1 = np.where(dist < len_event,
                          np.exp(-x1[n_obs[upos], np.clip(dist, 0, len_event - 1)]), 1.0)
        far.append(np.where((dist >= 0) & ~is_short[dclip] & (prob[dclip] > 0),
                            prob[dclip] * f1, 0.0))
        fac = np.zeros((len(gaps), n_states, n_pos))
        for ig, gap in enumerate(gaps):
            if prob[gap] == 0:
                continue
            for s in range(n_states):
                log_f = np.zeros(n_pos)
                for k, hk in enumerate(states.distances[s]):
                    if hk + gap >= len_event:
                        break  # distances increase, farther events cannot overlap either
                    x = _get_x(xs, k + 1, event)
                    if x is None:
                        continue
                    log_f += x[n_obs[pos + gap + hk], hk + gap]
                with np.errstate(over="ignore"):
                    fac[ig, s] = prob[gap] * np.exp(-log_f)
        short.append(fac)
    return far, short, n_obs


def forward_backward_reference(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915, PLR0917
    log_evidence, n_pos, pmfs, xs, width, len_event, posteriors=True, tables=None,
    keep_forward=False,
):
    """
    Run the exact-state forward-backward step (numpy reference implementation).

    The forward and backward values are scaled per event, so large evidence values do not
    overflow. Positions are counted from the trial end.

    Parameters
    ----------
    log_evidence : np.ndarray
        3D array (n_trials, max_pos, n_events), ``omega' h(t) - 0.5 omega' E(t) omega`` for every
        event and position (left-aligned, positions beyond a trial are ignored).
    n_pos : np.ndarray
        Number of possible event positions of each trial.
    pmfs : list of np.ndarray
        Stage-duration pmfs (n_events + 1 arrays, at least max_pos long).
    xs : dict
        Overlap exponents, see ``overlap_tables``. Missing orders count as no overlap.
    width : int
        Template length, in samples.
    len_event : int
        Length of a whitened event, in samples.
    posteriors : bool, optional
        Whether to compute the event probabilities and expected counts. Default is True.
    tables : tuple, optional
        ``(states, far, short, n_obs)`` built for at least max_pos positions. Default is None.
    keep_forward : bool, optional
        Also return the scaled forward values and the transition tables (``alpha``, ``far``,
        ``short``, ``p_last``), as needed by ``sample_event_times``. Default is False.

    Returns
    -------
    dict
        ``ll`` (n_trials,) log-likelihood ratio of each trial against noise only (including the
        stage pmfs). With ``posteriors``: ``gamma`` (n_trials, max_pos, n_events) event
        probabilities, ``hist`` (n_events + 1, max_pos) expected stage-duration counts and
        ``pairs`` (n_events, max(n_events - 1, 1), len_event, len_event + 1), the expected
        number of pairs ``(k, k + order)`` at distance ``d`` with ``a`` observed samples of the
        earlier event, as ``pairs[order, k, d, a]``.
    """
    n_trials, n_max, n_events = log_evidence.shape
    if tables is None:
        states = ExactStates(pmfs, len_event, n_max)
        far_t, short_t, n_obs = _transition_tables(pmfs, xs, n_max, width, len_event, states)
    else:
        states, far_t, short_t, n_obs = tables
    gaps = list(states.short_gaps)
    n_states, far = states.n_states, states.far
    far_t = [None] + [t[:n_max, :n_max] for t in far_t[1:]]
    short_t = [None] + [t[:, :, :n_max] for t in short_t[1:]]
    pos = np.arange(n_max)
    rev = n_pos[:, None] - 1 - pos[None, :]
    valid = rev >= 0
    rows = np.arange(n_trials)[:, None]
    logev = np.where(valid[:, :, None], log_evidence[rows, np.clip(rev, 0, n_max - 1)], -np.inf)
    peak = logev.max(axis=1)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    ev = np.exp(logev - peak[:, None, :])
    first = np.asarray(pmfs[0], float)
    p_first = np.where(valid, first[np.clip(rev, 0, len(first) - 1)], 0.0)
    last = np.zeros(n_max)
    q = np.asarray(pmfs[n_events], float)[:n_max]
    last[: len(q)] = q
    p_last = np.where(valid, last[None, :], 0.0)
    alpha = np.zeros((n_events, n_trials, n_max, n_states))
    log_c = np.zeros(n_trials)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        alpha[0][:, :, far] = p_first * ev[:, :, 0]
        for event in range(n_events):
            a = alpha[event]
            if event > 0:
                prev = alpha[event - 1]
                a[:, :, far] = prev.sum(2) @ far_t[event]
                for ig, gap in enumerate(gaps):
                    if gap >= n_max:
                        continue
                    z = prev[:, gap:, :] * short_t[event][ig][:, : n_max - gap].T[None]
                    a[:, : n_max - gap, states.target_cols[ig]] += z @ states.merge[ig]
                a *= ev[:, :, event][:, :, None]
            c = a.sum((1, 2))
            a *= np.where(c > 0, 1.0 / c, 0.0)[:, None, None]
            log_c += np.log(c)
        c_end = (alpha[n_events - 1].sum(2) * p_last).sum(1)
        ll = log_c + np.log(c_end) + peak.sum(1)
    out = {"ll": ll, "states": states}
    if keep_forward:
        out.update(alpha=alpha, far=far_t, short=short_t, p_last=p_last)
    if not posteriors:
        return out
    ok = np.isfinite(ll)
    n_cells = len_event * (len_event + 1)
    hist = np.zeros((n_events + 1, n_max))
    pairs = np.zeros((n_events, max(n_events - 1, 1), len_event, len_event + 1))
    beta = np.zeros((n_events, n_trials, n_max, n_states))
    b = np.repeat(p_last[:, :, None], n_states, 2)
    scale = b.max((1, 2), keepdims=True)
    scale[scale == 0] = 1.0
    beta[n_events - 1] = b / scale
    dist = np.arange(n_max)[:, None] - np.arange(n_max)[None, :]
    upper = dist >= 0
    dflat = dist[upper]
    aflat = n_obs[np.arange(n_max)[:, None].repeat(n_max, 1)][upper]
    near = dflat < len_event
    for event in range(n_events - 1, 0, -1):
        wm = ev[:, :, event][:, :, None] * beta[event]
        b = np.zeros((n_trials, n_max, n_states))
        b += (wm[:, :, far] @ far_t[event].T)[:, :, None]
        for ig, gap in enumerate(gaps):
            if gap >= n_max:
                continue
            b[:, gap:, :] += wm[:, : n_max - gap, states.target[ig]] * \
                short_t[event][ig][:, : n_max - gap].T[None]
        with np.errstate(divide="ignore", invalid="ignore"):
            norm = (alpha[event - 1] * b).sum((1, 2))
            at = alpha[event - 1] * np.where((norm > 0) & ok, 1.0 / norm, 0.0)[:, None, None]
        hk = np.zeros(n_max)
        joint = (at.sum(2).T @ wm[:, :, far]) * far_t[event]  # [u', u]
        jflat = joint[upper]
        hk += np.bincount(dflat, weights=jflat, minlength=n_max)[:n_max]
        counts = {o: np.zeros(n_cells) for o in range(1, event + 1)}
        counts[1] += np.bincount(dflat[near] * (len_event + 1) + aflat[near],
                                 weights=jflat[near], minlength=n_cells)[:n_cells]
        for ig, gap in enumerate(gaps):
            if gap >= n_max:
                continue
            jg = np.einsum("nvs,nvs->sv", at[:, gap:, :], wm[:, : n_max - gap, states.target[ig]])
            jg = jg * short_t[event][ig][:, : n_max - gap]
            hk[gap] += jg.sum()
            usrc = np.arange(n_max - gap) + gap
            for s in range(n_states):
                for k, dk in enumerate(states.distances[s]):
                    order = k + 1
                    if dk + gap >= len_event or order > event:
                        break
                    ix = (dk + gap) * (len_event + 1) + n_obs[usrc + dk]
                    counts[order] += np.bincount(ix, weights=jg[s], minlength=n_cells)[:n_cells]
        hist[event] = hk
        for order in range(1, event + 1):
            pairs[order, event - order] = counts[order].reshape(len_event, len_event + 1)
        scale = b.max((1, 2), keepdims=True)
        scale[scale == 0] = 1.0
        beta[event - 1] = b / scale
    post = np.einsum("inus,inus->inu", alpha, beta)
    total = post.sum(2, keepdims=True)
    total[total == 0] = 1.0
    post = post / total
    post[:, ~ok, :] = 0.0
    tix = np.clip(n_pos[:, None] - 1 - pos[None, :], 0, n_max - 1)
    inside = pos[None, :] < n_pos[:, None]
    gamma = np.where(inside[:, :, None], np.transpose(post, (1, 2, 0))[rows, tix], 0.0)
    hist[0] = gamma[:, :, 0].sum(0)
    hist[n_events] = post[n_events - 1].sum(0)
    out.update(gamma=gamma, hist=hist, pairs=pairs)
    return out


@njit(cache=True)
def _kernel(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915, PLR0917
    logev, n_pos, p_first, p_last, p_far, f1, fac, target, gaps, dists, depth, n_src,
    d_min, n_obs, len_event, n_edge, posteriors, ll, gamma, hist, pairs,
):
    """Loop version of the exact-state forward-backward (states: 0 = far, then by depth).

    Runs trial by trial over the trial's own length. ``n_src[j]`` is the number of states event
    j can be in (an event holds at most j gaps). Short-gap factors are constant once every
    template is inside the trial, so ``fac`` holds only ``n_edge + 1`` rows of positions.
    """
    n_trials, _, n_events = logev.shape
    n_gaps = gaps.shape[0]
    n_states = target.shape[1]
    n_max = 1
    for n in range(n_trials):
        n_max = max(n_max, n_pos[n])
    ev = np.zeros((n_max, n_events))
    peak = np.zeros(n_events)
    alpha = np.zeros((n_events, n_max, n_states))
    beta = np.zeros((n_events, n_max, n_states))
    c_ev = np.zeros(n_events)
    tot = np.zeros(n_max)
    w_inside = np.zeros(n_max)
    wm = np.zeros((n_max, n_states))
    b = np.zeros((n_max, n_states))
    wf = np.zeros(n_max)
    g_pos = np.zeros(n_max)
    j_acc = np.zeros((max(n_gaps, 1), n_states))
    for n in range(n_trials):
        size = n_pos[n]
        for j in range(n_events):
            top = -np.inf
            for v in range(size):
                top = max(top, logev[n, size - 1 - v, j])
            if not np.isfinite(top):
                top = 0.0
            peak[j] = top
            for v in range(size):
                ev[v, j] = np.exp(logev[n, size - 1 - v, j] - top)
        for j in range(n_events):
            for v in range(size):
                for s in range(n_src[j]):
                    alpha[j, v, s] = 0.0
        log_c = 0.0
        bad = False
        for v in range(size):
            alpha[0, v, 0] = p_first[size - 1 - v] * ev[v, 0]
        for j in range(n_events):
            ns_t = n_src[j]
            if j > 0:
                ns = n_src[j - 1]
                for u in range(size):
                    acc = 0.0
                    for s in range(ns):
                        acc += alpha[j - 1, u, s]
                    tot[u] = acc
                dmn = d_min[j]
                for d in range(size):
                    w = p_far[j, d]
                    if d < len_event:
                        w *= f1[j, len_event, d]
                    w_inside[d] = w
                for v in range(size):
                    acc = 0.0
                    u0 = v + dmn
                    for u in range(u0, min(n_edge, size)):
                        d = u - v
                        w = p_far[j, d]
                        if d < len_event:
                            w *= f1[j, n_obs[u], d]
                        acc += tot[u] * w
                    for u in range(max(u0, n_edge), size):
                        acc += tot[u] * w_inside[u - v]
                    alpha[j, v, 0] = acc
                    row = min(v, n_edge)
                    for ig in range(n_gaps):
                        u = v + gaps[ig]
                        if u >= size:
                            continue
                        for s in range(ns):
                            alpha[j, v, target[ig, s]] += alpha[j - 1, u, s] * fac[j, row, ig, s]
                for v in range(size):
                    e = ev[v, j]
                    for s in range(ns_t):
                        alpha[j, v, s] *= e
            c = 0.0
            for v in range(size):
                for s in range(ns_t):
                    c += alpha[j, v, s]
            c_ev[j] = c
            if c > 0.0:
                for v in range(size):
                    for s in range(ns_t):
                        alpha[j, v, s] /= c
                log_c += np.log(c)
            else:
                bad = True
        c_end = 0.0
        for v in range(size):
            acc = 0.0
            for s in range(n_src[n_events - 1]):
                acc += alpha[n_events - 1, v, s]
            c_end += acc * p_last[v]
        if bad or c_end <= 0.0:
            ll[n] = -np.inf
            continue
        total_peak = 0.0
        for j in range(n_events):
            total_peak += peak[j]
        ll[n] = log_c + np.log(c_end) + total_peak
        if not posteriors:
            continue
        top = 0.0
        for v in range(size):
            top = max(top, p_last[v])
        for v in range(size):
            for s in range(n_src[n_events - 1]):
                beta[n_events - 1, v, s] = p_last[v] / top
        for j in range(n_events - 1, 0, -1):
            ns = n_src[j - 1]
            ns_t = n_src[j]
            z_sum = 0.0
            for v in range(size):
                e = ev[v, j]
                for s in range(ns_t):
                    wm[v, s] = e * beta[j, v, s]
                    z_sum += alpha[j, v, s] * beta[j, v, s]
            norm = c_ev[j] * z_sum  # = sum_(u, s) alpha[j - 1, u, s] b[u, s]
            inv = 1.0 / norm if norm > 0.0 else 0.0
            dmn = d_min[j]
            for d in range(size):
                w = p_far[j, d]
                if d < len_event:
                    w *= f1[j, len_event, d]
                w_inside[d] = w
            for v in range(size):
                wf[v] = wm[v, 0]
            for ig in range(n_gaps):
                for s in range(ns):
                    j_acc[ig, s] = 0.0
            for u in range(size):
                acc = 0.0
                for s in range(ns):
                    acc += alpha[j - 1, u, s]
                cz = acc * inv
                acc = 0.0
                if u < n_edge:
                    au = n_obs[u]
                    for d in range(dmn, u + 1):
                        q = wf[u - d] * p_far[j, d]
                        if d < len_event:
                            q *= f1[j, au, d]
                        acc += q
                        hist[j, d] += cz * q
                        if d < len_event:
                            pairs[1, j - 1, d, au] += cz * q
                else:
                    dl = min(len_event, u + 1)
                    for d in range(dmn, dl):
                        q = wf[u - d] * w_inside[d]
                        acc += q
                        hist[j, d] += cz * q
                        pairs[1, j - 1, d, len_event] += cz * q
                    for d in range(max(dmn, dl), u + 1):
                        q = wf[u - d] * w_inside[d]
                        acc += q
                        hist[j, d] += cz * q
                for s in range(ns):
                    b[u, s] = acc
                for ig in range(n_gaps):
                    g = gaps[ig]
                    v = u - g
                    if v < 0:
                        continue
                    row = min(v, n_edge)
                    if u >= n_edge:  # every partner is inside the trial: a = len_event
                        for s in range(ns):
                            q = wm[v, target[ig, s]] * fac[j, row, ig, s]
                            b[u, s] += q
                            j_acc[ig, s] += alpha[j - 1, u, s] * q
                    else:
                        for s in range(ns):
                            q = wm[v, target[ig, s]] * fac[j, row, ig, s]
                            b[u, s] += q
                            jw = alpha[j - 1, u, s] * q * inv
                            if jw == 0.0:
                                continue
                            hist[j, g] += jw
                            for k in range(depth[s] + 1):
                                hk = dists[s, k]
                                if hk + g >= len_event or k + 1 > j:
                                    break
                                pairs[k + 1, j - 1 - k, hk + g, n_obs[u + hk]] += jw
            for ig in range(n_gaps):
                g = gaps[ig]
                for s in range(ns):
                    jw = j_acc[ig, s] * inv
                    if jw == 0.0:
                        continue
                    hist[j, g] += jw
                    for k in range(depth[s] + 1):
                        hk = dists[s, k]
                        if hk + g >= len_event or k + 1 > j:
                            break
                        pairs[k + 1, j - 1 - k, hk + g, len_event] += jw
            top = 0.0
            for u in range(size):
                for s in range(ns):
                    top = max(top, b[u, s])
            if top == 0.0:
                top = 1.0
            for u in range(size):
                for s in range(ns):
                    beta[j - 1, u, s] = b[u, s] / top
        for j in range(n_events):
            tg = 0.0
            for v in range(size):
                acc = 0.0
                for s in range(n_src[j]):
                    acc += alpha[j, v, s] * beta[j, v, s]
                g_pos[v] = acc
                tg += acc
            if tg == 0.0:
                tg = 1.0
            for v in range(size):
                gamma[n, size - 1 - v, j] = g_pos[v] / tg
            if j == 0:
                for v in range(size):
                    hist[0, size - 1 - v] += g_pos[v] / tg
            if j == n_events - 1:
                for v in range(size):
                    hist[n_events, v] += g_pos[v] / tg


def _kernel_tables(pmfs, xs, n_max, width, len_event, states):  # noqa: PLR0913, PLR0914, PLR0917
    """Tables for ``_kernel`` (same factors as ``_transition_tables``, states in kernel order)."""
    n_events = len(pmfs) - 1
    n_edge = len_event - width
    gaps = np.array(states.short_gaps, np.int64)
    n_gaps, n_states = len(gaps), states.n_states
    n_obs = np.minimum(len_event, width + np.arange(n_max + 2 * len_event + 2)).astype(np.int64)

    def pad(q, n):
        out = np.zeros(n)
        q = np.asarray(q, float)[:n]
        out[: len(q)] = q
        return out

    p_first, p_last = pad(pmfs[0], n_max + 1), pad(pmfs[n_events], n_max + 1)
    p_far = np.zeros((n_events, n_max + 1))
    f1 = np.ones((n_events, len_event + 1, len_event))
    fac = np.zeros((n_events, max(n_gaps, 1), n_states, n_edge + 1))
    n_depth = int(states.depth.max()) + 1
    dists = np.full((n_states, n_depth), 10**6, np.int64)
    for s in range(n_states):
        dists[s, : len(states.distances[s])] = states.distances[s]
    rows = np.arange(n_edge + 1)
    for j in range(1, n_events):
        prob = pad(pmfs[j], n_max + len_event + 2)
        pf = prob[: n_max + 1].copy()
        if n_gaps:
            pf[gaps[gaps <= n_max]] = 0.0
        p_far[j] = pf
        x1 = _get_x(xs, 1, j)
        if x1 is not None:
            with np.errstate(over="ignore"):
                f1[j] = np.exp(-x1)
        if n_gaps == 0:
            continue
        log_f = np.zeros((n_gaps, n_states, n_edge + 1))
        for k in range(n_depth):
            x = _get_x(xs, k + 1, j)
            if x is None:
                continue
            hk = dists[:, k]
            dd = hk[None, :] + gaps[:, None]
            ok = (states.depth[None, :] >= k) & (dd < len_event)
            if not ok.any():
                continue
            ig, s = np.nonzero(ok)
            where = rows[None, :] + gaps[ig][:, None] + hk[s][:, None]
            log_f[ig, s] += x[n_obs[where], dd[ig, s][:, None]]
        with np.errstate(over="ignore"):
            fac[j] = prob[gaps][:, None, None] * np.exp(-log_f)
    perm = np.r_[states.far, np.arange(states.far)]  # kernel index -> state index
    inv = np.empty(n_states, np.int64)
    inv[perm] = np.arange(n_states)
    target = inv[states.target][:, perm] if n_gaps else np.zeros((1, n_states), np.int64)
    depth = states.depth[perm].astype(np.int64)
    n_src = np.array([int(np.sum(depth <= j)) for j in range(n_events)], np.int64)
    d_min = np.array([int(np.argmax(p_far[j] > 0)) if np.any(p_far[j] > 0) else n_max + 1
                      for j in range(n_events)], np.int64)
    return dict(p_first=p_first, p_last=p_last, p_far=p_far, f1=f1,
                fac=np.ascontiguousarray(fac[:, :, perm].transpose(0, 3, 1, 2)), d_min=d_min,
                target=np.ascontiguousarray(target, dtype=np.int64), gaps=gaps,
                dists=np.ascontiguousarray(dists[perm]), depth=depth, n_src=n_src, n_obs=n_obs,
                n_edge=n_edge)


def forward_backward_kernel(  # noqa: PLR0913, PLR0917
    log_evidence, n_pos, pmfs, xs, width, len_event, posteriors=True, states=None
):
    """
    Run the exact-state forward-backward step with the loop kernel.

    Same model, inputs and outputs as ``forward_backward_reference``. The kernel is compiled by
    numba when it is installed, otherwise it runs as plain Python (slow, used in tests).

    Parameters
    ----------
    log_evidence, n_pos, pmfs, xs, width, len_event, posteriors :
        As in ``forward_backward_reference``.
    states : ExactStates, optional
        State set built for the longest trial. Default is None.

    Returns
    -------
    dict
        As ``forward_backward_reference``.
    """
    n_trials, n_max, n_events = log_evidence.shape
    if states is None:
        states = ExactStates(pmfs, len_event, int(np.max(n_pos)))
    tab = _kernel_tables(pmfs, xs, n_max, width, len_event, states)
    ll = np.empty(n_trials)
    gamma = np.zeros((n_trials, n_max, n_events) if posteriors else (1, 1, 1))
    hist = np.zeros((n_events + 1, n_max))
    pairs = np.zeros((n_events, max(n_events - 1, 1), len_event, len_event + 1))
    _kernel(np.ascontiguousarray(log_evidence, dtype=np.float64), np.asarray(n_pos, np.int64),
            tab["p_first"], tab["p_last"], tab["p_far"], tab["f1"], tab["fac"], tab["target"],
            tab["gaps"], tab["dists"], tab["depth"], tab["n_src"], tab["d_min"], tab["n_obs"],
            int(len_event), int(tab["n_edge"]), bool(posteriors), ll, gamma, hist, pairs)
    out = {"ll": ll, "states": states}
    if posteriors:
        out.update(gamma=gamma, hist=hist, pairs=pairs)
    return out


def forward_backward(  # noqa: PLR0913, PLR0917
    log_evidence, n_pos, pmfs, xs, width, len_event, posteriors=True, use_kernel=None,
    n_buckets=12,
):
    """
    Run the exact-state forward-backward step on a set of trials.

    Parameters
    ----------
    log_evidence, n_pos, pmfs, xs, width, len_event, posteriors :
        As in ``forward_backward_reference``.
    use_kernel : bool, optional
        True for the loop kernel, False for the numpy reference. Default is None, which uses
        the kernel if numba is installed and the reference otherwise.
    n_buckets : int, optional
        The reference runs the trials in this many groups of similar length. Default is 12.

    Returns
    -------
    dict
        As ``forward_backward_reference``, without the state set.
    """
    use_kernel = HAS_NUMBA if use_kernel is None else use_kernel
    n_trials, n_max, n_events = log_evidence.shape
    states = ExactStates(pmfs, len_event, int(np.max(n_pos)))
    if use_kernel:
        out = forward_backward_kernel(log_evidence, n_pos, pmfs, xs, width, len_event,
                                      posteriors, states)
        out.pop("states")
        return out
    tables = (states, *_transition_tables(pmfs, xs, n_max, width, len_event, states))
    ll = np.empty(n_trials)
    gamma = np.zeros((n_trials, n_max, n_events))
    hist = np.zeros((n_events + 1, n_max))
    pairs = np.zeros((n_events, max(n_events - 1, 1), len_event, len_event + 1))
    order = np.argsort(n_pos, kind="stable")
    for bucket in np.array_split(order, min(n_buckets, n_trials)):
        if len(bucket) == 0:
            continue
        size = int(n_pos[bucket].max())
        if all(g < size for g in states.short_gaps):
            tab = tables
        else:  # some short gaps do not fit into these trials
            small = ExactStates(pmfs, len_event, size,
                                [g for g in states.short_gaps if g < size], states.min_gap)
            tab = (small, *_transition_tables(pmfs, xs, size, width, len_event, small))
        res = forward_backward_reference(log_evidence[bucket, :size], n_pos[bucket], pmfs, xs,
                                         width, len_event, posteriors, tab)
        ll[bucket] = res["ll"]
        if posteriors:
            gamma[bucket, :size] = res["gamma"]
            hist[:, :size] += res["hist"]
            pairs += res["pairs"]
    out = {"ll": ll}
    if posteriors:
        out.update(gamma=gamma, hist=hist, pairs=pairs)
    return out


def sample_event_times(  # noqa: PLR0913, PLR0914, PLR0917
    log_evidence, n_pos, pmfs, xs, width, len_event, n_draws=100, rng=None, n_buckets=24
):
    """
    Draw event times of every trial given the parameters (forward filtering, backward sampling).

    The draws come from ``p(event times | data, RT)`` of the exact model, with every overlapping
    pair in the state. The last event is drawn from its forward values times the last stage pmf,
    then each earlier event given the later ones, with weights from the forward values and the
    transition (stage pmf and overlap factors). This is sampling of the event times given fixed
    (fitted) parameters. It is not a Bayesian posterior of the parameters, so the uncertainty of
    the parameters themselves is not included.

    Parameters
    ----------
    log_evidence, n_pos, pmfs, xs, width, len_event :
        As in ``forward_backward_reference``.
    n_draws : int, optional
        Number of draws per trial. Default is 100.
    rng : np.random.Generator, optional
        Random generator. Default is None (a new one with seed 0).
    n_buckets : int, optional
        Trials are processed in this many groups of similar length. Default is 24.

    Returns
    -------
    np.ndarray
        3D integer array (n_trials, n_draws, n_events), the drawn start sample of every event
        (same positions as the event probabilities).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    n_pos = np.asarray(n_pos)
    n_trials, _, n_events = log_evidence.shape
    times = np.zeros((n_trials, n_draws, n_events), int)

    def draw(weights):
        """One index per draw from non-negative weights (..., n_choices)."""
        cum = np.cumsum(weights, -1)
        u = rng.random(cum.shape[:-1]) * cum[..., -1]
        return np.minimum((cum < u[..., None]).sum(-1), weights.shape[-1] - 1)

    order = np.argsort(n_pos, kind="stable")
    for bucket in np.array_split(order, min(n_buckets, n_trials)):
        if len(bucket) == 0:
            continue
        size = int(n_pos[bucket].max())
        n_b = len(bucket)
        states = ExactStates(pmfs, len_event, size)
        tables = (states, *_transition_tables(pmfs, xs, size, width, len_event, states))
        res = forward_backward_reference(log_evidence[bucket, :size], n_pos[bucket], pmfs, xs,
                                         width, len_event, posteriors=False, tables=tables,
                                         keep_forward=True)
        alpha, far_t, short_t = res["alpha"], res["far"], res["short"]
        n_states, far = states.n_states, states.far
        gap_index = {g: i for i, g in enumerate(states.short_gaps)}
        newest = np.array([t[0] if t else 0 for t in states.states], int)
        newest_index = np.array([gap_index.get(int(t[0]), 0) if t else 0
                                 for t in states.states], int)
        weights = (alpha[n_events - 1] * res["p_last"][:, :, None]).reshape(n_b, 1, -1)
        idx = draw(np.repeat(weights, n_draws, 1))
        u_j, s_j = idx // n_states, idx % n_states
        rev = np.zeros((n_b, n_draws, n_events), int)
        rev[:, :, n_events - 1] = u_j
        positions = np.arange(size)
        for event in range(n_events - 1, 0, -1):
            is_far = s_j == far
            prev = alpha[event - 1][:, None, :, :]
            fac_far = far_t[event][:, u_j].transpose(1, 2, 0)
            gap = newest[s_j]
            gap_i = newest_index[s_j]
            if states.short_gaps:
                fac_short = short_t[event][gap_i, :, u_j]
                fac_short = np.where(states.target[gap_i] == s_j[..., None], fac_short, 0.0)
            else:
                fac_short = np.zeros((n_b, n_draws, n_states))
            at_gap = positions[None, None, :] == (u_j + gap)[..., None]
            fac = np.where(is_far[..., None, None], fac_far[..., None],
                           at_gap[..., None] * fac_short[:, :, None, :])
            idx = draw((prev * fac).reshape(n_b, n_draws, size * n_states))
            u_j, s_j = idx // n_states, idx % n_states
            rev[:, :, event - 1] = u_j
        times[bucket] = n_pos[bucket][:, None, None] - 1 - rev
    return times


def stage_durations(event_times: np.ndarray, n_pos: np.ndarray) -> np.ndarray:
    """
    Return the stage durations of drawn event times.

    Parameters
    ----------
    event_times : np.ndarray
        3D array (n_trials, n_draws, n_events), as from ``sample_event_times``.
    n_pos : np.ndarray
        Number of possible event positions of each trial.

    Returns
    -------
    np.ndarray
        3D array (n_trials, n_draws, n_events + 1): first stage, the gaps, and the last stage
        (``n_pos - 1`` minus the last event time).
    """
    gaps = np.diff(event_times, axis=2)
    last = np.asarray(n_pos)[:, None, None] - 1 - event_times[:, :, -1:]
    return np.concatenate([event_times[:, :, :1], gaps, last], axis=2)
