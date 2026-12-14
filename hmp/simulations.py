"""Generating synthetic data to test HMP."""

import os
import os.path as op
from copy import deepcopy
from warnings import warn

import mne
import numpy as np
import xarray as xr
from scipy.stats import gamma

from hmp.io import read_mne_raw
from hmp.models.event import EventModel
from hmp.patterndata import PatternData
from hmp.utils import _define_random_state

root = os.path.dirname(os.path.abspath(__file__))

def available_sources():
    """List available sources for sample subject in MNE."""
    labels = np.load(op.join(root,'simulation_parameters','sources_list.npy'))
    return labels


def positions():
    """Recovering position of the simulated electrodes."""
    info = sim_info()
    positions = np.delete(
        mne.channels.layout._find_topomap_coords(info, "eeg"), 52, axis=0
    )  # inferring channel location using MNE
    return positions


def sim_info():
    """Recovering MNE's info file for simulated data."""
    info = mne.io.read_info(op.join(root,'simulation_parameters','info.fif'))
    return info


def event_shape(event_width, event_width_samples, steps):
    """Compute the template of a half-sine with given frequency f and sampling frequency."""
    event_idx = np.arange(event_width_samples) * steps + steps / 2
    event_frequency = 1000 / (
        event_width * 2
    )  # gives event frequency given that events are defined as half-sines
    template = np.sin(
        2 * np.pi * event_idx / 1000 * event_frequency
    )  # event morph based on a half sine with given event width and sampling frequency
    return template

def simulate(  # noqa  # Might need to be refactored.
    sources: list,
    n_trials: int,
    n_jobs: int,
    file: str,
    relations: list = None,
    data_type: str = "eeg",
    n_subj: int = 1,
    path: str = ".",
    overwrite: bool = False,
    verbose: bool = False,
    noise: bool = True,
    times: np.ndarray = None,
    seed: int = None,
    sfreq: float = 100.0,
    save_snr: bool = False,
    save_noiseless: bool = False,
    event_length_samples: list = None,
    proportions: list = None,
) -> list:
    """Simulate n_trials of EEG and/or MEG using MNE's tools based on the specified sources.

    Parameters
    ----------
    sources : list
        2D or 3D list with dimensions (n_subjects * ) sources * source_parameters.
        Source parameters should contain:

        - the name of the source (see the output of ``available_sources()``).
        - the duration of the event (in frequency, usually 10 Hz).
        - the amplitude or strength of the signal from the source, expressed in
          nAM (e.g., ``1e-8``).
        - the duration of the preceding stage as a ``scipy.stats`` distribution
          (e.g., ``scipy.stats.gamma(a, scale)``).
    n_trials : int
        Number of trials to simulate.
    n_jobs : int
        Number of jobs to use with MNE's functions (multithreading).
    file : str
        Name of the file to be saved (number of the subject will be added).
    relations : list, optional
        List of integers describing to which previous event each event is
        connected. 1 means stimulus, 2 means one event after stimulus, etc.
        One event cannot be connected to an upcoming one.
    data_type : str, optional
        Type of data to simulate. Options are ``"eeg"``, ``"meg"``, or
        ``"eeg/meg"``. Default is ``"eeg"``.
    n_subj : int, optional
        Number of subjects to simulate. Default is 1.
    path : str, optional
        Path where to save the data. Default is the current directory.
    overwrite : bool, optional
        Whether to overwrite existing files. Default is False.
    verbose : bool, optional
        Whether to display MNE's output. Default is False.
    noise : bool, optional
        Whether to add noise to the simulated sources. Default is True.
    times : numpy.ndarray, optional
        Deterministic simulation of event transition times. Format is
        ``(n_sources, n_trials)``.
    seed : int, optional
        Random seed for reproducibility. Default is None.
    sfreq : float, optional
        Sampling frequency in Hz. Default is 100.0.
    save_snr : bool, optional
        Whether to save the signal-to-noise ratio (SNR) at peak value and
        electrode noise. Default is False.
    save_noiseless : bool, optional
        Whether to save the noiseless version of the simulated data.
        Default is False.
    event_length_samples : list, optional
        List of event lengths in samples for each source (e.g. to simulate
        longer sine waves). Default is None.
    proportions : list, optional
        List of proportions of trials with each source. Default is None.

    Returns
    -------
    files : list
        A list of file names (``file`` + subject number) and associated
        metadata.
    """
    os.environ["SUBJECTS_DIR"] = op.join(root,'simulation_parameters')
    path = op.join(os.getcwd(), path)
    os.makedirs(path, exist_ok=True)

    if not verbose:
        mne.set_log_level("warning")
    else:
        mne.set_log_level(True)
    random_state = _define_random_state(seed)
    sources = np.array(sources, dtype=object)
    if len(np.shape(sources)) == 2:
        sources = [sources]  # If only one subject
    if relations is None:
        relations = np.arange(len(sources[0]) + 1) + 1
    if proportions is None:
        proportions = np.repeat(1, len(sources[0]) + 1)
    if np.shape(sources)[0] != n_subj:
        raise ValueError("Number of subject is not coherent with the sources provided")

    # Following code and comments largely comes from MNE examples (e.g. \
    # https://mne.tools/stable/auto_examples/simulation/simulated_raw_data_using_subject_anatomy.html)
    # It loads the data, info structure and forward solution for one example subject,
    # Note that all 'subject' will use this forward solution
    # First, we get an info structure from the test subject.
    info = sim_info()
    # To simulate sources, we also need a source space. It can be obtained from the
    # forward solution of the sample subject.
    fwd = mne.read_forward_solution(op.join(root,'simulation_parameters','sample_fwd.fif'))
    with info._unlock():
        info["sfreq"] = sfreq
    if data_type == "eeg":
        picked_type = mne.pick_types(info, meg=False, eeg=True)
        fwd = mne.pick_types_forward(fwd, meg=False, eeg=True)
    elif data_type == "meg":
        picked_type = mne.pick_types(info, meg=True, eeg=False)
        fwd = mne.pick_types_forward(fwd, meg=True, eeg=False)
    elif data_type == "eeg/meg":
        picked_type = mne.pick_types(info, meg=True, eeg=True)
        fwd = mne.pick_types_forward(fwd, meg=True, eeg=True)
    else:
        raise ValueError(f'Invalid data type {data_type}, expected "eeg", "meg" or "eeg/meg"')
    src = fwd["src"]
    info = mne.pick_info(info, picked_type)
    tstep = 1.0 / info["sfreq"]  # sample duration

    # For each subject, simulate associated sources
    files = []
    for subj in range(n_subj):
        sources_subj = sources[subj]
        # Pre-allocate the random times to avoid generating too long 'recordings'
        random_indices_list = []
        if times is None:
            rand_times = np.zeros((len(sources_subj), n_trials))
            for s, source in enumerate(sources_subj):
                # How many trials wil have the event, default is all
                props_trial = int(np.round(n_trials * proportions[s]))
                if proportions[s] < 1:
                    random_indices_list.append(
                        random_state.choice(np.arange(n_trials), size=props_trial, replace=False)
                    )
                else:
                    random_indices_list.append(np.arange(n_trials))
                rand_times[s, random_indices_list[-1]] = source[-1].rvs(
                    size=len(random_indices_list[-1]), random_state=random_state
                )
                seq_index = np.diff(relations, prepend=0) > 0
                if seq_index.all():  # If all events are sequential
                    trial_time = np.sum(rand_times, axis=0)
                else:
                    trial_time_seq = np.sum(rand_times[seq_index], axis=0)
                    trial_time_nonseq = np.sum(rand_times[~seq_index], axis=0)

                    trial_time = np.maximum(trial_time_seq, trial_time_nonseq)
        else:
            trial_time = np.sum(times, axis=1)
        trial_time /= 1000  # to seconds
        trial_time[1:] += trial_time[:-1] + 0.5
        trial_time = np.cumsum(trial_time)
        # Build simulator
        files_subj = []
        source_simulator = mne.simulation.SourceSimulator(
            src, tstep=tstep, first_samp=0, duration=trial_time[-1] + 10
        )  # add 10sec to the end of the last trial
        if n_subj == 1:
            subj_file = file + "_raw.fif"
        else:
            subj_file = file + f"_{subj}_raw.fif"
        if subj_file in os.listdir(path) and not overwrite:
            subj_file = op.join(path, subj_file)
            warn(f"{subj}_raw.fif exists no new simulation performed", UserWarning)
            files_subj.append(subj_file)
            files_subj.append(subj_file.split(".fif")[0] + "_generating_events.npy")
            if save_snr:
                files_subj.append(subj_file.split(".fif")[0] + "_snr.npy")
            if save_noiseless:
                files_subj.append(file + "_noiseless_raw.fif")
            files.append(files_subj)
        else:
            subj_file = op.join(path, subj_file)
            print(f"Simulating {subj}_raw.fif")
            # stim_onset occurs every x samples.
            events = np.zeros((n_trials, 3), int)
            stim_onsets = 1 + trial_time  # offset of first stim is 1 s
            events[:, 0] = stim_onsets / tstep  # last event
            events[:, 2] = 1  # trigger 1 = stimulus

            # Fake source, actually stimulus onset
            selected_label = mne.read_labels_from_annot(
                '', regexp=sources_subj[0][0], subjects_dir=op.join(root,'simulation_parameters'),
                verbose=verbose
            )[0]
            label = mne.label.select_sources(
                '', selected_label, subjects_dir=op.join(root,'simulation_parameters'),
                random_state=random_state
            )
            source_time_series = np.array([1e-20])  # stim trigger
            source_simulator.add_data(label, source_time_series, events)

            trigger = 2
            generating_events = events
            for s, source in enumerate(sources_subj):
                selected_label = mne.read_labels_from_annot(
                    '', regexp=source[0], subjects_dir=op.join(root,'simulation_parameters'),
                    verbose=verbose
                )[0]
                label = mne.label.select_sources(
                    '',
                    selected_label,
                    subjects_dir=op.join(root,'simulation_parameters'),
                    location=0,
                    grow_outside=False,
                    random_state=random_state,
                )
                # last two parameters ensure sources that are different enough
                # Define the time course of the activity for each source of the region to
                # activate
                if event_length_samples is None:
                    event_duration = int(((1 / source[1]) / 2) * info["sfreq"])
                    # Shift the trigger for the simulations
                    shift = event_duration // 2
                else:
                    event_duration = event_length_samples[s]
                    # Assumes the shortest event duration is a half-sine
                    shift = min(event_length_samples) // 2
                source_time_series = (
                    event_shape(((1000 / source[1]) / 2), event_duration, 1000 / info["sfreq"])
                    * source[2]
                )
                # adding source event, take as previous time the event defined by relation (default
                # is previous event)
                events = generating_events[generating_events[:, -1] == relations[s]].copy()
                if times is None:
                    random_indices = random_indices_list[s]
                    # Always at least one sample later
                    rand_i = np.maximum(1, rand_times[s] / (tstep * 1000))
                    rand_i = np.round(rand_i, decimals=0)
                else:
                    random_indices_list.append(np.arange(n_trials))
                    random_indices = random_indices_list[s]
                    rand_i = times[:, s] / (tstep * 1000)
                if len(rand_i[rand_i < 0]) > 0:
                    warn(
                        f"Negative stage duration were found, 1 is imputed for the"
                        f"{len(rand_i[rand_i < 0])} trial(s)",
                        UserWarning,
                    )
                    rand_i[rand_i < 0] = 1
                events[random_indices, 0] = (
                    events[random_indices, 0] + rand_i[random_indices]
                )  # Events sample.
                events[:, 2] = trigger  # All events have the sample id.
                trigger += 1
                generating_events = np.concatenate([generating_events, events.copy()])
                # Shift event to onset when simulating pattern
                # No simulation if last event (duration end)
                if trigger != len(sources_subj) + 2:
                    events[random_indices, 0] = events[random_indices, 0] - shift
                    # add these events
                    source_simulator.add_data(label, source_time_series, events[random_indices])

            generating_events = generating_events[generating_events[:, 0].argsort()]
            # Project the source time series to sensor space and add some noise. The source
            # simulator can be given directly to the simulate_raw function.
            raw = mne.simulation.simulate_raw(
                info, source_simulator, forward=fwd, n_jobs=n_jobs, verbose=verbose
            )

            n_events = len(sources_subj) - 1
            if save_noiseless:
                raw.save(file + "_noiseless_raw.fif", overwrite=True)
            if data_type == "eeg":
                raw = raw.pick_types(meg=False, eeg=True, stim=True)
            elif data_type == "meg":
                raw = raw.pick_types(meg=True, eeg=False, stim=True)
            elif data_type == "eeg/meg":
                raw = raw.pick_types(meg=True, eeg=True, stim=True)
            if save_snr:
                snr = np.zeros((len(info["ch_names"]), n_events))
                data = deepcopy(raw.get_data())
                for event in range(n_events):
                    times_out = generating_events[generating_events[:, 2] == event + 2, 0]
                    snr[:, event] = np.mean((data[:, times_out]) ** 2, axis=-1)
            if noise:
                cov = mne.make_ad_hoc_cov(raw.info, verbose=verbose)
                mne.simulation.add_noise(
                    raw,
                    cov,
                    verbose=verbose,
                    iir_filter=[0.2, -0.2, 0.04],
                    random_state=random_state,
                )

            raw.save(subj_file, overwrite=True)
            files_subj.append(subj_file)
            np.save(subj_file.split(".fif")[0] + "_generating_events.npy", generating_events)
            files_subj.append(subj_file.split(".fif")[0] + "_generating_events.npy")
            if save_snr:
                data = raw.get_data()
                for event in range(n_events):
                    times_out = generating_events[generating_events[:, 2] == event + 2, 0]
                    snr[:, event] /= np.var(data[:, times_out], axis=-1)
                np.save(subj_file.split(".fif")[0] + "_snr.npy", snr)
                files_subj.append(subj_file.split(".fif")[0] + "_snr.npy")
            files.append(files_subj)
            if save_noiseless:
                files_subj.append(file + "_noiseless_raw.fif")
            print(f"{subj}_raw.fif simulated")

    return files


def demo():
    """Create example data for the tutorials."""
    ## Imports and code specific to the simulation (see tutorial 3 and 4 for real data)
    cpus = 1
    seed = 123
    overwrite = True
    ## Parameters for the simulations
    frequency, amplitude = (
        10.0,
        .55e-7,
    )  # Frequency of the transition event and its amplitude in nAm
    shape = 2  # shape of the gamma distribution

    # Storing electrode position, specific to the simulations
    positions = sim_info()  # Electrode position
    sfreq = 100
    n_trials = 50  # Number of trials to simulate

    name_sources = ['caudalanteriorcingulate-rh', 'parsorbitalis-lh', 'superiortemporal-lh',
         'inferiorparietal-lh', 'bankssts-lh', 'pericalcarine-rh']
    times = np.array([50,75,100,100,150,200])
    times = times / shape

    sources = []
    for source in range(len(name_sources)):
        sources.append(
            [name_sources[source], frequency, amplitude, gamma(shape, scale=times[source])]
        )  # gamma returns times in ms

    file = "demo_dataset"  # Name of the file to save

    # Simulating and recover information on electrode location and true time of the simulated events
    files = simulate(
        sources, n_trials, cpus, file, path='sample_data', overwrite=overwrite, seed=seed,
        noise=True, sfreq=sfreq
    )
    eeg_file = [files[0][0]]
    event_file = files[0][1]
    generating_events = np.load(event_file)

    number_of_sources = len(np.unique(generating_events[:, 2])[1:])  # one trigger = one source
    random_source_times = np.reshape(
        np.diff(generating_events[:, 0], prepend=0), (n_trials, number_of_sources + 1)
    )[:, 1:]  # By-trial generated event times

    # Reading the necessary info to read the EEG data
    resp_trigger = int(
        np.max(np.unique(generating_events[:, 2]))
    )  # Resp trigger is the last source in each trial
    event_id = {"stimulus/dummy": 1}
    resp_id = {"response/dummy": resp_trigger}
    events = generating_events[
        (generating_events[:, 2] == 1) | (generating_events[:, 2] == resp_trigger)
    ]  # only retain stimulus and response triggers

    # Reading the data
    montage = sim_info().get_montage()
    preprocessing = dict(sfreq=sfreq, highpass=None, lowpass=40,
                            pick_channels='eeg', reference='average')
    epochin = dict(tmin=-.1, tmax=2)

    eeg_dat, info = read_mne_raw(eeg_file,
                                 centering_id=event_id,
                                 event_id=resp_id,
                                 events_provided=[events],
                                 montage = montage,
                                 preprocessing_kwargs=preprocessing,
                                 epoching_kwargs = epochin,
                                )

    all_other_chans = range(len(positions.ch_names[:-61]))  # non-eeg
    chan_list = list(np.arange(len(positions.ch_names)))
    chan_list = [e for e in chan_list if e not in all_other_chans]
    chan_list.pop(52)  # Bad elec
    return eeg_dat, random_source_times, info


def classification_true(
    true_topo: xr.DataArray, test_topo: xr.DataArray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Classifies events as belonging to one of the true events.

    Parameters
    ----------
    true_topo : xarray.DataArray
        Topographies for the true events simulated, obtained from
        `utils.event_channels(epoch_data, test_estimates, mean=True)`.
    test_topo : xarray.DataArray
        Topographies for the events found in the estimation procedure, obtained from
        `utils.event_channels(epoch_data, true_estimates, true_init, mean=True)`.

    Returns
    -------
    idx_true_positive : np.ndarray
        Indices of the true events found in the test estimation.
    corresp_true_idx : np.ndarray
        Indices in the test estimate that correspond to the true events.
    """
    test_topo = (test_topo.copy() - test_topo.mean(axis=1)) / test_topo.std(
        axis=1
    )
    true_topo = (true_topo.copy() - true_topo.mean(axis=1)) / true_topo.std(
        axis=1
    )
    true0 = np.vstack(
        (np.zeros(true_topo.shape[1]), true_topo)
    )  # add a zero electrode event
    classif = np.zeros(
        test_topo.shape[0], dtype=int
    )  # array of categorization in true events
    classif_vals = np.zeros(test_topo.shape[0])  # values of the squared diff
    for i, test_ev in enumerate(test_topo):
        all_distances = np.zeros(len(true0))
        for j, true_ev in enumerate(true0):
            all_distances[j] = np.median(np.abs(true_ev - test_ev))
        classif[i] = np.argmin(all_distances)
        classif_vals[i] = all_distances[classif[i]]

    mapping_true = {}
    for test_idx, (idx, val) in enumerate(zip(classif, classif_vals)):
        if idx > 0 and (idx not in mapping_true or val < mapping_true[idx][0]):
            mapping_true[idx] = (val, test_idx)

    corresp_true_idx = np.array(list(mapping_true.keys())) - 1
    idx_true_positive = np.array([test_idx for _, test_idx in mapping_true.values()])
    return idx_true_positive, corresp_true_idx


def simulated_times_and_parameters(
    generating_events: np.ndarray,
    model: EventModel,
    pattern_data: PatternData,
    resampling_freq: float = None,
    data: np.ndarray = None,
) -> tuple[np.ndarray, list, np.ndarray, np.ndarray]:
    """
    Recover the generating HMP parameters from the simulated EEG data.

    Parameters
    ----------
    generating_events : np.ndarray
        Times of the simulated events created by the function simulate().
    model : hmp
        Initialized EventModel.
    pattern_data : PatternData
        Object containing trial-specific data such as starts, ends, and cross-correlation.
    resampling_freq : float, optional
        Value of the new sampling frequency if there is a difference between the initialized HMP
        object and the generating_events. Default is None.
    data : np.ndarray, optional
        Alternative data to use instead of cross-correlation contained in pattern_data.crosscorr.
        Default is None.

    Returns
    -------
    random_source_times : np.ndarray
        Index of the true events found in the test estimation.
    true_time_pars : list
        List of true distribution parameters (2D array: stages * parameters).
    true_channel_pars : np.ndarray
        2D ndarray (n_events * components), true electrode contribution to each event.
    true_activities : np.ndarray
        Actual values at simulated event times.
    """
    sfreq = pattern_data.sfreq
    n_stages = len(np.unique(generating_events[:, 2])[1:])  # one trigger = one source
    n_events = n_stages - 1
    if resampling_freq is None:
        resampling_freq = sfreq

    # Recover the actual time of the simulated events
    random_source_times = np.zeros((int(len(generating_events) / (n_stages + 1)), n_stages))
    i, x = 1, 0
    while x < len(random_source_times):
        for j in np.arange(n_stages):  # recovering the individual duration- of event onset
            random_source_times[x, j] = generating_events[i, 0] - generating_events[i - 1, 0]
            i += 1
        i += 1
        x += 1

    ## Recover parameters, the distributions describe the stage durations after accounting for
    # locations.
    stage_means = np.mean(random_source_times, axis=0) - model._stage_locations(n_stages, sfreq)
    # True mean could be shorter than location (e.g., if events overlap). Got to fix the mean at min
    # 1 sample to prevent pmf from becoming zero everywhere which would result in an -inf llk
    stage_means = np.maximum(stage_means, 1)
    true_time_pars = np.tile(model.distribution.shape, (n_stages, 2)).astype(float)
    true_time_pars[:, 1] = model.distribution.mean_to_scale(stage_means)
    random_source_times = random_source_times * (1000 / sfreq) / (1000 / resampling_freq)
    ## Recover magnitudes
    sample_times = np.zeros((len(pattern_data.starts), n_events), dtype=int)
    for event in range(n_events):
        for trial in range(len(pattern_data.starts)):
            trial_time = pattern_data.starts[trial] +\
                np.sum(random_source_times[trial, : event + 1])
            if pattern_data.ends[trial] >= trial_time:  # exceeds RT
                sample_times[trial, event] = trial_time
            else:
                sample_times[trial, event] = pattern_data.ends[trial]
    if data is None:  # use crosscorrelated data
        true_activities = pattern_data.cross_corr[sample_times[:, :]]
    else:
        true_activities = data[sample_times[:, :]]
    true_channel_pars = np.mean(true_activities, axis=0)
    return random_source_times.astype(int), true_time_pars, true_channel_pars, true_activities
