"""EEG/MEG BIDS data format reading.

This module provides functions for reading BIDS data format
"""

import re
from copy import deepcopy
from typing import Callable, Optional

import mne_bids
import numpy as np
import pandas as pd
from mne import events_from_annotations, set_log_level
from mne.channels import DigMontage
from mne_bids.config import ALLOWED_DATATYPE_EXTENSIONS
from numpy.typing import DTypeLike
from xarray import Dataset

from hmp.io import preprocessing, utils
from hmp.utils import _get_mp_context


def read_bids_raw(
    bids_kwargs: dict,
    centering_id: dict,
    event_id: dict = {},
    montage: str | DigMontage | None = None,
    epoching_kwargs: dict = {},
    preprocessing_kwargs: dict = {},
    dtype: DTypeLike = np.float32,
    preprocessing_fn: Optional[Callable] = None,
    verbose: bool | str = True,
    cpus: int = 1,
) -> tuple[Dataset, Info]:
    """
    Read EEG/MEG data from a BIDS dataset using MNE and MNE-BIDS.
    
    Parameters
    ----------
    bids_kwargs : dict
        Keyword arguments passed to ``mne_bids.find_matching_paths``
        to locate BIDS files.
    
        Relevant keys include:
    
        - ``root`` (str): Path to the BIDS dataset root.
        - ``datatypes`` (list of str): BIDS datatype to match
          (e.g., ``'eeg'`` or ``'meg'``).
        - ``subjects`` (list of str, optional): Subject identifiers.
        - ``sessions`` (list of str, optional): Session identifiers.
        - ``tasks`` (list of str, optional): Task labels.
        - ``acquisitions`` (list of str, optional): Acquisition labels.
        - ``runs`` (list of str, optional): Run identifiers.
        - ``processings`` (list of str, optional): Processing labels.
        - ``recordings`` (list of str, optional): Recording labels.
    
    centering_id : dict
        Dictionary mapping stimulus descriptions to event codes.
    
    event_id : dict, optional
        Dictionary mapping non-centering event descriptions to event codes.
    
    montage : str or mne.channels.DigMontage or None, optional
        MNE DigMontage or name of a built-in MNE montage applied
        to all recordings.
    
    epoching_kwargs : dict, optional
        Keyword arguments passed to the MNE epoching functions.
    
        Relevant keys include:
    
        - ``proj`` (bool): Whether to apply projections.
          Default is False.
        - ``baseline`` (tuple or None): Baseline correction interval.
          Default is (None, 0).
        - ``detrend`` (int or None): Detrending parameter.
          Default is None.
        - ``on_missing`` (str): Behavior when events are missing.
          Default is ``'warn'``.
        - ``event_repeated`` (str): Handling of repeated events.
          Default is ``'drop'``.
        - ``reject_by_annotation`` (bool): Whether to reject epochs
          based on annotations. Default is False.
        - ``decim`` (int): Epoch decimation factor.
    
    preprocessing_kwargs : dict, optional
        Keyword arguments passed to the preprocessing functions.
    
        When ``preprocessing_fn`` is None, relevant keys include:
    
        - ``highpass`` (float): High-pass filter cutoff frequency.
        - ``lowpass`` (float): Low-pass filter cutoff frequency.
        - ``sfreq`` (float): Desired sampling frequency.
          Must not exceed the original sampling frequency.
        - ``reference`` (str): EEG referencing method or electrodes.
          Average reference or REST are recommended for HMP.
        - ``pick_channels`` (list of str or str): Channels to retain,
          including ``'eeg'`` or ``'meg'``.
    
        Downsampling is performed on continuous data.
        Event timing is preserved by passing events to the
        resampling function.
    
    dtype : numpy.dtype, optional
        Numerical precision used to store the processed data.
        Default is ``np.float32``.
    
    preprocessing_fn : callable or None, optional
        User-defined function for preprocessing continuous data
        before epoching.
    
    verbose : bool or str, optional
        Whether to display processing messages.
    
        Also supports MNE logging levels:
        ``'DEBUG'``, ``'INFO'``, ``'WARNING'``,
        ``'ERROR'``, and ``'CRITICAL'``.
    
    cpus : int, optional
        Number of CPUs used for parallel processing.
        Default is 1.
    
    Returns
    -------
    epoch_data : xarray.Dataset
        Dataset containing processed EEG/MEG data, events,
        channels, and participant information.
    
        Metadata and epoch indices are preserved.
    
    info : mne.Info
        MNE information object containing channel positions
        and other metadata required for HMP visualization.
    
    Notes
    -----
    The function reads BIDS recordings, applies preprocessing,
    extracts events, creates epochs, and combines recordings
    into an xarray Dataset.
    
    When ``preprocessing_fn`` is provided, it replaces the
    default preprocessing procedure.
    """
    set_log_level(verbose)
    # Dict integrity check
    _check_bids_kwargs(bids_kwargs)

    # Epoching defaults and check
    epoching_kwargs = utils._defaults_check_epoching(epoching_kwargs)

    # Same for preprocessing
    if preprocessing_fn is None:
        preprocessing_kwargs = utils._defaults_check_prep(preprocessing_kwargs)

    # Trigger definition and check
    centering_id, event_id = utils._format_trigger_description(centering_id, event_id)
    [utils._check_trigger_dicts(x) for x in [centering_id, event_id]]

    # Checking montage
    utils._check_montage(montage)

    # List all paths but exclude .fdt if old EEGLAB format
    all_paths = mne_bids.find_matching_paths(
        suffixes=bids_kwargs['datatypes'],
        ignore_json=True,
        ignore_nosub=True,
        **bids_kwargs
    )

    recordings = [x for x in all_paths
                  if x.fpath.suffix in ALLOWED_DATATYPE_EXTENSIONS[bids_kwargs['datatypes'][0]]
                  or x.fpath.suffix in {'.fif', '.set'}]

    # Processing loops/parallel
    if cpus == 1:
        epochs_list = [_process_bids_dataset(
                recording, montage, centering_id, event_id, verbose,
                preprocessing_fn, preprocessing_kwargs, epoching_kwargs
                )
                for recording in recordings
            ]
    else:
        ctx = _get_mp_context()
        with ctx.Pool(processes=cpus) as pool:
            epochs_list = pool.starmap(
                _process_bids_dataset,
                [(recording, montage, centering_id, event_id, verbose,
                preprocessing_fn, preprocessing_kwargs, epoching_kwargs)
                    for recording in recordings
                ],
            )

    epoch_data = [
        utils.hmp_data_format(
            epochs.get_data(copy=False).astype(dtype),
            epochs.info['sfreq'],
            epochs.tmin,
            epochs.tmax,
            epochs=[int(x) for x in valid_epoch_index],
            channel=epochs.ch_names,
            metadata=epochs.metadata,
        )
        for epochs, valid_epoch_index in epochs_list
    ]
    recordings = [x.fpath for x in recordings]
    # Recover info from first epochs object
    info = epochs_list[0][0].info
    final_prep_kwargs = deepcopy(preprocessing_kwargs)
    final_prep_kwargs['sfreq'] = epochs_list[0][0].info['sfreq']
    final_prep_kwargs['lowpass'] = epochs_list[0][0].info['lowpass']
    final_prep_kwargs['highpass'] = epochs_list[0][0].info['highpass']
    epoch_data = utils._concat_recordings(epoch_data, recordings,
                      epoching_kwargs, final_prep_kwargs)
    bids_info = [_parse_bids_name(r) for r in epoch_data.recording.values]

    # Add bids info to xr coords
    coords = {}
    all_keys = bids_info[0].keys()
    for key in all_keys:
        values = [x[key] for x in bids_info]
        if any(v is not None for v in values):
            coords[key] = ("recording", values)
    epoch_data = epoch_data.assign_coords(coords)
    return epoch_data, info

def _process_bids_dataset(recording, montage, centering_id, event_id, verbose,
                          preprocessing_fn, preprocessing_kwargs, epoching_kwargs):
    if verbose is True or verbose in ["DEBUG","INFO"]:
        print(f"Processing dataset {'_'.join(str(recording.basename).split('_')[:-1])}")

    data = mne_bids.read_raw_bids(
        bids_path = recording,
    )
    events, detected_event_id = events_from_annotations(data)
    # MNE bids extracts triggers from annotations but (sometimes?) loses the
    # original trigger values. The following ensures mapping by matching the
    # description between the events.tsv and the event_from_annotations
    # and uptating the trigger value in the expected stimulus/events dicts
    new_cent_id, new_resp_id, extras = _bids_to_annot(recording, detected_event_id,
                                               centering_id, event_id, verbose)
    # User level preprocessing, should include: re-referencing, channel selection
    # filtering and resampling if needed and take data, events, preprocessing_kwargs
    # as input and output data and events, see example in utils.preprocess_raw
    if preprocessing_fn is not None:
        data, events = preprocessing_fn(data, montage, events,
                   verbose, preprocessing_kwargs)
        set_log_level(verbose)
    else:
        data, events = preprocessing.preprocess_data(data, montage, events,
                   verbose, preprocessing_kwargs)

    # Epoching + resampling + metadata creation
    epochs, valid_epoch_index = utils._epoching_raw(
        data, events, new_cent_id, new_resp_id, verbose, epoching_kwargs, extras)
    return epochs, valid_epoch_index

def _bids_to_annot(path, detected_event_id, centering_id, event_id, verbose):
    path_to_tsv = path.copy().update(suffix="events", extension=".tsv")
    event_file = pd.read_csv(path_to_tsv, sep="\t")
    if not all(col in event_file.columns for col in ["trial_type", "value"]):
        raise ValueError("Missing expected columns 'trial_type' and/or 'value'"
                        f"got {event_file.columns}")
    events_dict = mne_bids.events_file_to_annotation_kwargs(path_to_tsv)
    read_event_id = events_dict['event_id']
    # Remap based on user requested dict
    if verbose is True:
        print(f'Found events {np.sort(list(read_event_id.values()))} in '
              f'{path_to_tsv}, \n mapping to the declared '
              f'triggers: {np.sort(list((centering_id | event_id).values()))}')
    old_stim_id = {v:k for k,v in centering_id.items()}
    old_resp_id = {v:k for k,v in event_id.items()}
    new_stim_id = {}
    new_resp_id = {}
    not_found = []
    for k,v in read_event_id.items():
        if v in old_stim_id or v in old_resp_id:
            new_v = detected_event_id[k]
            if v in centering_id.values():
                new_stim_id[old_stim_id[v]] = int(new_v)
            elif v in event_id.values():
                new_resp_id[old_resp_id[v]] = int(new_v)
        else:
            not_found.append(v)
    if len(not_found)>0:
        print(f"Did not found equivalence of triggers {not_found} "
            "in provided centered_id/event_id")
    extras = event_file[event_file["value"].isin(centering_id.values())]
    extras = extras.drop(columns=["trial_type", "value"]).reset_index(names="event_number")
    if "sample" in extras.columns:
        extras = extras.rename(columns={"sample": "sample_continuous"})
    return new_stim_id, new_resp_id, extras

def _check_bids_kwargs(bids_kwargs):
    if 'root' not in bids_kwargs:
        raise ValueError("No 'root' directory provided for this BIDS dataset")
    for key in bids_kwargs.keys():
        if key != 'root' and  not isinstance(bids_kwargs[key], list):
            raise ValueError(f"The provided '{key}' variable should be a list")
    if len(bids_kwargs['datatypes']) > 1:
        raise NotImplementedError('Reading multiple datatype is not supported yet, open an issue '
                                  'on https://github.com/GWeindel/hmp/ if this is needed')

def _parse_bids_name(name):
    pattern = (
        r"sub-(?P<subject>[A-Za-z0-9]+)"
        r"(?:_ses-(?P<ses>[A-Za-z0-9]+))?"
        r"(?:_task-(?P<task>[A-Za-z0-9]+))?"
        r"(?:_acq-(?P<acq>[A-Za-z0-9]+))?"
        r"(?:_run-(?P<run>[A-Za-z0-9]+))?"
    )
    match = re.match(pattern, name)
    return match.groupdict()
