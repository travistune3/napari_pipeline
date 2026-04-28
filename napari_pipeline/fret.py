# -*- coding: utf-8 -*-
"""
FRET math module — pure numpy, no UI dependencies.

Handles background subtraction, FRET correction, efficiency calculation,
and force lookup.  Projection logic lives in projection.py.
"""

import numpy as np

# Channel indices in raw z-stack (Z, 5, H, W)
CH_CLOVER = 0    # donor (idd)
CH_FRET = 1      # sensitized emission (dxam)
CH_RUBY = 2      # acceptor (iaa)
CH_COLLAGEN = 3  # ECM
CH_ACTININ = 4   # cell bodies

CHANNEL_NAMES = ['clover', 'fret', 'ruby', 'collagen', 'actinin']


def default_channel_map():
    """Return channel-index dict matching dataset-1 (cardiomyocytes) layout."""
    return {
        'clover':      CH_CLOVER,
        'fret':        CH_FRET,
        'ruby':        CH_RUBY,
        'ecm':         CH_COLLAGEN,
        'ecm_is_real': True,
        'actinin':     CH_ACTININ,
        'nuclei':      None,
    }


def channel_map_from_params(params):
    """Build a channel-map dict from a params dict, falling back to defaults."""
    result = default_channel_map()
    result.update(params.get('channels', {}))
    return result


def load_force_lut(path):
    """
    Load the 2-column whitespace-separated force lookup table.

    Parameters
    ----------
    path : str or Path
        Path to LUT file (e.g. Clover_mRuby2_GGSGGS7_force_new.txt).

    Returns
    -------
    eff_values : np.ndarray
        1D array of FRET efficiency values.
    force_values : np.ndarray
        1D array of corresponding force values (pN).
    """
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1]


def background_subtract(image, method='mode', bin_size=10):
    """
    Mode-based background subtraction replicating MATLAB bs_ff.m behavior.

    Finds the histogram peak of positive pixels and subtracts it.
    Structured so optical corrections (registration, distortion, darkfield,
    shade) can be inserted as a preprocessing step before this function later.

    Parameters
    ----------
    image : np.ndarray
        2D image array.
    method : str
        Subtraction method. Currently only 'mode' is implemented.
    bin_size : int
        Bin width for mode calculation (default 10).

    Returns
    -------
    result : np.ndarray
        Background-subtracted image, clipped to >= 0.
    """
    img = image.astype(np.float64)
    if method == 'mode':
        positives = img[img >= 0]
        if len(positives) == 0:
            return np.clip(img, 0, None)
        # MATLAB: mode(floor(img[img >= 0] / bin)) * bin
        binned = np.floor(positives / bin_size).astype(np.int64)
        values, counts = np.unique(binned, return_counts=True)
        mode_val = values[np.argmax(counts)] * bin_size
        img = img - mode_val
    return np.clip(img, 0, None)


def fret_correct(idd, dxam, iaa, abt, dbt, G, venus_thres,
                 leave_neg=False, lut_eff=None, lut_force=None):
    """
    Compute corrected FRET, efficiency, and force from donor/FRET/acceptor images.

    Parameters
    ----------
    idd : np.ndarray
        2D donor (Clover) image.
    dxam : np.ndarray
        2D sensitized emission (raw FRET) image.
    iaa : np.ndarray
        2D acceptor (Ruby) image.
    abt : float
        Acceptor bleedthrough coefficient.
    dbt : float
        Donor bleedthrough coefficient.
    G : float
        G factor for efficiency calculation.
    venus_thres : float
        Minimum acceptor intensity threshold; below this, pixels are zeroed.
    leave_neg : bool
        If False (default), clip efficiency to [0, 1] and fc negatives to 0.
    lut_eff : np.ndarray, optional
        1D efficiency values from force LUT.
    lut_force : np.ndarray, optional
        1D force values from force LUT.

    Returns
    -------
    dict with keys 'fc', 'eff', 'force' (each 2D np.ndarray).
    """
    idd = idd.astype(np.float64)
    dxam = dxam.astype(np.float64)
    iaa = iaa.astype(np.float64)

    # Overexposure mask: saturated pixels
    over_mask = (idd >= 65535) | (dxam >= 65535) | (iaa >= 65535)
    # Underexposure mask: acceptor below threshold
    under_mask = iaa < venus_thres
    # Combined exclusion mask
    exclude = over_mask | under_mask

    # Zero excluded pixels in working copies
    idd_w = np.where(exclude, 0.0, idd)
    dxam_w = np.where(exclude, 0.0, dxam)
    iaa_w = np.where(exclude, 0.0, iaa)

    # Corrected FRET
    fc = dxam_w - (abt * iaa_w) - (dbt * idd_w)

    # FRET efficiency
    fc_over_G = fc / G if G != 0 else fc
    denom = idd_w + fc_over_G
    eff = np.zeros_like(denom)
    nonzero = denom != 0
    np.divide(fc_over_G, denom, out=eff, where=nonzero)

    if not leave_neg:
        eff = np.clip(eff, 0, 1)
        fc = np.clip(fc, 0, None)

    # Force lookup — only where eff > 0; eff=0 (no signal) stays at 0 force
    force = np.zeros_like(eff)
    if lut_eff is not None and lut_force is not None:
        pos = eff > 0
        force[pos] = np.interp(eff[pos], lut_eff, lut_force)

    # Zero excluded regions
    fc[exclude] = 0.0
    eff[exclude] = 0.0
    force[exclude] = 0.0

    return {'fc': fc, 'eff': eff, 'force': force}


