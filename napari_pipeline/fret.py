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


def warn_channel_collisions(channel_map):
    """
    Report channel assignments that make two classifier classes indistinguishable.

    The pixel classifier trains one random forest per class on a *different*
    source image: ECM from the ``ecm`` channel, adhesions from ``clover``. If
    those name the same physical channel, both forests are fitted on identical
    features and can be separated only by the painted labels — so the two masks
    are free to disagree arbitrarily on any pixel nobody painted.

    Sharing ``ecm`` with ``fret`` is a different and milder situation: it is the
    deliberate ECM-proxy configuration of the CF dataset, flagged by
    ``ecm_is_real=False``, not a mistake to warn about here.

    Returns the list of warning strings (also printed), so callers can surface
    them in a UI rather than only on stdout.
    """
    warnings_out = []
    ecm = channel_map.get('ecm')
    clover = channel_map.get('clover')
    actinin = channel_map.get('actinin')

    if ecm is not None and ecm == clover:
        warnings_out.append(
            f"channel map: 'ecm' and 'clover' are both channel {ecm}. The ECM "
            f"and adhesion classifiers will see identical features and are "
            f"separated by their labels alone — their masks are not "
            f"independent measurements.")
    if actinin is not None and actinin == clover:
        warnings_out.append(
            f"channel map: 'actinin' and 'clover' are both channel {actinin}. "
            f"The cell and adhesion classifiers share an input channel.")

    for msg in warnings_out:
        print(f"[fret] WARNING: {msg}")
    return warnings_out


def channel_map_from_params(params):
    """Build a channel-map dict from a params dict, falling back to defaults."""
    result = default_channel_map()
    result.update(params.get('channels', {}))
    warn_channel_collisions(result)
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


def eff_floor_from_force_ceiling(force_ceiling_pn, lut_eff, lut_force):
    """
    Efficiency below which the force LUT is not trusted, from a max force.

    The LUT steepens without limit as efficiency falls (E=0.05 -> 12.9 pN,
    E=0.01 -> 37.9 pN, E=0 -> 64.1 pN), so near E=0 a few counts of donor
    noise read as tens of pN.  Everything below the efficiency matching the
    ceiling is reported as "not measurable" (NaN), never as a large force.

    Where the ceiling sits is a choice about the biology, not a property of
    the LUT: an efficiency error moves the force by the same fraction at 7 pN
    as at 1 pN, and the steep part begins above 10 pN.  The default is the
    top of the published vinculin load range for this sensor.  The censored
    pixels are the highest-force ones, so any statistic over the measurable
    pixels is biased low by however many were censored.

    Parameters
    ----------
    force_ceiling_pn : float
        Maximum reportable force in pN.  ``0`` (or None) disables the ceiling
        and returns a floor of 0.0.
    lut_eff, lut_force : np.ndarray
        Force lookup table arrays from :func:`load_force_lut`.  ``lut_eff``
        increases; ``lut_force`` decreases with it.

    Returns
    -------
    float
        Efficiency floor.  For the Clover-mRuby2 (GGSGGS)7 LUT, a 7 pN
        ceiling gives ~0.150.
    """
    if not force_ceiling_pn:
        return 0.0
    # np.interp needs an increasing x; lut_force decreases with eff, so invert
    # on the reversed arrays.
    return float(np.interp(force_ceiling_pn, lut_force[::-1], lut_eff[::-1]))


def eff_to_force(eff, lut_eff, lut_force, eff_floor=0.0):
    """
    Convert FRET efficiency to force via the LUT, NaN where not measurable.

    This is the only place efficiency is inverted through the LUT, so the
    "unmeasurable" convention stays consistent everywhere.

    Parameters
    ----------
    eff : np.ndarray
        FRET efficiency.
    lut_eff, lut_force : np.ndarray
        Force lookup table arrays.
    eff_floor : float
        Efficiency at or below which no force is reported.  ``0.0`` still
        excludes exact zeros, which removes the old clip-then-skip
        discontinuity where E=0 read as 0 pN but E=1e-6 read as 64 pN.

    Returns
    -------
    np.ndarray float64
        Force in pN; ``np.nan`` where efficiency is non-finite or at/below
        ``eff_floor``.
    """
    eff = np.asarray(eff, dtype=np.float64)
    force = np.full(eff.shape, np.nan, dtype=np.float64)
    with np.errstate(invalid='ignore'):
        measurable = np.isfinite(eff) & (eff > eff_floor)
    force[measurable] = np.interp(eff[measurable], lut_eff, lut_force)
    return force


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
                 leave_neg=False, lut_eff=None, lut_force=None,
                 eff_floor=0.0, sat_mask=None):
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
    eff_floor : float
        Efficiency at or below which force is reported as NaN.  See
        :func:`eff_floor_from_force_ceiling`.
    sat_mask : np.ndarray bool, optional
        Pre-computed camera-saturation mask.  Pass this when the inputs have
        already been background-subtracted — a subtracted image can never
        reach 65535, so the internal fallback below would never fire.

    Returns
    -------
    dict with keys 'fc', 'eff', 'force', 'valid' (each 2D np.ndarray).
        'valid' is the boolean complement of the exclusion mask: True where
        the pixel was measurable (acceptor above threshold, not saturated).
        'force' is NaN wherever no force could be measured.
    """
    idd = idd.astype(np.float64)
    dxam = dxam.astype(np.float64)
    iaa = iaa.astype(np.float64)

    # Overexposure mask: saturated pixels. Must be derived from the *raw*
    # stack — after background subtraction nothing reaches 65535, so the
    # fallback here only fires when the caller passes unsubtracted images.
    if sat_mask is not None:
        over_mask = np.asarray(sat_mask, dtype=bool)
    else:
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

    # Zero excluded regions before the force lookup so excluded pixels fall
    # below the floor and come back as NaN ("not measurable"), never as the
    # LUT's E=0 asymptote.
    fc[exclude] = 0.0
    eff[exclude] = 0.0

    if lut_eff is not None and lut_force is not None:
        force = eff_to_force(eff, lut_eff, lut_force, eff_floor=eff_floor)
    else:
        force = np.zeros_like(eff)

    return {'fc': fc, 'eff': eff, 'force': force, 'valid': ~exclude}


