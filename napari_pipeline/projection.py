# -*- coding: utf-8 -*-
"""
Projection module — 2-D smart projection from z-stacks.

ECM/collagen: simple sum projection.
Actinin: per-slice alpha bleed-through correction (ECM → actinin) then sum,
         with optional post-filters and 2-D correction passes.

FRET channels (clover/fret/ruby): per-slice FRET correction then max-project.
"""

import numpy as np
from skimage.filters import rank
from skimage.morphology import disk

from .fret import (
    CH_CLOVER, CH_FRET, CH_RUBY, CH_COLLAGEN, CH_ACTININ,
    background_subtract, fret_correct,
)


def estimate_alphas(col_zyx, actin_zyx,
                    col_percentile=75, actin_upper_percentile=50,
                    ratio_percentile=50, min_col_signal=50):
    """
    Estimate per-slice ECM-to-actinin bleed-through coefficients.

    Selects pixels where collagen is bright AND actinin is below its median —
    these are pure ECM regions not covered by cells, so their actinin signal
    is almost entirely bleed-through.  Alpha is the median actin/col ratio
    over those pixels.

    Parameters
    ----------
    col_zyx, actin_zyx : (Z, H, W) array-like
    col_percentile : float       -- bright-ECM lower bound percentile (default 75)
    actin_upper_percentile : float -- actinin upper bound percentile to exclude
                                      cell-covered pixels (default 50)
    ratio_percentile : float     -- percentile of ratio to use as alpha (default 50)
    min_col_signal : float       -- minimum collagen signal to consider (default 50)

    Returns
    -------
    alphas : (Z,) float32
    """
    col   = np.asarray(col_zyx,   dtype=np.float32)
    actin = np.asarray(actin_zyx, dtype=np.float32)
    Z = col.shape[0]
    alphas = np.zeros(Z, dtype=np.float32)

    for z in range(Z):
        c = col[z]
        a = actin[z]
        col_thresh   = max(np.percentile(c, col_percentile), min_col_signal)
        actin_upper  = np.percentile(a, actin_upper_percentile)
        # High ECM, low actinin = pure ECM bleed-through (no cells)
        mask = (c > col_thresh) & (a < actin_upper)
        if mask.sum() < 10:
            alphas[z] = 0.0
        else:
            ratio = a[mask] / c[mask]
            alphas[z] = max(0.0, np.percentile(ratio, ratio_percentile))

    return alphas


def estimate_alpha_2d(col_2d, actin_2d, **kwargs):
    """
    Estimate ECM-to-actinin bleed-through coefficient for a single 2-D image.

    Wraps estimate_alphas treating the 2-D image as a single z-slice.

    Returns
    -------
    float
    """
    alphas = estimate_alphas(
        col_2d[np.newaxis], actin_2d[np.newaxis], **kwargs)
    return float(alphas[0])


def project_actinin(col_zyx, actin_zyx, actin_filter='none', filter_params=None):
    """
    Smart actinin projection: per-slice alpha correction then sum.

    Parameters
    ----------
    col_zyx, actin_zyx : (Z, H, W) array-like
    actin_filter : str  -- 'none', 'percentile', 'local_otsu', or 'multiotsu'
    filter_params : dict or None
        'percentile': {'percentile': 20}
        'local_otsu': {'radius': 50}
        'multiotsu':  {'n_classes': 3}

    Returns
    -------
    (H, W) float32
    """
    if filter_params is None:
        filter_params = {}

    col   = np.asarray(col_zyx,   dtype=np.float32)
    actin = np.asarray(actin_zyx, dtype=np.float32)

    alphas    = estimate_alphas(col, actin)
    corrected = np.clip(actin - alphas[:, None, None] * col, 0, None)
    proj      = corrected.sum(axis=0).astype(np.float32)

    if actin_filter == 'none':
        return proj

    if actin_filter == 'percentile':
        p = filter_params.get('percentile', 20)
        nonzero = proj[proj > 0]
        if len(nonzero) == 0:
            return proj
        floor = np.percentile(nonzero, p)
        return (proj * (proj > floor)).astype(np.float32)

    if actin_filter == 'local_otsu':
        if proj.max() == 0:
            return proj
        radius = filter_params.get('radius', 50)
        proj_max  = proj.max()
        proj_u16  = (proj / proj_max * 65535).astype(np.uint16)
        footprint = disk(radius)
        local_thresh = rank.otsu(proj_u16, footprint)
        return (proj * (proj_u16 >= local_thresh)).astype(np.float32)

    if actin_filter == 'multiotsu':
        from skimage.filters import threshold_multiotsu
        if proj.max() == 0:
            return proj
        n_classes = filter_params.get('n_classes', 3)
        try:
            thresholds = threshold_multiotsu(proj, classes=n_classes)
            threshold  = thresholds[-1]   # keep only the brightest class
        except ValueError:
            # Fallback if image has too few unique values
            threshold = np.percentile(proj[proj > 0], 90)
        return (proj * (proj >= threshold)).astype(np.float32)

    raise ValueError(f"Unknown actin_filter: {actin_filter!r}")


def _collagen_guided_suppress(collagen, actinin,
                               ecm_percentile=75,
                               cell_protect_percentile=75):
    """
    Suppress ECM bleed-through in the actinin projection using the collagen channel.

    Only suppresses pixels that are:
      - in a bright ECM region (collagen > ecm_percentile)
      - NOT protected by genuine cell signal (actinin < cell_protect_percentile)

    Cell-over-ECM regions (high collagen AND high actinin) are left untouched,
    preserving the biologically important overlap areas.

    Parameters
    ----------
    collagen, actinin : (H, W) float32
    ecm_percentile : float  -- collagen threshold percentile (default 75)
    cell_protect_percentile : float -- actinin threshold above which pixels are
                                       protected from suppression (default 75)

    Returns
    -------
    (H, W) float32
    """
    alpha = estimate_alpha_2d(collagen, actinin)
    if alpha == 0.0:
        return actinin

    ecm_mask  = collagen > np.percentile(collagen, ecm_percentile)
    cell_mask = actinin  > np.percentile(actinin,  cell_protect_percentile)

    # Suppress only pure ECM pixels (ECM present, no cell signal)
    suppress  = ecm_mask & ~cell_mask

    result = actinin.copy()
    result[suppress] = np.clip(
        result[suppress] - alpha * collagen[suppress], 0, None)
    return result.astype(np.float32)


def project_channels(stack_zcyx, fret_params, lut_eff, lut_force,
                     actin_filter='none', filter_params=None,
                     apply_post_correction=False,
                     collagen_suppress=False):
    """
    Full projection pipeline: FRET (per-slice) + smart actinin + sum collagen.

    Parameters
    ----------
    stack_zcyx : (Z, 5, H, W) ndarray
    fret_params : dict  -- keys: abt, dbt, G, venus_thres, leave_neg
    lut_eff, lut_force : ndarray  -- force lookup table arrays
    actin_filter : str  -- 'none', 'percentile', 'local_otsu', or 'multiotsu'
    filter_params : dict or None  -- filter-specific parameters
    apply_post_correction : bool
        After projection, run a 2-D alpha correction on the projected images
        to catch residual bleed-through not removed by per-slice correction.
    collagen_suppress : bool
        After projection, suppress actinin in bright ECM regions that are not
        protected by genuine cell signal (high actinin).

    Returns
    -------
    dict with keys 'collagen', 'actinin', 'fc', 'eff', 'force' — all (H,W) float32
    """
    nz = stack_zcyx.shape[0]
    h, w = stack_zcyx.shape[2], stack_zcyx.shape[3]

    fc_vol    = np.zeros((nz, h, w), dtype=np.float64)
    eff_vol   = np.zeros((nz, h, w), dtype=np.float64)
    force_vol = np.zeros((nz, h, w), dtype=np.float64)

    for z in range(nz):
        result = fret_correct(
            background_subtract(stack_zcyx[z, CH_CLOVER]),
            background_subtract(stack_zcyx[z, CH_FRET]),
            background_subtract(stack_zcyx[z, CH_RUBY]),
            lut_eff=lut_eff, lut_force=lut_force,
            **fret_params
        )
        fc_vol[z]    = result['fc']
        eff_vol[z]   = result['eff']
        force_vol[z] = result['force']

    col_zyx   = stack_zcyx[:, CH_COLLAGEN].astype(np.float32)
    actin_zyx = stack_zcyx[:, CH_ACTININ ].astype(np.float32)

    collagen = col_zyx.sum(axis=0).astype(np.float32)
    actinin  = project_actinin(col_zyx, actin_zyx, actin_filter, filter_params)

    if apply_post_correction:
        alpha_2d = estimate_alpha_2d(collagen, actinin)
        actinin  = np.clip(
            actinin - alpha_2d * collagen, 0, None).astype(np.float32)
        print(f"[Projection] 2-D post-correction alpha={alpha_2d:.4f}")

    if collagen_suppress:
        actinin = _collagen_guided_suppress(collagen, actinin)
        print("[Projection] Collagen-guided suppression applied.")

    return {
        'collagen': collagen,
        'actinin':  actinin,
        'fc':       np.max(fc_vol,    axis=0).astype(np.float32),
        'eff':      np.max(eff_vol,   axis=0).astype(np.float32),
        'force':    np.max(force_vol, axis=0).astype(np.float32),
    }
