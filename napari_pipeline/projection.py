# -*- coding: utf-8 -*-
"""
Projection module — 2-D smart projection from z-stacks.

ECM/collagen: simple sum projection.
Actinin: per-slice alpha bleed-through correction (ECM → actinin) then sum,
         with optional post-filters and 2-D correction passes.

FRET channels (clover/fret/ruby): per-slice FRET correction then weighted-mean
project using the background-subtracted acceptor (ruby) intensity as the weight.
Pixels with no sensor signal in any slice fall back to zero.
Max projection is available via fret_projection='max' for comparison.
"""

import numpy as np
from skimage.filters import rank
from skimage.morphology import disk

from .fret import (
    CH_CLOVER, CH_FRET, CH_RUBY, CH_COLLAGEN, CH_ACTININ,
    background_subtract, fret_correct, default_channel_map,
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


def trim_z_by_sharpness(stack_zcyx, threshold_fraction=0.2):
    """
    Drop leading/trailing Z slices whose Laplacian variance falls below
    threshold_fraction * max_variance.  Handles blurry edge slices common
    in thick fibroblast stacks.

    Returns the trimmed stack (unchanged if all slices pass).
    """
    from scipy.ndimage import laplace as _laplace
    n_z = stack_zcyx.shape[0]
    variances = np.array([
        float(_laplace(stack_zcyx[z, 0].astype(np.float32)).var())
        for z in range(n_z)
    ])
    max_v = variances.max()
    if max_v == 0:
        return stack_zcyx
    keep_idx = np.where(variances >= threshold_fraction * max_v)[0]
    if len(keep_idx) == 0:
        return stack_zcyx
    z0, z1 = int(keep_idx[0]), int(keep_idx[-1]) + 1
    n_dropped = n_z - (z1 - z0)
    if n_dropped > 0:
        print(f"[Projection] Z sharpness trim: kept {z0}-{z1 - 1} "
              f"(dropped {n_dropped}/{n_z} slices)")
    return stack_zcyx[z0:z1]


def _fret_weighted_mean(vol, weight_vol):
    """
    Weighted mean of vol along Z, using weight_vol as per-voxel weights.

    Pixels where the total weight is zero (no sensor signal anywhere in Z)
    are returned as 0.0 rather than NaN.
    """
    total_w = weight_vol.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        proj = np.where(total_w > 0,
                        (vol * weight_vol).sum(axis=0) / total_w,
                        0.0)
    return proj.astype(np.float32)


def project_channels(stack_zcyx, fret_params, lut_eff, lut_force,
                     actin_filter='none', filter_params=None,
                     apply_post_correction=False,
                     collagen_suppress=False,
                     channel_map=None,
                     z_sharpness_trim=False,
                     fret_projection='weighted_mean'):
    """
    Full projection pipeline: FRET (per-slice) + smart actinin + sum collagen.

    Parameters
    ----------
    stack_zcyx : (Z, C, H, W) ndarray
    fret_params : dict  -- keys: abt, dbt, G, venus_thres, leave_neg
    lut_eff, lut_force : ndarray  -- force lookup table arrays
    actin_filter : str  -- 'none', 'percentile', 'local_otsu', or 'multiotsu'
    filter_params : dict or None  -- filter-specific parameters
    apply_post_correction : bool
        After projection, run a 2-D alpha correction on the projected images
        to catch residual bleed-through not removed by per-slice correction.
    collagen_suppress : bool
        After projection, suppress actinin in bright ECM regions that are not
        protected by genuine cell signal (high actinin).  Skipped automatically
        when channel_map['ecm_is_real'] is False.
    channel_map : dict or None
        Channel index mapping.  Keys: 'clover', 'fret', 'ruby', 'ecm',
        'ecm_is_real', 'actinin', 'nuclei'.  Defaults to dataset-1 layout
        (CH_CLOVER=0 … CH_ACTININ=4) when None.
    z_sharpness_trim : bool
        If True, drop leading/trailing Z slices with low Laplacian variance
        before projection (removes blurry edges).
    fret_projection : str
        How to collapse the per-slice FRET volumes into 2-D.
        'weighted_mean' (default) — weighted mean using background-subtracted
            acceptor (ruby) intensity as the per-voxel weight.  Emphasises
            slices where the FRET sensor is genuinely present; much less noisy
            than max projection.
        'max' — legacy behaviour, take the per-pixel maximum across Z.

    Returns
    -------
    dict with keys 'collagen', 'actinin', 'fc', 'eff', 'force' — all (H,W) float32.
    Also includes 'nuclei' (H,W) float32 sum-projection when channel_map['nuclei']
    is not None.
    """
    cm = channel_map if channel_map is not None else default_channel_map()
    ch_clover    = cm['clover']
    ch_fret      = cm['fret']
    ch_ruby      = cm['ruby']
    ch_ecm       = cm['ecm']
    ch_actin     = cm['actinin']
    ch_nuclei    = cm.get('nuclei')
    ecm_is_real  = cm.get('ecm_is_real', True)

    if fret_projection not in ('weighted_mean', 'max'):
        raise ValueError(f"fret_projection must be 'weighted_mean' or 'max', "
                         f"got {fret_projection!r}")

    if z_sharpness_trim:
        stack_zcyx = trim_z_by_sharpness(stack_zcyx)

    nz = stack_zcyx.shape[0]
    h, w = stack_zcyx.shape[2], stack_zcyx.shape[3]

    fc_vol      = np.zeros((nz, h, w), dtype=np.float64)
    eff_vol     = np.zeros((nz, h, w), dtype=np.float64)
    force_vol   = np.zeros((nz, h, w), dtype=np.float64)
    weight_vol  = np.zeros((nz, h, w), dtype=np.float64)
    clover_vol  = np.zeros((nz, h, w), dtype=np.float32)

    for z in range(nz):
        idd = background_subtract(stack_zcyx[z, ch_clover])
        iaa = background_subtract(stack_zcyx[z, ch_ruby]).astype(np.float64)
        result = fret_correct(
            idd,
            background_subtract(stack_zcyx[z, ch_fret]),
            iaa,
            lut_eff=lut_eff, lut_force=lut_force,
            **fret_params
        )
        fc_vol[z]     = result['fc']
        eff_vol[z]    = result['eff']
        force_vol[z]  = result['force']
        weight_vol[z] = np.clip(iaa, 0, None)
        clover_vol[z] = np.clip(idd, 0, None)

    col_zyx   = stack_zcyx[:, ch_ecm  ].astype(np.float32)
    actin_zyx = stack_zcyx[:, ch_actin].astype(np.float32)

    collagen = col_zyx.sum(axis=0).astype(np.float32)
    actinin  = project_actinin(col_zyx, actin_zyx, actin_filter, filter_params)

    if apply_post_correction:
        alpha_2d = estimate_alpha_2d(collagen, actinin)
        actinin  = np.clip(
            actinin - alpha_2d * collagen, 0, None).astype(np.float32)
        print(f"[Projection] 2-D post-correction alpha={alpha_2d:.4f}")

    if collagen_suppress and ecm_is_real:
        actinin = _collagen_guided_suppress(collagen, actinin)
        print("[Projection] Collagen-guided suppression applied.")

    if fret_projection == 'weighted_mean':
        fc_2d  = _fret_weighted_mean(fc_vol,  weight_vol)
        eff_2d = _fret_weighted_mean(eff_vol, weight_vol)
        # Compute force from projected efficiency (not weighted mean of per-slice
        # force) to avoid nonlinearity error from averaging through the LUT.
        force_2d = np.zeros_like(eff_2d)
        pos = eff_2d > 0
        if lut_eff is not None and lut_force is not None:
            force_2d[pos] = np.interp(eff_2d[pos], lut_eff, lut_force)
        print(f"[Projection] FRET weighted-mean projection "
              f"(weight=ruby, {nz} slices)")
    else:
        fc_2d    = np.max(fc_vol,    axis=0).astype(np.float32)
        eff_2d   = np.max(eff_vol,   axis=0).astype(np.float32)
        force_2d = np.max(force_vol, axis=0).astype(np.float32)
        print(f"[Projection] FRET max projection ({nz} slices)")

    result_dict = {
        'collagen': collagen,
        'actinin':  actinin,
        'fc':       fc_2d,
        'eff':      eff_2d,
        'force':    force_2d,
        'clover':   clover_vol.sum(axis=0).astype(np.float32),
    }
    if ch_nuclei is not None:
        result_dict['nuclei'] = (
            stack_zcyx[:, ch_nuclei].sum(axis=0).astype(np.float32))
    return result_dict
