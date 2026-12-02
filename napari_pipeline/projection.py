# -*- coding: utf-8 -*-
"""
Projection module — 2-D smart projection from z-stacks.

ECM/collagen, clover and nuclei: mean projection over Z.
Actinin: per-slice alpha bleed-through correction (ECM → actinin) then mean,
         with optional post-filters and 2-D correction passes.  Correction is
         skipped when the ECM channel is a proxy (ecm_is_real=False).

**Mean, not sum — depth invariance.**  These four channels are the inputs to
the random-forest pixel classifier, whose features are absolute intensities, so
the projected brightness must not depend on how many slices the operator
acquired.  A sum makes it depend directly — deep stacks would come out mostly
"matrix" — and a mean removes that scaling.

Caveat: a mean is only depth-invariant if the extra slices contain comparable
signal.  Where a deep stack is deep because of empty space above and below the
cell, averaging dilutes rather than inflates.  ``z_sharpness_trim`` (off by
default) drops out-of-focus leading/trailing slices and makes the mean closer
to genuinely invariant; verify it on your data rather than assuming.

FRET channels (clover/fret/ruby): per-slice FRET correction then weighted-mean
project using the background-subtracted acceptor (ruby) intensity *masked to
the voxels FRET correction accepted* as the weight.  Pixels with no valid
sensor signal in any slice come back as NaN, not zero — zero would be read as
efficiency 0, which sits on the LUT's 64 pN asymptote.

Force convention in the projected 'force' map (and hence channel 5 of the
7-channel output):
    NaN     — not measurable (no valid signal, or efficiency below the floor
              implied by force_ceiling_pn)
    finite  — measured force in pN
"""


import numpy as np
from skimage.filters import rank
from skimage.morphology import disk

from .fret import (
    CH_CLOVER, CH_FRET, CH_RUBY, CH_COLLAGEN, CH_ACTININ,
    background_subtract as _bg_subtract, fret_correct, default_channel_map,
    eff_floor_from_force_ceiling, eff_to_force,
)


def _channels_needed(channel_map):
    cm = channel_map if channel_map is not None else default_channel_map()
    return max(v for k, v in cm.items()
               if k != 'ecm_is_real' and isinstance(v, (int, np.integer))) + 1


def as_zcyx(stack, channel_map=None):
    """
    Return a raw image as a (Z, C, H, W) array, or raise ValueError.

    Shape alone decides, so this is the fallback for arrays whose axes are
    unlabelled; :func:`read_stack` uses the file's own axis labels first.
    A 4-D array is (Z, C, H, W); a 3-D array is a single (C, H, W) plane and
    gains a Z axis of length 1, so its projection is that plane.  The channel
    axis must be shorter than both image axes, which rejects channels-last
    data, and long enough for the highest index in ``channel_map``.  A
    single-channel (Z, H, W) stack with at least that many slices cannot be
    told from a plane by shape; only axis labels catch it.
    """
    needed = _channels_needed(channel_map)
    arr = np.asarray(stack)
    if arr.ndim == 3:
        arr = arr[np.newaxis]
    elif arr.ndim != 4:
        raise ValueError(
            f"expected a (Z, C, H, W) stack or a (C, H, W) plane, "
            f"got shape {arr.shape}")
    n_c, h, w = arr.shape[1:]
    if not n_c < min(h, w):
        raise ValueError(
            f"shape {np.shape(stack)} does not read as (Z, C, H, W) or "
            f"(C, H, W): the channel axis is not the short one. Is the image "
            f"stored channels-last?")
    if n_c < needed:
        raise ValueError(
            f"image has {n_c} channel(s) (shape {np.shape(stack)}) but the "
            f"channel map uses index {needed - 1}; check the axis order and "
            f"the channel map")
    return arr


def read_stack(path, channel_map=None):
    """
    Read a raw TIF as a (Z, C, H, W) array, or raise ValueError.

    When the file labels its axes (ImageJ and OME TIFFs do), the labels
    decide: Z and C are moved into place, a missing Z becomes length 1, and
    a missing C, or any other axis longer than 1, is refused.  Unlabelled
    files fall back to :func:`as_zcyx`.
    """
    import tifffile
    with tifffile.TiffFile(str(path)) as tf:
        series = tf.series[0]
        axes = series.axes
        arr = series.asarray()
    if set(axes) <= set('ZCYXTS') and {'Y', 'X', 'C'} <= set(axes):
        for extra in 'TS':
            if extra in axes:
                i = axes.index(extra)
                if arr.shape[i] != 1:
                    raise ValueError(
                        f"{path}: axis {extra} has length {arr.shape[i]} "
                        f"(axes {axes}, shape {arr.shape}); expected Z, C, Y, X")
                arr = arr.take(0, axis=i)
                axes = axes[:i] + axes[i + 1:]
        if 'Z' not in axes:
            arr, axes = arr[np.newaxis], 'Z' + axes
        arr = np.transpose(arr, [axes.index(a) for a in 'ZCYX'])
    elif {'Y', 'X'} <= set(axes) and 'C' not in axes and 'Q' not in axes:
        raise ValueError(
            f"{path}: axes {axes} have no channel axis; the pipeline needs a "
            f"multi-channel image")
    try:
        return as_zcyx(arr, channel_map)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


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


def project_actinin(col_zyx, actin_zyx, actin_filter='none', filter_params=None,
                    ecm_is_real=True):
    """
    Smart actinin projection: per-slice alpha correction then mean over Z.

    Parameters
    ----------
    col_zyx, actin_zyx : (Z, H, W) array-like
    actin_filter : str  -- 'none', 'percentile', 'local_otsu', or 'multiotsu'
    filter_params : dict or None
        'percentile': {'percentile': 20}
        'local_otsu': {'radius': 50}
        'multiotsu':  {'n_classes': 3}
    ecm_is_real : bool
        Whether the ECM channel is genuine collagen.  When False the channel
        is a proxy (e.g. FRET bleed-through), so subtracting alpha x ECM would
        be "correcting collagen bleed-through" using a channel the user has
        declared not to be collagen — the correction is skipped and actinin is
        projected as-is.

    Returns
    -------
    (H, W) float32
    """
    if filter_params is None:
        filter_params = {}

    col   = np.asarray(col_zyx,   dtype=np.float32)
    actin = np.asarray(actin_zyx, dtype=np.float32)

    if ecm_is_real:
        alphas    = estimate_alphas(col, actin)
        corrected = np.clip(actin - alphas[:, None, None] * col, 0, None)
    else:
        corrected = actin
    # Mean, not sum: see the note on depth invariance in project_channels.
    proj      = corrected.mean(axis=0).astype(np.float32)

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

    Pixels where the total weight is zero — no *valid* sensor signal anywhere
    in Z — are returned as NaN, not 0.0.  Returning 0 there would be read
    downstream as "efficiency zero", which the LUT maps to its 64 pN
    asymptote; NaN routes them into the not-measurable path instead.
    """
    total_w = weight_vol.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        proj = np.where(total_w > 0,
                        (vol * weight_vol).sum(axis=0) / total_w,
                        np.nan)
    return proj.astype(np.float32)


def project_channels(stack_zcyx, fret_params, lut_eff, lut_force,
                     actin_filter='none', filter_params=None,
                     apply_post_correction=False,
                     collagen_suppress=False,
                     channel_map=None,
                     z_sharpness_trim=False,
                     background_subtract=True,
                     force_ceiling_pn=7.0):
    """
    Full projection pipeline: FRET (per-slice) + smart actinin + sum collagen.

    Parameters
    ----------
    stack_zcyx : (Z, C, H, W) ndarray, or a (C, H, W) plane — see :func:`as_zcyx`
    fret_params : dict  -- keys: abt, dbt, G, venus_thres, leave_neg
    lut_eff, lut_force : ndarray  -- force lookup table arrays
    actin_filter : str  -- 'none', 'percentile', 'local_otsu', or 'multiotsu'
    filter_params : dict or None  -- filter-specific parameters
    apply_post_correction : bool
        After projection, run a 2-D alpha correction on the projected images
        to catch residual bleed-through not removed by per-slice correction.
        Skipped when channel_map['ecm_is_real'] is False — there is no
        collagen bleed-through to correct if the ECM channel is a proxy.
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
    background_subtract : bool
        Apply mode-based background subtraction to *every* channel before use
        — the three FRET channels before correction, and collagen / actinin /
        nuclei before projection.  The camera offset is a per-acquisition
        constant the classifier would otherwise read as signal.  Harmless on
        data that is already offset-corrected: the mode is then ~0 and the
        subtraction is a no-op (this is the case for the CM dataset).
    force_ceiling_pn : float
        Maximum reportable force in pN; efficiencies mapping above it are
        reported as NaN.  ``0`` disables.  See
        :func:`~napari_pipeline.fret.eff_floor_from_force_ceiling`.

    Returns
    -------
    dict with keys 'collagen', 'actinin', 'fc', 'eff', 'force' — all (H,W) float32.
    Also includes 'nuclei' (H,W) float32 sum-projection when channel_map['nuclei']
    is not None.

    The projected 'force' map uses NaN for "not measurable" (no valid sensor
    signal anywhere in Z, or efficiency below the force ceiling's floor).
    """
    cm = channel_map if channel_map is not None else default_channel_map()
    ch_clover    = cm['clover']
    ch_fret      = cm['fret']
    ch_ruby      = cm['ruby']
    ch_ecm       = cm['ecm']
    ch_actin     = cm['actinin']
    ch_nuclei    = cm.get('nuclei')
    ecm_is_real  = cm.get('ecm_is_real', True)
    stack_zcyx = as_zcyx(stack_zcyx, cm)

    if z_sharpness_trim:
        stack_zcyx = trim_z_by_sharpness(stack_zcyx)

    nz = stack_zcyx.shape[0]
    h, w = stack_zcyx.shape[2], stack_zcyx.shape[3]

    has_lut = lut_eff is not None and lut_force is not None
    eff_floor = (eff_floor_from_force_ceiling(force_ceiling_pn, lut_eff, lut_force)
                 if has_lut else 0.0)

    fc_vol      = np.zeros((nz, h, w), dtype=np.float64)
    eff_vol     = np.zeros((nz, h, w), dtype=np.float64)
    weight_vol  = np.zeros((nz, h, w), dtype=np.float64)
    clover_vol  = np.zeros((nz, h, w), dtype=np.float32)

    def _prep(img):
        """Background-subtract when enabled; otherwise just float + clip."""
        if background_subtract:
            return _bg_subtract(img)
        return np.clip(np.asarray(img, dtype=np.float64), 0, None)

    def _prep_stack(vol):
        """Per-slice _prep over a (Z, H, W) volume, back to float32."""
        if not background_subtract:
            return np.clip(vol, 0, None).astype(np.float32)
        return np.stack(
            [_bg_subtract(vol[z]) for z in range(vol.shape[0])]
        ).astype(np.float32)

    n_sat_fret = 0
    for z in range(nz):
        raw_clover = stack_zcyx[z, ch_clover]
        raw_fret   = stack_zcyx[z, ch_fret]
        raw_ruby   = stack_zcyx[z, ch_ruby]
        # Saturation must be read off the raw stack: after background
        # subtraction no pixel can still be at 65535, so a post-subtraction
        # test never fires on data with a non-zero camera offset.
        sat = ((raw_clover >= 65535) | (raw_fret >= 65535) | (raw_ruby >= 65535))
        n_sat_fret += int(sat.sum())

        idd = _prep(raw_clover)
        iaa = _prep(raw_ruby).astype(np.float64)
        result = fret_correct(
            idd,
            _prep(raw_fret),
            iaa,
            lut_eff=lut_eff, lut_force=lut_force,
            eff_floor=eff_floor, sat_mask=sat,
            **fret_params
        )
        fc_vol[z]     = result['fc']
        eff_vol[z]    = result['eff']
        # Weight only by voxels FRET correction accepted. Weighting by raw
        # acceptor brightness lets sub-threshold voxels — whose efficiency was
        # forced to 0 — vote in the mean and drag it toward the LUT asymptote.
        weight_vol[z] = np.clip(iaa, 0, None) * result['valid']
        clover_vol[z] = np.clip(idd, 0, None)

    if n_sat_fret:
        print(f"[Projection] WARNING: {n_sat_fret} saturated FRET-channel "
              f"voxel(s) excluded ({100.0 * n_sat_fret / (nz * h * w):.3f}%)")

    col_zyx   = stack_zcyx[:, ch_ecm  ].astype(np.float32)
    actin_zyx = stack_zcyx[:, ch_actin].astype(np.float32)

    for label, arr in (('collagen/ECM', col_zyx), ('actinin', actin_zyx)):
        n_sat = int((arr >= 65535).sum())
        if n_sat:
            print(f"[Projection] WARNING: {label} channel saturated in "
                  f"{n_sat} voxel(s) ({100.0 * n_sat / arr.size:.3f}%) — "
                  f"intensity-based features there are clipped")

    # The non-FRET channels get the same per-slice offset removal as the FRET
    # ones. The offset is a per-acquisition constant that the classifier would
    # otherwise see as signal, and it varies between images by a sizeable
    # fraction of the real signal. Saturation is read off the raw stack above,
    # so subtracting here is safe.
    col_zyx   = _prep_stack(col_zyx)
    actin_zyx = _prep_stack(actin_zyx)

    collagen = col_zyx.mean(axis=0).astype(np.float32)
    actinin  = project_actinin(col_zyx, actin_zyx, actin_filter, filter_params,
                               ecm_is_real=ecm_is_real)

    if apply_post_correction and ecm_is_real:
        alpha_2d = estimate_alpha_2d(collagen, actinin)
        actinin  = np.clip(
            actinin - alpha_2d * collagen, 0, None).astype(np.float32)
        print(f"[Projection] 2-D post-correction alpha={alpha_2d:.4f}")
    elif apply_post_correction:
        print("[Projection] 2-D post-correction skipped (ecm_is_real=False)")

    if collagen_suppress and ecm_is_real:
        actinin = _collagen_guided_suppress(collagen, actinin)
        print("[Projection] Collagen-guided suppression applied.")

    # Weighted mean is the only FRET projection. Not max: it takes the single
    # brightest slice per pixel, so it reports the extreme of a noisy
    # per-slice efficiency rather than an estimate of it.
    fc_2d  = _fret_weighted_mean(fc_vol,  weight_vol)
    eff_2d = _fret_weighted_mean(eff_vol, weight_vol)
    print(f"[Projection] FRET weighted-mean projection "
          f"(weight=ruby x valid, {nz} slices)")

    # Force comes from the projected efficiency, not a projection of per-slice
    # force: averaging through the nonlinear LUT would bias the result.
    if has_lut:
        force_2d = eff_to_force(
            eff_2d, lut_eff, lut_force, eff_floor=eff_floor).astype(np.float32)
    else:
        force_2d = np.zeros_like(eff_2d)

    result_dict = {
        'collagen': collagen,
        'actinin':  actinin,
        'fc':       fc_2d,
        'eff':      eff_2d,
        'force':    force_2d,
        'clover':   clover_vol.mean(axis=0).astype(np.float32),
    }
    if ch_nuclei is not None:
        result_dict['nuclei'] = _prep_stack(
            stack_zcyx[:, ch_nuclei].astype(np.float32)
        ).mean(axis=0).astype(np.float32)
    return result_dict
