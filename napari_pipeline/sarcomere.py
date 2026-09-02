# -*- coding: utf-8 -*-
"""Z-line detection and myofibril tracing for the cardiomyocyte dataset.

**Exploratory. Not part of the measured pipeline.** Nothing here is called by
``batch.py``, nothing is registered in ``analysis.METRIC_REGISTRY``, and no
column it could produce appears in any CSV. It exists so the Sarcomere tab can
show what the method does on real data, and so the diagnostics in
``docs/AUDIT.md`` §19 can be reproduced. Read §19-§20 before trusting any number
this module returns — three of its results bear directly on how it may be used:

* **The sarcomere length to quote is the spectral one** (`patch_maps`,
  `dominant_period`), which has no tuning parameter. The chain-derived length
  from `trace` tracks the midpoint of the distance gate it was given (§19.5),
  so it is close to circular and must not be reported as a measurement of
  length. The chain identifies myofibrils; it does not measure them. The
  reciprocal test loosens that dependence -- the slope against the gate
  midpoint falls from 0.59 to 0.38 -- but does not remove it.
* **The z-lines here are round.** 85% of the objects are shorter than Cao's
  4-px skeleton threshold, so they carry no usable orientation and the three
  tracing rules that need one cannot fire. `trace` gets the constraint back
  two other ways, and both are departures from the paper: `fibril_direction`
  where the spectrum can name a direction, and a **reciprocal support** test
  everywhere else -- a link is kept only if both of its ends show a fibril
  axis running through them. `use_direction=False` and `reciprocal=False`
  turn them off.
* **What filters is context, not shape.** The reciprocal test takes collagen
  links from 31 to 3 while actinin keeps two thirds of its own (§20.9). Area
  and length gates do nothing for that ratio and cost a fifth of the links,
  which is why `zline_objects` has them and defaults them off. The price of
  the reciprocal test is a floor: **the smallest myofibril it can seed is four
  collinear z-disks.**
* **The threshold must be absolute, not a percentile** (§19.9). A percentile
  passes a fixed *fraction* of pixels whatever the input, which made collagen
  produce as many "z-lines" as actinin. `DEFAULT_THRESHOLD` is the value
  calibrated on CM actinin.
* **Specificity is incomplete.** Collagen is cleanly rejected; the clover
  (donor) channel is not, being punctate at the same spatial scale. What this
  detects is periodic fibrillar structure in the channel it is given.

The method follows Cao et al., *Microscopy and Microanalysis* **29**, 254
(2023). Every size constant is in microns and is scaled by ``px_um`` at use.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, morphology, segmentation

__all__ = [
    'DEFAULT_SL_UM', 'DEFAULT_THRESHOLD', 'PROM_MIN', 'PROM_NULL_P95',
    'PATCH_PX', 'STRIDE_PX', 'DIR_TOL_DEG', 'ENDPOINT_UM', 'ENDPOINT_BEND',
    'DIR_PROM_MIN', 'DIR_PROM_NULL_MAX', 'TIE_FAR_DEG', 'TIE_RATIO',
    'RECIP_TOL_DEG', 'SPLIT_AREA_UM2', 'SPLIT_GAP_UM',
    'BRIDGE_K', 'BRIDGE_FRAC', 'BRIDGE_BEND',
    'RIDGE_SIGMAS_UM', 'RIDGE_DEFAULT_THRESHOLD',
    'bandpass', 'ridge_response', 'stage1',
    'zline_mask', 'zline_labels', 'zline_objects', 'trace',
    'axis_diff', 'chain_step',
    'detect',
    'dominant_period', 'patch_maps', 'fibril_direction', 'structure_tensor',
]

#: Measured sarcomere length for the CM dataset (AUDIT §19.2): 1.84 um, from
#: 859 patches over 41 images, consistent across all four mice. Neither Cao's
#: 1.6 um (immature hPSC-CM) nor the adult-mouse 2.2 um is right for this data.
DEFAULT_SL_UM = 1.84

#: Absolute threshold on the contrast-stretched bandpass output, calibrated on
#: CM actinin (AUDIT §19.9). The bandpass stretches to 0..1, so this is
#: scale-free and comparable across channels -- which is what makes the
#: negative controls mean anything.
DEFAULT_THRESHOLD = 0.113

#: Ridge-filter scales, in microns, set by the z-disk **thickness** (~3.5 px,
#: 0.63 um) rather than its length -- a Hessian ridge filter is tuned to how
#: thick the structure is. These are 1.0, 1.5 and 2.0 px at the CM pixel size.
RIDGE_SIGMAS_UM = (0.18, 0.27, 0.36)

#: A **declared operating point for `ridge_response`, not an optimum.** It is
#: the value that passes the same fraction of in-mask pixels (6.7%) that the
#: annulus passes at `DEFAULT_THRESHOLD`, measured on CM actinin over planes
#: 0/2/5. That is a *matching* rule, not a calibration: it says only "compare
#: the two filters at equal output", which is the one comparison that is not
#: confounded -- moving the annulus threshold alone drives the round fraction
#: from 0.66 to 0.98, straight through the range a ridge filter is supposed to
#: deliver, so comparing the two at their own thresholds measures the
#: thresholds and not the filters.
RIDGE_DEFAULT_THRESHOLD = 0.0897

#: A 1/f null (80 synthetic draws) puts patch prominence at median 2.0, p95
#: 3.5, max 4.2. 5.0 is the reporting threshold used throughout §19.
PROM_NULL_P95 = 3.5
PROM_MIN = 5.0

#: `fibril_direction` keeps the argmax over the band in 2-D instead of
#: averaging it radially, and the maximum of a few hundred noisy ratios is much
#: larger than their mean -- so it needs its own null, not `PROM_MIN`. 300
#: synthetic draws at the measured background slope (P ~ k^-2.6) put it at
#: median 11.2, p95 18.6, max 24.0, against median 1.5 / p95 2.3 / max 3.2 for
#: the radial statistic on the same draws. 26.0 sits above the null's maximum
#: and passes 14% of in-cell patches, in line with the 16% the radial estimator
#: passes (AUDIT §20.8). `PROM_MIN` was used here at first and, being far below
#: this null, passed 99.5% of patches -- i.e. gated nothing.
DIR_PROM_NULL_MAX = 24.0
DIR_PROM_MIN = 26.0

#: `fibril_direction`'s tie-break (AUDIT §21.8). A rival peak must sit at
#: least `TIE_FAR_DEG` from the argmax to count as a different structure
#: rather than the same lobe, and the argmax keeps the patch unless the rival
#: is within a factor `TIE_RATIO` of it. 45 deg and 1.5 are chosen so the
#: tie-break can only act where the spectrum was close to a coin flip: 18% of
#: contested patches on the CM image measured, none of the clear ones.
TIE_FAR_DEG = 45.0
TIE_RATIO = 1.5

PATCH_PX = 64        # 11.5 um at 0.18 um/px, about 6 sarcomeres
STRIDE_PX = 32

#: How far a chain link may depart from the local spectral fibril direction.
#: Cao's 30 deg, but applied to the direction the *spectrum* gives rather than
#: to a per-object orientation, which this data does not support (see `trace`).
DIR_TOL_DEG = 30.0

#: How far apart two z-disks may be judged collinear when neither has a usable
#: orientation of its own -- the tolerance on `trace`'s reciprocal-support test.
RECIP_TOL_DEG = 30.0

#: Blobs at or above this area are candidates for splitting, using intensity
#: peaks at least `SPLIT_GAP_UM` apart as seeds. 0.35 um^2 is about 11 px, half
#: again a single z-disk; 0.55 um is about 3 px, below the z-disk length so a
#: merged pair is separable but a single disk has one peak.
SPLIT_AREA_UM2 = 0.35
SPLIT_GAP_UM = 0.55

#: Cao's endpoint-joining pass (their Fig. 4f): 2.5 um, both resulting fibril
#: angles above 120 deg, and their sum below 360. Note that 2.5 um is *inside*
#: the default 1.2-2.6 um chain gate, so at the defaults this pass only
#: recovers links the rules dropped on degree or cycle grounds -- for Cao it
#: reached one pixel further than their gate (14 px against 13).
ENDPOINT_UM = 2.5
ENDPOINT_BEND = 120.0

#: Gap bridging. A missed z-disk cuts a myofibril in two, and 36% of chain ends
#: have a straight-ahead z-disk sitting beyond the gate (AUDIT §20.11). A bridge
#: spans up to `BRIDGE_K` local spacings, but only where the gap is within
#: `BRIDGE_FRAC` of a whole multiple of the chain's *own* median link length --
#: it has to look like whole missing z-disks, not merely like something nearby.
#: `BRIDGE_BEND` is the straightness required, tighter than the endpoint pass.
BRIDGE_K = 3
BRIDGE_FRAC = 0.25
BRIDGE_BEND = 155.0

_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


# --------------------------------------------------------------------------
# Stage 1 -- z-line segmentation
# --------------------------------------------------------------------------

def _stretch(img, lo_pct=0.3, hi_pct=99.7):
    """The contrast stretch every stage-1 filter starts from.

    Shared so that `bandpass` and `ridge_response` put their thresholds in the
    same units -- both operate on a 0..1 image, which is what makes an
    absolute threshold comparable between channels and hence what makes the
    negative controls mean anything (AUDIT §19.9).
    """
    a = np.asarray(img, dtype=float)
    lo, hi = np.percentile(a, [lo_pct, hi_pct])
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)


def ridge_response(img, px_um, sigmas_um=RIDGE_SIGMAS_UM, alpha=1.0 / 3.0):
    """Hessian ridge filter -- stage 1 that keeps z-line elongation.

    The annulus in `bandpass` is isotropic, so it passes the sarcomere spatial
    frequency in *every* direction. The low frequencies that run *along* a
    z-line -- the ones that encode "this is long" -- sit inside its inner
    radius and are discarded, and along a bright band the ring imposes a
    sarcomere-spaced ripple where the structure was continuous. That is why
    85% of the objects come out round (§20.1) and why a chain running along a
    z-line looks like one crossing sarcomeres (§20.12).

    A ridge filter has the opposite selectivity. At each pixel the Hessian --
    the matrix of second derivatives at scale ``sigma`` -- has eigenvalues
    ``l1``, ``l2`` with ``|l1| <= |l2|``. On a bright bar the curvature across
    it is large and negative while along it is near zero; on a blob both are
    large; on flat background both are near zero. So "``l2`` large, ``l1``
    near zero" selects elongated bright structure and *suppresses* round
    blobs. ``sigma`` is set by the structure's **thickness**, not its length --
    the z-disks here are about 3.5 px thick.

    **This does not call `skimage.filters.meijering`, deliberately.** That
    function divides each scale's response by its own maximum, so the
    brightest ridge in any image always comes out at 1.0. A threshold on it
    would be a *relative* threshold wearing an absolute threshold's clothes,
    which is the §19.9 failure exactly: collagen would be renormalised up to
    full scale just as actinin is, and the negative control would stop
    meaning anything. The eigenvalue combination below is Meijering's, on the
    shared 0..1 stretch and with no per-image normalisation, so the numbers
    are comparable between channels and between images.

    Responses at different ``sigma`` are made comparable by the usual
    ``sigma**2`` scale normalisation before the maximum is taken.

    Returns
    -------
    (response, angle) : ndarray, ndarray
        ``response`` is >= 0 in the units of the 0..1 stretch. ``angle`` is
        the ridge direction in degrees mod 180 from the column (x) axis --
        ``atan2(dy, dx)``, the convention `zline_objects` and `trace` use.
        Orientation comes out of the filter for every pixel, which is the
        thing `bandpass` cannot supply.
    """
    from skimage.feature import hessian_matrix

    a = -_stretch(img)          # Meijering's convention is dark ridges
    best = np.zeros(a.shape, float)
    ang = np.zeros(a.shape, float)
    for s_um in sigmas_um:
        s = max(float(s_um) / px_um, 0.5)
        Hrr, Hrc, Hcc = hessian_matrix(a, sigma=s, mode='reflect',
                                       use_gaussian_derivatives=True)
        Hrr, Hrc, Hcc = (s ** 2 * Hrr, s ** 2 * Hrc, s ** 2 * Hcc)
        tmp = np.sqrt(np.maximum((Hrr - Hcc) ** 2 + 4.0 * Hrc ** 2, 0.0))
        e1 = 0.5 * (Hrr + Hcc + tmp)          # larger by value
        e2 = 0.5 * (Hrr + Hcc - tmp)          # smaller by value
        # Order by magnitude, then Meijering's normalised eigenvalue
        # l = e_big + alpha * e_small.
        swap = np.abs(e2) > np.abs(e1)
        big = np.where(swap, e2, e1)
        small = np.where(swap, e1, e2)
        vals = np.maximum(big + alpha * small, 0.0)
        # The ridge runs along the *smaller* curvature, and the answer has to
        # come out in this module's `atan2(dy, dx) mod 180` convention -- the
        # one `zline_objects` and `trace` use. Mixing the row-axis convention
        # `regionprops` uses with this one is what silently inverted the
        # perpendicularity rule once already (§20.2), so the sign here is
        # **verified against a diagonal synthetic bar**, not derived and
        # trusted: horizontal and vertical bars are degenerate (Hrc = 0) and
        # agree under either sign, so only the diagonal case pins it down.
        theta = np.degrees(0.5 * np.arctan2(-2.0 * Hrc, Hrr - Hcc)) % 180.0
        take = vals > best
        best = np.where(take, vals, best)
        ang = np.where(take, theta, ang)
    return best, ang


def bandpass(img, px_um, sl_lo=1.2, sl_hi=2.6, smooth=3):
    """Contrast-stretch, then keep only the sarcomere-band spatial frequencies.

    The annulus radius is Cao's ``N / (R * SL)`` with ``N`` the next power of
    two above the image size and ``R`` pixels per micron. The filter is
    isotropic, so it is indifferent to how the myofibrils are oriented -- the
    property that makes the method survive this data's poor alignment
    (AUDIT §19.3).

    Returns
    -------
    (filtered, (r_lo, r_hi)) : ndarray, tuple of float
        The filtered image, in the 0..1 units of the contrast stretch, and the
        annulus radii in frequency pixels.
    """
    a = np.asarray(img, dtype=float)
    lo, hi = np.percentile(a, [0.3, 99.7])
    a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)

    n = 1 << int(np.ceil(np.log2(max(a.shape))))
    # Mirror rather than zero into the power-of-two buffer: a zero pad puts a
    # step edge at the image border, whose spectrum is broadband and lands
    # inside the annulus. A no-op on the 1024x1024 CM stacks, which are
    # already a power of two, but not on anything else.
    buf = np.pad(a, ((0, n - a.shape[0]), (0, n - a.shape[1])), mode='reflect')
    spec = np.fft.fftshift(np.fft.fft2(buf))

    c = n // 2
    y, x = np.ogrid[:n, :n]
    r = np.sqrt((y - c) ** 2 + (x - c) ** 2)
    R = 1.0 / px_um
    r_hi = n / (R * sl_lo)          # a short sarcomere is a large radius
    r_lo = n / (R * sl_hi)
    ring = ((r >= r_lo) & (r <= r_hi)).astype(float)
    for _ in range(smooth):
        ring = ndi.percentile_filter(ring, 50, size=3)

    out = np.real(np.fft.ifft2(np.fft.ifftshift(spec * ring)))
    return out[:a.shape[0], :a.shape[1]], (float(r_lo), float(r_hi))


def stage1(img, px_um=0.18, sl_lo=1.2, sl_hi=2.6, kind='annulus',
           sigmas_um=RIDGE_SIGMAS_UM):
    """Run the selected stage-1 filter. Returns ``(response, angle, radii)``.

    ``kind`` is one of

    ``'annulus'``
        Cao's isotropic FFT band, `bandpass`. No per-pixel orientation, so
        ``angle`` is None. **This is the default and its output is unchanged
        from before this switch existed.**
    ``'ridge'``
        `ridge_response`. Keeps elongation and supplies an orientation, but is
        not band-limited, so it has no periodicity gate of its own.
    ``'hybrid'``
        The ridge response gated by the annulus: a pixel has to be both
        ridge-like *and* carry the sarcomere spatial frequency. The point is
        that the ridge filter's blindness to periodicity is what a fibrous
        non-sarcomeric channel such as collagen would exploit, and the annulus
        is exactly the missing gate. Judge it against the collagen control.
    """
    if kind == 'annulus':
        bp, radii = bandpass(img, px_um, sl_lo, sl_hi)
        return bp, None, radii
    if kind in ('ridge', 'hybrid'):
        resp, ang = ridge_response(img, px_um, sigmas_um)
        if kind == 'ridge':
            return resp, ang, None
        bp, radii = bandpass(img, px_um, sl_lo, sl_hi)
        # Geometric mean rather than a product: it keeps the result in the
        # same units as its inputs, so a threshold on it stays comparable to
        # the two it is built from instead of being their square.
        return np.sqrt(np.maximum(resp, 0) * np.maximum(bp, 0)), ang, radii
    raise ValueError(f"unknown stage-1 filter {kind!r}")


def zline_mask(img, mask=None, px_um=0.18, sl_lo=1.2, sl_hi=2.6,
               thresh_abs=DEFAULT_THRESHOLD, thresh_pct=None,
               min_area_um2=0.05, kind='annulus', sigmas_um=RIDGE_SIGMAS_UM):
    """Binary z-line mask from the stage-1 response.

    Pass ``thresh_pct`` instead of ``thresh_abs`` only to reproduce §19.9's
    first pass -- a percentile threshold cannot tell actinin from collagen,
    because it passes the same fraction of pixels either way.

    ``kind`` selects the stage-1 filter; see `stage1`. **The threshold belongs
    to the filter**, so ``DEFAULT_THRESHOLD`` is meaningless for ``'ridge'``
    and ``RIDGE_DEFAULT_THRESHOLD`` is meaningless for ``'annulus'``. Neither
    is an optimum. Compare two filters at matched output, never at their own
    numbers.

    Returns ``(mask, response, radii)``; ``radii`` is None where the filter
    has no annulus. The per-pixel ridge angle is available from `stage1` and
    is returned by `detect` as ``resp_ang``.
    """
    bp, _ang, radii = stage1(img, px_um, sl_lo, sl_hi, kind, sigmas_um)
    return _threshold(bp, mask, px_um, thresh_abs, thresh_pct,
                      min_area_um2), bp, radii


def _threshold(bp, mask, px_um, thresh_abs, thresh_pct, min_area_um2):
    """Threshold a stage-1 response and drop specks. Shared by `zline_mask`
    and `detect`, so `detect` can run stage 1 once and keep its angle map
    rather than paying for the filter twice."""
    sel = mask.astype(bool) if mask is not None else np.ones(bp.shape, bool)
    if sel.sum() < 100:
        return np.zeros(bp.shape, bool)
    t = (np.percentile(bp[sel], thresh_pct) if thresh_pct is not None
         else float(thresh_abs))
    zl = (bp >= t) & sel
    min_px = max(int(min_area_um2 / px_um ** 2), 2)
    # Done by hand rather than through skimage.morphology, whose
    # remove_small_objects signature is mid-deprecation and would emit a
    # FutureWarning on every recompute in the GUI.
    lab, _ = ndi.label(zl)
    if lab.max():
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        zl = counts[lab] >= min_px
    return zl


def zline_labels(zl, px_um=0.18, intensity=None,
                 split_area_um2=SPLIT_AREA_UM2, split_gap_um=SPLIT_GAP_UM):
    """Open with a 3x3 cross, then split blobs that hold more than one z-disk.

    Cao's step 2 is the opening alone. The split is the same idea as
    `segmentation._split_fused_cells`: find the cores, then hand every pixel to
    the nearest one. The surface has to be the **raw** channel, not the
    bandpass: the annulus is band-limited to the sarcomere spacing, so a
    bandpass blob has one peak by construction and splitting on it does almost
    nothing. On the raw actinin it splits 4-7% of blobs, which is worth about
    10% more objects and 10% more links (AUDIT §20.9). Pass ``intensity=None``
    to skip it and get Cao's step 2 unchanged.

    Returns an int label image.
    """
    opened = ndi.binary_opening(zl, _CROSS)
    lab = measure.label(opened)
    if intensity is None:
        return lab

    smooth = ndi.gaussian_filter(np.asarray(intensity, dtype=float), 1.0)
    split_px = split_area_um2 / px_um ** 2
    gap = max(int(round(split_gap_um / px_um)), 2)

    out = np.zeros(lab.shape, np.int32)
    nxt = 1
    for p in measure.regionprops(lab):
        r0, c0, r1, c1 = p.bbox
        sub = lab[r0:r1, c0:c1] == p.label
        local = smooth[r0:r1, c0:c1]
        peaks = ([] if p.area < split_px else
                 feature.peak_local_max(np.where(sub, local, local.min()),
                                        min_distance=gap, labels=sub,
                                        exclude_border=False))
        if len(peaks) < 2:
            out[r0:r1, c0:c1][sub] = nxt
            nxt += 1
            continue
        markers = np.zeros(sub.shape, np.int32)
        for n, (yy, xx) in enumerate(peaks, 1):
            markers[yy, xx] = n
        ws = segmentation.watershed(-local, markers, mask=sub)
        for n in range(1, len(peaks) + 1):
            piece = ws == n
            if piece.sum() >= 3:
                out[r0:r1, c0:c1][piece] = nxt
                nxt += 1
    return out


def zline_objects(zl, px_um=0.18, round_um=0.71, intensity=None,
                  min_area_um2=0.0, max_area_um2=None, max_len_um=None,
                  split_area_um2=SPLIT_AREA_UM2, split_gap_um=SPLIT_GAP_UM):
    """Per-object centroid, orientation and size, after `zline_labels`.

    Orientation is Cao's: skeletonise the object, then fit a line to the
    skeleton pixels (total least squares, so a vertical z-line is not a special
    case). An object whose **skeleton** is shorter than ``round_um`` -- Cao's
    4 px, and 3.9 px here -- is labelled ``round`` and carries no orientation
    at all, because a blob that short has none to measure.

    That definition matters more on this data than it did on Cao's. Measuring
    "round" off the ellipse major axis instead, as this function used to,
    calls 23-35% of the objects round; Cao's skeleton test calls **85%** of
    them round (AUDIT §19.4). The CM z-disks are 6-8 px long by 3.5 px thick
    and the bandpass annulus removes everything coarser than the sarcomere
    spacing, so what survives is very nearly isotropic. The ellipse
    orientation of such a blob is noise, and feeding it to the +/-30 deg
    parallelism rule and the crowded-region perpendicularity rule rejects real
    connections. Flagging them round is what lets `trace` skip those rules
    instead of obeying a number that means nothing.

    Angles are in degrees mod 180, measured from the column (x) axis, i.e.
    ``atan2(dy, dx)`` -- the same convention `trace` uses for the direction of
    a connection, so the two are directly comparable.

    ``min_area_um2`` / ``max_area_um2`` / ``max_len_um`` are shape gates, and
    they default to **off**. They were measured (AUDIT §20.9) and they do not
    earn their place: for the same reason the objects are round, they are also
    all much the same size, so a gate at 0.20 um^2 costs 13% of the objects and
    19% of the links and changes the collagen negative control not at all. The
    filter that does discriminate is `trace`'s reciprocal-support test, which
    is about context rather than shape. The knobs are here to be swept, not
    because a value for them is recommended.
    """
    lab = zline_labels(zl, px_um, intensity, split_area_um2, split_gap_um)
    lo = max(min_area_um2 / px_um ** 2, 3)
    hi = np.inf if max_area_um2 is None else max_area_um2 / px_um ** 2
    max_px = np.inf if max_len_um is None else max_len_um / px_um
    round_px = round_um / px_um
    objs = []
    for p in measure.regionprops(lab):
        if not (lo <= p.area <= hi) or p.axis_major_length > max_px:
            continue
        cy, cx = p.centroid
        skel = morphology.skeletonize(p.image)
        n_skel = int(skel.sum())
        ang, rnd = np.nan, True
        if n_skel >= round_px:
            ys, xs = np.nonzero(skel)
            pts = np.column_stack([ys - ys.mean(), xs - xs.mean()]).astype(float)
            u = np.linalg.svd(pts, full_matrices=False)[2][0]
            ang = float(np.degrees(np.arctan2(u[0], u[1])) % 180.0)
            rnd = False
        objs.append(dict(
            y=float(cy), x=float(cx), area=int(p.area), skel=n_skel,
            ang=ang, major=float(p.axis_major_length), round=rnd))
    return objs, lab


# --------------------------------------------------------------------------
# Stage 2 -- myofibril tracing
# --------------------------------------------------------------------------

def axis_diff(a, b):
    """Smallest difference between two axial (mod 180) angles, in degrees.

    Module-level and public because `myofibril.py` needs exactly this
    comparison and there must be **one** angle convention in the codebase --
    ``atan2(dy, dx)`` mod 180. Mixing it with `regionprops`' row-axis
    convention silently inverted the perpendicularity rule once already
    (AUDIT §20.2), and a second copy of the arithmetic is a second chance to
    do it again.
    """
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


#: The name this was called before it was lifted out of `trace`'s scope.
#: Kept so nothing that imported the private name breaks.
_axis_diff = axis_diff


def chain_step(a, nbr, P, default):
    """The median link length of the chain ``a`` belongs to, in pixels.

    Walks out from ``a`` along both of its arms and takes the median of the
    link lengths it crosses. ``nbr`` is the adjacency list and ``P`` the
    (n, 2) array of centroids; ``default`` is returned for an object with no
    links at all -- `trace` passes the nominal sarcomere spacing there.

    Lifted out of `trace` unchanged so `myofibril.py` can measure a chain's
    own spacing the same way. **A chain's own median spacing is the quantity
    that lets growth predict where the next z-disk should be without reading
    it off the distance gate**, which is what AUDIT §19.5 measured as
    circular.
    """
    ds, seen = [], {a}
    for first in list(nbr[a]):
        prev, cur = a, first
        while True:
            ds.append(float(np.hypot(*(P[prev] - P[cur]))))
            seen.add(cur)
            nxt = [k for k in nbr[cur] if k != prev and k not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
    return float(np.median(ds)) if ds else float(default)


def trace(objs, px_um=0.18, d_lo_um=1.2, d_hi_um=2.6, max_ang_diff=30.0,
          min_bend=135.0, perp_lo=45.0, crowd_thresh=7,
          sl_um=DEFAULT_SL_UM, shape=None, dir_map=None,
          dir_stride=STRIDE_PX, dir_off=PATCH_PX / 2.0, dir_tol=DIR_TOL_DEG,
          dir_lock=None,
          endpoint_um=ENDPOINT_UM, endpoint_bend=ENDPOINT_BEND,
          reciprocal=True, recip_tol=RECIP_TOL_DEG, dir_yields=True,
          dir_cover=True,
          bridge_k=BRIDGE_K, bridge_frac=BRIDGE_FRAC,
          bridge_bend=BRIDGE_BEND, record=None):
    """Connect z-lines into myofibrils by Cao's rules (their Fig. 4g).

    The flowchart, step by step: each z-line takes at most two partners (7);
    a partner must lie inside the distance gate (8); unless either object is
    round (9) the two orientations must agree within ``max_ang_diff`` (10);
    the resulting chain must bend by more than ``min_bend`` at both ends (11);
    and in a crowded region (12) -- found as Cao does, by convolving the
    centroid mask with a disk of 1.5 sarcomere lengths -- the connection must
    also run across the z-lines rather than along them (13). Where several
    partners survive, the crowded branch takes the most perpendicular (19) and
    the uncrowded branch the straightest (17). A final pass joins chain
    endpoints within ``endpoint_um`` when both resulting angles clear
    ``endpoint_bend`` and sum to less than 360 (Cao's Fig. 4f); it was missing
    from this implementation entirely.

    **``dir_map`` is this implementation's one departure from the paper, and
    it is what makes the tracing work here.** Cao's rules 3, 5 and 13 all lean
    on knowing which way a z-line points, and on this data 85% of the objects
    are round (see `zline_objects`), so those rules almost never fire and the
    tracer ends up connecting nearest neighbours in whatever direction they
    happen to lie. Passing the local spectral fibril direction from
    `fibril_direction` restores the constraint from a measurement the data
    does support: a link must run within ``dir_tol`` of it, and among the
    survivors the closest to it wins. Over 8 CM images, regressing the median
    chain length on the midpoint of the distance gate gives a slope of 0.59
    without the direction map and 0.38 with it, against a spectral length of
    1.843 um on the same images that does not move at all.

    That is an improvement, not an escape: 0.38 is still not zero, so §19.5
    stands and the chain length is still **not** a measurement of sarcomere
    length. Quote `patch_maps`. The chain identifies myofibrils.

    **The reciprocal-support test** (``reciprocal``) is the second departure,
    and it is the one that filters. Cao asks a one-sided question -- does this
    z-line point at that one -- and on round objects it cannot be asked at all.
    Asking it from both ends instead, and answering it from the neighbourhood
    when the object itself cannot: a link i-j is kept only if there is evidence
    of a fibril axis through i towards j *and* through j towards i. The
    evidence at an end is any one of

    * the object's own orientation, when it has one -- the link must cross the
      z-line rather than run along it (Cao's assumption 5, which their
      flowchart only checks inside crowded regions);
    * the chain it is already part of, continuing straight through it;
    * failing both, **another z-disk on the opposite side**, collinear within
      ``recip_tol``. A seed link therefore needs a run of four collinear disks,
      and the chain grows out from there.

    Relaxing this so that a chain-anchored end excuses its partner from the
    test was tried and rejected: it lengthened nothing and made the links
    measurably worse (§20.11).

    So an isolated pair of blobs that happen to sit a sarcomere apart is not a
    myofibril and is dropped, while a genuine run survives whole. Measured over
    8 CM images: links 4713 -> 3178, chains 2461 -> 950, **median chain length
    2 -> 4 z-lines**. On the collagen negative control it takes links from 31
    to 3, a five-fold gain in specificity over the actinin channel, which no
    shape-based gate came close to (AUDIT §20.9).

    **``dir_yields`` is what keeps a crossing from cutting a myofibril in two.**
    ``dir_map`` is single-valued at 64-px patch resolution, so where two
    myofibrils cross, the patch spectrum names whichever one dominates and the
    other one's links are refused as ``'direction'`` -- the chain simply ends
    at the crossing. Measured over 8 CM images, that was **9% of all chain
    ends**: a link that continued its chain straight (bend > 135 deg) and was
    still vetoed, and in 59% of those the *chain's own axis* already departed
    from the same ``dir_map`` value by more than ``dir_tol``, a third of them
    by more than 60 deg. The map was not describing that fibril at all.

    So the map only gets to veto a link at an end whose chain it actually
    describes: if the existing arm at either end departs from that same local
    fibril angle by more than ``dir_tol``, the map is following a different
    structure through that patch and is overruled. This is the evidence
    `support` already trusts -- a chain continuing straight through an object
    -- given the same standing against the spectrum that it has against a
    round object's missing orientation. Where ``dir_map`` *does* describe the
    chain, a departing link is still refused, so the constraint is not
    loosened where it means anything.

    Over those 8 images: links 2276 -> 2382, chains 601 -> **584** (they merge
    rather than multiply), median chain length 4 -> **5**, p90 8 -> 9, and the
    z-disks sitting in chains of 8 or longer 0.123 -> **0.155**. The endpoints
    killed by ``'direction'`` on a straight continuation fall 9.0% -> 4.7%.
    It costs nothing that matters: the collagen negative control stays at 2
    links either way, and the §19.5 gate slope is 0.55 -> 0.54. Set
    ``dir_yields=False`` for the previous behaviour.

    **``dir_cover`` reads that map over the window it measured.**
    `fibril_direction` strides by half a patch, so a point lies inside up to
    four 64-px windows; the lookup used to consult the single nearest patch
    *centre*, a median 2.31 um from a link -- further than a sarcomere -- and
    not necessarily a patch covering it at all. 16.1% of all ``'direction'``
    refusals had a covering patch that agreed within the existing ``dir_tol``.
    It is **rescue-only**: where the nearest centre is NaN the map still says
    nothing and Cao's rules apply unchanged. Letting covering patches also
    extend the map's reach was tried and rejected -- 144 links and 52 chains
    for nothing any control could see (AUDIT §20.15).

    **Do not reach for ``dir_tol`` instead.** Widening it was measured against
    clover, the control §19.9 says is *not* cleanly rejected: 30 deg -> 60 deg
    moves clover 205 -> 208 links and the actinin/clover ratio not at all, so
    it lets nothing measurable in -- but it buys only 3% more links. The
    direction gate is neither what discriminates here (the reciprocal test is)
    nor what limits chain length. Nor should it be scaled by confidence: the
    patches that veto are *more* coherent than those that pass (0.78 against
    0.55) and equally prominent, so trust-weighting would loosen the gate
    exactly where it is most trustworthy.

    Parameters
    ----------
    dir_map : ndarray or None
        ``ang`` from `fibril_direction`, NaN where no period clears the 1/f
        null. Sampled at ``dir_stride`` with the patch centre at ``dir_off``.
        Where it is NaN the paper's own rules are used unchanged.
    record : dict or None
        Left ``None`` -- the default -- this function behaves exactly as it did
        before the parameter existed. Pass a dict and every candidate pair that
        is *refused* lands in it as ``{(i, j): rule}`` with ``i < j``, the rule
        being one of ``'degree'``, ``'cycle'``, ``'orientation'``, ``'bend'``,
        ``'direction'``, ``'reciprocal'``, ``'perpendicular'`` or
        ``'contended'`` -- the last meaning the pair cleared every rule and
        still lost to a better partner, which §20.11 measured at 28% of chain
        ends and which would otherwise be invisible.

        The entry is **overwritten on every sweep and deleted if the pair is
        later linked**, so what survives is the reason each pair failed *in the
        end* -- which is the question worth asking, and keeps the dict bounded
        by the number of distinct candidate pairs (2531 on a representative CM
        image, against 1696 objects). Recording is a dict write per refusal and
        does not measurably change the runtime.

        Note that ``'distance'`` is **not** among the rules. A pair outside the
        gate never becomes a candidate at all, so it is not refused by a rule;
        §20.11 measured that population separately and found it to be the
        largest one, which is what gap bridging addresses.

    **Gap bridging** closes the commonest break. A single missed z-disk cuts a
    myofibril in two, and 36% of chain ends have a straight-ahead z-disk just
    beyond the distance gate (§20.11). Cao's endpoint pass cannot reach it --
    at these defaults its 2.5 um is *inside* the 2.6 um gate. So a second
    joining pass spans up to ``bridge_k`` local spacings, but only where the
    gap is within ``bridge_frac`` of a whole multiple of **the chain's own
    median link length**: it has to look like whole missing z-disks rather than
    merely like something in the neighbourhood. A bridged link is part of the
    chain's topology and is **excluded from the returned sarcomeres**, because
    it spans a gap of unknown content and is not a measured sarcomere.

    It is worth about a quarter more of the traced z-disks sitting in chains of
    8 or longer (0.19 -> 0.25), at no cost to the collagen negative control, to
    the gate-slope, or to how well the links follow the spectral fibril
    direction.

    Returns
    -------
    (chains, sarcomeres, bridges) : list of list of int,
                                    list of (int, int, float),
                                    list of (int, int)
        Chains are ordered object indices; each sarcomere is a pair of indices
        and the distance between them in microns; bridges are the index pairs
        that span a gap and are therefore absent from the sarcomeres.
    """
    n = len(objs)
    if n < 2:
        return [], [], []

    from scipy.spatial import cKDTree

    P = np.array([[o['y'], o['x']] for o in objs], dtype=float)
    A = np.array([o['ang'] for o in objs], dtype=float)
    is_round = np.array([o['round'] for o in objs], dtype=bool)
    d_lo, d_hi = d_lo_um / px_um, d_hi_um / px_um

    crowded = np.zeros(n, bool)
    if shape is not None:
        cm = np.zeros(shape, np.float32)
        for yy, xx in P:
            cm[int(round(yy)), int(round(xx))] += 1
        rad = int(1.5 * sl_um / px_um)
        gy, gx = np.ogrid[-rad:rad + 1, -rad:rad + 1]
        disk = (gy ** 2 + gx ** 2 <= rad ** 2).astype(np.float32)
        dens = ndi.convolve(cm, disk, mode='constant')
        crowded = np.array([dens[int(round(y)), int(round(x))] > crowd_thresh
                            for y, x in P])

    patch_px = 2.0 * dir_off
    if dir_lock is not None:
        dir_lock = np.asarray(dir_lock, bool)
        if dir_map is None or dir_lock.shape != np.shape(dir_map):
            raise ValueError(
                "dir_lock needs the dir_map it was merged into: pass "
                "dir_hints.merge(dir_map, ang, lock)'s two outputs together")

    def locked_dirs(y, x):
        """Every hand-drawn angle governing this point (`dir_lock`).

        Covering patches count, not just the centred one -- that is the
        §20.15 departure, and it is what lets a stroke reach the ground the
        spectrum had no opinion about.
        """
        if dir_lock is None:
            return []
        out = []
        i0 = max(0, int(np.ceil((y - patch_px) / dir_stride)))
        j0 = max(0, int(np.ceil((x - patch_px) / dir_stride)))
        for i in range(i0, min(dir_lock.shape[0], int(y // dir_stride) + 1)):
            for j in range(j0, min(dir_lock.shape[1],
                                   int(x // dir_stride) + 1)):
                if dir_lock[i, j]:
                    a = float(dir_map[i, j])
                    if np.isfinite(a):
                        out.append(a)
        return out

    def local_dirs(y, x):
        """Every spectral fibril direction measured *over* an image point.

        `fibril_direction` measures one angle per patch, and that angle
        describes the whole ``patch_px`` window, not its centre pixel. At the
        default stride the windows overlap by half, so a point lies inside up
        to four of them. Consulting only the nearest centre -- which is a
        median 2.3 um away from a link, further than a sarcomere -- discards
        the other three and was refusing 16% of the links it refused on the
        word of a patch that does not cover them (AUDIT §20.15).
        """
        if dir_map is None:
            return []
        out = []
        i0 = max(0, int(np.ceil((y - patch_px) / dir_stride)))
        j0 = max(0, int(np.ceil((x - patch_px) / dir_stride)))
        for i in range(i0, min(dir_map.shape[0], int(y // dir_stride) + 1)):
            for j in range(j0, min(dir_map.shape[1], int(x // dir_stride) + 1)):
                a = float(dir_map[i, j])
                if np.isfinite(a):
                    out.append(a)
        return out

    def local_dir(y, x):
        """The single nearest-centre direction -- `dir_cover=False`'s lookup."""
        if dir_map is None:
            return np.nan
        i = int(round((y - dir_off) / dir_stride))
        j = int(round((x - dir_off) / dir_stride))
        if 0 <= i < dir_map.shape[0] and 0 <= j < dir_map.shape[1]:
            return float(dir_map[i, j])
        return np.nan

    def dir_offset(y, x, conn):
        """Smallest departure of a link from any direction measured over it.

        Returns ``(offset, fibril, locked)``; the first two are NaN where no
        patch names a direction there, and ``locked`` says the answer came
        from a hand-drawn hint rather than from the spectrum. The minimum,
        not the mean: two overlapping patches that disagree are two
        structures, and a link only has to follow one.
        """
        drawn = locked_dirs(y, x)
        if drawn:
            # A stroke is consulted first and alone: the spectral angles of
            # unlocked neighbours do not get to dilute it.
            offs = [_axis_diff(conn, a) for a in drawn]
            k = int(np.argmin(offs))
            return offs[k], drawn[k], True
        near_a = local_dir(y, x)
        if not np.isfinite(near_a):
            # No patch is centred here, so the map says nothing and Cao's own
            # rules apply -- exactly as before. Covering patches are allowed to
            # *overrule* a veto, never to extend the map's reach into ground it
            # had no opinion about: extending it costs 144 links and 52 chains
            # for nothing the negative control can see (AUDIT §20.15). A
            # hand-drawn hint is the one exception, handled above.
            return np.nan, np.nan, False
        angs = local_dirs(y, x) if dir_cover else []
        if near_a not in angs:
            angs = angs + [near_a]
        offs = [_axis_diff(conn, a) for a in angs]
        k = int(np.argmin(offs))
        return offs[k], angs[k], False

    tree = cKDTree(P)
    near = {i: [j for j in tree.query_ball_point(P[i], d_hi)
                if j != i and np.hypot(*(P[i] - P[j])) >= d_lo]
            for i in range(n)}
    # Signed bearings, in [0, 360). The reciprocal test needs to tell "on the
    # far side of me" from "on the same side", which mod 180 cannot.
    bearing = {}
    for i in range(n):
        for j in near[i]:
            v = P[j] - P[i]
            bearing[(i, j)] = float(np.degrees(np.arctan2(v[0], v[1])) % 360.0)

    deg = np.zeros(n, int)
    nbr = [[] for _ in range(n)]
    comp = list(range(n))
    bridges = set()

    def find(a):
        while comp[a] != a:
            comp[a] = comp[comp[a]]
            a = comp[a]
        return a

    def bend_at(k, new):
        """Smallest angle at ``k`` between an existing arm and the new one."""
        best = 180.0
        for o in nbr[k]:
            v1, v2 = P[o] - P[k], P[new] - P[k]
            cosang = float(np.dot(v1, v2) /
                           (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
            best = min(best, float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))))
        return best

    def arm_axis(a, b):
        """Axis of the straightest existing chain arm at ``a``, or NaN.

        Only an arm that ``a-b`` genuinely continues counts, so the same
        ``min_bend`` the chain itself was built with is required.
        """
        best, ax = min_bend, np.nan
        for o in nbr[a]:
            v1, v2 = P[o] - P[a], P[b] - P[a]
            cosang = float(np.dot(v1, v2) /
                           (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
            bend = float(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
            if bend > best:
                best = bend
                ax = float(np.degrees(np.arctan2(*(P[a] - P[o]))) % 180.0)
        return ax

    def disowned(a, b, fibril):
        """Does the chain already at ``a`` show that ``fibril`` is not its own?"""
        ax = arm_axis(a, b)
        return np.isfinite(ax) and _axis_diff(ax, fibril) > dir_tol

    def support(a, b):
        """Is there evidence at ``a`` of a fibril axis running towards ``b``?"""
        u = bearing[(a, b)]
        if not is_round[a]:
            return _axis_diff(u % 180.0, A[a]) >= perp_lo
        if nbr[a] and bend_at(a, b) > min_bend:
            return True
        back = (u + 180.0) % 360.0
        for k in near[a]:
            if k == b:
                continue
            d = abs(bearing[(a, k)] - back) % 360.0
            if min(d, 360.0 - d) <= recip_tol:
                return True
        return False

    def rej(i, j, why):
        """Note why this pair was refused. A no-op unless `record` was passed.

        A pair that is *already linked* is skipped. The sweep repeats until
        nothing more connects, and on every pass after the one that joined
        them a linked pair trips ``find(i) == find(j)`` -- they are in the same
        component because they are joined -- and often ``deg[j] >= 2`` too. So
        without this guard the two commonest "refusals" are overwhelmingly
        links that were in fact made, which is exactly backwards.
        """
        if record is not None and j not in nbr[i]:
            record[(i, j) if i < j else (j, i)] = why

    def link(i, j):
        nbr[i].append(j); nbr[j].append(i)
        deg[i] += 1; deg[j] += 1
        comp[find(i)] = find(j)
        if record is not None:
            # An earlier sweep may have refused this pair; it is linked now, so
            # the refusal is stale and must not be reported.
            record.pop((i, j) if i < j else (j, i), None)

    # Cao iterates z-line by z-line and picks the best partner for each, rather
    # than sorting every candidate pair once and taking them greedily. Largest
    # objects go first -- they are the ones whose orientation is real -- and
    # the sweep repeats until nothing more connects (flowchart step 4's loop).
    order = np.argsort([-o['area'] for o in objs])
    changed = True
    while changed:
        changed = False
        for i in order:
            if deg[i] >= 2:                                     # step 7
                continue
            best = None
            passed = []
            for j in near[i]:                                   # steps 5, 6, 8
                if deg[j] >= 2 or find(i) == find(j):
                    rej(i, j, 'cycle' if deg[j] < 2 else 'degree')
                    continue
                if not (is_round[i] or is_round[j]) and \
                        _axis_diff(A[i], A[j]) > max_ang_diff:  # steps 9, 10
                    rej(i, j, 'orientation')
                    continue
                bend = min(bend_at(i, j), bend_at(j, i))        # step 11
                if bend <= min_bend:
                    rej(i, j, 'bend')
                    continue
                v = P[j] - P[i]
                conn = float(np.degrees(np.arctan2(v[0], v[1])) % 180.0)
                off, fibril, locked = dir_offset(*((P[i] + P[j]) / 2.0), conn)
                if np.isfinite(off) and off > dir_tol and not (
                        dir_yields and not locked and
                        (disowned(i, j, fibril) or
                         disowned(j, i, fibril))):
                    rej(i, j, 'direction')
                    continue
                if reciprocal and not (support(i, j) and support(j, i)):
                    rej(i, j, 'reciprocal')
                    continue
                perp = [_axis_diff(conn, A[k]) for k in (i, j)
                        if not is_round[k]]
                if (crowded[i] or crowded[j]) and perp and \
                        min(perp) < perp_lo:                    # steps 12, 13
                    rej(i, j, 'perpendicular')
                    continue
                if np.isfinite(off):
                    key = (2, -off)                 # closest to the spectrum
                elif crowded[i] or crowded[j]:
                    key = (1, np.mean(perp) if perp else 90.0)  # step 19
                else:
                    key = (0, bend)                             # step 17
                if record is not None:
                    passed.append(j)
                if best is None or key > best[0]:
                    best = (key, j)
            if best is not None:
                link(i, best[1])
                changed = True
            # A candidate that cleared every rule and still lost is refused by
            # contention, not by a rule -- §20.11 found that population to be
            # 28% of chain ends, so it must not be silently absent.
            for j in passed:
                if best is None or j != best[1]:
                    rej(i, j, 'contended')

    def joining_pass(radius, bend_min, is_bridge, lo=0.0):
        pairs = []
        for i in range(n):
            if deg[i] > 1:
                continue
            for j in tree.query_ball_point(P[i], radius):
                if j <= i or deg[j] > 1:
                    continue
                d = float(np.hypot(*(P[i] - P[j])))
                if d >= lo:
                    pairs.append((d, i, j))
        for d, i, j in sorted(pairs):
            if deg[i] >= 2 or deg[j] >= 2 or find(i) == find(j):
                continue
            a1 = bend_at(i, j) if nbr[i] else 180.0
            a2 = bend_at(j, i) if nbr[j] else 180.0
            if a1 <= bend_min or a2 <= bend_min or a1 + a2 >= 360.0:
                continue
            if is_bridge:
                if not (nbr[i] or nbr[j]):
                    continue          # a bridge has to extend a real chain
                step = chain_step(i if nbr[i] else j, nbr, P,
                                  sl_um / px_um)
                k = int(round(d / step))
                if not (2 <= k <= bridge_k) or abs(d - k * step) > bridge_frac * step:
                    continue           # the gap must be whole missing z-disks
            v = P[j] - P[i]
            conn = float(np.degrees(np.arctan2(v[0], v[1])) % 180.0)
            off, fibril, locked = dir_offset(*((P[i] + P[j]) / 2.0), conn)
            if np.isfinite(off) and off > dir_tol and \
                    not (dir_yields and not locked and
                         (disowned(i, j, fibril) or
                          disowned(j, i, fibril))):
                continue
            link(i, j)
            if is_bridge:
                bridges.add((min(i, j), max(i, j)))

    # Endpoint connection -- Cao's Fig. 4f, applied after the rules above.
    joining_pass(endpoint_um / px_um, endpoint_bend, False)
    if bridge_k >= 2:
        joining_pass((bridge_k + bridge_frac) * sl_um / px_um, bridge_bend,
                     True, lo=d_hi * 1.02)

    seen, chains = set(), []
    for s in range(n):
        if deg[s] != 1 or s in seen:
            continue
        path, prev, cur = [s], None, s
        seen.add(s)
        while True:
            nxt = [k for k in nbr[cur] if k != prev]
            if not nxt or nxt[0] in seen:
                break
            prev, cur = cur, nxt[0]
            path.append(cur); seen.add(cur)
        if len(path) > 1:
            chains.append(path)

    sarc = [(a, b, float(np.hypot(*(P[a] - P[b]))) * px_um)
            for ch in chains for a, b in zip(ch[:-1], ch[1:])
            if (min(a, b), max(a, b)) not in bridges]
    return chains, sarc, sorted(bridges)


def detect(img, mask=None, px_um=0.18, sl_lo=1.2, sl_hi=2.6,
           thresh_abs=DEFAULT_THRESHOLD, thresh_pct=None, use_direction=True,
           split=True, object_kw=None, record_rejections=False,
           kind='annulus', sigmas_um=RIDGE_SIGMAS_UM, **trace_kw):
    """Both stages in one call. Returns a dict of every intermediate.

    ``use_direction`` computes the spectral fibril-direction map and hands it
    to `trace`; ``split`` gives `zline_labels` the raw channel so it can
    separate merged z-disks. Both are on by default; see those functions for
    why. Setting both False, with ``reciprocal=False``, gets the paper's
    method unaided, which is what §19's diagnostics ran.

    ``traced`` in the result marks which objects a myofibril actually claimed
    -- the ones the reciprocal test found context for. The rest are the
    "cannot clearly be a z-disk" residue and are worth looking at as such.

    ``record_rejections`` puts `trace`'s refusals in ``rejected`` as
    ``{(i, j): rule}``, which is what lets the Sarcomere tab draw the links a
    rule threw away next to the ones it kept. It is off here and ``None`` in
    the result unless asked for, so nothing that does not want it pays for it.
    """
    object_kw = dict(object_kw or {})
    bp, resp_ang, radii = stage1(img, px_um, sl_lo, sl_hi, kind, sigmas_um)
    zl = _threshold(bp, mask, px_um, thresh_abs, thresh_pct, 0.05)
    objs, labels = zline_objects(zl, px_um, intensity=(img if split else None),
                                 **object_kw)
    dir_map = dir_prom = None
    if use_direction and 'dir_map' not in trace_kw:
        dir_map, dir_prom = fibril_direction(img, px_um)
        trace_kw['dir_map'] = dir_map
    rejected = {} if record_rejections else None
    chains, sarc, bridges = trace(objs, px_um, shape=img.shape,
                                  record=rejected, **trace_kw)
    in_chain = {k for c in chains for k in c}
    return dict(zl=zl, bp=bp, radii=radii, labels=labels, opened=labels > 0,
                objs=objs, chains=chains, sarc=sarc, bridges=bridges,
                dir_map=dir_map, dir_prom=dir_prom, rejected=rejected,
                resp_ang=resp_ang, kind=kind,
                traced=np.array([i in in_chain for i in range(len(objs))], bool))


# --------------------------------------------------------------------------
# The spectral instrument -- parameter-free, and the one to quote
# --------------------------------------------------------------------------

def dominant_period(patch, px_um, pad=4, lo_um=1.0, hi_um=3.0,
                    fit_lo_um=0.6, fit_hi_um=8.0):
    """Local sarcomere length as the excess over a power-law background.

    The radial power spectrum of a patch is dominated by 1/f, so a plain peak
    search returns the edge of whatever band it is given. Fitting
    ``log P = a log k + b`` outside the sarcomere band and taking the largest
    ``P / P_fit`` inside it removes that, and the radial average discards
    orientation -- so this needs no alignment, no ROI rotation and no
    orientation correction (AUDIT §19.3).

    Returns ``(lambda_um, prominence)``; prominence of 1.0 means no excess at
    all, and `PROM_MIN` is the threshold calibrated against a 1/f null.
    """
    n0 = patch.shape[0]
    a = np.asarray(patch, dtype=float)
    if not np.isfinite(a).all() or a.std() == 0:
        return np.nan, np.nan
    a = a - a.mean()
    win = np.outer(np.hanning(n0), np.hanning(n0))

    n = n0 * pad
    buf = np.zeros((n, n))
    o = (n - n0) // 2
    buf[o:o + n0, o:o + n0] = a * win
    spec = np.fft.fftshift(np.fft.fft2(buf))
    P = spec.real ** 2 + spec.imag ** 2

    c = n // 2
    y, x = np.ogrid[:n, :n]
    ri = np.sqrt((y - c) ** 2 + (x - c) ** 2).astype(int)
    tot = np.bincount(ri.ravel(), weights=P.ravel())
    cnt = np.bincount(ri.ravel())
    k = np.arange(len(tot))[cnt > 0]
    Pr = tot[cnt > 0] / cnt[cnt > 0]

    lam = np.where(k > 0, n * px_um / np.maximum(k, 1e-9), np.inf)
    fit = (lam >= fit_lo_um) & (lam <= fit_hi_um) & (Pr > 0)
    band = (lam >= lo_um) & (lam <= hi_um)
    base = fit & ~band
    if base.sum() < 8 or band.sum() < 3:
        return np.nan, np.nan
    coef = np.polyfit(np.log(k[base]), np.log(Pr[base]), 1)
    ratio = Pr[band] / np.exp(np.polyval(coef, np.log(k[band])))
    i = int(np.argmax(ratio))
    return float(lam[band][i]), float(ratio[i])


def patch_maps(img, mask, px_um, patch=PATCH_PX, stride=STRIDE_PX,
               min_cover=0.8, prom_min=PROM_MIN):
    """`dominant_period` over a strided grid.

    Returns ``(lambda_map, prominence_map)`` on the grid, with the wavelength
    NaN wherever the prominence fails ``prom_min``. Multiply grid indices by
    ``stride`` and offset by ``patch / 2`` to place them in image coordinates.
    """
    h = (img.shape[0] - patch) // stride + 1
    w = (img.shape[1] - patch) // stride + 1
    lam = np.full((h, w), np.nan, np.float32)
    prom = np.full((h, w), np.nan, np.float32)
    sel = mask.astype(bool) if mask is not None else np.ones(img.shape, bool)
    for i in range(h):
        for j in range(w):
            r, c = i * stride, j * stride
            if sel[r:r + patch, c:c + patch].mean() < min_cover:
                continue
            lam[i, j], prom[i, j] = dominant_period(
                img[r:r + patch, c:c + patch], px_um)
    return np.where(prom >= prom_min, lam, np.nan), prom


def fibril_direction(img, px_um, patch=PATCH_PX, stride=STRIDE_PX,
                     lo_um=1.4, hi_um=2.4, pad=2, prom_min=DIR_PROM_MIN,
                     fit_lo_um=0.6, fit_hi_um=8.0,
                     resp_ang=None, resp=None, tie_far_deg=TIE_FAR_DEG,
                     tie_ratio=TIE_RATIO):
    """Local myofibril direction, from the same spectrum `dominant_period` uses.

    A striation's wave vector points **along** the fibril, so the angle of the
    strongest in-band Fourier component of a patch is the direction a
    sarcomere-to-sarcomere link should take. It is measured the same way
    `dominant_period` measures the period -- as the largest excess over a
    fitted ``log P = a log k + b`` background. Keeping the argmax in 2-D rather
    than averaging radially makes the statistic much larger under noise, so it
    is gated by its **own** 1/f null, `DIR_PROM_MIN`, not by `PROM_MIN`. Below
    it the angle is NaN and `trace` falls back to Cao's rules.

    Angles are degrees mod 180 from the column (x) axis, matching
    `zline_objects` and `trace`.

    **The bare argmax cannot tell a striation from a competing in-band
    periodicity** (AUDIT §21.8). Where three or four myofibrils run in
    parallel, the *lateral* spacing between them also lands in the 1.4-2.4 um
    band, so the patch spectrum carries two peaks tens of degrees apart -- the
    striation along the fibrils and the packing across them -- and this
    function used to return whichever was larger with no indication that the
    question had even been close. Measured on a CM image: of 115 in-cell
    patches carrying two in-band peaks at least 45 deg apart, **18% had the
    two within 15% of each other**, so a few percent of prominence was
    deciding a 45-90 deg question. That is what draws a chain across a bundle
    of parallel myofibrils instead of along one, and worse, it makes `trace`'s
    ``direction`` rule *endorse* that chain.

    Passing ``resp_ang`` and ``resp`` from `ridge_response` breaks the tie
    with an **independent** estimator. The z-disks are elongated across the
    fibril, so the fibril axis is the local ridge angle plus 90 deg; a Hessian
    eigenvector per pixel is a different measurement from a patch spectrum, so
    using one to choose between two peaks of the other is not circular. On
    those 115 patches it sits a median **14.6 deg** from the argmax and
    **56.8 deg** from the far peak -- it agrees with the spectrum 77% of the
    time and overrules it in the 23% where the spectrum was contested. Note
    that this is a far stronger use of ``resp_ang`` than scoring a whole chain
    by it, which §21.5 measured at AUC 0.669 and rejected: choosing between
    two stated hypotheses 45 deg apart is a much easier question than
    classifying a chain outright.

    Left at ``None`` -- the default -- **this function is unchanged**, so
    nothing §19 or §20 measured moves.

    Parameters
    ----------
    resp_ang, resp : ndarray or None
        Per-pixel ridge angle and response from `ridge_response`, on the same
        grid as ``img``. Both or neither.
    tie_far_deg : float
        How far from the argmax a competing peak must lie to count as a rival
        rather than as the same lobe.
    tie_ratio : float
        The argmax keeps the patch unless a rival's prominence is at least
        ``1 / tie_ratio`` of it. Above that the patch is contested and
        ``resp_ang`` chooses.

    Returns
    -------
    (ang, prom) : ndarray, ndarray
        Both on the strided grid, ``ang`` NaN where ``prom < prom_min``.
        Multiply grid indices by ``stride`` and offset by ``patch / 2`` to
        place them in image coordinates.
    """
    h = (img.shape[0] - patch) // stride + 1
    w = (img.shape[1] - patch) // stride + 1
    ang = np.full((h, w), np.nan, np.float32)
    prom = np.full((h, w), np.nan, np.float32)
    if h < 1 or w < 1:
        return ang, prom

    n = patch * pad
    c = n // 2
    yy, xx = np.mgrid[:n, :n]
    dy, dx = (yy - c).astype(float), (xx - c).astype(float)
    r = np.sqrt(dy ** 2 + dx ** 2)
    ri = np.maximum(r.astype(int), 1)
    lam = np.where(r > 0, n * px_um / np.maximum(r, 1e-9), np.inf)
    band = (lam >= lo_um) & (lam <= hi_um)
    base = (lam >= fit_lo_um) & (lam <= fit_hi_um) & ~band
    if band.sum() < 3 or base.sum() < 8:
        return ang, prom
    theta = np.degrees(np.arctan2(dy, dx)) % 180.0
    win = np.outer(np.hanning(patch), np.hanning(patch))
    o = (n - patch) // 2

    k_base, th_band, k_band = ri[base], theta[band], ri[band]
    for i in range(h):
        for j in range(w):
            a = np.asarray(img[i * stride:i * stride + patch,
                               j * stride:j * stride + patch], dtype=float)
            if not np.isfinite(a).all() or a.std() == 0:
                continue
            buf = np.zeros((n, n))
            buf[o:o + patch, o:o + patch] = (a - a.mean()) * win
            spec = np.fft.fftshift(np.fft.fft2(buf))
            P = spec.real ** 2 + spec.imag ** 2
            pb = P[base]
            ok = pb > 0
            if ok.sum() < 8:
                continue
            coef = np.polyfit(np.log(k_base[ok]), np.log(pb[ok]), 1)
            ratio = P[band] / np.maximum(
                np.exp(np.polyval(coef, np.log(k_band))), 1e-30)
            m = int(np.argmax(ratio))
            if resp_ang is not None and resp is not None:
                m = _break_tie(ratio, th_band, m, resp_ang, resp,
                               i * stride, j * stride, patch,
                               tie_far_deg, tie_ratio)
            prom[i, j] = float(ratio[m])
            ang[i, j] = float(th_band[m])
    return np.where(prom >= prom_min, ang, np.nan), prom


def _ridge_axis(resp_ang, resp, r0, c0, patch, keep_pct=90.0):
    """Response-weighted mean z-disk orientation over one patch, or None.

    A circular mean at double angle, because these are axial (mod 180)
    quantities -- averaging 179 and 1 the naive way gives 90, which is the
    one answer that is certainly wrong. Weighted by the ridge response and
    restricted to the strongest pixels, so background orientation, which is
    isotropic noise, does not dilute the estimate.
    """
    a = resp_ang[r0:r0 + patch, c0:c0 + patch]
    w = resp[r0:r0 + patch, c0:c0 + patch]
    if a.size == 0:
        return None
    thr = np.percentile(w, keep_pct)
    m = np.isfinite(a) & np.isfinite(w) & (w >= thr) & (w > 0)
    if m.sum() < 20:
        return None
    t = np.radians(2.0 * a[m])
    ww = w[m]
    return float((np.degrees(np.arctan2(float((ww * np.sin(t)).sum()),
                                        float((ww * np.cos(t)).sum())))
                  / 2.0) % 180.0)


def _break_tie(ratio, th_band, m, resp_ang, resp, r0, c0, patch,
               far_deg, tie_ratio):
    """Choose between the argmax and its strongest far rival using `resp_ang`.

    Returns the index to use. The argmax is kept unless a rival at least
    ``far_deg`` away is within ``tie_ratio`` of it *and* the ridge angle
    prefers the rival -- so this can only act where the spectrum was already
    close to a coin flip, and never overrules a clear winner.
    """
    top = float(ratio[m])
    if top <= 0:
        return m
    far = np.abs(((th_band - th_band[m] + 90.0) % 180.0) - 90.0) >= far_deg
    if not far.any():
        return m
    idx = np.flatnonzero(far)
    k = idx[int(np.argmax(ratio[idx]))]
    if float(ratio[k]) * tie_ratio < top:
        return m                      # the argmax wins outright
    axis = _ridge_axis(resp_ang, resp, r0, c0, patch)
    if axis is None:
        return m
    want = (axis + 90.0) % 180.0      # the fibril runs across the z-disks
    d_m = abs(((th_band[m] - want + 90.0) % 180.0) - 90.0)
    d_k = abs(((th_band[k] - want + 90.0) % 180.0) - 90.0)
    return k if d_k < d_m else m


def structure_tensor(img, sigma_grad=1.0, sigma_int=6.0):
    """Local coherence and orientation of the intensity field.

    Provided because §19.3 used it, and with its result: **coherence does not
    predict where a sarcomere period is detectable** -- detection peaks in the
    0.20-0.25 bin and falls above 0.30. Do not gate the period estimate on it.
    """
    from scipy.ndimage import gaussian_filter
    a = np.asarray(img, dtype=float)
    gy, gx = np.gradient(gaussian_filter(a, sigma_grad))
    Jxx = gaussian_filter(gx * gx, sigma_int)
    Jyy = gaussian_filter(gy * gy, sigma_int)
    Jxy = gaussian_filter(gx * gy, sigma_int)
    tr = Jxx + Jyy
    d = np.sqrt(np.maximum((Jxx - Jyy) ** 2 + 4 * Jxy ** 2, 0))
    with np.errstate(invalid='ignore', divide='ignore'):
        coh = np.where(tr > 0, d / tr, 0.0)
    ang = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
    return coh, ang, tr
