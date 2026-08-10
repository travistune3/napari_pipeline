# -*- coding: utf-8 -*-
"""
Single-image analysis metrics for the napari pipeline.

Computes per-cell, per-adhesion, and per-image ECM statistics from the
7-channel segmented output and returns tidy DataFrames / dicts suitable
for plotting and batch comparison.

Ported and extended from analysis_pipeline.py — operates on one image
at a time.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import regionprops

from .segmentation import scale_px_linear, scale_px_area, REFERENCE_PIXEL_SIZE_UM

try:
    from skan import Skeleton, summarize
    try:
        from skan import sholl_analysis as _sholl_analysis
    except ImportError:
        _sholl_analysis = None
    _SKAN = True
except ImportError:
    _sholl_analysis = None
    _SKAN = False

try:
    from astropy.stats import RipleysKEstimator as _RipleysKEstimator
    _ASTROPY = True
except ImportError:
    _ASTROPY = False


# Channel indices in the 7-channel output (H, W, 7)
CH = {
    'ecm_raw':        0,
    'ecm_mask':       1,
    'ecm_skeleton':   2,
    'cell_raw':       3,
    'cell_labels':    4,
    'force_intensity': 5,
    'adhesion_labels': 6,   # instance-labeled adhesions (watershed-separated)
}

# Sholl radii in *reference* pixels (tuned at REFERENCE_PIXEL_SIZE_UM). Scaled
# to the dataset's actual pixel size inside measure_ecm via scale_px_linear so
# the shells cover the same physical distances regardless of camera/mag.
_SHOLL_RADII_REF = np.arange(10, 150, 20)  # 7 radii for Sholl analysis

# Number of skeleton centres sampled for the Sholl profile, drawn at random
# with a fixed seed so the result is reproducible but not corner-biased.
_SHOLL_MAX_CENTERS = 20

# Adhesions rounder than this have no meaningful major axis — the principal-axis
# fit returns an essentially uniform random angle — so alignment_angle is
# reported NaN rather than noise.  1.5 is the conventional "measurably
# elongated" cut; expose it as a parameter so it can be moved deliberately.
DEFAULT_MIN_ASPECT_FOR_ALIGNMENT = 1.5

# Fraction of an image's median gradient energy below which the local matrix
# orientation is treated as undefined (ecm_angle_deviation -> NaN). Only meant
# to exclude flat background; see the note where it is used.
_ECM_ORIENT_ENERGY_FRAC = 0.1


# -----------------------------------------------------------------------
# Physical units
# -----------------------------------------------------------------------
# Every raw measurement below is in pixels, because that is what regionprops
# and the distance transforms return.  Pixels are not comparable across
# datasets (0.18 um/px for the CM set, 0.2167 for the CF set — a 45% difference
# in area), so each pixel-valued column gets a physical-unit twin.  The twin is
# what METRIC_REGISTRY exposes; the pixel column stays so nothing silently
# changes meaning and old outputs remain readable.
#
#   <name>          px       ->  <name>_um         um
#   <name>          px^2     ->  <name>_um2        um^2
#   <name>          1/px     ->  <name>_per_um     1/um
#   <name>          1/px^2   ->  <name>_per_um2    1/um^2

def _add_physical_units(df, pixel_size_um,
                        linear=(), area=(), inv_linear=(), inv_area=()):
    """Append um-valued twins of the named pixel-valued columns, in place."""
    s = float(pixel_size_um)
    for col in linear:
        if col in df:
            df[f'{col}_um'] = df[col] * s
    for col in area:
        if col in df:
            df[f'{col}_um2'] = df[col] * s ** 2
    for col in inv_linear:
        if col in df:
            df[f'{col}_per_um'] = df[col] / s
    for col in inv_area:
        if col in df:
            df[f'{col}_per_um2'] = df[col] / s ** 2
    return df


def _extract(image_7ch):
    """Extract named channels from a (H, W, 7) array."""
    return {name: image_7ch[:, :, idx] for name, idx in CH.items()}


def _distance_maps(ch):
    """Compute distance transforms for ECM, skeleton, and cell boundaries.

    Sign convention — consistent across all three maps:
      * dist_to_skel : 0 on skeleton centerline, positive moving away.
                       (Skeleton is 1 px wide so there is no meaningful
                       interior; a plain outward EDT is sufficient.)
      * dist_to_ecm  : SIGNED.  0 on the ECM boundary, negative inside
                       an ECM fiber, positive outside.  Computed as
                       edt(outside) - edt(inside).
      * dist_to_cell : SIGNED.  0 on the cell boundary, negative inside
                       the cell body, positive outside.  Same formula.

    IMPORTANT — do not replace the signed ECM/cell transforms with a plain
    edt(mask) or edt(~mask).  edt(mask) gives 0 *outside* and positive
    *inside* (depth), which inverts the sign and breaks every downstream
    consumer.  edt(~mask) alone gives 0 on the structure but loses the
    inside/outside distinction.  The subtraction is intentional.
    """
    ecm_bin  = ch['ecm_mask'] > 0
    cell_bin = ch['cell_labels'] > 0
    skel_bin = ch['ecm_skeleton'] > 0

    dist_to_ecm  = (ndimage.distance_transform_edt(~ecm_bin)
                    - ndimage.distance_transform_edt(ecm_bin))
    dist_to_cell = (ndimage.distance_transform_edt(~cell_bin)
                    - ndimage.distance_transform_edt(cell_bin))
    dist_to_skel = (ndimage.distance_transform_edt(~skel_bin)
                    if skel_bin.any()
                    else np.full_like(ch['ecm_mask'], np.inf, dtype=float))

    return dist_to_ecm, dist_to_skel, dist_to_cell


def _build_curvature_maps(skel_obj):
    """
    Pre-compute arc-length-parameterized curvature along each skan branch.

    Returns
    -------
    branch_curvatures : dict  branch_id -> 1-D float array (endpoints trimmed)
    branch_coords_map : dict  branch_id -> ordered (N-2, 2) coordinate array
    """
    branch_curvatures = {}
    branch_coords_map = {}

    for branch_id in range(skel_obj.n_paths):
        try:
            path_coords = skel_obj.path_coordinates(branch_id)
            if len(path_coords) < 5:
                continue

            # Trim junction-node endpoints to avoid curvature spike artifacts
            pc = path_coords[1:-1]

            # Arc-length parameterization: gradient w.r.t. cumulative distance
            seg_lengths = np.concatenate(
                [[0], np.linalg.norm(np.diff(pc, axis=0), axis=1)])
            t = np.cumsum(seg_lengths)
            # Avoid division by zero for degenerate paths
            if t[-1] < 1e-6:
                continue

            dy = np.gradient(pc[:, 0], t)   # d(row)/ds
            dx = np.gradient(pc[:, 1], t)   # d(col)/ds
            ddy = np.gradient(dy, t)
            ddx = np.gradient(dx, t)

            numerator = np.abs(dx * ddy - dy * ddx)
            denominator = np.maximum((dx**2 + dy**2) ** 1.5, 1e-6)
            curvature = numerator / denominator

            branch_curvatures[branch_id] = curvature
            branch_coords_map[branch_id] = pc
        except Exception:
            continue

    return branch_curvatures, branch_coords_map


def _adhesion_force_stats(force_int, adhesion_labels, min_valid_frac=0.5):
    """
    Per-adhesion force statistics that tolerate unmeasurable pixels.

    Channel 5 uses NaN for "inside an adhesion but not measurable" (see
    :func:`napari_pipeline.segmentation.compute_force_intensity`).
    ``regionprops(...).intensity_mean`` returns NaN if *any* pixel is NaN,
    which would poison every force metric, so statistics are computed over the
    finite pixels only.

    An adhesion whose measured fraction falls below ``min_valid_frac`` gets NaN
    force statistics: too little of it was measured for a mean to mean
    anything. ``valid_frac`` is always reported so callers can audit coverage.

    Parameters
    ----------
    force_int : ndarray (H, W)
        Channel-5 force intensity image.
    adhesion_labels : ndarray (H, W)
        Instance-labelled adhesions.
    min_valid_frac : float
        Minimum fraction of measurable pixels required to report force.

    Returns
    -------
    dict
        ``label -> (mean, max, median, valid_frac)``
    """
    stats = {}
    for region in regionprops(np.asarray(adhesion_labels, dtype=np.int32)):
        vals = force_int[tuple(region.coords.T)]
        n_px = vals.size
        if n_px == 0:
            stats[region.label] = (np.nan, np.nan, np.nan, 0.0)
            continue
        finite = np.isfinite(vals)
        valid_frac = float(finite.sum()) / n_px
        if valid_frac < min_valid_frac or not finite.any():
            stats[region.label] = (np.nan, np.nan, np.nan, valid_frac)
            continue
        v = vals[finite]
        stats[region.label] = (
            float(v.mean()), float(v.max()), float(np.median(v)), valid_frac)
    return stats


# -----------------------------------------------------------------------
# Per-adhesion metrics
# -----------------------------------------------------------------------

def measure_adhesions(image_7ch, max_dist_to_cell=15,
                      pixel_size_um=REFERENCE_PIXEL_SIZE_UM,
                      min_aspect_for_alignment=DEFAULT_MIN_ASPECT_FOR_ALIGNMENT):
    """
    Compute per-adhesion metrics from a single 7-channel image.

    Returns a DataFrame with one row per adhesion near a cell:
        adhesion_id, centroid_row, centroid_col,
        area, aspect_ratio, mean_force, max_force, median_force,
        total_force, force_valid_frac,
        dist_to_ecm, dist_to_skeleton, dist_to_cell,
        on_ecm, ecm_overlap_frac,
        alignment_angle, fiber_width, branch_overlap_count,
        local_ecm_curvature

    Force statistics cover the *measurable* pixels only — unmeasurable pixels
    (NaN in channel 5) are excluded, not treated as zero — and are themselves
    NaN when fewer than half the adhesion's pixels were measurable.

    Parameters
    ----------
    max_dist_to_cell : float
        Adhesion-to-cell cutoff, in *reference* pixels (tuned at
        REFERENCE_PIXEL_SIZE_UM). Scaled to the dataset's actual pixel size
        via pixel_size_um so the same physical distance is used across
        cameras/magnifications.
    pixel_size_um : float
        Isotropic pixel size (um/px) of this dataset. All pixel-space
        distance gates below are pegged to it, and every pixel-valued column
        gets a um-valued twin (``area_um2``, ``dist_to_ecm_um``, ...).
    min_aspect_for_alignment : float
        Adhesions rounder than this report ``alignment_angle`` as NaN — a
        near-circular region has no reliable major axis, so the angle would be
        noise. Set to 0 to disable the gate and recover the old behaviour.
    """
    # Peg every pixel-space distance gate to the dataset's pixel size so the
    # metrics measure the same physical neighbourhood regardless of um/px.
    max_dist_to_cell = scale_px_linear(max_dist_to_cell, pixel_size_um)
    align_skel_gate  = scale_px_linear(20, pixel_size_um)  # d_skel proximity
    align_ball_r     = scale_px_linear(10, pixel_size_um)  # skeleton PCA window
    curv_query_gate  = scale_px_linear(20, pixel_size_um)  # curvature lookup
    curv_match_tol   = scale_px_linear(2,  pixel_size_um)  # skel-coord match tol

    ch = _extract(image_7ch)
    adhesion_labels = ch['adhesion_labels'].astype(np.int32)
    force_int = ch['force_intensity']
    skeleton_img = ch['ecm_skeleton']
    skel_bin = skeleton_img > 0

    regions = regionprops(adhesion_labels)
    force_stats = _adhesion_force_stats(force_int, adhesion_labels)

    dist_to_ecm, dist_to_skel, dist_to_cell = _distance_maps(ch)

    # Skeleton KDTree for fiber-width and alignment lookups
    skel_coords = np.column_stack(np.where(skel_bin)) if skel_bin.any() else None
    skel_tree = cKDTree(skel_coords) if skel_coords is not None else None

    # Structure-tensor orientation of the matrix, used for the coverage-robust
    # replacement of alignment_angle. The retired metric took its reference
    # direction from the skeleton, which is the axis of a blob once coverage is
    # high; this takes it from the intensity field, which does not collapse.
    ecm_theta, ecm_energy = _ecm_orientation_field(ch['ecm_raw'])
    # "Enough gradient to have an orientation at all". Scaled to a fraction of
    # the image's own median gradient energy, so it adapts to exposure rather
    # than hard-coding a count level that would mean different things in the
    # two datasets. Deliberately a small fraction: the job is to exclude flat
    # background where orientation is undefined, not to keep only the
    # brightest structure. Gating at the median itself would discard half of
    # every image by construction.
    ecm_energy_gate = (_ECM_ORIENT_ENERGY_FRAC
                       * float(np.median(ecm_energy[ecm_energy > 0]))
                       if np.any(ecm_energy > 0) else np.inf)

    # Pre-build skan objects for branch overlap, curvature, and fiber-width
    branch_labeled = None
    branch_curvatures = {}
    branch_coords_map = {}
    if _SKAN and skel_bin.any():
        try:
            skel_obj = Skeleton(skel_bin)
            bd = summarize(skel_obj, separator='-')
            if len(bd) > 0:
                # Branch-overlap image (dilated for tolerance)
                bl = np.zeros_like(skel_bin, dtype=np.int32)
                for idx in range(len(bd)):
                    for pt in skel_obj.path_coordinates(idx):
                        r, c = int(pt[0]), int(pt[1])
                        if 0 <= r < bl.shape[0] and 0 <= c < bl.shape[1]:
                            bl[r, c] = idx + 1
                from skimage.morphology import dilation, disk
                branch_labeled = dilation(bl, disk(2))

                # Curvature maps with arc-length parameterization
                branch_curvatures, branch_coords_map = _build_curvature_maps(skel_obj)
        except Exception:
            pass

    rows = []
    for region in regions:
        coords = tuple(region.coords.T)

        d_cell = dist_to_cell[coords].mean()
        if d_cell > max_dist_to_cell:
            continue

        d_ecm = dist_to_ecm[coords].mean()
        d_skel = dist_to_skel[coords].mean()

        # Force statistics over measurable pixels only (NaN = unmeasurable).
        mean_force, max_force, median_force, force_valid_frac = force_stats.get(
            region.label, (np.nan, np.nan, np.nan, 0.0))
        n_valid_px = force_valid_frac * region.area

        # ECM overlap fraction (continuous) and binary threshold
        ecm_overlap_frac = float((dist_to_ecm[coords] <= 0).mean())
        on_ecm = ecm_overlap_frac >= 0.1

        # Aspect ratio from regionprops axes
        if region.axis_minor_length > 0:
            ar = region.axis_major_length / region.axis_minor_length
        else:
            ar = 1.0

        # Alignment angle: adhesion orientation vs local ECM skeleton direction
        # Both angles computed with identical arctan2(row, col) convention to
        # avoid the reference-frame inversion bug from region.orientation.
        #
        # Gated on aspect ratio: for a near-circular adhesion the two principal
        # eigenvalues are nearly equal, so which eigenvector is "major" is
        # decided by noise and the resulting angle is uniform on [0, 90).
        # Reporting that as a measurement puts pure noise into the ranked metric
        # table and inflates the BH correction for every other metric.
        alignment_angle = np.nan
        if (skel_tree is not None and d_skel <= align_skel_gate
                and ar >= min_aspect_for_alignment):
            centroid = np.array(region.centroid)
            nearby_idx = skel_tree.query_ball_point(centroid, r=align_ball_r)
            if len(nearby_idx) >= 3:
                nearby = skel_coords[nearby_idx]
                skel_centered = nearby - nearby.mean(axis=0)
                try:
                    skel_cov = np.cov(skel_centered.T)
                    skel_evals, skel_evecs = np.linalg.eigh(skel_cov)
                    main_dir = skel_evecs[:, np.argmax(skel_evals)]
                    skel_angle = np.arctan2(main_dir[0], main_dir[1])

                    adh_coords_f = region.coords.astype(float)
                    adh_centered = adh_coords_f - adh_coords_f.mean(axis=0)
                    if adh_centered.shape[0] >= 2:
                        adh_cov = np.cov(adh_centered.T)
                        adh_evals, adh_evecs = np.linalg.eigh(adh_cov)
                        adh_dir = adh_evecs[:, np.argmax(adh_evals)]
                        adh_angle = np.arctan2(adh_dir[0], adh_dir[1])

                        diff = abs(adh_angle - skel_angle) % np.pi
                        if diff > np.pi / 2:
                            diff = np.pi - diff
                        alignment_angle = float(np.degrees(diff))
                except Exception:
                    pass

        # Fiber width: skeleton intensity at nearest skeleton pixel.
        # Gated on the same proximity used for curvature — without a distance
        # gate an adhesion nowhere near any matrix still reports the width of
        # whatever fibre happens to be closest.
        fiber_width = np.nan
        if skel_tree is not None:
            centroid = np.array(region.centroid)
            dist_to_nearest, nearest_idx = skel_tree.query(centroid)
            if dist_to_nearest <= curv_query_gate:
                pt = skel_coords[nearest_idx]
                fiber_width = float(skeleton_img[pt[0], pt[1]])

        # Branch overlap count
        branch_overlap_count = np.nan
        if branch_labeled is not None:
            branch_ids = branch_labeled[coords]
            branch_overlap_count = float(len(np.unique(branch_ids[branch_ids > 0])))

        # Local ECM curvature at nearest skeleton branch point
        local_ecm_curvature = np.nan
        if branch_coords_map and skel_tree is not None:
            centroid = np.array(region.centroid)
            dist_to_nearest, nearest_idx = skel_tree.query(centroid)
            if dist_to_nearest <= curv_query_gate:
                nearest_pt = skel_coords[nearest_idx]
                # Take the *closest* branch point within tolerance, not the
                # first one dict iteration happens to reach.
                best_d = np.inf
                for bid, pc in branch_coords_map.items():
                    dists = np.linalg.norm(pc - nearest_pt, axis=1)
                    min_idx = int(np.argmin(dists))
                    if dists[min_idx] < curv_match_tol and dists[min_idx] < best_d:
                        best_d = dists[min_idx]
                        local_ecm_curvature = float(branch_curvatures[bid][min_idx])

        # Angular deviation between the adhesion's major axis and the local
        # matrix orientation, 0-90 deg. 0 = adhesion lies along the matrix,
        # 90 = across it. A *relative* angle, so it does not depend on how the
        # field happened to be rotated at acquisition, and its reference comes
        # from the intensity field rather than the collapsed skeleton.
        ecm_angle_deviation = np.nan
        if ar >= min_aspect_for_alignment:
            cr = int(np.clip(region.centroid[0], 0, ecm_theta.shape[0] - 1))
            cc = int(np.clip(region.centroid[1], 0, ecm_theta.shape[1] - 1))
            if ecm_energy[cr, cc] >= ecm_energy_gate:
                # region.orientation is measured from the row axis; convert to
                # the same arctan2(row, col) convention as ecm_theta.
                adh_theta = np.mod(np.pi / 2.0 - region.orientation, np.pi)
                diff = abs(adh_theta - ecm_theta[cr, cc]) % np.pi
                ecm_angle_deviation = float(np.degrees(min(diff, np.pi - diff)))

        rows.append({
            'adhesion_id':         region.label,
            'centroid_row':        float(region.centroid[0]),
            'centroid_col':        float(region.centroid[1]),
            'area':                region.area,
            'aspect_ratio':        float(ar),
            'ecm_angle_deviation': ecm_angle_deviation,
            'mean_force':          mean_force,
            'max_force':           max_force,
            'median_force':        median_force,
            # Mean over *measured* pixels x measured area — never zero-filled.
            'total_force':         mean_force * n_valid_px,
            'force_valid_frac':    force_valid_frac,
            'dist_to_ecm':         float(d_ecm),
            'dist_to_skeleton':    float(d_skel),
            'dist_to_cell':        float(d_cell),
            'on_ecm':              on_ecm,
            'ecm_overlap_frac':    ecm_overlap_frac,
            'alignment_angle':     alignment_angle,
            'fiber_width':         fiber_width,
            'branch_overlap_count': branch_overlap_count,
            'local_ecm_curvature': local_ecm_curvature,
        })

    return _add_physical_units(
        pd.DataFrame(rows), pixel_size_um,
        linear=('dist_to_ecm', 'dist_to_skeleton', 'dist_to_cell',
                'fiber_width'),
        area=('area', 'total_force'),
        inv_linear=('local_ecm_curvature',))


# -----------------------------------------------------------------------
# Per-cell metrics
# -----------------------------------------------------------------------

def measure_cells(image_7ch, pixel_size_um=REFERENCE_PIXEL_SIZE_UM):
    """
    Compute per-cell metrics from a single 7-channel image.

    Returns a DataFrame with one row per cell:
        cell_id, area, ecm_coverage, n_adhesions,
        adhesion_density, force_per_cell_area,
        adhesions_on_ecm_frac,
        mean_force, force_std, force_polarization,
        mean_force_on_ecm, mean_force_off_ecm,
        mean_adhesion_ecm_gap, ecm_alignment_cosine,
        orientation_coherence,
        ripleys_l

    Every label present in channel 4 is measured. There is deliberately no
    area filter here: :func:`~napari_pipeline.segmentation._instance_cells`
    already dropped sub-threshold blobs at segmentation time, using the
    ``min_cell_area`` recorded in ``batch_params.json``. A second, smaller
    threshold at measurement time could only ever remove cells that are in the
    segmented stack but absent from cells.csv — making the two disagree
    silently — so the segmentation owns this decision outright.

    Parameters
    ----------
    pixel_size_um : float
        Isotropic pixel size (um/px) of this dataset. Pegs the distance gates
        and produces the um-valued metric columns.
    """
    ch = _extract(image_7ch)
    cell_labels = ch['cell_labels'].astype(np.int32)
    ecm_mask = ch['ecm_mask'] > 0
    force_int = ch['force_intensity']
    adhesion_labels = ch['adhesion_labels'].astype(np.int32)

    force_regions = regionprops(adhesion_labels)
    # label -> (mean, max, median, valid_frac); mean is NaN when too little of
    # the adhesion was measurable. Every force aggregate below drops those
    # adhesions rather than counting them as zero force.
    force_stats = _adhesion_force_stats(force_int, adhesion_labels)

    def _adh_mean_force(region):
        return force_stats.get(region.label, (np.nan,))[0]

    def _adh_valid_area(region):
        return force_stats.get(region.label, (np.nan, np.nan, np.nan, 0.0))[3] \
            * region.area

    dist_to_ecm, _, _ = _distance_maps(ch)

    # Nearest ECM pixel indices (for ecm_alignment_cosine)
    if ecm_mask.any():
        _, nearest_ecm_idx = ndimage.distance_transform_edt(
            ~ecm_mask, return_distances=True, return_indices=True
        )
    else:
        nearest_ecm_idx = None

    # Assign adhesions to cells via pixel majority vote (robust to concave edges)
    adh_by_cell = {}
    for region in force_regions:
        coords = tuple(region.coords.T)
        cell_votes = cell_labels[coords]
        cell_votes = cell_votes[cell_votes > 0]
        if len(cell_votes) == 0:
            continue
        majority = int(np.bincount(cell_votes).argmax())
        if majority > 0:
            adh_by_cell.setdefault(majority, []).append(region)

    rows = []
    for cid in np.unique(cell_labels):
        if cid == 0:
            continue
        mask = cell_labels == cid
        area = int(mask.sum())

        # ECM coverage
        ecm_cov = float(np.logical_and(mask, ecm_mask).sum() / area)

        # Cell centroid
        cell_coords = np.argwhere(mask)
        centroid = cell_coords.mean(axis=0)  # [row, col]

        cell_adhesions = adh_by_cell.get(int(cid), [])
        n_adh = len(cell_adhesions)

        # Fraction of adhesions on ECM (centroid-based signed distance check)
        n_on_ecm = sum(1 for r in cell_adhesions
                       if dist_to_ecm[int(r.centroid[0]), int(r.centroid[1])] <= 0)
        adh_ecm_frac = n_on_ecm / n_adh if n_adh > 0 else 0.0

        # Force statistics (pixel-level, measurable adhesion pixels in cell)
        force_vals = force_int[mask]
        force_nz = force_vals[np.isfinite(force_vals) & (force_vals > 0)]
        mean_force    = float(np.mean(force_nz)) if len(force_nz) > 0 else 0.0
        force_std_val = float(np.std(force_nz))  if len(force_nz) > 1 else 0.0

        # Adhesions with a usable force measurement, kept alongside their
        # mean so every force aggregate below works off the same subset.
        measured = [(r, _adh_mean_force(r)) for r in cell_adhesions]
        measured = [(r, f) for r, f in measured if np.isfinite(f)]

        # Derived cell-level force metrics
        adhesion_density = n_adh / area if area > 0 else 0.0
        total_adhesion_force = float(sum(
            f * _adh_valid_area(r) for r, f in measured))
        force_per_cell_area = total_adhesion_force / area if area > 0 else 0.0

        # On-ECM vs off-ECM mean force (per-adhesion mean, split by ecm_overlap_frac)
        on_forces  = [f for r, f in measured
                      if dist_to_ecm[int(r.centroid[0]), int(r.centroid[1])] <= 0]
        off_forces = [f for r, f in measured
                      if dist_to_ecm[int(r.centroid[0]), int(r.centroid[1])] > 0]
        mean_force_on_ecm  = float(np.mean(on_forces))  if on_forces  else np.nan
        mean_force_off_ecm = float(np.mean(off_forces)) if off_forces else np.nan

        # Force polarization index
        total_f = 0.0
        polarization = 0.0
        force_centroid = centroid.copy()
        if measured:
            adh_centroids = np.array([r.centroid for r, _ in measured])
            adh_forces = np.array([f for _, f in measured])
            total_f = adh_forces.sum()
            if total_f > 0:
                force_centroid = (adh_centroids * adh_forces[:, None]).sum(axis=0) / total_f
                polarization = float(
                    np.linalg.norm(force_centroid - centroid) / max(np.sqrt(area), 1))

        # Mean adhesion-ECM gap (signed distance at adhesion centroid)
        if n_adh > 0:
            gaps = [dist_to_ecm[int(r.centroid[0]), int(r.centroid[1])]
                    for r in cell_adhesions]
            mean_gap = float(np.mean(gaps))
        else:
            mean_gap = np.nan

        # Force-ECM alignment cosine.
        # Undefined when the cell centroid already sits inside ECM: the
        # "direction to the nearest ECM pixel" is then a sub-pixel artifact of
        # the distance transform, not a direction.
        ecm_align_cos = np.nan
        centroid_in_ecm = dist_to_ecm[
            int(np.clip(centroid[0], 0, ecm_mask.shape[0] - 1)),
            int(np.clip(centroid[1], 0, ecm_mask.shape[1] - 1))] <= 0
        if (nearest_ecm_idx is not None and n_adh > 0 and total_f > 0
                and not centroid_in_ecm):
            pol_vec = force_centroid - centroid
            pol_mag = np.linalg.norm(pol_vec)
            if pol_mag > 0:
                cr = int(np.clip(centroid[0], 0, ecm_mask.shape[0] - 1))
                cc = int(np.clip(centroid[1], 0, ecm_mask.shape[1] - 1))
                nr = nearest_ecm_idx[0, cr, cc]
                nc = nearest_ecm_idx[1, cr, cc]
                ecm_vec = np.array([nr - centroid[0], nc - centroid[1]])
                ecm_mag = np.linalg.norm(ecm_vec)
                if ecm_mag > 0:
                    ecm_align_cos = float(
                        np.dot(pol_vec / pol_mag, ecm_vec / ecm_mag))

        # Slope of per-sensor tension against adhesion area, pN per um2.
        #
        # Read this carefully: mean_force is an *intensive* quantity — the mean
        # tension borne by each sensor molecule — not the adhesion's total
        # load. The classical "focal adhesion force scales with area" result is
        # about total force, and regressing total_force on area here would be
        # near-tautological because total_force is defined as
        # mean_force x measured area. So this slope asks a different and
        # non-trivial question: are individual vinculin molecules loaded more
        # heavily in larger adhesions, or does a bigger adhesion simply share
        # the same per-molecule tension across more of them?
        #
        # It is normalised in the way that matters here: insensitive to how
        # many adhesions the cell made and to how far it spread, both of which
        # vary between fields for reasons unrelated to the matrix.
        # Needs enough adhesions to fit, and some spread in area, or the slope
        # is determined by a single point.
        force_area_slope = np.nan
        if len(measured) >= 5:
            areas_um2 = np.array([r.area for r, _ in measured],
                                 dtype=float) * pixel_size_um ** 2
            forces_arr = np.array([f for _, f in measured], dtype=float)
            if areas_um2.std() > 0:
                force_area_slope = float(
                    np.polyfit(areas_um2, forces_arr, 1)[0])

        # Area-weighted mean adhesion size (sum(a^2)/sum(a)), in um2.
        # Deliberately threshold-free: adhesion maturation is a shift of the
        # size distribution's tail, and a plain median throws that away while
        # any "large adhesion" cutoff would be arbitrary. This weights each
        # adhesion by its own area, so it moves when the tail moves.
        adhesion_area_weighted_size = np.nan
        if n_adh > 0:
            a_um2 = np.array([r.area for r in cell_adhesions],
                             dtype=float) * pixel_size_um ** 2
            if a_um2.sum() > 0:
                adhesion_area_weighted_size = float(
                    (a_um2 ** 2).sum() / a_um2.sum())

        # Orientation coherence (nematic order R), force-weighted
        orientation_coherence = np.nan
        if len(measured) >= 3:
            orientations = np.array([r.orientation for r, _ in measured])
            adh_forces_arr = np.array([f for _, f in measured])
            total_fw = adh_forces_arr.sum()
            if total_fw > 0:
                angles_2x = 2.0 * orientations
                cos_m = np.sum(adh_forces_arr * np.cos(angles_2x)) / total_fw
                sin_m = np.sum(adh_forces_arr * np.sin(angles_2x)) / total_fw
                orientation_coherence = float(np.sqrt(cos_m**2 + sin_m**2))

        # Ripley's L (adhesion spatial clustering within cell)
        ripleys_l = np.nan
        if _ASTROPY and n_adh >= 3:
            try:
                adh_centroids_arr = np.array([r.centroid for r in cell_adhesions])
                y_min, x_min = adh_centroids_arr.min(axis=0)
                y_max, x_max = adh_centroids_arr.max(axis=0)
                width  = float(x_max - x_min) or 1.0
                height = float(y_max - y_min) or 1.0
                # Intensity must match the window K is estimated over. Passing
                # the cell area with an adhesion-bounding-box window makes
                # lambda = n/area inconsistent with the window and biases L.
                # Caveat: cells are not convex, so the rectangular window still
                # over-states the area actually available to adhesions.
                window_area = width * height
                centroids_xy = np.column_stack([
                    adh_centroids_arr[:, 1] - x_min,
                    adh_centroids_arr[:, 0] - y_min,
                ])
                radii = np.linspace(scale_px_linear(5, pixel_size_um),
                                    scale_px_linear(50, pixel_size_um), 10)
                Kest = _RipleysKEstimator(
                    area=window_area, x_max=width, y_max=height,
                    x_min=0, y_min=0)
                # Ripley's isotropic edge correction. 'none' applies no
                # correction at all and biases K downward near the border.
                # 'translation' would be the usual alternative but is
                # unusable here: it divides by the window-window intersection
                # area, which is exactly zero for the pair of points spanning
                # the full window width or height — and since the window *is*
                # the points' own bounding box, such a pair always exists, so
                # every radius comes back NaN. Padding the window to avoid it
                # makes L a function of the padding constant (CSR drifts from
                # 0 to +2.7 as the pad grows), so it is not an option either.
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', category=RuntimeWarning)
                    k_vals = Kest(data=centroids_xy, radii=radii,
                                  mode='ripley')
                k_vals = np.asarray(k_vals, dtype=float)
                if not np.isfinite(k_vals).all():
                    raise ValueError('Ripley K undefined for this window')
                l_vals = np.sqrt(np.maximum(k_vals, 0) / np.pi) - radii
                ripleys_l = float(np.mean(l_vals))
            except Exception:
                pass

        rows.append({
            'cell_id':               int(cid),
            'area':                  area,
            'ecm_coverage':          ecm_cov,
            'n_adhesions':           n_adh,
            'adhesion_density':      adhesion_density,
            'force_per_cell_area':   force_per_cell_area,
            'adhesions_on_ecm_frac': adh_ecm_frac,
            'mean_force':            mean_force,
            'force_std':             force_std_val,
            'force_polarization':    polarization,
            'mean_force_on_ecm':     mean_force_on_ecm,
            'mean_force_off_ecm':    mean_force_off_ecm,
            'mean_adhesion_ecm_gap': mean_gap,
            'ecm_alignment_cosine':  ecm_align_cos,
            'orientation_coherence': orientation_coherence,
            'ripleys_l':             ripleys_l,
            # Coverage-robust additions — see METRIC_META for what each is for.
            'force_area_slope':      force_area_slope,
            'adhesion_area_weighted_size': adhesion_area_weighted_size,
        })

    return _add_physical_units(
        pd.DataFrame(rows), pixel_size_um,
        linear=('mean_adhesion_ecm_gap', 'ripleys_l'),
        area=('area',),
        inv_area=('adhesion_density', 'force_per_cell_area'))


# -----------------------------------------------------------------------
# ECM topology metrics (per image)
# -----------------------------------------------------------------------

def _structure_tensor(img, sigma=2.0, rho_sigma=6.0):
    """
    Components of the 2-D structure tensor, Gaussian-smoothed.

    The structure tensor is the local covariance of image gradients. Its
    eigen-decomposition gives the dominant orientation of the intensity field
    and how strongly that orientation is expressed, without thresholding or
    skeletonising anything — which is why it survives a near-confluent mask
    where medial-axis methods collapse (docs/AUDIT.md O1).

    Parameters
    ----------
    img : ndarray (H, W)
    sigma : float
        Pre-smoothing before the gradient; sets the finest structure resolved.
    rho_sigma : float
        Integration scale; the neighbourhood over which orientation is pooled.

    Returns
    -------
    (Jxx, Jyy, Jxy) : tuple of ndarray
    """
    a = np.asarray(img, dtype=np.float64)
    gy, gx = np.gradient(ndimage.gaussian_filter(a, sigma))
    return (ndimage.gaussian_filter(gx * gx, rho_sigma),
            ndimage.gaussian_filter(gy * gy, rho_sigma),
            ndimage.gaussian_filter(gx * gy, rho_sigma))


def _ecm_orientation_field(ecm_raw, sigma=2.0, rho_sigma=6.0):
    """
    Per-pixel ECM fibre orientation and the confidence in it.

    This replaces the skeleton as the reference direction for "which way is the
    matrix running here". The skeleton answer is unusable on this data: for a
    mask covering a median 64% of the field, neighbouring fibres merge and
    their two centrelines become one, so the local skeleton direction is the
    axis of a blob rather than of a fibre.

    Returns
    -------
    theta : ndarray (H, W)
        Orientation of the dominant local structure, radians, modulo pi.
        Measured with the same arctan2(row, col) convention used for adhesion
        orientation, so the two can be differenced directly.
    energy : ndarray (H, W)
        Gradient energy (trace of the tensor). Orientation is meaningless where
        this is ~0, so callers must gate on it rather than averaging blindly.
    """
    Jxx, Jyy, Jxy = _structure_tensor(ecm_raw, sigma, rho_sigma)
    # Eigenvector of the *smallest* eigenvalue points along the structure
    # (gradients are perpendicular to an edge), which is the fibre direction.
    theta = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy) + np.pi / 2.0
    return np.mod(theta, np.pi), Jxx + Jyy


def _ecm_texture_metrics(ecm_raw, ecm_mask, sigma=2.0, rho_sigma=6.0,
                         glcm_levels=32, glcm_distance=5):
    """
    Coverage-robust ECM architecture metrics.

    The skeleton metrics in ``measure_ecm`` are near-deterministic functions of
    how much of the field is called matrix — measured on this data at Spearman
    |rho| up to 0.87 against coverage — because skeletonisation returns the
    medial axis, and for a near-confluent mask neighbouring fibres merge into
    blobs whose centrelines collapse into one. They therefore report coverage,
    not architecture. See docs/AUDIT.md O1.

    These four are computed from the ECM *intensity* image rather than the
    binary mask (except the gap metric, which uses the mask's complement), and
    screened on the 78 CF images for two properties fixed in advance: low
    coupling to coverage, and between-mouse reliability at least as good as the
    metrics they replace. Measured |rho| against coverage:

        ecm_gap_count_norm      0.193   (skeleton incumbents: 0.79 - 0.87)
        ecm_coherence           0.250
        ecm_glcm_contrast       0.265
        ecm_orient_dispersion   0.285

    Candidates that failed the screen and are deliberately absent: gap size CV
    (rho = -0.808, as coverage-bound as the incumbents), FFT anisotropy and GLCM
    homogeneity (between-mouse reliability 0.25 and 0.23, too noisy to carry a
    per-mouse comparison).

    None of these reach rho = 0, and they should not be expected to: if coverage
    genuinely differs because the matrix genuinely differs, an architecture
    metric *ought* to move with it. What has been removed is the mechanical
    coupling, not the biology.

    Parameters
    ----------
    ecm_raw : ndarray (H, W)
        Projected ECM/collagen intensity — channel 0, not the mask.
    ecm_mask : ndarray (H, W) of bool
        Binary ECM mask, used only for the gap metric.

    Returns
    -------
    dict
        ecm_coherence, ecm_orient_dispersion, ecm_glcm_contrast,
        ecm_gap_count_norm.  NaN where the image carries no usable signal.
    """
    from skimage.feature import graycomatrix, graycoprops

    nan_out = {'ecm_coherence': np.nan, 'ecm_orient_dispersion': np.nan,
               'ecm_glcm_contrast': np.nan, 'ecm_gap_count_norm': np.nan}
    img = np.asarray(ecm_raw, dtype=np.float64)
    if img.size == 0 or not np.isfinite(img).any():
        return dict(nan_out)
    out = {}

    # --- Structure tensor: coherence and orientation dispersion -------------
    # Coherence is (l1-l2)/(l1+l2) of the local gradient covariance: 0 for an
    # isotropic neighbourhood, 1 for a perfectly oriented one. It is a ratio of
    # eigenvalues, so it is invariant to intensity scaling and — unlike a
    # medial axis — does not care what fraction of the frame is occupied.
    Jxx, Jyy, Jxy = _structure_tensor(img, sigma, rho_sigma)

    tmp = np.sqrt((Jxx - Jyy) ** 2 + 4.0 * Jxy ** 2)
    trace = Jxx + Jyy                      # == l1 + l2
    coh = np.where(trace > 0, tmp / np.maximum(trace, 1e-12), 0.0)

    # Weight by gradient energy: orientation is undefined in flat regions, and
    # averaging it there would pull every image toward the same value.
    w = trace
    wsum = float(w.sum())
    if wsum <= 0:
        out.update(ecm_coherence=np.nan, ecm_orient_dispersion=np.nan)
    else:
        theta = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy)
        # Orientation is modulo pi, so circular statistics run on 2*theta.
        C = float((w * np.cos(2.0 * theta)).sum()) / wsum
        S = float((w * np.sin(2.0 * theta)).sum()) / wsum
        out['ecm_coherence'] = float((w * coh).sum() / wsum)
        out['ecm_orient_dispersion'] = float(1.0 - np.hypot(C, S))

    # --- GLCM contrast ------------------------------------------------------
    # Quantised to each image's own 1-99 percentile range, so absolute
    # brightness (which differs between acquisitions) drops out and only the
    # spatial arrangement of intensities is compared.
    finite = img[np.isfinite(img)]
    lo, hi = (np.percentile(finite, [1, 99]) if finite.size else (0.0, 0.0))
    if hi <= lo:
        out['ecm_glcm_contrast'] = np.nan
    else:
        q = np.clip((np.nan_to_num(img, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
        q = (q * (glcm_levels - 1)).astype(np.uint8)
        g = graycomatrix(q, distances=[int(glcm_distance)],
                         angles=[0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                         levels=glcm_levels, symmetric=True, normed=True)
        out['ecm_glcm_contrast'] = float(graycoprops(g, 'contrast').mean())

    # --- Gap structure ------------------------------------------------------
    # For a near-confluent mask the informative structure is the holes, not the
    # medial axis of the occupied part. Normalising the count by background
    # area keeps this from simply restating coverage.
    mask = np.asarray(ecm_mask, dtype=bool)
    bg = ~mask
    bg_area = int(bg.sum())
    if bg_area == 0:
        out['ecm_gap_count_norm'] = 0.0
    else:
        _, n_gaps = ndimage.label(bg)
        out['ecm_gap_count_norm'] = float(n_gaps / bg_area * 1e4)

    return out


def measure_ecm(image_7ch, pixel_size_um=REFERENCE_PIXEL_SIZE_UM):
    """
    Compute ECM-level metrics from a single 7-channel image.

    Returns a dict with:
        ecm_area, skeleton_length, mean_fiber_width, branch_points,
        n_branches, branch_density, mean_branch_length,
        dead_end_ratio, sholl_auc, sholl_peak,
        ecm_coherence, ecm_orient_dispersion, ecm_glcm_contrast,
        ecm_gap_count_norm

    The first group is skeleton-derived and tracks ECM coverage rather than
    architecture on this data; the second is the coverage-robust replacement
    set (see ``_ecm_texture_metrics``). Both are returned so nothing silently
    changes meaning.

    skan-dependent keys are NaN when skan is not installed.

    Parameters
    ----------
    pixel_size_um : float
        Isotropic pixel size (um/px); pegs the Sholl shell radii so they cover
        the same physical distances across cameras/magnifications.
    """
    sholl_radii = scale_px_linear(_SHOLL_RADII_REF, pixel_size_um)
    ch = _extract(image_7ch)
    ecm_mask = ch['ecm_mask'] > 0
    skeleton = ch['ecm_skeleton']
    skel_bin = skeleton > 0

    ecm_area = int(ecm_mask.sum())
    skel_length = int(skel_bin.sum())

    widths = skeleton[skel_bin]
    mean_width = float(widths.mean()) if len(widths) > 0 else 0.0

    # Branch points: skeleton pixels with > 2 neighbours
    if skel_bin.any():
        from scipy.signal import convolve2d
        kernel = np.ones((3, 3), dtype=np.uint8)
        kernel[1, 1] = 0
        neighbor_count = convolve2d(
            skel_bin.astype(np.uint8), kernel, mode='same', boundary='fill')
        branch_points = int((skel_bin & (neighbor_count > 2)).sum())
    else:
        branch_points = 0

    # skan-based topology
    n_branches       = np.nan
    branch_density   = np.nan
    mean_branch_length = np.nan
    dead_end_ratio   = np.nan
    sholl_auc        = np.nan
    sholl_peak       = np.nan

    if _SKAN and skel_bin.any():
        try:
            skel_obj = Skeleton(skel_bin, spacing=1)
            bd = summarize(skel_obj, separator='-')
            if len(bd) > 0:
                n_branches = len(bd)
                total_length = float(bd['branch-distance'].sum())
                # Branches per px² of ECM — what the name claims. Dividing by
                # total skeleton length instead makes this the exact
                # reciprocal of mean_branch_length, i.e. the same number
                # twice, which also inflates the BH multiple-testing count.
                branch_density = (n_branches / ecm_area
                                  if ecm_area > 0 else np.nan)
                mean_branch_length = float(bd['branch-distance'].mean())
                type_counts = bd['branch-type'].value_counts(normalize=True)
                # Type 1 = junction-to-endpoint (one free tip);
                # type 0 = endpoint-to-endpoint (an isolated fibre, two free
                # tips). Both are "ends at a free tip rather than a junction".
                dead_end_ratio = float(type_counts.get(0, 0)
                                       + type_counts.get(1, 0))

                # Sholl on full-image skeleton using junction points as centers.
                # Junction nodes (degree > 2) are biologically meaningful centers
                # for network complexity measurements.  Falls back to evenly-spaced
                # skeleton points if the network has no junctions (isolated fibers).
                if _sholl_analysis is not None:
                    skel_coords = np.column_stack(np.where(skel_bin))
                    junction_mask = skel_obj.degrees > 2
                    junction_coords = skel_obj.coordinates[junction_mask].astype(int)
                    # Sample randomly (fixed seed) rather than taking the first
                    # few in raster order — that samples the top-left corner of
                    # every image, not the network.
                    rng = np.random.default_rng(0)
                    n_sample = _SHOLL_MAX_CENTERS
                    if len(junction_coords) >= 1:
                        pool = junction_coords
                    else:
                        pool = skel_coords
                    if len(pool) > n_sample:
                        sample_pts = pool[
                            rng.choice(len(pool), n_sample, replace=False)]
                    else:
                        sample_pts = pool

                    profiles = []
                    for center in sample_pts:
                        try:
                            _, _, counts = _sholl_analysis(
                                skel_obj, center=tuple(center),
                                shells=sholl_radii)
                            profiles.append(counts)
                        except Exception:
                            pass
                    if profiles:
                        mean_profile = np.mean(profiles, axis=0)
                        sholl_auc  = float(np.sum(mean_profile))
                        sholl_peak = float(np.max(mean_profile))
        except Exception:
            pass

    out = {
        'ecm_area':          ecm_area,
        'skeleton_length':   skel_length,
        'mean_fiber_width':  mean_width,
        'branch_points':     branch_points,
        'n_branches':        n_branches,
        'branch_density':    branch_density,
        'mean_branch_length': mean_branch_length,
        'dead_end_ratio':    dead_end_ratio,
        'sholl_auc':         sholl_auc,
        'sholl_peak':        sholl_peak,
    }
    # Coverage-robust replacements for the skeleton block above. Computed from
    # the ECM intensity channel, so they survive a near-confluent mask.
    out.update(_ecm_texture_metrics(ch['ecm_raw'], ecm_mask))
    # Physical-unit twins — see _add_physical_units. This function returns a
    # dict rather than a frame, so the same conversions are applied by hand.
    s = float(pixel_size_um)
    out['ecm_area_um2']           = out['ecm_area'] * s ** 2
    out['skeleton_length_um']     = out['skeleton_length'] * s
    out['mean_fiber_width_um']    = out['mean_fiber_width'] * s
    out['mean_branch_length_um']  = out['mean_branch_length'] * s
    out['branch_density_per_um2'] = out['branch_density'] / s ** 2
    # ecm_gap_count_norm is gaps per 1e4 px² of background; the twin is gaps
    # per µm² of background. The other three texture metrics are ratios and
    # already dimensionless, so they need no conversion.
    out['ecm_gap_density_per_um2'] = out['ecm_gap_count_norm'] / 1e4 / s ** 2
    return out


# -----------------------------------------------------------------------
# Registry of available metrics for the UI
# -----------------------------------------------------------------------

METRIC_REGISTRY = {
    # Per-cell
    'Cell Area':                          ('cells', 'area_um2'),
    'Cell ECM Coverage':                  ('cells', 'ecm_coverage'),
    'Cell Adhesion Count':                ('cells', 'n_adhesions'),
    'Adhesion Density':                   ('cells', 'adhesion_density_per_um2'),
    'Force per Cell Area':                ('cells', 'force_per_cell_area_per_um2'),
    'Cell Mean Force':                    ('cells', 'mean_force'),
    'Within-Cell Force Heterogeneity':    ('cells', 'force_std'),
    'Cell Force Polarization':            ('cells', 'force_polarization'),
    'Mean Force On ECM':                  ('cells', 'mean_force_on_ecm'),
    'Force Direction vs ECM':             ('cells', 'ecm_alignment_cosine'),
    'Adhesion Orientation Agreement':     ('cells', 'orientation_coherence'),
    'Adhesion Force–Size Slope':          ('cells', 'force_area_slope'),
    'Adhesion Size (area-weighted)':      ('cells', 'adhesion_area_weighted_size'),
    'Adhesion ECM Embedding':             ('cells', 'mean_adhesion_ecm_gap_um'),
    "Ripley's L (Adhesion Clustering)":   ('cells', 'ripleys_l_um'),
    # Per-adhesion
    'Adhesion Area':                      ('adhesions', 'area_um2'),
    'Adhesion Total Force':               ('adhesions', 'total_force_um2'),
    'Adhesion Aspect Ratio':              ('adhesions', 'aspect_ratio'),
    'Adhesion Mean Force':                ('adhesions', 'mean_force'),
    'Adhesion Max Force':                 ('adhesions', 'max_force'),
    'Adhesion Median Force':              ('adhesions', 'median_force'),
    'Adhesion Force Coverage':            ('adhesions', 'force_valid_frac'),
    'Adhesion Dist to ECM':               ('adhesions', 'dist_to_ecm_um'),
    'Adhesion Dist to Cell':              ('adhesions', 'dist_to_cell_um'),
    'Adhesion–Matrix Angle Deviation':    ('adhesions', 'ecm_angle_deviation'),
    # Per-image ECM
    'ECM Area':                           ('ecm', 'ecm_area_um2'),
    # Per-image ECM — coverage-robust architecture (see _ecm_texture_metrics)
    'ECM Coherence':                      ('ecm', 'ecm_coherence'),
    'ECM Orientation Dispersion':         ('ecm', 'ecm_orient_dispersion'),
    'ECM Texture Contrast':               ('ecm', 'ecm_glcm_contrast'),
    'ECM Gap Density':                    ('ecm', 'ecm_gap_density_per_um2'),
}

# Metrics that are still COMPUTED and still written to the CSVs, but are no
# longer offered for ranking, plotting or the BH family, because measurement
# showed they cannot support a conclusion on this data. Nothing is deleted:
# every column survives in cells.csv / adhesions.csv / ecm.csv, so old outputs
# stay readable and anyone who wants to re-examine one can.
#
# Three distinct reasons, which are not interchangeable:
#   'degenerate'  — the value is near-constant, so it carries no information
#   'instrument'  — the measurement is invalid on this data, whatever its value
#   'underpowered'— real and valid, but no between-mouse signal at this n
#
# Numbers below are from output_v15 (78 CF images, 13 mice), measured
# 2026-08-10. 'reliability' is the between-mouse share of image-level variance;
# 'rho' is Spearman against ECM coverage.
RETIRED_METRICS = {
    # --- degenerate: the number barely varies -----------------------------
    'Adhesion ECM Overlap Fraction': ('adhesions', 'ecm_overlap_frac', 'degenerate',
        '86.5% of adhesions report exactly 1.0 and the between-mouse CV is 0.000. '
        'With the ECM mask covering a median 64% of the field, essentially every '
        'adhesion is inside "ECM", so this asks a question with only one answer. '
        'It measures the O1 over-call, not adhesion placement.'),
    'Branch Overlap Count': ('adhesions', 'branch_overlap_count', 'degenerate',
        '75.4% of adhesions report exactly 0 and the 95th percentile is 1. '
        'Near-constant, and built on the same collapsed skeleton as Mean Fiber Width.'),
    'Local ECM Curvature': ('adhesions', 'local_ecm_curvature_per_um', 'degenerate',
        'Median is exactly 0 and 48% of adhesions are NaN. Curvature of a medial '
        'axis is undefined once neighbouring fibres merge into blobs, which is the '
        'normal state of this mask.'),
    'Adhesions on ECM (fraction)': ('cells', 'adhesions_on_ecm_frac', 'degenerate',
        'Median 0.93 with a third of cells pinned at exactly 1.0 — ceiling-saturated '
        'for the same reason as Adhesion ECM Overlap Fraction.'),
    'Mean Force Off ECM': ('cells', 'mean_force_off_ecm', 'degenerate',
        '88% NaN: only 12% of cells have any adhesion off ECM, because the mask '
        'covers most of the field. The off-ECM population is too small to compare '
        'against the on-ECM one, which is the only reason this metric exists.'),
    # --- instrument: invalid measurement, whatever the number --------------
    'Mean Fiber Width': ('ecm', 'mean_fiber_width_um', 'instrument',
        'Reports a median 7.0 µm fibre width for collagen fibrils that are '
        '0.1–1 µm — a physically impossible value, produced consistently. '
        'Skeletonisation returns the medial axis, so once fibres merge this '
        'measures blob half-width. Tracks coverage at rho = +0.79.'),
    'Local Fiber Width': ('adhesions', 'fiber_width_um', 'instrument',
        'Per-adhesion version of Mean Fiber Width, median 7.8 µm, 47% NaN, '
        'rho = +0.43 against coverage. Same defect.'),
    'Branch Density': ('ecm', 'branch_density_per_um2', 'instrument',
        'rho = -0.87 against ECM coverage. The audit\'s dilation test destroyed '
        '96% of branches with the underlying structure unchanged, so this is a '
        'measurement of coverage wearing an architecture label.'),
    'Mean Branch Length': ('ecm', 'mean_branch_length_um', 'instrument',
        'rho = +0.87 against coverage; same dilation result as Branch Density.'),
    'Skeleton Length': ('ecm', 'skeleton_length_um', 'instrument',
        'Dilating a real mask by 12 px cut skeleton length from 15,760 to 5,538 px '
        'with identical underlying structure. Everything derived from the skeleton '
        'inherits this.'),
    'Dead-End Branch Ratio': ('ecm', 'dead_end_ratio', 'instrument',
        'Skeleton-derived, and separately the least reliable metric in the ECM '
        'table (0.178) — almost all variance is within-mouse.'),
    'ECM Network Complexity': ('ecm', 'sholl_auc', 'instrument',
        'Sholl analysis measures how a branching arbor radiates from a soma. A '
        'confluent matrix has no soma; centres are sampled skeleton junctions, so '
        '"crossings at radius r" reduces to skeleton density. rho = -0.46 against '
        'coverage. Wrong instrument for this structure, not a tuning problem.'),
    'Peak Network Crossings': ('ecm', 'sholl_peak', 'instrument',
        'Same as ECM Network Complexity; rho = -0.32 against coverage.'),
    'Adhesion Alignment Angle': ('adhesions', 'alignment_angle', 'instrument',
        'Takes its reference direction from the local skeleton, which is the axis '
        'of a blob rather than of a fibre once coverage is high. 75% NaN and '
        'reliability 0.028 — the lowest of any metric measured. Replaced by '
        'Adhesion–Matrix Angle Deviation, which asks the same question against the '
        'intensity field instead.'),
    'Adhesion Dist to Skeleton': ('adhesions', 'dist_to_skeleton_um', 'instrument',
        'Distance to a structure that moves whenever coverage moves. '
        'Reliability 0.120.'),
}

# Optimal plot type for each metric — used by the analysis tab to auto-select
# the most visually informative representation without a user dropdown.
#
# 'hist_kde'   — histogram + KDE overlay (large-N continuous distributions)
# 'strip_box'  — jittered scatter over boxplot (small-N, reveals individual points)
# 'angle_hist' — polar rose diagram 0–90° with uniform reference (angular data)
# 'count_bar'  — grouped bar chart of normalized frequencies (discrete integers)
METRIC_PLOT_TYPE = {
    # Per-adhesion — large N, continuous → histogram+KDE shows shape/modality
    'Adhesion Area':                   'hist_kde',
    'Adhesion Total Force':            'hist_kde',
    'Adhesion Aspect Ratio':           'hist_kde',
    'Adhesion Mean Force':             'hist_kde',
    'Adhesion Max Force':              'hist_kde',
    'Adhesion Median Force':           'hist_kde',
    'Adhesion Force Coverage':         'hist_kde',
    'Adhesion Dist to ECM':            'hist_kde',
    'Adhesion Dist to Skeleton':       'hist_kde',
    'Adhesion Dist to Cell':           'hist_kde',
    'Adhesion ECM Overlap Fraction':   'hist_kde',
    'Local Fiber Width':               'hist_kde',
    'Local ECM Curvature':             'hist_kde',
    # Per-adhesion special types
    'Adhesion Alignment Angle':        'angle_hist',
    'Branch Overlap Count':            'count_bar',
    # Per-cell — moderate-to-small N → strip+box reveals individual cells
    'Cell Area':                       'strip_box',
    'Cell ECM Coverage':               'strip_box',
    'Cell Adhesion Count':             'strip_box',
    'Adhesion Density':                'strip_box',
    'Force per Cell Area':             'strip_box',
    'Adhesions on ECM (fraction)':     'strip_box',
    'Cell Mean Force':                 'strip_box',
    'Within-Cell Force Heterogeneity': 'strip_box',
    'Cell Force Polarization':         'strip_box',
    'Mean Force On ECM':               'strip_box',
    'Mean Force Off ECM':              'strip_box',
    'Force Direction vs ECM':          'strip_box',
    'Adhesion Orientation Agreement':  'strip_box',
    'Adhesion ECM Embedding':          'strip_box',
    "Ripley's L (Adhesion Clustering)":'strip_box',
    # Per-image ECM — very small N → strip+box shows every image
    'ECM Area':                        'strip_box',
    'Skeleton Length':                 'strip_box',
    'Mean Fiber Width':                'strip_box',
    'Branch Density':                  'strip_box',
    'Mean Branch Length':              'strip_box',
    'Dead-End Branch Ratio':           'strip_box',
    'ECM Network Complexity':          'strip_box',
    'Peak Network Crossings':          'strip_box',
    'ECM Coherence':                   'strip_box',
    'ECM Orientation Dispersion':      'strip_box',
    'ECM Texture Contrast':            'strip_box',
    'ECM Gap Density':                 'strip_box',
    # Coverage-robust additions
    'Adhesion–Matrix Angle Deviation': 'angle_hist',
    'Adhesion Force–Size Slope':       'strip_box',
    'Adhesion Size (area-weighted)':   'strip_box',
}

# Per-metric unit and description.
# unit: string appended to axis labels, e.g. "px²" → "Cell Area (px²)"
# description: shown in the UI when a batch metric is plotted
# Reported distances/areas are in this dataset's own pixels (multiply by the
# project's pixel_size_um to get µm). The internal distance thresholds used to
# compute the metrics are pegged to pixel_size_um so they cover a fixed
# physical scale regardless of camera/magnification.
METRIC_META = {
    'Cell Area': {
        'unit': 'µm²',
        'description': 'Per-cell. Total pixel area of the segmented cell body.',
    },
    'Cell ECM Coverage': {
        'unit': 'fraction',
        'depends_on': 'ecm_mask',
        'description': 'Per-cell. Fraction of the cell footprint overlapping ECM (0–1). Higher = more cell sitting on matrix.',
    },
    'Cell Adhesion Count': {
        'unit': 'count',
        'description': 'Per-cell. Number of focal adhesions found inside the cell.',
    },
    'Adhesion Density': {
        'unit': 'adhesions/µm²',
        'description': 'Per-cell. Number of adhesions divided by cell area. Normalizes adhesion count for cell size.',
    },
    'Force per Cell Area': {
        'unit': 'pN/µm²',
        'description': 'Per-cell. Total contractile force of all adhesions divided by cell area. Measures overall force engagement normalized by cell spread.',
    },
    'Adhesions on ECM (fraction)': {
        'unit': 'fraction',
        'depends_on': 'ecm_mask',
        'description': 'Per-cell. Fraction of the cell\'s adhesions sitting directly on an ECM fiber.',
    },
    'Cell Mean Force': {
        'unit': 'pN',
        'description': 'Per-cell. Mean vinculin tension across all adhesion pixels in the cell.',
    },
    'Within-Cell Force Heterogeneity': {
        'unit': 'pN',
        'description': 'Per-cell. Standard deviation of per-pixel force within the cell\'s adhesions. Higher = more uneven force distribution.',
    },
    'Cell Force Polarization': {
        'unit': '',
        'description': 'Per-cell. How far the force-weighted adhesion center is from the cell centroid, normalized by cell size. Higher = force concentrated on one side.',
    },
    'Mean Force On ECM': {
        'unit': 'pN',
        'depends_on': 'ecm_mask',
        'description': 'Per-cell. Mean force of adhesions whose centroid is on or inside an ECM fiber. Compare with Mean Force Off ECM to assess ECM-dependent force transmission.',
    },
    'Mean Force Off ECM': {
        'unit': 'pN',
        'depends_on': 'ecm_mask',
        'description': 'Per-cell. Mean force of adhesions whose centroid is outside ECM fibers. NaN if all adhesions are on ECM.',
    },
    'Force Direction vs ECM': {
        'unit': '',
        'depends_on': 'ecm_mask',
        'description': 'Per-cell. Cosine of the angle between the force polarization direction and the nearest ECM fiber (+1 = toward ECM, −1 = away).',
    },
    'Adhesion Orientation Agreement': {
        'unit': '',
        'description': 'Per-cell. How consistently all adhesions within the cell point in the same direction (0–1), weighted by force. 1 = all parallel.',
    },
    'Adhesion ECM Embedding': {
        'unit': 'µm',
        'depends_on': 'ecm_mask',
        'description': 'Per-cell. Mean signed distance from each adhesion centroid to the ECM boundary. Negative = adhesions embedded inside ECM fibers; 0 = on the fiber edge; positive = outside ECM.',
    },
    "Ripley's L (Adhesion Clustering)": {
        'unit': 'µm',
        'description': "Per-cell. Ripley's L(r) averaged over radii 5–50 px. L > 0 = adhesions cluster more than random; L ≈ 0 = random; L < 0 = dispersed.",
    },
    'Adhesion Area': {
        'unit': 'µm²',
        'description': 'Per-adhesion. Pixel area of the focal adhesion.',
    },
    'Adhesion Total Force': {
        'unit': 'pN·µm²',
        'description': 'Per-adhesion. Mean force × *measured* area — total mechanical load the adhesion transmits over the pixels where force could be measured. Unmeasurable pixels are excluded, not counted as zero force.',
    },
    'Adhesion Aspect Ratio': {
        'unit': '',
        'description': 'Per-adhesion. Major axis / minor axis length. Higher = more elongated adhesion.',
    },
    'Adhesion Mean Force': {
        'unit': 'pN',
        'description': 'Per-adhesion. Mean vinculin tension (FRET-derived) over the pixels where force was measurable. Unmeasurable pixels are excluded, not zero-filled; NaN when under half the adhesion was measurable.',
    },
    'Adhesion Max Force': {
        'unit': 'pN',
        'description': 'Per-adhesion. Peak vinculin tension over the measurable pixels. Relevant for threshold-based signaling (e.g., talin unfolding above ~5–7 pN). Capped by the force ceiling set in the FRET tab.',
    },
    'Adhesion Median Force': {
        'unit': 'pN',
        'description': 'Per-adhesion. Median vinculin tension over the measurable pixels. More robust than mean when a few bright pixels dominate.',
    },
    'Adhesion Force Coverage': {
        'unit': 'fraction',
        'description': 'Per-adhesion QC. Fraction of the adhesion where force could be measured (acceptor above threshold, unsaturated, efficiency above the force-ceiling floor). Low values flag under-exposed images whose force numbers should not be trusted; force metrics are NaN below 0.5.',
    },
    'Adhesion Dist to ECM': {
        'unit': 'µm',
        'depends_on': 'ecm_mask',
        'description': 'Per-adhesion. Mean signed distance from adhesion pixels to the ECM boundary. Negative = inside an ECM fiber; 0 = on the fiber edge; positive = outside ECM.',
    },
    'Adhesion Dist to Skeleton': {
        'unit': 'µm',
        'depends_on': 'ecm_mask',
        'description': 'Per-adhesion. Mean distance from adhesion pixels to the ECM skeleton centerline. Always ≥ 0; 0 = sitting on the centerline.',
    },
    'Adhesion Dist to Cell': {
        'unit': 'µm',
        'description': 'Per-adhesion. Mean signed distance from adhesion pixels to the cell boundary. Negative = inside the cell body; 0 = on the cell edge; positive = outside.',
    },
    'Adhesion ECM Overlap Fraction': {
        'unit': 'fraction',
        'depends_on': 'ecm_mask',
        'description': 'Per-adhesion. Fraction of adhesion pixels that lie on or inside an ECM fiber (signed dist ≤ 0). 0 = fully outside, 1 = fully embedded.',
    },
    'Adhesion Alignment Angle': {
        'unit': 'degrees',
        'description': 'Per-adhesion. Angle between the adhesion long axis and the local ECM fiber direction. 0° = perfectly aligned with fiber. Both axes computed in identical arctan2(row, col) convention.',
    },
    'Local Fiber Width': {
        'unit': 'µm (half-width)',
        'depends_on': 'ecm_mask',
        'description': 'Per-adhesion. Half-width of the nearest ECM fiber at the adhesion location, from the skeleton distance transform.',
    },
    'Branch Overlap Count': {
        'unit': 'count',
        'depends_on': 'ecm_mask',
        'description': 'Per-adhesion. Number of distinct ECM skeleton branches the adhesion overlaps with.',
    },
    'Local ECM Curvature': {
        'unit': '1/µm',
        'depends_on': 'ecm_mask',
        'description': 'Per-adhesion. Geometric curvature of the nearest ECM fiber at the adhesion site, using arc-length-parameterized derivatives. Higher = more curved fiber.',
    },
    'ECM Area': {
        'unit': 'µm²',
        'depends_on': 'ecm_mask',
        'description': 'Per-image. Total pixel area of the ECM mask.',
    },
    'Skeleton Length': {
        'unit': 'µm',
        'depends_on': 'ecm_mask',
        'description': 'Per-image. Total length of the ECM centerline skeleton.',
    },
    'Mean Fiber Width': {
        'unit': 'µm (half-width)',
        'depends_on': 'ecm_mask',
        'description': 'Per-image. Mean ECM fiber half-width along the skeleton.',
    },
    'Branch Density': {
        'unit': 'branches/µm²',
        'depends_on': 'ecm_mask',
        'description': 'Per-image. Number of skeleton branches per pixel² of ECM area. Higher = more branched ECM network for the same amount of matrix.',
    },
    'Mean Branch Length': {
        'unit': 'µm',
        'depends_on': 'ecm_mask',
        'description': 'Per-image. Mean length of individual ECM skeleton segments between junctions.',
    },
    'Dead-End Branch Ratio': {
        'unit': 'fraction',
        'depends_on': 'ecm_mask',
        'description': 'Per-image. Fraction of skeleton branches with at least one free tip — junction-to-endpoint plus isolated endpoint-to-endpoint fibers. Higher = more loose fiber ends.',
    },
    'ECM Network Complexity': {
        'unit': 'crossings',
        'depends_on': 'ecm_mask',
        'description': 'Per-image. Total ECM skeleton crossings summed across 7 Sholl shells (10–130 px at the reference pixel size, rescaled to this dataset\'s um/px), centered on up to 20 randomly sampled junction nodes. Higher = more complex, interconnected ECM.',
    },
    'Peak Network Crossings': {
        'unit': 'crossings',
        'depends_on': 'ecm_mask',
        'description': 'Per-image. Maximum ECM skeleton crossings at any single Sholl radius.',
    },
    # Coverage-robust ECM architecture. These read the ECM *intensity* channel
    # rather than the binary mask, so they are not gated by the ECM-mask
    # checkbox — mask quality is not what limits them. They remain subject to
    # O1 root cause #1 (whether that channel is really matrix), which is a
    # question about the acquisition, not the segmentation.
    'ECM Coherence': {
        'unit': '',
        'depends_on': 'ecm_channel',
        'description': 'Per-image. Structure-tensor coherence of the ECM intensity field (0–1). 0 = isotropic texture, 1 = strongly oriented fibres. A ratio of local eigenvalues, so it is invariant to brightness and to how much of the frame is occupied — unlike the skeleton metrics, which track coverage at |rho| up to 0.87.',
    },
    'ECM Orientation Dispersion': {
        'unit': '',
        'depends_on': 'ecm_channel',
        'description': 'Per-image. Circular dispersion of local ECM fibre orientation, gradient-energy weighted (0–1). 0 = every fibre parallel, 1 = orientations uniformly spread. Measures alignment without needing a skeleton.',
    },
    'ECM Texture Contrast': {
        'unit': '',
        'depends_on': 'ecm_channel',
        'description': 'Per-image. GLCM contrast of the ECM intensity, quantised to each image\'s own 1–99 percentile range so absolute brightness drops out. Higher = coarser, more sharply delineated matrix texture.',
    },
    'ECM Gap Density': {
        'unit': 'gaps/µm²',
        'depends_on': 'ecm_mask',
        'description': 'Per-image. Number of connected holes in the ECM mask, normalised by background area. For a near-confluent matrix the gaps carry the structure that the medial axis destroys. Mask-derived, so it is gated with the other ECM-mask metrics — but it is the least coverage-coupled of them (|rho| = 0.19 against 0.79–0.87).',
    },
    'Adhesion–Matrix Angle Deviation': {
        'unit': 'degrees',
        'depends_on': 'ecm_channel',
        'description': 'Per-adhesion. Angle between the adhesion\'s major axis and the local matrix orientation from the structure tensor (0° = adhesion lies along the matrix, 90° = across it). A relative angle, so acquisition rotation cancels, and its reference direction comes from the intensity field rather than the skeleton. Replaces Adhesion Alignment Angle. Reported only for adhesions elongated enough to have a major axis (aspect ratio ≥ 1.5) and sitting where the matrix has enough gradient to define an orientation.',
    },
    'Adhesion Force–Size Slope': {
        'unit': 'pN/µm²',
        'description': 'Per-cell. Slope of adhesion mean force against adhesion area. Mean force is per-sensor tension (intensive), not the adhesion\'s total load, so this asks whether individual vinculin molecules are loaded more heavily in larger adhesions — not the classical total-force-scales-with-area result, which would be tautological here since total_force is defined as mean force × measured area. Insensitive to adhesion count and cell spreading, both of which vary between fields for non-matrix reasons. NaN for cells with fewer than 5 measurable adhesions (34% of cells). Reliability is low (0.145) on this dataset — underpowered at n = 3 v 4, kept because it is valid, not because it is currently decisive.',
    },
    'Adhesion Size (area-weighted)': {
        'unit': 'µm²',
        'description': 'Per-cell. Area-weighted mean adhesion size, Σa²/Σa. Adhesion maturation shows up as a shift in the tail of the size distribution, which a plain median discards; weighting each adhesion by its own area makes this move with the tail without needing an arbitrary "large adhesion" cutoff.',
    },
}

# Documentation for the retired metrics. Kept in METRIC_META so anything that
# looks up a column found in an old CSV still gets an explanation rather than a
# KeyError — and so the reason travels with the number.
for _name, (_tbl, _col, _kind, _why) in RETIRED_METRICS.items():
    METRIC_META.setdefault(_name, {'unit': '', 'description': ''})
    METRIC_META[_name]['retired'] = _kind
    METRIC_META[_name]['retired_reason'] = _why
    METRIC_META[_name]['description'] = (
        f"⛔ RETIRED ({_kind}) — do not use for conclusions. {_why}  "
        f"Still computed and still written to the CSVs as '{_col}'; removed "
        f"from the ranking table and the BH family only. See docs/AUDIT.md O1."
    )
del _name, _tbl, _col, _kind, _why
