# -*- coding: utf-8 -*-
"""
Single-image analysis metrics for the napari pipeline.

Computes per-cell, per-adhesion, and per-image ECM statistics from the
7-channel segmented output and returns tidy DataFrames / dicts suitable
for plotting and batch comparison.

Ported and extended from analysis_pipeline.py — operates on one image
at a time.
"""

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import regionprops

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

_SHOLL_RADII = np.arange(10, 150, 20)  # 7 radii for Sholl analysis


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


# -----------------------------------------------------------------------
# Per-adhesion metrics
# -----------------------------------------------------------------------

def measure_adhesions(image_7ch, max_dist_to_cell=15):
    """
    Compute per-adhesion metrics from a single 7-channel image.

    Returns a DataFrame with one row per adhesion near a cell:
        adhesion_id, centroid_row, centroid_col,
        area, aspect_ratio, mean_force, max_force, median_force,
        total_force,
        dist_to_ecm, dist_to_skeleton, dist_to_cell,
        on_ecm, ecm_overlap_frac,
        alignment_angle, fiber_width, branch_overlap_count,
        local_ecm_curvature
    """
    ch = _extract(image_7ch)
    adhesion_labels = ch['adhesion_labels'].astype(np.int32)
    force_int = ch['force_intensity']
    skeleton_img = ch['ecm_skeleton']
    skel_bin = skeleton_img > 0

    regions = regionprops(adhesion_labels, intensity_image=force_int)

    dist_to_ecm, dist_to_skel, dist_to_cell = _distance_maps(ch)

    # Skeleton KDTree for fiber-width and alignment lookups
    skel_coords = np.column_stack(np.where(skel_bin)) if skel_bin.any() else None
    skel_tree = cKDTree(skel_coords) if skel_coords is not None else None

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

        # Force statistics — ch5 now stores true per-pixel FRET force
        force_px = force_int[coords]
        force_nz = force_px[force_px > 0]
        mean_force   = float(force_px.mean())
        max_force    = float(force_px.max())
        median_force = float(np.median(force_nz)) if len(force_nz) > 0 else 0.0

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
        alignment_angle = np.nan
        if skel_tree is not None and d_skel <= 20:
            centroid = np.array(region.centroid)
            nearby_idx = skel_tree.query_ball_point(centroid, r=10)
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

        # Fiber width: skeleton intensity at nearest skeleton pixel
        fiber_width = 0.0
        if skel_tree is not None:
            centroid = np.array(region.centroid)
            _, nearest_idx = skel_tree.query(centroid)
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
            if dist_to_nearest <= 20:
                nearest_pt = skel_coords[nearest_idx]
                for bid, pc in branch_coords_map.items():
                    dists = np.linalg.norm(pc - nearest_pt, axis=1)
                    min_idx = np.argmin(dists)
                    if dists[min_idx] < 2:
                        local_ecm_curvature = float(branch_curvatures[bid][min_idx])
                        break

        rows.append({
            'adhesion_id':         region.label,
            'centroid_row':        float(region.centroid[0]),
            'centroid_col':        float(region.centroid[1]),
            'area':                region.area,
            'aspect_ratio':        float(ar),
            'mean_force':          mean_force,
            'max_force':           max_force,
            'median_force':        median_force,
            'total_force':         mean_force * region.area,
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

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------
# Per-cell metrics
# -----------------------------------------------------------------------

def _morans_i(centroids, forces, threshold=50):
    """
    Compute Moran's I for spatial autocorrelation of force at adhesion sites.

    Uses a binary spatial weight matrix (1 if within threshold pixels, else 0).
    Self-contained — no PySAL dependency.

    Returns float (Moran's I) or nan if insufficient variation or connectivity.
    """
    n = len(forces)
    if n < 3:
        return np.nan
    z = forces - forces.mean()
    if np.std(z) == 0:
        return np.nan

    tree = cKDTree(centroids)
    pairs = list(tree.query_pairs(threshold))
    if len(pairs) == 0:
        return np.nan

    W = np.zeros((n, n))
    for i, j in pairs:
        W[i, j] = W[j, i] = 1.0
    W_sum = W.sum()

    return float((n / W_sum) * (z @ W @ z) / (z @ z))


def measure_cells(image_7ch, min_cell_area=500, compute_morans=False):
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
        ripleys_l, morans_i

    Parameters
    ----------
    compute_morans : bool
        Moran's I is expensive for large cell counts; disabled by default
        for interactive viewer speed.  Set True for batch analysis.
    """
    ch = _extract(image_7ch)
    cell_labels = ch['cell_labels'].astype(np.int32)
    ecm_mask = ch['ecm_mask'] > 0
    force_int = ch['force_intensity']
    adhesion_labels = ch['adhesion_labels'].astype(np.int32)

    force_regions = regionprops(adhesion_labels, intensity_image=force_int)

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
        if area < min_cell_area:
            continue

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

        # Force statistics (pixel-level mean across all adhesion pixels in cell)
        force_vals = force_int[mask]
        force_nz = force_vals[force_vals > 0]
        mean_force    = float(np.mean(force_nz)) if len(force_nz) > 0 else 0.0
        force_std_val = float(np.std(force_nz))  if len(force_nz) > 1 else 0.0

        # Derived cell-level force metrics
        adhesion_density = n_adh / area if area > 0 else 0.0
        total_adhesion_force = float(sum(
            r.intensity_mean * r.area for r in cell_adhesions))
        force_per_cell_area = total_adhesion_force / area if area > 0 else 0.0

        # On-ECM vs off-ECM mean force (per-adhesion mean, split by ecm_overlap_frac)
        on_forces  = [r.intensity_mean for r in cell_adhesions
                      if dist_to_ecm[int(r.centroid[0]), int(r.centroid[1])] <= 0]
        off_forces = [r.intensity_mean for r in cell_adhesions
                      if dist_to_ecm[int(r.centroid[0]), int(r.centroid[1])] > 0]
        mean_force_on_ecm  = float(np.mean(on_forces))  if on_forces  else np.nan
        mean_force_off_ecm = float(np.mean(off_forces)) if off_forces else np.nan

        # Force polarization index
        total_f = 0.0
        polarization = 0.0
        force_centroid = centroid.copy()
        if n_adh > 0:
            adh_centroids = np.array([r.centroid for r in cell_adhesions])
            adh_forces = np.array([r.intensity_mean for r in cell_adhesions])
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

        # Force-ECM alignment cosine
        ecm_align_cos = np.nan
        if nearest_ecm_idx is not None and n_adh > 0 and total_f > 0:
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

        # Orientation coherence (nematic order R), force-weighted
        orientation_coherence = np.nan
        if n_adh >= 3:
            orientations = np.array([r.orientation for r in cell_adhesions])
            adh_forces_arr = np.array([r.intensity_mean for r in cell_adhesions])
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
                cell_area_f = float(area)
                centroids_xy = np.column_stack([
                    adh_centroids_arr[:, 1] - x_min,
                    adh_centroids_arr[:, 0] - y_min,
                ])
                radii = np.linspace(5, 50, 10)
                Kest = _RipleysKEstimator(
                    area=cell_area_f, x_max=width, y_max=height,
                    x_min=0, y_min=0)
                k_vals = Kest(data=centroids_xy, radii=radii, mode='none')
                l_vals = np.sqrt(np.maximum(k_vals, 0) / np.pi) - radii
                ripleys_l = float(np.mean(l_vals))
            except Exception:
                pass

        # Moran's I (gated — expensive for many cells)
        morans_i_val = np.nan
        if compute_morans and n_adh >= 3:
            adh_centroids_arr = np.array([r.centroid for r in cell_adhesions])
            adh_forces_arr = np.array([r.intensity_mean for r in cell_adhesions])
            morans_i_val = _morans_i(adh_centroids_arr, adh_forces_arr)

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
            'morans_i':              morans_i_val,
        })

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------
# ECM topology metrics (per image)
# -----------------------------------------------------------------------

def measure_ecm(image_7ch):
    """
    Compute ECM-level metrics from a single 7-channel image.

    Returns a dict with:
        ecm_area, skeleton_length, mean_fiber_width, branch_points,
        n_branches, branch_density, mean_branch_length,
        dead_end_ratio, sholl_auc, sholl_peak

    skan-dependent keys are NaN when skan is not installed.
    """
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
                branch_density = (n_branches / total_length
                                  if total_length > 0 else 0.0)
                mean_branch_length = float(bd['branch-distance'].mean())
                type_counts = bd['branch-type'].value_counts(normalize=True)
                dead_end_ratio = float(type_counts.get(1, 0))

                # Sholl on full-image skeleton using junction points as centers.
                # Junction nodes (degree > 2) are biologically meaningful centers
                # for network complexity measurements.  Falls back to evenly-spaced
                # skeleton points if the network has no junctions (isolated fibers).
                if _sholl_analysis is not None:
                    skel_coords = np.column_stack(np.where(skel_bin))
                    junction_mask = skel_obj.degrees > 2
                    junction_coords = skel_obj.coordinates[junction_mask].astype(int)
                    if len(junction_coords) >= 1:
                        sample_pts = junction_coords[:5]
                    else:
                        sample_pts = skel_coords[::max(1, len(skel_coords) // 5)][:5]

                    profiles = []
                    for center in sample_pts:
                        try:
                            _, _, counts = _sholl_analysis(
                                skel_obj, center=tuple(center),
                                shells=_SHOLL_RADII)
                            profiles.append(counts)
                        except Exception:
                            pass
                    if profiles:
                        mean_profile = np.mean(profiles, axis=0)
                        sholl_auc  = float(np.sum(mean_profile))
                        sholl_peak = float(np.max(mean_profile))
        except Exception:
            pass

    return {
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


# -----------------------------------------------------------------------
# Registry of available metrics for the UI
# -----------------------------------------------------------------------

METRIC_REGISTRY = {
    # Per-cell
    'Cell Area':                          ('cells', 'area'),
    'Cell ECM Coverage':                  ('cells', 'ecm_coverage'),
    'Cell Adhesion Count':                ('cells', 'n_adhesions'),
    'Adhesion Density':                   ('cells', 'adhesion_density'),
    'Force per Cell Area':                ('cells', 'force_per_cell_area'),
    'Adhesions on ECM (fraction)':        ('cells', 'adhesions_on_ecm_frac'),
    'Cell Mean Force':                    ('cells', 'mean_force'),
    'Within-Cell Force Heterogeneity':    ('cells', 'force_std'),
    'Cell Force Polarization':            ('cells', 'force_polarization'),
    'Mean Force On ECM':                  ('cells', 'mean_force_on_ecm'),
    'Mean Force Off ECM':                 ('cells', 'mean_force_off_ecm'),
    'Force Direction vs ECM':             ('cells', 'ecm_alignment_cosine'),
    'Adhesion Orientation Agreement':     ('cells', 'orientation_coherence'),
    'Adhesion ECM Embedding':             ('cells', 'mean_adhesion_ecm_gap'),
    "Ripley's L (Adhesion Clustering)":   ('cells', 'ripleys_l'),
    "Moran's I (Force Clustering)":       ('cells', 'morans_i'),
    # Per-adhesion
    'Adhesion Area':                      ('adhesions', 'area'),
    'Adhesion Total Force':               ('adhesions', 'total_force'),
    'Adhesion Aspect Ratio':              ('adhesions', 'aspect_ratio'),
    'Adhesion Mean Force':                ('adhesions', 'mean_force'),
    'Adhesion Max Force':                 ('adhesions', 'max_force'),
    'Adhesion Median Force':              ('adhesions', 'median_force'),
    'Adhesion Dist to ECM':               ('adhesions', 'dist_to_ecm'),
    'Adhesion Dist to Skeleton':          ('adhesions', 'dist_to_skeleton'),
    'Adhesion Dist to Cell':              ('adhesions', 'dist_to_cell'),
    'Adhesion ECM Overlap Fraction':      ('adhesions', 'ecm_overlap_frac'),
    'Adhesion Alignment Angle':           ('adhesions', 'alignment_angle'),
    'Local Fiber Width':                  ('adhesions', 'fiber_width'),
    'Branch Overlap Count':               ('adhesions', 'branch_overlap_count'),
    'Local ECM Curvature':                ('adhesions', 'local_ecm_curvature'),
    # Per-image ECM
    'ECM Area':                           ('ecm', 'ecm_area'),
    'Skeleton Length':                    ('ecm', 'skeleton_length'),
    'Mean Fiber Width':                   ('ecm', 'mean_fiber_width'),
    'Branch Density':                     ('ecm', 'branch_density'),
    'Mean Branch Length':                 ('ecm', 'mean_branch_length'),
    'Dead-End Branch Ratio':              ('ecm', 'dead_end_ratio'),
    'ECM Network Complexity':             ('ecm', 'sholl_auc'),
    'Peak Network Crossings':             ('ecm', 'sholl_peak'),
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
    "Moran's I (Force Clustering)":    'strip_box',
    # Per-image ECM — very small N → strip+box shows every image
    'ECM Area':                        'strip_box',
    'Skeleton Length':                 'strip_box',
    'Mean Fiber Width':                'strip_box',
    'Branch Density':                  'strip_box',
    'Mean Branch Length':              'strip_box',
    'Dead-End Branch Ratio':           'strip_box',
    'ECM Network Complexity':          'strip_box',
    'Peak Network Crossings':          'strip_box',
}

# Per-metric unit and description.
# unit: string appended to axis labels, e.g. "px²" → "Cell Area (px²)"
# description: shown in the UI when a batch metric is plotted
# Distances/lengths are in pixels (1 px = 0.18 µm at standard acquisition).
METRIC_META = {
    'Cell Area': {
        'unit': 'px²',
        'description': 'Per-cell. Total pixel area of the segmented cell body.',
    },
    'Cell ECM Coverage': {
        'unit': 'fraction',
        'description': 'Per-cell. Fraction of the cell footprint overlapping ECM (0–1). Higher = more cell sitting on matrix.',
    },
    'Cell Adhesion Count': {
        'unit': 'count',
        'description': 'Per-cell. Number of focal adhesions found inside the cell.',
    },
    'Adhesion Density': {
        'unit': 'adhesions/px²',
        'description': 'Per-cell. Number of adhesions divided by cell area. Normalizes adhesion count for cell size.',
    },
    'Force per Cell Area': {
        'unit': 'pN/px²',
        'description': 'Per-cell. Total contractile force of all adhesions divided by cell area. Measures overall force engagement normalized by cell spread.',
    },
    'Adhesions on ECM (fraction)': {
        'unit': 'fraction',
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
        'description': 'Per-cell. Mean force of adhesions whose centroid is on or inside an ECM fiber. Compare with Mean Force Off ECM to assess ECM-dependent force transmission.',
    },
    'Mean Force Off ECM': {
        'unit': 'pN',
        'description': 'Per-cell. Mean force of adhesions whose centroid is outside ECM fibers. NaN if all adhesions are on ECM.',
    },
    'Force Direction vs ECM': {
        'unit': '',
        'description': 'Per-cell. Cosine of the angle between the force polarization direction and the nearest ECM fiber (+1 = toward ECM, −1 = away).',
    },
    'Adhesion Orientation Agreement': {
        'unit': '',
        'description': 'Per-cell. How consistently all adhesions within the cell point in the same direction (0–1), weighted by force. 1 = all parallel.',
    },
    'Adhesion ECM Embedding': {
        'unit': 'px',
        'description': 'Per-cell. Mean signed distance from each adhesion centroid to the ECM boundary. Negative = adhesions embedded inside ECM fibers; 0 = on the fiber edge; positive = outside ECM.',
    },
    "Ripley's L (Adhesion Clustering)": {
        'unit': 'px',
        'description': "Per-cell. Ripley's L(r) averaged over radii 5–50 px. L > 0 = adhesions cluster more than random; L ≈ 0 = random; L < 0 = dispersed.",
    },
    "Moran's I (Force Clustering)": {
        'unit': '',
        'description': "Per-cell. Moran's I spatial autocorrelation of adhesion force (−1 to +1). +1 = high-force adhesions cluster together; 0 = no pattern; −1 = checkerboard. Computed only in batch mode.",
    },
    'Adhesion Area': {
        'unit': 'px²',
        'description': 'Per-adhesion. Pixel area of the focal adhesion.',
    },
    'Adhesion Total Force': {
        'unit': 'pN·px²',
        'description': 'Per-adhesion. Mean force × area — total mechanical load the adhesion transmits. Larger adhesions with high mean force score highest.',
    },
    'Adhesion Aspect Ratio': {
        'unit': '',
        'description': 'Per-adhesion. Major axis / minor axis length. Higher = more elongated adhesion.',
    },
    'Adhesion Mean Force': {
        'unit': 'pN',
        'description': 'Per-adhesion. Mean vinculin tension (FRET-derived) within the adhesion.',
    },
    'Adhesion Max Force': {
        'unit': 'pN',
        'description': 'Per-adhesion. Peak vinculin tension within the adhesion. Relevant for threshold-based signaling (e.g., talin unfolding above ~5–7 pN).',
    },
    'Adhesion Median Force': {
        'unit': 'pN',
        'description': 'Per-adhesion. Median vinculin tension within the adhesion. More robust than mean when a few bright pixels dominate.',
    },
    'Adhesion Dist to ECM': {
        'unit': 'px',
        'description': 'Per-adhesion. Mean signed distance from adhesion pixels to the ECM boundary. Negative = inside an ECM fiber; 0 = on the fiber edge; positive = outside ECM.',
    },
    'Adhesion Dist to Skeleton': {
        'unit': 'px',
        'description': 'Per-adhesion. Mean distance from adhesion pixels to the ECM skeleton centerline. Always ≥ 0; 0 = sitting on the centerline.',
    },
    'Adhesion Dist to Cell': {
        'unit': 'px',
        'description': 'Per-adhesion. Mean signed distance from adhesion pixels to the cell boundary. Negative = inside the cell body; 0 = on the cell edge; positive = outside.',
    },
    'Adhesion ECM Overlap Fraction': {
        'unit': 'fraction',
        'description': 'Per-adhesion. Fraction of adhesion pixels that lie on or inside an ECM fiber (signed dist ≤ 0). 0 = fully outside, 1 = fully embedded.',
    },
    'Adhesion Alignment Angle': {
        'unit': 'degrees',
        'description': 'Per-adhesion. Angle between the adhesion long axis and the local ECM fiber direction. 0° = perfectly aligned with fiber. Both axes computed in identical arctan2(row, col) convention.',
    },
    'Local Fiber Width': {
        'unit': 'px (half-width)',
        'description': 'Per-adhesion. Half-width of the nearest ECM fiber at the adhesion location, from the skeleton distance transform.',
    },
    'Branch Overlap Count': {
        'unit': 'count',
        'description': 'Per-adhesion. Number of distinct ECM skeleton branches the adhesion overlaps with.',
    },
    'Local ECM Curvature': {
        'unit': '1/px',
        'description': 'Per-adhesion. Geometric curvature of the nearest ECM fiber at the adhesion site, using arc-length-parameterized derivatives. Higher = more curved fiber.',
    },
    'ECM Area': {
        'unit': 'px²',
        'description': 'Per-image. Total pixel area of the ECM mask.',
    },
    'Skeleton Length': {
        'unit': 'px',
        'description': 'Per-image. Total length of the ECM centerline skeleton.',
    },
    'Mean Fiber Width': {
        'unit': 'px (half-width)',
        'description': 'Per-image. Mean ECM fiber half-width along the skeleton.',
    },
    'Branch Density': {
        'unit': 'branches/px',
        'description': 'Per-image. Number of skeleton branches per pixel of total skeleton length. Higher = more branched ECM network.',
    },
    'Mean Branch Length': {
        'unit': 'px',
        'description': 'Per-image. Mean length of individual ECM skeleton segments between junctions.',
    },
    'Dead-End Branch Ratio': {
        'unit': 'fraction',
        'description': 'Per-image. Fraction of skeleton branches that end at a free tip rather than a junction. Higher = more loose fiber ends.',
    },
    'ECM Network Complexity': {
        'unit': 'crossings',
        'description': 'Per-image. Total ECM skeleton crossings summed across Sholl radii (10–130 px), centered on junction nodes. Higher = more complex, interconnected ECM.',
    },
    'Peak Network Crossings': {
        'unit': 'crossings',
        'description': 'Per-image. Maximum ECM skeleton crossings at any single Sholl radius.',
    },
}
