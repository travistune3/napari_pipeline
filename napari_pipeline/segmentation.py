# -*- coding: utf-8 -*-
"""
Segmentation utilities for the napari pipeline.

Post-classification processing: mask extraction, skeletonization,
force masking, and 7-channel output assembly.
"""

import numpy as np
import scipy.ndimage
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize, closing, disk
from skimage.segmentation import relabel_sequential

# Pixel size the built-in area/radius defaults below (min_cell_area=5000,
# min_adhesion_area=15, cell_closing_radius=5, cell_min_d_max=8) were tuned
# at. Datasets shot at a different um/px need these rescaled — see
# scale_px_area / scale_px_linear — so the same *physical* structure size is
# used regardless of camera/magnification.
REFERENCE_PIXEL_SIZE_UM = 0.18


def scale_px_linear(value_px, pixel_size_um, reference_pixel_size_um=REFERENCE_PIXEL_SIZE_UM):
    """Rescale a pixel-space length (e.g. a radius) tuned at reference_pixel_size_um
    to the equivalent pixel count at pixel_size_um, preserving physical size."""
    return value_px * (reference_pixel_size_um / pixel_size_um)


def scale_px_area(value_px2, pixel_size_um, reference_pixel_size_um=REFERENCE_PIXEL_SIZE_UM):
    """Rescale a pixel-space area tuned at reference_pixel_size_um to the
    equivalent pixel count at pixel_size_um, preserving physical area."""
    return value_px2 * (reference_pixel_size_um / pixel_size_um) ** 2


def compute_force_intensity(force_raw, adhesion_labels):
    """
    Return per-pixel force values masked to adhesion regions.

    Parameters
    ----------
    force_raw : ndarray (H, W)
        Raw force/tension sensor intensity image (per-pixel FRET force).
    adhesion_labels : ndarray (H, W)
        Instance-labeled adhesion mask (0 = background, 1..N = adhesions).

    Returns
    -------
    output : ndarray (H, W)
        force_raw values inside adhesion regions, zero outside.
        Downstream consumers derive mean/max/median via regionprops
        rather than reading a pre-averaged value.

        The three states are unambiguous because the force LUT bottoms out at
        0.0986 pN — a real measured force can never be exactly 0:
            0.0    — not inside an adhesion
            NaN    — inside an adhesion, force not measurable
            finite — inside an adhesion, measured force in pN
        NaN propagates through the np.where, which is intentional.
    """
    return np.where(adhesion_labels > 0, force_raw, 0.0).astype(force_raw.dtype)


def _merge_small_fragments(labels, min_area):
    """
    Merge sub-threshold labelled fragments into the neighbour they touch.

    Watershed over-segmentation leaves slivers along the ridge between two
    cells. Deleting them outright punches holes into otherwise-valid cells, so
    a fragment that touches another label is absorbed into its nearest
    neighbour (same nearest-label EDT pattern as :func:`_split_fused_cells`);
    only genuinely isolated fragments — real debris — are removed.

    Parameters
    ----------
    labels : ndarray int32 (H, W)
        Instance labels; modified in place and returned.
    min_area : float
        Fragments smaller than this (px²) are merged or deleted.

    Returns
    -------
    ndarray int32 (H, W)
    """
    small = [r.label for r in regionprops(labels) if r.area < min_area]
    if not small:
        return labels

    survivors = np.where(np.isin(labels, small), 0, labels)
    if not survivors.any():
        # Nothing large enough survives — every fragment is isolated debris.
        labels[np.isin(labels, small)] = 0
        return labels

    _, idx = scipy.ndimage.distance_transform_edt(
        survivors == 0, return_indices=True,
    )
    nearest = survivors[idx[0], idx[1]]

    structure = np.ones((3, 3), dtype=bool)
    for lbl in small:
        frag = labels == lbl
        border = scipy.ndimage.binary_dilation(frag, structure) & ~frag
        if survivors[border].any():
            # Touches a surviving cell — absorb rather than punch a hole.
            labels[frag] = nearest[frag]
        else:
            labels[frag] = 0
    return labels


def _split_fused_cells(blob, min_cell_area, erode_frac, min_peak_ratio,
                       min_d_max):
    """
    Conservatively split a dumbbell-shaped fused-cell blob into lobes.

    Operates on a single connected component (bbox-cropped). Erodes the
    blob by a fraction of its own inscribed radius to reveal cores; if
    two or more cores survive viability checks (size + EDT peak height),
    the original blob is partitioned by nearest-core assignment.

    Parameters
    ----------
    blob : ndarray bool (H, W)
        Binary mask of one cell connected component (bbox crop).
    min_cell_area : int
        Minimum area (px²) each surviving lobe must cover.
    erode_frac : float
        Erosion radius as a fraction of the blob's ``d_max`` (max EDT).
        Higher values split only deep, well-defined necks.
    min_peak_ratio : float
        Each lobe's local EDT peak must be ≥ ``min_peak_ratio × d_max``.
    min_d_max : float
        Minimum ``d_max`` (px) required to consider splitting at all.

    Returns
    -------
    ndarray int32 (H, W)
        Labels 1..N_lobes within the blob, 0 outside. If no split is
        warranted, all blob pixels get label 1.
    """
    result = np.zeros(blob.shape, dtype=np.int32)

    dist = scipy.ndimage.distance_transform_edt(blob)
    d_max = float(dist.max()) if blob.any() else 0.0

    if d_max < min_d_max:
        result[blob] = 1
        return result

    core = dist > (erode_frac * d_max)
    core_labels = label(core).astype(np.int32)
    if core_labels.max() < 2:
        result[blob] = 1
        return result

    peak_floor = min_peak_ratio * d_max
    viable = np.zeros_like(core_labels)
    next_id = 1
    for region in regionprops(core_labels):
        if region.area < min_cell_area:
            continue
        r0, c0, r1, c1 = region.bbox
        region_mask = core_labels[r0:r1, c0:c1] == region.label
        if dist[r0:r1, c0:c1][region_mask].max() < peak_floor:
            continue
        viable[core_labels == region.label] = next_id
        next_id += 1

    n_lobes = next_id - 1
    if n_lobes < 2:
        result[blob] = 1
        return result

    _, idx = scipy.ndimage.distance_transform_edt(
        viable == 0, return_indices=True,
    )
    nearest = viable[idx[0], idx[1]]
    result[blob] = nearest[blob]
    return result


def _instance_cells(cell_filled, min_cell_area,
                    erode_frac=0.6, min_peak_ratio=0.5, min_d_max=8):
    """
    Instance-label a filled binary cell mask, splitting obvious fusions.

    One connected component starts as one cell. Blobs smaller than
    ``min_cell_area`` are removed as debris. Blobs that look like two
    cell bodies joined by a clear neck (dumbbell shape) are split via
    :func:`_split_fused_cells`; oblong, lumpy, or spur-bearing blobs pass
    through unchanged.

    Parameters
    ----------
    cell_filled : ndarray bool (H, W)
    min_cell_area : int
    erode_frac : float
        Fraction of each blob's ``d_max`` used as erosion radius. Set to
        ``0`` or ``None`` to disable splitting entirely.
    min_peak_ratio : float
        Per-lobe EDT peak height required, relative to parent ``d_max``.
    min_d_max : float
        Minimum blob inscribed radius (px) before splitting is attempted.

    Returns
    -------
    labels : ndarray int32 (H, W)
    """
    if not cell_filled.any():
        return np.zeros(cell_filled.shape, dtype=np.int32)

    labels = label(cell_filled).astype(np.int32)
    for region in regionprops(labels):
        if region.area < min_cell_area:
            labels[labels == region.label] = 0

    if erode_frac and erode_frac > 0:
        next_label = int(labels.max()) + 1
        for region in regionprops(labels):
            r0, c0, r1, c1 = region.bbox
            blob = (labels[r0:r1, c0:c1] == region.label)
            split = _split_fused_cells(
                blob, min_cell_area, erode_frac, min_peak_ratio, min_d_max,
            )
            n_lobes = int(split.max())
            if n_lobes <= 1:
                continue
            labels[r0:r1, c0:c1][blob] = 0
            for lobe_id in range(1, n_lobes + 1):
                labels[r0:r1, c0:c1][split == lobe_id] = next_label
                next_label += 1

        # Post-split cleanup: an under-sized lobe here is a split artifact
        # inside a real cell, not debris (that was already removed above), so
        # merge it back into its neighbour instead of zeroing it.
        labels = _merge_small_fragments(labels, min_cell_area)

    labels, _, _ = relabel_sequential(labels)
    return labels.astype(np.int32)


def _instance_cells_nuclear(cell_filled, nuclei_2d, ecm_pred, min_cell_area,
                            pixel_size_um=REFERENCE_PIXEL_SIZE_UM):
    """
    Nuclear-seeded watershed for cell instance segmentation.

    Uses nuclear peaks as watershed seeds so each nucleus generates exactly
    one cell label.  ECM-contaminated nuclei are suppressed before seeding.
    Falls back to _instance_cells when no seeds are found.

    The seed-smoothing sigma and minimum seed separation are expressed in
    *reference* pixels (tuned at REFERENCE_PIXEL_SIZE_UM) and pegged to
    pixel_size_um so the same physical nucleus spacing is enforced regardless
    of camera/magnification.
    """
    from scipy.ndimage import gaussian_filter
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    seed_sigma = scale_px_linear(3.0, pixel_size_um)
    seed_min_distance = max(1, int(round(scale_px_linear(20, pixel_size_um))))

    nuclei_clean = np.asarray(nuclei_2d, dtype=np.float32) * (ecm_pred == 0)
    nuclei_smooth = gaussian_filter(nuclei_clean, sigma=seed_sigma)

    # exclude_border=False: the default drops peaks within min_distance of the
    # frame edge, so an edge nucleus produces no seed and its cell either
    # merges into a neighbour or disappears.
    coords = peak_local_max(
        nuclei_smooth, min_distance=seed_min_distance,
        exclude_border=False,
        labels=cell_filled.astype(bool))

    if len(coords) == 0:
        return _instance_cells(cell_filled, min_cell_area)

    markers = np.zeros(cell_filled.shape, dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i

    dist = scipy.ndimage.distance_transform_edt(cell_filled)
    labels = watershed(-dist, markers, mask=cell_filled).astype(np.int32)

    # Watershed fragments are slivers of real cells, not debris — absorb them
    # into the neighbour they touch rather than zeroing them, which would
    # leave holes in the surviving cell masks.
    labels = _merge_small_fragments(labels, min_cell_area)

    labels, _, _ = relabel_sequential(labels)
    return labels.astype(np.int32)


def _split_adhesion_branches(blob):
    """
    Split a binary adhesion blob at skeleton branch points.

    A branch point is a skeleton pixel connected to 3 or more other skeleton
    pixels (e.g. the junction of a V- or Y-shaped merged adhesion pair).
    Removing branch points breaks the skeleton into separate arms; each blob
    pixel is then assigned to its nearest arm by Euclidean distance.

    Parameters
    ----------
    blob : ndarray bool (H, W)
        Binary mask of one adhesion connected component (bounding-box crop).

    Returns
    -------
    ndarray int32 (H, W)
        Labels 1..N_arms within the blob, 0 outside.
        If no branch points exist, all blob pixels get label 1.
    """
    skel = skeletonize(blob)

    # Count skeleton neighbors in a 3x3 window (includes self).
    # A branch point has >=3 neighbors, so neighbor_count >= 4.
    neighbor_count = scipy.ndimage.convolve(
        skel.astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        mode='constant', cval=0,
    )
    branch_points = skel & (neighbor_count >= 4)

    if not branch_points.any():
        result = np.zeros(blob.shape, dtype=np.int32)
        result[blob] = 1
        return result

    # Remove branch points → skeleton splits into disconnected arms
    skel_arms = skel & ~branch_points
    arm_labels = label(skel_arms).astype(np.int32)
    n_arms = int(arm_labels.max())

    if n_arms <= 1:
        result = np.zeros(blob.shape, dtype=np.int32)
        result[blob] = 1
        return result

    # Classify arms as real (>= 10 skeleton px) or spur (artifact).
    # Spurs are absorbed into the nearest real arm via Voronoi expansion
    # rather than suppressing the whole split.
    min_arm_skel = 10
    real_arms = [a for a in range(1, n_arms + 1)
                 if np.sum(arm_labels == a) >= min_arm_skel]

    if len(real_arms) < 2:
        # Fewer than 2 real arms — no genuine junction, leave as one label
        result = np.zeros(blob.shape, dtype=np.int32)
        result[blob] = 1
        return result

    # Build a remapped label array using only real arm pixels as seeds.
    # Spur pixels are left as 0 and will expand into the nearest real arm.
    arm_labels_real = np.zeros_like(arm_labels)
    for new_id, arm_id in enumerate(real_arms, start=1):
        arm_labels_real[arm_labels == arm_id] = new_id

    known = arm_labels_real > 0
    _, idx = scipy.ndimage.distance_transform_edt(
        ~known, return_indices=True,
    )
    nearest_arm = arm_labels_real[idx[0], idx[1]]

    result = np.zeros(blob.shape, dtype=np.int32)
    result[blob] = nearest_arm[blob]
    return result


def extract_masks(ecm_pred, cell_pred, adhesion_pred,
                  nuclei_2d=None,
                  min_cell_area=5000,
                  min_adhesion_area=15,
                  cell_closing_radius=5,
                  cell_erode_frac=0.6,
                  cell_min_peak_ratio=0.5,
                  cell_min_d_max=8,
                  pixel_size_um=REFERENCE_PIXEL_SIZE_UM):
    """
    Post-process pixel classification output into analysis-ready masks.

    Parameters
    ----------
    ecm_pred : ndarray (H, W)
        Binary ECM prediction.
    cell_pred : ndarray (H, W)
        Binary cell prediction.
    adhesion_pred : ndarray (H, W)
        Binary adhesion prediction.
    nuclei_2d : ndarray (H, W) or None
        Nuclear stain projection.  When provided, nuclear-seeded watershed
        is used for cell instance segmentation instead of the dumbbell-split
        approach.
    min_cell_area : int
        Blobs smaller than this (px²) are removed as cell debris.
    min_adhesion_area : int
        Adhesion regions smaller than this (px²) are removed.
    cell_closing_radius : int
        Radius (px) of the disk used to close striation gaps in the cell
        mask before hole-filling. 0 disables closing.
    cell_erode_frac : float
        Fraction of each cell blob's inscribed radius used as an erosion
        threshold when detecting fused dumbbell-shaped cells. Set ``0``
        to disable all cell splitting.
    cell_min_peak_ratio : float
        Per-lobe EDT peak ratio required to accept a split (each lobe's
        local inscribed radius relative to the parent blob's ``d_max``).
    cell_min_d_max : float
        Minimum blob inscribed radius (px) before cell splitting is
        attempted; thinner blobs are left as one label.

    Returns
    -------
    dict with keys:
        'ecm_mask'       : ndarray int32 (H, W)
        'ecm_skeleton'   : ndarray float32 (H, W) — skeleton weighted by width
        'cell_labels'    : ndarray int32 (H, W) — instance labels
        'adhesion_labels': ndarray int32 (H, W) — instance labels
    """
    # ECM
    ecm_mask = np.asarray(ecm_pred > 0, dtype=np.int32)
    ecm_skel_bin = skeletonize(ecm_mask > 0)
    width_map = scipy.ndimage.distance_transform_edt(ecm_mask)
    ecm_skeleton = (ecm_skel_bin * width_map).astype(np.float32)

    # Cells: close striation gaps → fill holes → instance label
    cell_binary = cell_pred > 0
    if cell_closing_radius > 0:
        # Grayscale `closing` on a boolean image == binary closing; skimage
        # deprecated `binary_closing` in 0.26 (removal in 0.28).
        # disk() needs an int radius — a float (e.g. 4.15 from pixel-size
        # rescaling) yields an even-sized footprint with no centre pixel,
        # which shifts the closed mask by half a pixel.
        cell_binary = closing(
            cell_binary, disk(int(round(cell_closing_radius))))
    cell_filled = scipy.ndimage.binary_fill_holes(cell_binary)
    if nuclei_2d is not None:
        cell_labels = _instance_cells_nuclear(
            cell_filled, nuclei_2d, ecm_pred, min_cell_area,
            pixel_size_um=pixel_size_um)
    else:
        cell_labels = _instance_cells(
            cell_filled, min_cell_area,
            erode_frac=cell_erode_frac,
            min_peak_ratio=cell_min_peak_ratio,
            min_d_max=cell_min_d_max,
        )

    # Adhesions: connected components → remove small regions → split V-junctions
    adh_binary = np.asarray(adhesion_pred > 0, dtype=np.int32)
    adh_labels = label(adh_binary).astype(np.int32)
    for region in regionprops(adh_labels):
        if region.area < min_adhesion_area:
            adh_labels[adh_labels == region.label] = 0

    # Split branching (V/Y-shaped) blobs at skeleton branch points
    next_label = int(adh_labels.max()) + 1
    for region in regionprops(adh_labels):
        r0, c0, r1, c1 = region.bbox
        blob = (adh_labels[r0:r1, c0:c1] == region.label)
        split = _split_adhesion_branches(blob)
        n_arms = int(split.max())
        if n_arms <= 1:
            continue
        adh_labels[r0:r1, c0:c1][blob] = 0
        for arm_id in range(1, n_arms + 1):
            adh_labels[r0:r1, c0:c1][split == arm_id] = next_label
            next_label += 1

    adh_labels, _, _ = relabel_sequential(adh_labels)
    adhesion_labels = adh_labels.astype(np.int32)

    return {
        'ecm_mask':        ecm_mask,
        'ecm_skeleton':    ecm_skeleton,
        'cell_labels':     cell_labels,
        'adhesion_labels': adhesion_labels,
    }


def assemble_output(collagen, ecm_mask, ecm_skeleton, actinin,
                    cell_labels, force_intensity, adhesion_labels):
    """
    Assemble the standard 7-channel output array.

    Parameters
    ----------
    collagen, ecm_mask, ecm_skeleton, actinin, cell_labels,
    force_intensity, adhesion_labels : ndarray (H, W)

    Returns
    -------
    ndarray float32 (H, W, 7)
        Ch 0: collagen, Ch 1: ECM mask, Ch 2: ECM skeleton,
        Ch 3: actinin, Ch 4: cell labels, Ch 5: force intensity,
        Ch 6: adhesion labels (instance labeled).
    """
    return np.stack([
        collagen.astype(np.float32),
        ecm_mask.astype(np.float32),
        ecm_skeleton.astype(np.float32),
        actinin.astype(np.float32),
        cell_labels.astype(np.float32),
        force_intensity.astype(np.float32),
        adhesion_labels.astype(np.float32),
    ], axis=-1)


def postprocess_pipeline(ecm_pred, cell_pred, adhesion_pred,
                         actinin, collagen, force,
                         nuclei_2d=None,
                         min_cell_area=5000,
                         min_adhesion_area=15,
                         cell_closing_radius=5,
                         cell_erode_frac=0.6,
                         cell_min_peak_ratio=0.5,
                         cell_min_d_max=8,
                         pixel_size_um=REFERENCE_PIXEL_SIZE_UM):
    """
    Run the full post-classification pipeline in one call.

    Parameters
    ----------
    ecm_pred : ndarray (H, W)
        Binary ECM prediction.
    cell_pred : ndarray (H, W)
        Binary cell prediction.
    adhesion_pred : ndarray (H, W)
        Binary adhesion prediction.
    actinin : ndarray (H, W)
        Projected actinin intensity.
    collagen : ndarray (H, W)
        Projected collagen intensity.
    force : ndarray (H, W)
        FRET force map.
    min_cell_area : int
        Cell debris removal threshold (px²).
    min_adhesion_area : int
        Adhesion debris removal threshold (px²).
    cell_closing_radius : int
        Disk radius (px) for morphological closing of the cell mask
        before hole-filling.
    cell_erode_frac : float
        Erosion fraction used to detect fused dumbbell-shaped cells.
        Set ``0`` to disable cell splitting.
    cell_min_peak_ratio : float
        Per-lobe EDT peak ratio required to accept a cell split.
    cell_min_d_max : float
        Minimum blob inscribed radius (px) before cell splitting is
        attempted.

    Returns
    -------
    dict with keys:
        'ecm_mask', 'ecm_skeleton', 'cell_labels', 'adhesion_labels',
        'force_intensity', 'segmented_7ch'
    """
    masks = extract_masks(
        ecm_pred, cell_pred, adhesion_pred,
        nuclei_2d=nuclei_2d,
        min_cell_area=min_cell_area,
        min_adhesion_area=min_adhesion_area,
        cell_closing_radius=cell_closing_radius,
        cell_erode_frac=cell_erode_frac,
        cell_min_peak_ratio=cell_min_peak_ratio,
        cell_min_d_max=cell_min_d_max,
        pixel_size_um=pixel_size_um,
    )

    force_intensity = compute_force_intensity(force, masks['adhesion_labels'])

    segmented_7ch = assemble_output(
        collagen, masks['ecm_mask'], masks['ecm_skeleton'], actinin,
        masks['cell_labels'], force_intensity, masks['adhesion_labels'],
    )

    return {
        'ecm_mask':        masks['ecm_mask'],
        'ecm_skeleton':    masks['ecm_skeleton'],
        'cell_labels':     masks['cell_labels'],
        'adhesion_labels': masks['adhesion_labels'],
        'force_intensity': force_intensity,
        'segmented_7ch':   segmented_7ch,
    }
