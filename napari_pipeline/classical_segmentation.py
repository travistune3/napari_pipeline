# -*- coding: utf-8 -*-
"""
Classical image-processing segmentation for ECM and cell bodies.

Alternative to the ilastik-style Random Forest pixel classifier.
Uses morphological Chan-Vese for ECM and adaptive watershed for cells,
with no training required.

Ported from segment_images.py for side-by-side comparison with the RF
pipeline.
"""

import numpy as np
import scipy.ndimage
from scipy.ndimage import percentile_filter
from skimage import morphology, exposure
from skimage.filters import (
    gaussian, threshold_li, threshold_multiotsu, threshold_local,
)
from skimage.measure import label, regionprops
from skimage.morphology import disk, remove_small_objects, remove_small_holes
from skimage.feature import peak_local_max
from skimage.segmentation import (
    morphological_chan_vese, watershed, relabel_sequential,
)

from .segmentation import (
    compute_force_mask, compute_force_intensity, assemble_output,
)


# -----------------------------------------------------------------------
# ECM segmentation
# -----------------------------------------------------------------------

def segment_ecm(collagen):
    """
    Segment ECM (collagen) channel using morphological Chan-Vese.

    Parameters
    ----------
    collagen : ndarray (H, W)
        Projected collagen/ECM channel (alpha-corrected sum projection).

    Returns
    -------
    ecm_mask : ndarray int32 (H, W)
        Binary mask of ECM (largest connected region).
    ecm_skeleton : ndarray float32 (H, W)
        Skeletonized ECM with intensity encoding local width.
    """
    # Preprocess: local threshold on collagen (already alpha-corrected projection)
    image_col = threshold_local(
        collagen,
        block_size=15,
        method='median',
    )

    # Normalize and apply adaptive histogram equalization
    if np.max(np.abs(image_col)) > 0:
        image_col = image_col / np.max(np.abs(image_col))
    image_col = exposure.equalize_adapthist(image_col, clip_limit=0.03)

    # Initial level set from multi-Otsu thresholding
    init_ls_col = image_col > threshold_multiotsu(image_col)[0]

    # Morphological Chan-Vese segmentation
    ls_col = morphological_chan_vese(
        image_col,
        num_iter=30,
        init_level_set=init_ls_col,
        smoothing=3,
        lambda2=20,
    )

    # Select largest connected region
    label_img = label(ls_col)
    regions = regionprops(label_img)
    if not regions:
        return (np.zeros_like(collagen, dtype=np.int32),
                np.zeros_like(collagen, dtype=np.float32))

    regions = sorted(regions, key=lambda r: r.area, reverse=True)
    largest_label = regions[0].label
    ecm_mask = (label_img == largest_label).astype(np.int32)

    # Skeleton with width encoding
    skeleton = morphology.skeletonize(ecm_mask, method='lee')
    width_map = scipy.ndimage.distance_transform_edt(ecm_mask)
    ecm_skeleton = (skeleton * width_map).astype(np.float32)

    return ecm_mask, ecm_skeleton


# -----------------------------------------------------------------------
# Cell segmentation helpers
# -----------------------------------------------------------------------

def self_normalizing_suppression(actinin, ecm_raw, sigma=3.0,
                                 suppression_strength=1.5,
                                 gradient_boost=2.0, intensity_boost=1.0,
                                 local_window=151):
    """
    Suppress ECM leakage in actinin channel using local image statistics.

    Self-normalizing: adapts to per-image SNR without group labels.

    Parameters
    ----------
    actinin : ndarray (H, W)
        Raw actinin/cell channel image.
    ecm_raw : ndarray (H, W)
        Raw ECM channel image.
    sigma : float
        Gaussian sigma for gradient computation.
    suppression_strength : float
        Global suppression multiplier.
    gradient_boost : float
        Weight for gradient-based suppression at fiber edges.
    intensity_boost : float
        Weight for intensity-based suppression at fiber centers.
    local_window : int
        Window size for local percentile filter.  Must be > average cell
        diameter (~100 px) to avoid self-deletion.

    Returns
    -------
    suppressed : ndarray (H, W)
        Actinin channel with ECM leakage suppressed.
    """
    actin_float = actinin.astype(np.float64)
    ecm_float = ecm_raw.astype(np.float64)

    # Normalize ECM to [0, 1]
    if ecm_float.max() > ecm_float.min():
        ecm_norm = (ecm_float - ecm_float.min()) / (ecm_float.max() - ecm_float.min())
    else:
        ecm_norm = np.zeros_like(ecm_float)

    # ECM gradient magnitude (catches fiber edges)
    ecm_smooth = gaussian(ecm_norm, sigma=sigma)
    grad_y, grad_x = np.gradient(ecm_smooth)
    gradient_mag = np.sqrt(grad_y**2 + grad_x**2)
    if gradient_mag.max() > 0:
        gradient_mag = gradient_mag / gradient_mag.max()

    # Combined suppression: gradient (edges) + intensity (fiber centers)
    suppression_map = (gradient_boost * gradient_mag) + (intensity_boost * ecm_norm)

    # Local 95th percentile — the key self-normalizing mechanism
    local_actin_scale = percentile_filter(actin_float, 95, size=local_window)

    # Apply suppression
    suppressed = actin_float - (
        ecm_norm * local_actin_scale * suppression_strength * (1 + suppression_map)
    )
    return np.clip(suppressed, 0, None)


def ecm_proximity_erosion(binary_mask, ecm_mask, min_erosion=2,
                          max_erosion=10, proximity_distance=50):
    """
    Variable erosion based on distance to ECM.

    Pixels near ECM receive aggressive erosion; pixels far from ECM
    receive minimal erosion.

    Parameters
    ----------
    binary_mask : ndarray
        Binary cell mask to erode.
    ecm_mask : ndarray
        Binary ECM mask (1 = ECM).
    min_erosion : int
        Erosion radius far from ECM.
    max_erosion : int
        Erosion radius near ECM.
    proximity_distance : int
        Distance (px) at which erosion reaches minimum.

    Returns
    -------
    eroded : ndarray bool
    """
    ecm_distance = scipy.ndimage.distance_transform_edt(~(ecm_mask > 0))
    proximity = 1 - np.clip(ecm_distance / proximity_distance, 0, 1)
    erosion_radius = min_erosion + (max_erosion - min_erosion) * proximity

    eroded = np.zeros_like(binary_mask, dtype=bool)

    for r in range(min_erosion, max_erosion + 1):
        level_mask = (erosion_radius >= r - 0.5) & (erosion_radius < r + 0.5)
        if not level_mask.any():
            continue
        local_eroded = morphology.erosion(binary_mask, disk(r))
        eroded = eroded | (local_eroded & level_mask)

    # Regions far from ECM get minimal erosion
    far_from_ecm = erosion_radius <= min_erosion
    minimal_eroded = morphology.erosion(binary_mask, disk(min_erosion))
    eroded = eroded | (minimal_eroded & far_from_ecm)

    return eroded


def ecm_barrier_watershed(dist_map, markers, binary_mask, ecm_skeleton,
                          barrier_weight=1000, barrier_dilation=3):
    """
    Watershed with dilated ECM skeleton as elevation barriers.

    The skeleton is dilated into a ~7 px wide "mountain range" to prevent
    watershed from tunnelling through 1-pixel gaps.

    Parameters
    ----------
    dist_map : ndarray
        Distance transform of binary mask.
    markers : ndarray
        Marker image for watershed seeds.
    binary_mask : ndarray
        Binary mask constraining watershed extent.
    ecm_skeleton : ndarray
        ECM skeleton (binary or width-encoded).
    barrier_weight : float
        Elevation value for ECM barriers.
    barrier_dilation : int
        Radius to dilate skeleton.

    Returns
    -------
    labels : ndarray int32
    """
    elevation = -dist_map.copy()
    skeleton_binary = ecm_skeleton > 0
    skeleton_dilated = morphology.dilation(skeleton_binary, disk(barrier_dilation))
    elevation[skeleton_dilated] = barrier_weight
    return watershed(elevation, markers, mask=binary_mask)


# -----------------------------------------------------------------------
# Main cell segmentation
# -----------------------------------------------------------------------

def segment_cell(actinin, ecm_mask=None, ecm_skeleton=None,
                 force_mask=None,
                 # Cell filtering
                 min_cell_area=3500, min_solidity=0.60,
                 min_adhesions=3, min_adhesion_size=10,
                 # ECM-proximity erosion
                 min_erosion=2, max_erosion=10, proximity_distance=50,
                 use_adaptive_erosion=True,
                 # ECM-barrier watershed
                 use_ecm_barriers=True, barrier_weight=1000,
                 barrier_dilation=3,
                 # Other
                 blur_sigma=2.5, closing_radius=15,
                 peak_min_distance=250):
    """
    Segment cell bodies using adaptive watershed.

    All adaptation comes from local image statistics, not experimental
    group labels.

    Parameters
    ----------
    actinin : ndarray (H, W)
        Projected actinin channel (alpha-corrected sum projection).
    ecm_mask : ndarray, optional
        Binary ECM mask for proximity erosion.
    ecm_skeleton : ndarray, optional
        ECM skeleton for watershed barriers.
    force_mask : ndarray, optional
        Binary force mask for adhesion-based filtering.
    min_cell_area : int
        Minimum cell area in pixels.
    min_solidity : float
        Minimum solidity for valid cells.
    min_adhesions : int
        Minimum adhesion count per cell.
    min_adhesion_size : int
        Minimum size for adhesion objects.
    min_erosion : int
        Minimum erosion radius.
    max_erosion : int
        Maximum erosion radius near ECM.
    proximity_distance : int
        Distance for erosion transition.
    use_adaptive_erosion : bool
        Enable ECM-proximity erosion.
    use_ecm_barriers : bool
        Enable ECM skeleton barriers in watershed.
    barrier_weight : float
        Elevation weight for ECM barriers.
    barrier_dilation : int
        Dilation radius for skeleton barriers.
    blur_sigma : float
        Gaussian blur sigma for thresholding.
    closing_radius : int
        Morphological closing radius.
    peak_min_distance : int
        Minimum distance between cell markers.

    Returns
    -------
    cell_labels : ndarray int32 (H, W)
        Instance-labeled cell mask. Background is 0.
    """
    # 1. Light blur for robust thresholding
    blurred = gaussian(actinin, sigma=blur_sigma)

    if blurred.max() < 1e-10:
        return np.zeros_like(actinin, dtype=np.int32)

    # 3. Threshold (Li's method)
    thresh = threshold_li(blurred)
    binary = blurred > thresh
    del blurred

    # 4. Morphological cleanup
    binary = morphology.closing(binary, footprint=disk(closing_radius))
    binary = scipy.ndimage.binary_fill_holes(binary)
    binary = remove_small_objects(binary, max_size=499)
    binary = remove_small_holes(binary, max_size=999)

    # 5. Erosion
    if use_adaptive_erosion and ecm_mask is not None:
        binary = ecm_proximity_erosion(
            binary, ecm_mask,
            min_erosion=min_erosion,
            max_erosion=max_erosion,
            proximity_distance=proximity_distance,
        )
    else:
        binary = morphology.erosion(binary, disk(min_erosion))

    if not binary.any():
        return np.zeros_like(actinin, dtype=np.int32)

    # 6. Distance-based marker generation
    dist_map = scipy.ndimage.distance_transform_edt(binary)
    dist_map_smooth = gaussian(dist_map, sigma=2)

    coords = peak_local_max(
        dist_map_smooth, min_distance=peak_min_distance,
        threshold_rel=0.3, exclude_border=False,
    )

    if len(coords) == 0:
        return binary.astype(np.int32)

    markers = np.zeros(binary.shape, dtype=np.int32)
    for i, (r, c) in enumerate(coords):
        markers[r, c] = i + 1

    # 7. Watershed (with or without ECM barriers)
    if use_ecm_barriers and ecm_skeleton is not None:
        labels = ecm_barrier_watershed(
            dist_map_smooth, markers, binary, ecm_skeleton,
            barrier_weight=barrier_weight,
            barrier_dilation=barrier_dilation,
        )
    else:
        labels = watershed(-dist_map_smooth, markers, mask=binary)

    # 8. Multi-stage filtering
    regions = regionprops(labels)

    if force_mask is not None:
        force_mask_filtered = remove_small_objects(
            force_mask > 0, max_size=min_adhesion_size - 1)
        labeled_adhesions = label(force_mask_filtered)
    else:
        labeled_adhesions = None

    valid_labels = []
    for region in regions:
        if region.area < min_cell_area:
            continue
        if region.solidity < min_solidity:
            continue
        if labeled_adhesions is not None:
            cell_mask = labels == region.label
            adhesion_labels_in_cell = np.unique(labeled_adhesions[cell_mask])
            adhesion_count = len(adhesion_labels_in_cell[adhesion_labels_in_cell > 0])
            if adhesion_count < min_adhesions:
                continue
        valid_labels.append(region.label)

    # 9. Sequential relabeling
    valid_mask = np.isin(labels, valid_labels)
    filtered_labels = np.where(valid_mask, labels, 0)
    cleaned_labels, _, _ = relabel_sequential(filtered_labels)

    return cleaned_labels.astype(np.int32)


# -----------------------------------------------------------------------
# Top-level wrapper (same return format as postprocess_pipeline)
# -----------------------------------------------------------------------

def postprocess_pipeline_classical(collagen, actinin, force,
                                   force_threshold,
                                   cellpose_model=None,
                                   cellpose_diameter=None,
                                   **cell_params):
    """
    Classical segmentation pipeline returning the same dict as
    ``postprocess_pipeline`` from ``segmentation.py``.

    Parameters
    ----------
    collagen : ndarray (H, W)
        Projected collagen intensity.
    actinin : ndarray (H, W)
        Projected actinin intensity.
    force : ndarray (H, W)
        FRET force map.
    force_threshold : float
        Actinin threshold for force mask.
    cellpose_model : str or None
        If given, replace cell_labels with Cellpose output.
    cellpose_diameter : int or None
        Cellpose diameter (None = auto).
    **cell_params
        Forwarded to ``segment_cell`` (e.g. min_cell_area,
        suppression_strength, closing_radius, etc.).

    Returns
    -------
    dict with keys:
        ecm_mask, ecm_skeleton, cell_labels, adhesion_mask,
        force_mask, force_intensity, segmented_7ch
    """
    # Force mask first — needed by segment_cell for adhesion filtering
    force_mask = compute_force_mask(actinin, force_threshold)

    # ECM segmentation (Chan-Vese)
    ecm_mask, ecm_skeleton = segment_ecm(collagen)

    # Cell segmentation (adaptive watershed)
    cell_labels = segment_cell(
        actinin,
        ecm_mask=ecm_mask,
        ecm_skeleton=ecm_skeleton,
        force_mask=force_mask,
        **cell_params,
    )

    # Optional Cellpose override
    if cellpose_model:
        from cellpose.models import CellposeModel
        model = CellposeModel(model_type=cellpose_model, gpu=False)
        cp_masks, _, _ = model.eval(actinin, diameter=cellpose_diameter)
        cell_labels = cp_masks.astype(np.int32)

    force_intensity = compute_force_intensity(force, force_mask)
    adhesion_mask = force_mask.astype(np.int32)

    segmented_7ch = assemble_output(
        collagen, ecm_mask, ecm_skeleton, actinin,
        cell_labels, force_intensity, force_mask,
    )

    return {
        'ecm_mask': ecm_mask,
        'ecm_skeleton': ecm_skeleton,
        'cell_labels': cell_labels,
        'adhesion_mask': adhesion_mask,
        'force_mask': force_mask,
        'force_intensity': force_intensity,
        'segmented_7ch': segmented_7ch,
    }
