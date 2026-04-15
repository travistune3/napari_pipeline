# -*- coding: utf-8 -*-
"""
Automatic seed-label generation for the multi-label pixel classifier.

Only seeds the Adhesion layer — ECM and Cell are faster
and more reliable to paint manually with a few strokes.

Seeding strategy
----------------
Adhesion — force > 1 pN AND actinin > 90th percentile AND inside a cell.
           force > 1 pN removes the LUT-floor noise (tiny FRET efficiency
           maps to ~0.1 pN); the 90th percentile actinin ensures seeds
           fall inside bright cell regions where adhesions live.
           An optional cell_mask restricts seeds to pixels classified as
           cell, preventing false seeds in ECM / background.
           Yields ~3-8% image coverage across the dataset.
"""

import numpy as np

from .pixel_classifier import CLASS_ADHESION


def generate_seeds(actinin_2d, force_2d, cell_mask=None,
                   force_min=1.0, actinin_pct=90):
    """
    Generate adhesion seed annotations from force and actinin data.

    Parameters
    ----------
    actinin_2d : (H, W) float
        Projected actinin channel.
    force_2d : (H, W) float
        Projected force image (from FRET per-slice).
    cell_mask : (H, W) array-like or None
        Binary mask of cell regions.  When provided, seeds are restricted
        to pixels inside cells so adhesions are not placed in ECM or
        background.
    force_min : float
        Minimum force in pN to count as adhesion (default 1.0).
    actinin_pct : float
        Actinin intensity percentile threshold (default 90).

    Returns
    -------
    seeds : (H, W, 3) uint8
        Only the adhesion channel (index 2) is populated, with value 1 (positive).
    """
    act = np.asarray(actinin_2d, dtype=np.float32)
    force = np.asarray(force_2d, dtype=np.float32)

    H, W = act.shape
    seeds = np.zeros((H, W, 3), dtype=np.uint8)

    act_thresh = np.percentile(act, actinin_pct)
    mask = (force > force_min) & (act > act_thresh)

    if cell_mask is not None:
        mask = mask & (np.asarray(cell_mask) > 0)

    seeds[:, :, CLASS_ADHESION] = mask.astype(np.uint8)

    n_adh = seeds[:, :, CLASS_ADHESION].sum()
    pct = 100 * n_adh / (H * W)
    constraint = " (cell-masked)" if cell_mask is not None else ""
    print(f"[SeedLabels] Adhesion={n_adh} pixels ({pct:.1f}% of image) "
          f"(force>{force_min} pN, actinin>p{actinin_pct}={act_thresh:.0f})"
          f"{constraint}")

    return seeds
