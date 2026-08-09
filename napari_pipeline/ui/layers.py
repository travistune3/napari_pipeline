# -*- coding: utf-8 -*-
"""Get-or-create helpers for napari layers, plus force-map contrast limits."""

import numpy as np


def _ensure_image_layer(viewer, name, data, **kwargs):
    """Update an existing image layer or create it."""
    if name in viewer.layers:
        layer = viewer.layers[name]
        layer.data = data
        if 'visible' in kwargs:
            layer.visible = kwargs['visible']
        if 'contrast_limits' in kwargs:
            layer.contrast_limits = kwargs['contrast_limits']
    else:
        viewer.add_image(data, name=name, **kwargs)


def _force_contrast_limits(force):
    """Contrast limits for a force map, ignoring NaN and structural zeros.

    napari's auto-ranging computes min/max over the raw array, which is NaN
    the moment any pixel is unmeasurable — leaving the contrast slider broken
    and the layer blank. Range over the measured pixels instead.
    """
    vals = np.asarray(force, dtype=np.float64)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size == 0:
        return (0.0, 1.0)
    lo, hi = np.nanpercentile(vals, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return (0.0, float(max(hi, 1.0)) if np.isfinite(hi) else 1.0)
    return (float(lo), float(hi))


def _ensure_labels_layer(viewer, name, data, color=None, color2=None, **kwargs):
    """Update an existing labels layer or create it.

    Parameters
    ----------
    color : str or None
        Colour for label value 1 (positive).
    color2 : str or None
        Colour for label value 2 (negative), e.g. '#ff4444'.
    """
    cmap = None
    if color is not None:
        from napari.utils.colormaps import DirectLabelColormap
        color_dict = {0: 'transparent', 1: color, None: 'transparent'}
        if color2 is not None:
            color_dict[2] = color2
        cmap = DirectLabelColormap(color_dict=color_dict)
    if name in viewer.layers:
        viewer.layers[name].data = data.astype(np.int32)
        if cmap is not None:
            viewer.layers[name].colormap = cmap
        viewer.layers[name].refresh()
    else:
        extra = {}
        if cmap is not None:
            extra['colormap'] = cmap
        viewer.add_labels(data.astype(np.int32), name=name, **extra, **kwargs)
    return viewer.layers[name]
