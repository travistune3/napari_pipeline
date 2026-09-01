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


# --------------------------------------------------------------------------
# Update-in-place helpers for the overlay tabs
#
# Re-running a detection used to remove every layer and add it back, which
# tears the whole scenegraph down and rebuilds it inside one callback. On
# Windows that surfaced as
#
#     OSError: exception: access violation reading 0x000000000000001C
#
# from inside vispy's glDrawArrays. Everything below updates an existing
# layer instead, and only creates one when it is genuinely absent. Reusing
# the layer also keeps the visibility, opacity and camera the user set on
# the previous run.
#
# These were private methods on `SarcomereTab` until the Myofibril tab needed
# the same five. They live here so there is one copy: `set_data` in
# particular carries a fix for a napari-internals crash that must not be
# forked (see below).
# --------------------------------------------------------------------------

def set_data(lyr, data):
    """Set a layer's data and make sure its slice is recomputed.

    `Layer.refresh` returns early when the layer is not visible, so a hidden
    layer keeps the `_indices_view` of the data it held before. Assigning a
    per-element property next -- `face_color`, `edge_color` -- emits an event
    the vispy layer answers by re-reading `_view_data` through those stale
    indices, which raises ``IndexError: index N is out of bounds for axis 0
    with size N`` whenever the new data is shorter. Only stage-gated layers
    are ever hidden, which is why this only showed up after a re-run with
    fewer objects than the last one.
    """
    lyr.data = data
    if lyr.visible:
        return
    # Guarded rather than called outright: the tab tests drive `_show` through
    # a stand-in layer object that stores what it is handed, and it has no
    # `refresh` -- the point of those tests is that no OpenGL is involved.
    refresh = getattr(lyr, 'refresh', None)
    if refresh is None:
        return
    try:
        refresh(force=True)
    except TypeError:               # napari without the `force` keyword
        refresh()


def ensure_image(viewer, name, data, contrast_limits, **create_only):
    """Update an image layer in place, creating it only if absent.

    ``contrast_limits`` is derived from the data, so it is always refreshed;
    everything in ``create_only`` applies to a first build alone, so a
    colormap or opacity the user changed is left as they set it.
    """
    if name in viewer.layers:
        lyr = viewer.layers[name]
        lyr.data = data
        lyr.contrast_limits = contrast_limits
        return lyr
    return viewer.add_image(data, name=name, contrast_limits=contrast_limits,
                            **create_only)


def ensure_labels(viewer, name, data, **create_only):
    """Update a labels layer in place, creating it only if absent."""
    if name in viewer.layers:
        viewer.layers[name].data = data
        return viewer.layers[name]
    return viewer.add_labels(data, name=name, **create_only)


def edge_colors(color, n):
    """Normalise an edge colour to something a Shapes layer will take.

    A colour *name* is fine and an (N, 4) array of RGBA is fine, but a bare
    4-tuple is not: napari cannot tell one RGBA from four colour entries and
    raises "Should be the name of a color, an array of colors, or the name of
    a property". One colour for the whole layer is the natural way to write
    these call sites, so the widening happens here rather than at each of
    them.
    """
    if isinstance(color, str):
        return color
    arr = np.asarray(color, np.float32)
    if arr.ndim == 1:
        if not n:
            # An empty (0, 4) array makes napari warn that the colour
            # "contained illegal values" and fall back to black. The layer
            # holds no shapes so the colour is moot, but a rule that did not
            # fire on this image builds an empty layer on every recompute and
            # the GUI would warn every time.
            return 'white'
        return np.tile(arr, (n, 1))
    return arr


def ensure_points(viewer, name, data, face_color, **create_only):
    """Update a points layer in place, creating it only if absent.

    ``data`` is set before ``face_color`` because changing the length resets
    the colours, and the colour goes through `edge_colors` for the same reason
    a Shapes edge colour does: napari cannot tell one RGBA 4-tuple from four
    colour entries and raises "face_color should be the name of a color, an
    array of colors, or the name of an property". One colour for a whole
    layer is the natural way to write these call sites.
    """
    face_color = edge_colors(face_color, len(data))
    if name in viewer.layers:
        lyr = viewer.layers[name]
        set_data(lyr, data)
        lyr.face_color = face_color
        return lyr
    return viewer.add_points(data, name=name, face_color=face_color,
                             **create_only)


def ensure_vectors(viewer, name, data, **create_only):
    """Update a vectors layer in place, creating it only if absent."""
    if name in viewer.layers:
        viewer.layers[name].data = data
        return viewer.layers[name]
    return viewer.add_vectors(data, name=name, **create_only)


def ensure_paths(viewer, name, paths, edge_width, edge_color, **create_only):
    """Update a Shapes layer of paths in place, creating it if absent.

    `Shapes.data` infers the shape type from the layer's existing shapes and
    falls back to 'polygon' when there are none, so the type is passed
    explicitly, one entry per path, rather than left to be inferred.
    """
    edge_color = edge_colors(edge_color, len(paths))
    if name in viewer.layers:
        lyr = viewer.layers[name]
        # A bare 'path' string breaks the setter when the shape count grows,
        # and the setter pads edge_width with 1 rather than the layer's own
        # width, so both are restated here.
        set_data(lyr, (paths, ['path'] * len(paths)))
        if paths:
            lyr.edge_width = edge_width
            lyr.edge_color = edge_color
        return lyr
    return viewer.add_shapes(paths, shape_type='path', name=name,
                             edge_width=edge_width, edge_color=edge_color,
                             **create_only)


def ensure_shapes(viewer, name, shapes, shape_type, edge_width, edge_color,
                  face_color='transparent', **create_only):
    """Update a Shapes layer of arbitrary shapes in place.

    `ensure_paths` with the shape type opened up and a face colour, for the
    Myofibril tab's search-window rectangles. Same contract otherwise.
    """
    n = len(shapes)
    edge_color = edge_colors(edge_color, n)
    face_color = edge_colors(face_color, n)
    if name in viewer.layers:
        lyr = viewer.layers[name]
        set_data(lyr, (shapes, [shape_type] * n))
        if n:
            lyr.edge_width = edge_width
            lyr.edge_color = edge_color
            lyr.face_color = face_color
        return lyr
    return viewer.add_shapes(shapes, shape_type=shape_type, name=name,
                             edge_width=edge_width, edge_color=edge_color,
                             face_color=face_color, **create_only)
