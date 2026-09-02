# -*- coding: utf-8 -*-
"""Hand-drawn fibril axes that overrule the spectral direction map.

Qt-free on purpose, the same contract `ui/stats.py` keeps in the other
direction: the Myofibril tab draws the strokes, but a
``docs/snippets/`` script must be able to replay them without importing
napari. Nothing here knows what a viewer is.

Why this exists
---------------
Both halves of AUDIT §21.8-§21.12 route through one object, `dir_map`:

* `sarcomere.fibril_direction` takes a bare **argmax** over the 1.4-2.4 um
  band. Where three or four myofibrils run in parallel their *lateral
  packing* lands in that same band, so the patch can return the packing
  angle -- and `sarcomere.trace`'s ``direction`` rule then does not merely
  fail to stop a chain laid across the bundle, it **endorses** it, because
  ``key = (2, -off)`` is the best score available. 18% of contested patches
  had the two peaks within 15% of each other.
* Where the map says nothing, nothing constrains. §21.10 measured **67% of
  chains** sitting where `dir_map` has no opinion at all, and growth accepts
  0.6% of the windows it opens, so a seed in a NaN patch is unconstrained.

A stroke drawn down a visible bundle answers both: it overwrites the packing
angle where the spectrum got it wrong, and it fills the region the spectrum
was silent over. **No new algorithm is needed** -- `sarcomere.trace`'s
``dir_offset`` and `myofibril._Ctx.dir_offset_at` already read that array and
already own the accept/reject rule. What a hint changes is only *which cells
of the map are authoritative*.

The deal, stated once
---------------------
A painted patch has **absolute authority**: it overwrites the spectrum, it
fills NaN, and ``dir_yields`` -- which §21.12 measured as disarming itself
exactly where a chain is most wrong -- does not fire against it. That is a
deliberate departure from the rescue-only contract of §20.15, and it is
justified only because a hand-drawn axis is not the weak evidence an
off-centre spectral estimate is. It is also why ``DIR_TOL_DEG`` is **not**
widened for hints: §20.15 measured 30 deg -> 60 deg at three percent more
links and no movement in the control.

A hint is an input to a measurement, so a run that used one is not
comparable with a run that did not. Say so in whatever you report.
"""

import json

import numpy as np

from . import sarcomere as sarc

__all__ = ['HINT_WIDTH_UM', 'STORE_VERSION', 'STORE_NAME',
           'rasterize', 'merge', 'grid_shape', 'load', 'save', 'key',
           'normalise']

#: A stroke governs a band this wide, in microns, unless it carries its own.
#: Four microns is about two sarcomeres across -- wide enough to cover a
#: hand-drawn line's wobble, narrow enough not to swallow the neighbouring
#: fibril in a bundle.
HINT_WIDTH_UM = 4.0

STORE_VERSION = 1
STORE_NAME = 'myofibril_hints.json'


def key(filename, slice_idx):
    """The store key for one plane: ``'<basename>#<slice>'``.

    Keyed by basename rather than by full path so a project folder can be
    moved without orphaning its hints.
    """
    from pathlib import Path
    return f'{Path(str(filename)).name}#{int(slice_idx)}'


def normalise(hints, default_width_um=HINT_WIDTH_UM):
    """Accept polylines in any of the shapes the callers hold them in.

    A hint is ``{'points': [[y, x], ...], 'width_um': float}``. A bare array
    of points is accepted too and takes ``default_width_um``, because that is
    what a Shapes layer hands back before anything has been said about width.
    Strokes with fewer than two points are dropped -- a single click has no
    tangent and therefore names no direction.
    """
    out = []
    for h in hints or ():
        if isinstance(h, dict):
            pts = np.asarray(h.get('points'), float)
            w = float(h.get('width_um', default_width_um))
        else:
            pts = np.asarray(h, float)
            w = float(default_width_um)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
            continue
        out.append({'points': pts[:, -2:].astype(float),
                    'width_um': max(float(w), 1e-6)})
    return out


def grid_shape(shape, stride=sarc.STRIDE_PX, patch=sarc.PATCH_PX):
    """The shape of `sarcomere.fibril_direction`'s output for an image.

    Computed from the image shape rather than read off a ``dir_map``, so
    hints still work with ``use_direction`` off and no map at all -- which is
    two thirds of the point, since §21.10's unconstrained chains are the ones
    the spectrum never had an opinion about.
    """
    h = (int(shape[0]) - int(patch)) // int(stride) + 1
    w = (int(shape[1]) - int(patch)) // int(stride) + 1
    return max(h, 0), max(w, 0)


def _centres(shape, stride, patch):
    """Patch centres in image coordinates, exactly as `fibril_direction`.

    Cell ``(i, j)`` covers ``[i*stride, i*stride + patch)`` and its centre is
    therefore ``i*stride + patch/2``. This has to match the detector's grid
    to the pixel or a hint governs the wrong patches.
    """
    h, w = grid_shape(shape, stride, patch)
    ii = np.arange(h, dtype=float) * stride + patch / 2.0
    jj = np.arange(w, dtype=float) * stride + patch / 2.0
    return np.meshgrid(ii, jj, indexing='ij')


def _segment_distance(cy, cx, p0, p1):
    """Distance from every grid centre to the segment ``p0 -> p1``."""
    vy, vx = p1[0] - p0[0], p1[1] - p0[1]
    den = vy * vy + vx * vx
    if den <= 1e-12:
        return np.hypot(cy - p0[0], cx - p0[1])
    t = np.clip(((cy - p0[0]) * vy + (cx - p0[1]) * vx) / den, 0.0, 1.0)
    return np.hypot(cy - (p0[0] + t * vy), cx - (p0[1] + t * vx))


def rasterize(hints, shape, px_um, stride=sarc.STRIDE_PX, patch=sarc.PATCH_PX,
              default_width_um=HINT_WIDTH_UM):
    """Paint polylines onto `fibril_direction`'s grid.

    Parameters
    ----------
    hints : sequence
        Polylines in image (row, column) coordinates -- see `normalise`.
    shape : tuple
        The image shape the hints were drawn on. The grid is derived from it
        rather than from a ``dir_map``, so this works with no map at all.
    px_um : float
        Pixel size, used only to turn each stroke's ``width_um`` into pixels.

    Returns
    -------
    (ang, lock) : ndarray of float32, ndarray of bool
        ``ang`` is the governing angle per patch, NaN where nothing was
        painted; ``lock`` marks the patches a stroke governs. **Nearest
        segment wins** where two strokes overlap, each judged against its own
        half-width, so a narrow hint drawn over a wide one is not swallowed
        by it.
    """
    h, w = grid_shape(shape, stride, patch)
    ang = np.full((h, w), np.nan, np.float32)
    lock = np.zeros((h, w), bool)
    strokes = normalise(hints, default_width_um)
    if not strokes or h < 1 or w < 1:
        return ang, lock

    cy, cx = _centres(shape, stride, patch)
    best = np.full((h, w), np.inf)
    px_um = float(px_um)
    for s in strokes:
        pts = s['points']
        radius = 0.5 * s['width_um'] / max(px_um, 1e-9)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            # ONE angle convention: atan2(dy, dx) mod 180, matching
            # `myofibril._ang` and `trace`'s `conn`. napari points are
            # (row, col), so dy is the row difference. Mixing this with
            # `regionprops`' row-axis convention silently inverted the
            # perpendicularity rule once already (AUDIT §20.2) -- do not
            # "fix" the argument order here.
            a = float(np.degrees(np.arctan2(p1[0] - p0[0],
                                            p1[1] - p0[1])) % 180.0)
            d = _segment_distance(cy, cx, p0, p1)
            m = (d <= radius) & (d < best)
            if not m.any():
                continue
            best[m] = d[m]
            ang[m] = a
            lock[m] = True
    return ang, lock


def merge(dir_map, ang, lock):
    """Overwrite ``dir_map`` where ``lock``, leaving the rest untouched.

    Returns a **fresh** array -- the caller's ``dir_map`` is never mutated,
    because the same map is handed to more than one tracer in the controls
    and a hint must not leak between two rows of a table.

    ``dir_map`` may be None (``use_direction`` off, or the spectrum found
    nothing anywhere), in which case the hints become the whole map. That is
    the case §21.10 says is two thirds of the chains.
    """
    ang = np.asarray(ang, np.float32)
    lock = np.asarray(lock, bool)
    if ang.shape != lock.shape:
        raise ValueError(f"ang {ang.shape} and lock {lock.shape} disagree")
    if dir_map is None:
        out = np.full(ang.shape, np.nan, np.float32)
    else:
        out = np.asarray(dir_map, np.float32).copy()
        if out.shape != ang.shape:
            raise ValueError(
                f"hint grid {ang.shape} does not match dir_map {out.shape} -- "
                "the hints were rasterized for a different image shape")
    out[lock] = ang[lock]
    # A locked cell whose angle is NaN would claim authority and then say
    # nothing, which is the one state the tracers cannot act on.
    lock = lock & np.isfinite(out)
    return out, lock


# --------------------------------------------------------------- storage ---
def load(path):
    """Read a hint store, or ``{}`` for a missing or unreadable file.

    A store carries the ``px_um`` it was drawn at because a stroke is drawn
    in **pixels** while its width is stated in **microns**. Loading against a
    different pixel size is a warning, not a silent rescale: rescaling would
    move the strokes off the structure they were drawn on.
    """
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return {}
    try:
        blob = json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return {}
    if not isinstance(blob, dict):
        return {}
    hints = blob.get('hints') or {}
    out = {}
    for k, v in hints.items():
        strokes = normalise(v)
        if strokes:
            out[str(k)] = strokes
    return out


def store_pixel_size(path):
    """The ``px_um`` a store was drawn at, or None. See `load`."""
    from pathlib import Path
    p = Path(path)
    try:
        v = json.loads(p.read_text(encoding='utf-8')).get('px_um')
        return float(v) if v else None
    except Exception:
        return None


def save(path, store, px_um=None):
    """Write a hint store. Empty keys are dropped rather than stored empty."""
    from pathlib import Path
    p = Path(path)
    hints = {}
    for k, v in (store or {}).items():
        strokes = normalise(v)
        if strokes:
            hints[str(k)] = [
                {'points': [[float(y), float(x)] for y, x in s['points']],
                 'width_um': float(s['width_um'])} for s in strokes]
    blob = {'version': STORE_VERSION, 'hints': hints}
    if px_um:
        blob['px_um'] = float(px_um)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(blob, indent=1), encoding='utf-8')
    return p
