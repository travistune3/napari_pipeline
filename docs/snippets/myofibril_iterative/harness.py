"""Shared harness for the §21 iterative-tracer diagnostics.

Deliberately thin: the image list, the manifest, the cached projections and
the cell labels all come from `docs/snippets/sarcomere_diagnostics/common.py`. Named `harness` rather
than `common` so it does not shadow that module on `sys.path`,
so §21 is measured on exactly the images §19 and §20 were measured on. What is
added here is one stage-1 pass shared by both tracers -- comparing them on
different masks would measure the mask.
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "sarcomere_diagnostics"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))

import common as sd                                        # noqa: E402
from napari_pipeline import sarcomere as sarc               # noqa: E402
from napari_pipeline import myofibril as myo                # noqa: E402
from napari_pipeline import dir_hints as dh                 # noqa: E402

PX = sd.PX_UM

#: The channels §19.9 / §20.9 compare. Actinin is the positive; collagen is
#: cleanly rejected; **clover is not**, which is why it is the control that
#: can price a loosened gate.
CHANNELS = dict(actinin=sd.CH_ACTININ_RAW, collagen=sd.CH_COLLAGEN_RAW,
                clover=0)


def images(n_per_mouse=2):
    """A fixed, mouse-balanced subset, in a stable order."""
    man = sd.manifest()
    by_mouse = {}
    for f in sd.image_list():
        b = os.path.basename(f)
        if b in man:
            by_mouse.setdefault(man[b][1], []).append(f)
    return [f for m in sorted(by_mouse)
            for f in sorted(by_mouse[m])[:n_per_mouse]]


def stage1(path, channel, thresh, use_direction=True, kind='annulus',
           dir_tiebreak=False):
    """One stage-1 pass: response, mask, objects, and the direction map.

    Returned once and handed to **both** tracers, so the only difference
    between the two rows of a control table is stage 2.
    """
    img = sd.projections(path, channel=channel)["mean"]
    cells = sd.cell_labels(os.path.basename(path))
    mask = None if cells is None else (cells > 0)
    resp, resp_ang, _radii = sarc.stage1(img, PX, kind=kind)
    zl = sarc._threshold(resp, mask, PX, thresh, None, 0.05)
    objs, labels = sarc.zline_objects(zl, PX, intensity=img)
    dir_map = None
    if use_direction:
        if dir_tiebreak:
            # §21.8: break a contested in-band peak with the ridge angle.
            # `fibril_direction` reads the raw image, so the angle is computed
            # here whatever stage-1 filter is in use.
            rr, ra = ((resp, resp_ang) if resp_ang is not None
                      else sarc.ridge_response(img, PX))
            dir_map, _prom = sarc.fibril_direction(img, PX, resp_ang=ra,
                                                   resp=rr)
        else:
            dir_map, _prom = sarc.fibril_direction(img, PX)
    return dict(img=img, mask=mask, resp=resp, resp_ang=resp_ang, zl=zl,
                objs=objs, labels=labels, dir_map=dir_map)


def chain_stats(chains, n_objs):
    """The five numbers every §19/§20 control table reports."""
    lens = np.array([len(c) for c in chains], float)
    return dict(
        objs=n_objs,
        links=int(sum(len(c) - 1 for c in chains)),
        chains=len(chains),
        med_len=float(np.median(lens)) if lens.size else float('nan'),
        p90_len=float(np.percentile(lens, 90)) if lens.size else float('nan'),
        frac8=float(lens[lens >= 8].sum() / lens.sum()) if lens.sum() else 0.0,
    )


# ----------------------------------------------------- hand-drawn hints ---
def hint_key(path):
    """The `dir_hints` key the Myofibril tab would have stored for an image.

    The tab keys by ``'<segmented stack>#<slice>'`` because that is what it
    has on screen; these scripts iterate raw image paths. The batch manifest
    is what relates the two, so the translation lives here rather than being
    guessed at each call site.
    """
    man = sd.manifest()
    b = os.path.basename(path)
    if b not in man:
        return None
    geno, _mouse, idx = man[b]
    return dh.key(f"{geno}_segmented.tiff", idx)


def hints_for(store, path):
    """The strokes drawn on one image, or ``[]``.

    Falls back to the raw basename so a store written by a script -- rather
    than by the tab -- can be keyed the obvious way.
    """
    if not store:
        return []
    k = hint_key(path)
    if k and k in store:
        return store[k]
    b = os.path.basename(path)
    return store.get(dh.key(b, 0)) or store.get(b) or []


def apply_hints(store, path, dir_map, shape):
    """``(dir_map, dir_lock)`` for one image, or ``(dir_map, None)``.

    ``None`` means the run is the audited path, bit-identical -- which is the
    row every hinted number has to be read against.
    """
    strokes = hints_for(store, path)
    if not strokes:
        return dir_map, None
    ang, lock = dh.rasterize(strokes, shape, PX)
    if not lock.any():
        return dir_map, None
    return dh.merge(dir_map, ang, lock)
