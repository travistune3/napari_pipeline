"""Two questions the Myofibrils tab could not answer: masking order, and bleed-through.

**1. What if the cell mask is applied BEFORE the filter?**
`zline_mask` filters the whole frame and ANDs the mask in at threshold time.
The stated reason is that masking first puts a step edge at the cell boundary
whose spectrum is broadband and lands inside the annulus -- the same argument
that makes `bandpass` mirror-pad rather than zero-pad. That has never been
measured. If it is right, pre-masking should pile spurious objects up ON the
boundary, so the diagnostic is the distance from each object to the mask edge,
not the object count.

**2. Does collagen bleed-through matter?**
`sarcomere_tab` carries an explicit, untested prediction: subtracting
bleed-through should change the *annulus* result by essentially nothing,
because the annulus discards everything coarser than 2.6 um and bleed-through
is a smooth low-frequency background -- but **it should matter for the ridge,
which is not band-limited**. The tab defaults to the hybrid now (§21.10), so
this prediction is suddenly load-bearing and is tested here.

Usage:  python mask_and_bleed.py [n_images_per_mouse]

Results and reasoning: AUDIT §21.14.
"""
import sys

import numpy as np
from scipy import ndimage as ndi

import harness as C
from harness import myo, sarc
from napari_pipeline.projection import (estimate_alpha_2d,
                                        _collagen_guided_suppress)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1
KINDS = (('annulus', sarc.DEFAULT_THRESHOLD),
         ('ridge', sarc.RIDGE_DEFAULT_THRESHOLD),
         ('hybrid', sarc.RIDGE_DEFAULT_THRESHOLD))
files = C.images(N)


def run(img, mask, kind, thresh, premask=None):
    """premask: None | 'zero' | 'mean' -- what to do outside the cell first."""
    a = np.asarray(img, np.float32)
    if premask == 'zero':
        a = np.where(mask, a, 0.0)
    elif premask == 'mean':
        # A softer edge: the in-cell mean rather than zero, so the step is as
        # small as it can be made without inpainting.
        a = np.where(mask, a, float(a[mask].mean()))
    resp, ang, _ = sarc.stage1(a, C.PX, kind=kind)
    zl = sarc._threshold(resp, mask, C.PX, thresh, None, 0.05)
    objs, _lab = sarc.zline_objects(zl, C.PX, intensity=a)
    return resp, zl, objs


def edge_stats(objs, mask):
    """How close the objects sit to the cell boundary.

    `distance_transform_edt` of the mask gives, at every in-cell pixel, the
    distance to the nearest outside pixel -- so a small value is a boundary
    object. A pre-mask edge artifact would show up here and nowhere else.
    """
    d = ndi.distance_transform_edt(mask)
    v = np.array([d[int(round(o['y'])), int(round(o['x']))] for o in objs
                  if 0 <= int(round(o['y'])) < d.shape[0]
                  and 0 <= int(round(o['x'])) < d.shape[1]])
    if not v.size:
        return 0.0, 0.0, float('nan')
    return float(np.mean(v < 5)), float(np.mean(v < 10)), float(np.median(v))


print(f"{len(files)} CM images\n")
print("=" * 74)
print("1. MASKING ORDER  (objects, and how many sit on the cell boundary)")
print("=" * 74)
print(f"{'filter':9s} {'mask applied':16s} {'objects':>8s} {'<5px of edge':>13s} "
      f"{'<10px':>7s} {'chains':>7s}")
for kind, th in KINDS:
    base = None
    for pm, label in ((None, 'at threshold'), ('mean', 'before (mean fill)'),
                      ('zero', 'before (zeroed)')):
        nobj = nch = 0
        e5 = []
        e10 = []
        for f in files:
            img = C.sd.projections(f, channel=C.CHANNELS['actinin'])["mean"]
            mask = C.sd.cell_labels(f.split('/')[-1]) > 0
            _r, _zl, objs = run(img, mask, kind, th, pm)
            a, b, _m = edge_stats(objs, mask)
            e5.append(a)
            e10.append(b)
            nobj += len(objs)
            ch, _s, _b = sarc.trace(objs, C.PX, shape=img.shape)
            nch += len(ch)
        if base is None:
            base = nobj
        print(f"{kind:9s} {label:16s} {nobj:8d} {np.mean(e5):12.1%} "
              f"{np.mean(e10):6.1%} {nch:7d}"
              + ("" if pm is None else f"   ({100*(nobj-base)/max(base,1):+.1f}% objects)"))
    print()

print("=" * 74)
print("2. COLLAGEN BLEED-THROUGH  (the prediction in sarcomere_tab, tested)")
print("=" * 74)
print(f"{'filter':9s} {'suppression':22s} {'objects':>8s} {'links':>7s} "
      f"{'chains':>7s} {'vs none':>9s}")
for kind, th in KINDS:
    base = None
    for mode in ('none', '2-D alpha', 'collagen-guided'):
        nobj = nlink = nch = 0
        alphas = []
        for f in files:
            img = C.sd.projections(f, channel=C.CHANNELS['actinin'])["mean"]
            col = C.sd.projections(f, channel=C.CHANNELS['collagen'])["mean"]
            mask = C.sd.cell_labels(f.split('/')[-1]) > 0
            a = np.asarray(img, np.float32)
            if mode == '2-D alpha':
                al = estimate_alpha_2d(col.astype(np.float32), a)
                alphas.append(al)
                a = np.clip(a - al * col, 0, None).astype(np.float32)
            elif mode == 'collagen-guided':
                a = _collagen_guided_suppress(col.astype(np.float32), a)
            _r, _zl, objs = run(a, mask, kind, th)
            nobj += len(objs)
            ch, _s, _b = sarc.trace(objs, C.PX, shape=img.shape)
            nch += len(ch)
            nlink += sum(len(c) - 1 for c in ch)
        if base is None:
            base = (nobj, nlink, nch)
        dl = 100 * (nlink - base[1]) / max(base[1], 1)
        extra = f"  (alpha {np.mean(alphas):.3f})" if alphas else ""
        print(f"{kind:9s} {mode:22s} {nobj:8d} {nlink:7d} {nch:7d} "
              f"{dl:+8.1f}%{extra}")
    print()
