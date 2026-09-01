"""§19.5 sweep C, for both tracers — is the chain length still the gate's?

§19.5's finding is the one that governs how any of this may be reported: the
**chain-derived** sarcomere length tracks the midpoint of the distance gate it
was given, so it is close to circular and must never be quoted as a length.
`sarcomere.trace` has a slope of 0.38 against that midpoint (0.59 before the
reciprocal test), against a spectral length that does not move at all.

`trace_iterative` predicts from the chain's **own** median spacing rather than
from the gate, so its slope should be lower. It cannot be zero: the gate is
still what seeds every chain.

    Lower slope  -> the prediction is following the data.
    Higher slope -> the prediction is following the gate, and the growth is
                    just a more expensive way of reading the parameter back.

Usage:  python gate_sweep.py [n_images_per_mouse]

Results and reasoning: AUDIT §21.4.
"""
import sys

import numpy as np

import harness as C
from harness import myo, sarc

N_PER_MOUSE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
THRESH = sarc.DEFAULT_THRESHOLD

#: The same gates §19.5 swept: the band is held and only the chain gate moves,
#: so stage 1 is identical across a row and only stage 2 sees the change.
GATES = [(1.0, 2.2), (1.1, 2.4), (1.2, 2.6), (1.4, 2.9), (1.6, 3.2)]

files = C.images(N_PER_MOUSE)
print(f"{len(files)} images, threshold {THRESH:.4f}\n")

stages = [C.stage1(f, C.CHANNELS['actinin'], THRESH) for f in files]

mids, sl_trace, sl_iter = [], [], []
print(f"{'gate µm':>12s} {'mid':>6s} {'trace SL':>9s} {'iter SL':>9s} "
      f"{'trace len':>10s} {'iter len':>9s}")
for lo, hi in GATES:
    mid = (lo + hi) / 2.0
    a, b, la, lb = [], [], [], []
    for s in stages:
        ch_a, sarc_a, _ = sarc.trace(s['objs'], C.PX, d_lo_um=lo, d_hi_um=hi,
                                     shape=s['img'].shape,
                                     dir_map=s['dir_map'])
        res = myo.trace_iterative(
            s['objs'], C.PX, resp=s['resp'], resp_ang=s['resp_ang'],
            shape=s['img'].shape, thresh=THRESH, dir_map=s['dir_map'],
            seed_kw=dict(d_lo_um=lo, d_hi_um=hi))
        if sarc_a:
            a.append(np.median([d for _i, _j, d in sarc_a]))
            la.append(np.median([len(c) for c in ch_a]))
        if res['sarc']:
            b.append(np.median([d for _i, _j, d in res['sarc']]))
            lb.append(np.median([len(c) for c in res['chains']]))
    mids.append(mid)
    sl_trace.append(np.nanmedian(a) if a else np.nan)
    sl_iter.append(np.nanmedian(b) if b else np.nan)
    print(f"{lo:5.1f}-{hi:<6.1f} {mid:6.2f} {sl_trace[-1]:9.3f} "
          f"{sl_iter[-1]:9.3f} {np.nanmedian(la):10.1f} "
          f"{np.nanmedian(lb):9.1f}", flush=True)

m = np.array(mids)
for label, v in (('trace', np.array(sl_trace)),
                 ('iterative', np.array(sl_iter))):
    ok = np.isfinite(v)
    slope = np.polyfit(m[ok], v[ok], 1)[0] if ok.sum() > 1 else np.nan
    print(f"\n{label:10s} chain SL vs gate midpoint: slope {slope:+.3f}")
print(f"\n{'spectral':10s} SL does not move at all: "
      f"{sarc.DEFAULT_SL_UM:.3f} µm (§19.2, no tuning parameter)")
print("Whatever these slopes are, quote the spectral length.")
