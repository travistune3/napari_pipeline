"""§20.4's non-circular test, for both tracers.

Trace with ``dir_map=None`` — so the spectral fibril direction is **not** an
input to the tracing at all — then measure the median angle between the links
it made and that independently measured direction. Nothing here is circular:
the tracer never saw the quantity it is being scored against.

The measured baseline, from §20.4:

    random pairs within the gate     45.0°   (chance)
    Cao's rules alone                36.2°
    + the reciprocal-support test    27.7°

Lower is better; 0° would mean every link runs exactly along the local
striation. If `trace_iterative` grows chains that are *not* myofibrils, this is
the number that should get worse even while the chains get longer.

Usage:  python fibril_agreement.py [n_images_per_mouse]

Results and reasoning: AUDIT §21.3.
"""
import sys

import numpy as np

import harness as C
from harness import myo, sarc

N_PER_MOUSE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
THRESH = sarc.DEFAULT_THRESHOLD


def offsets(chains, objs, dir_map):
    """Angle between each link and the fibril direction measured over it."""
    P = np.array([[o['y'], o['x']] for o in objs], float)
    off = []
    for c in chains:
        for a, b in zip(c[:-1], c[1:]):
            mid = (P[a] + P[b]) / 2.0
            i = int(round((mid[0] - sarc.PATCH_PX / 2.0) / sarc.STRIDE_PX))
            j = int(round((mid[1] - sarc.PATCH_PX / 2.0) / sarc.STRIDE_PX))
            if not (0 <= i < dir_map.shape[0] and 0 <= j < dir_map.shape[1]):
                continue
            ang = float(dir_map[i, j])
            if not np.isfinite(ang):
                continue
            v = P[b] - P[a]
            conn = float(np.degrees(np.arctan2(v[0], v[1])) % 180.0)
            off.append(sarc.axis_diff(conn, ang))
    return off


files = C.images(N_PER_MOUSE)
print(f"{len(files)} images, threshold {THRESH:.4f}, dir_map NOT given to "
      f"either tracer\n")

rows = {'trace': [], 'iterative': []}
for f in files:
    s = C.stage1(f, C.CHANNELS['actinin'], THRESH)
    ch_a, _sa, _ba = sarc.trace(s['objs'], C.PX, shape=s['img'].shape,
                                dir_map=None)
    rows['trace'] += offsets(ch_a, s['objs'], s['dir_map'])
    res = myo.trace_iterative(s['objs'], C.PX, resp=s['resp'],
                              resp_ang=s['resp_ang'], shape=s['img'].shape,
                              thresh=THRESH, dir_map=None)
    rows['iterative'] += offsets(res['chains'], res['objs'], s['dir_map'])
    print(f"  {f.split('/')[-1][:40]:40s} "
          f"trace {len(ch_a):4d} chains, iterative {len(res['chains']):4d}",
          flush=True)

print(f"\n{'tracer':12s} {'links scored':>13s} {'median angle':>13s}")
for k, v in rows.items():
    print(f"{k:12s} {len(v):13d} {np.median(v) if v else float('nan'):12.1f}°")
print("\nreference (§20.4): chance 45.0°, Cao's rules 36.2°, "
      "+ reciprocal 27.7°")
