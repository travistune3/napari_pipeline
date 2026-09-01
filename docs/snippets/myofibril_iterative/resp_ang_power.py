"""Can `resp_ang` separate a chain along a z-band from one across sarcomeres?

§21.5 measured the `perp` term as a chain-averaged SCORE at weight 1 and found
it does nothing. That is a weak way to ask: a mean over a chain, used only to
prune, cannot act on the link that was wrong. Before building a per-link gate
on the same signal, this asks the prior question directly.

The geometry, if `resp_ang` works: it is the z-disk's own long axis, so a real
sarcomere-to-sarcomere link **crosses** it (near 90°) and a chain running
along a z-band **follows** it (near 0°). If the two populations separate, a
gate is worth building. If they do not, `resp_ang` is measured at chance here
in the same way §20.11 measured the structure tensor, and the honest answer is
to say so and stop.

Ground truth is `dir_map`, which is independent of `resp_ang` -- one is the
spectrum of a 64-px patch, the other a Hessian eigenvector at a pixel -- so
this is not circular. It is only available on the chains `dir_map` can judge,
which is the price of having a ground truth at all.

Usage:  python resp_ang_power.py [n_images_per_mouse]

Results and reasoning: AUDIT §21.8.
"""
import sys

import numpy as np

import harness as C
from harness import myo, sarc
from perpendicular_chains import chain_axis_offset, ALIGNED, PERP

N_PER_MOUSE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
# resp_ang exists only for the ridge and hybrid filters -- the annulus has no
# per-pixel orientation at all, which is §20.12's whole complaint.
KIND, THRESH = 'hybrid', sarc.RIDGE_DEFAULT_THRESHOLD


def link_perp(chain, objs, resp_ang):
    """Mean angle between a chain's links and the local ridge angle, 0-90."""
    vals = []
    for a, b in zip(chain[:-1], chain[1:]):
        pa = np.array([objs[a]['y'], objs[a]['x']])
        pb = np.array([objs[b]['y'], objs[b]['x']])
        mid = (pa + pb) / 2.0
        r, c = int(round(mid[0])), int(round(mid[1]))
        if not (0 <= r < resp_ang.shape[0] and 0 <= c < resp_ang.shape[1]):
            continue
        v = float(resp_ang[r, c])
        if np.isfinite(v):
            conn = float(np.degrees(np.arctan2(*(pb - pa))) % 180.0)
            vals.append(sarc.axis_diff(conn, v))
    return float(np.mean(vals)) if vals else None


files = C.images(N_PER_MOUSE)
print(f"{len(files)} images, stage 1 = {KIND}, threshold {THRESH:.4f}\n")

groups = {'aligned': [], 'perpendicular': []}
for f in files:
    s = C.stage1(f, C.CHANNELS['actinin'], THRESH, kind=KIND)
    dm, ra = s['dir_map'], s['resp_ang']
    res = myo.trace_iterative(s['objs'], C.PX, resp=s['resp'], resp_ang=ra,
                              shape=s['img'].shape, thresh=THRESH, dir_map=dm)
    for c in res['chains']:
        off, _axis = chain_axis_offset(c, res['objs'], dm)
        if off is None:
            continue
        key = ('aligned' if off <= ALIGNED else
               'perpendicular' if off >= PERP else None)
        if key is None:
            continue
        p = link_perp(c, res['objs'], ra)
        if p is not None:
            groups[key].append(p)
    print(f"  {f.split('/')[-1][:40]:40s} done", flush=True)

print("\nMean angle between a chain's links and the local ridge angle")
print("(if resp_ang works: ALIGNED chains cross the z-disks -> near 90,")
print(" PERPENDICULAR chains follow them -> near 0)\n")
print(f"{'chain class':16s} {'n':>5s} {'median':>8s} {'p25':>7s} {'p75':>7s}")
for k, v in groups.items():
    if v:
        a = np.array(v)
        print(f"{k:16s} {a.size:5d} {np.median(a):8.1f} "
              f"{np.percentile(a, 25):7.1f} {np.percentile(a, 75):7.1f}")

a, b = np.array(groups['aligned']), np.array(groups['perpendicular'])
if a.size and b.size:
    # Separation, as the AUC of the one-sided test "is a chain aligned?".
    # 0.5 is chance; that is the number that decides whether a gate on this
    # signal could work at all.
    wins = int((a[:, None] > b[None, :]).sum())
    ties = int((a[:, None] == b[None, :]).sum())
    auc = (wins + 0.5 * ties) / float(a.size * b.size)
    print(f"\nseparation (AUC, 0.5 = chance): {auc:.3f}")
    print(f"difference of medians: {np.median(a) - np.median(b):+.1f} deg")
    print("\nA gate on resp_ang is worth building only if this is well above"
          "\n0.5. §20.11 measured the structure tensor at chance and rejected"
          "\nit; the same standard applies here.")
