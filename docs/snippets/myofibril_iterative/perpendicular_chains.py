"""Are chains running ALONG a z-band instead of across the sarcomeres?

Reported from the GUI: where three or four myofibrils run in parallel, the
tracer lays short chains **perpendicular** to them, plus noise at the ends.

The geometry that would explain it: parallel myofibrils are in lateral
register, so their z-disks form a 2-D lattice rather than independent rows. A
z-band spanning four parallel fibrils *is* four collinear disks a
sarcomere-ish apart, which is exactly what the isotropic seed gate accepts and
exactly what the reciprocal-support test asks for. This is AUDIT §20.12 in
concrete form: with an isotropic stage 1, a chain along a z-line and a chain
across sarcomeres are the same object.

`dir_map` is the one measurement that can tell them apart -- a striation's wave
vector points ALONG the fibril, so a real link runs within `dir_tol` of it and
a z-band chain runs near 90° to it. This script classifies every chain by that
angle, and separately asks whether the chains it condemns are the short ones.

Three questions, three answers:

1. how many chains run perpendicular to the local fibril direction;
2. whether they are short (the report says they are);
3. whether they are **seeded** that way or **grown** that way -- i.e. whether
   this is inherited from `sarcomere.trace` or added here.

Usage:  python perpendicular_chains.py [n_images_per_mouse]

Results and reasoning: AUDIT §21.10.
"""
import sys

import numpy as np

import harness as C
from harness import myo, sarc

N_PER_MOUSE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
THRESH = sarc.DEFAULT_THRESHOLD
ALIGNED, PERP = 30.0, 60.0


def chain_axis_offset(chain, objs, dir_map):
    """Angle between a chain's own axis and the local fibril direction.

    The chain's axis is a TLS fit over all of its centroids, and the fibril
    direction is the median over the patches its links sit in -- one number
    per chain rather than per link, because the question is about the chain.
    Returns None where no patch names a direction anywhere along it.
    """
    P = np.array([[objs[i]['y'], objs[i]['x']] for i in chain], float)
    u = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
    axis = float(np.degrees(np.arctan2(u[0], u[1])) % 180.0)
    angs = []
    for a, b in zip(chain[:-1], chain[1:]):
        mid = (P[list(chain).index(a)] + P[list(chain).index(b)]) / 2.0
        i = int(round((mid[0] - sarc.PATCH_PX / 2.0) / sarc.STRIDE_PX))
        j = int(round((mid[1] - sarc.PATCH_PX / 2.0) / sarc.STRIDE_PX))
        if 0 <= i < dir_map.shape[0] and 0 <= j < dir_map.shape[1]:
            v = float(dir_map[i, j])
            if np.isfinite(v):
                angs.append(v)
    if not angs:
        return None, axis
    return sarc.axis_diff(axis, float(np.median(angs))), axis


def classify(chains, objs, dir_map):
    rows = []
    for c in chains:
        off, _axis = chain_axis_offset(c, objs, dir_map)
        if off is None:
            rows.append(('unknown', len(c)))
        elif off <= ALIGNED:
            rows.append(('aligned', len(c)))
        elif off >= PERP:
            rows.append(('perpendicular', len(c)))
        else:
            rows.append(('oblique', len(c)))
    return rows


def report(name, rows):
    tot = len(rows)
    print(f"\n  {name}  ({tot} chains)")
    for k in ('aligned', 'oblique', 'perpendicular', 'unknown'):
        sel = [n for c, n in rows if c == k]
        if not sel:
            continue
        print(f"    {k:14s} {len(sel):5d}  {100 * len(sel) / tot:5.1f}%   "
              f"median length {np.median(sel):4.1f}   "
              f"p90 {np.percentile(sel, 90):4.1f}")
    known = [n for c, n in rows if c in ('aligned', 'perpendicular')]
    perp = [n for c, n in rows if c == 'perpendicular']
    if known:
        print(f"    -> of the chains the spectrum can judge, "
              f"{100 * len(perp) / len(known):.1f}% run across the fibrils")


if __name__ == '__main__':
    files = C.images(N_PER_MOUSE)
    print(f"{len(files)} images, threshold {THRESH:.4f}")
    print(f"aligned <= {ALIGNED:.0f}deg, perpendicular >= {PERP:.0f}deg "
          f"from the local spectral fibril direction")

    all_rows = {'trace': [], 'iterative': [], 'seeds': []}
    end_resp = {'trace': [], 'iterative': []}

    for f in files:
        s = C.stage1(f, C.CHANNELS['actinin'], THRESH)
        dm = s['dir_map']

        ch_a, _sa, _ba = sarc.trace(s['objs'], C.PX, shape=s['img'].shape,
                                    dir_map=dm)
        all_rows['trace'] += classify(ch_a, s['objs'], dm)

        hist = []
        res = myo.trace_iterative(s['objs'], C.PX, resp=s['resp'],
                                  resp_ang=s['resp_ang'], shape=s['img'].shape,
                                  thresh=THRESH, dir_map=dm, history=hist)
        all_rows['iterative'] += classify(res['chains'], res['objs'], dm)
        seeds = next((st.chains for st in hist if st.phase == 'seed'), [])
        all_rows['seeds'] += classify(seeds, res['objs'], dm)

        # "Noise at the end": how the stage-1 response at the last object of a
        # chain compares with the median over the chain's interior. A growth
        # phase with no response floor can append anything the geometry allows.
        for label, chains, objs in (('trace', ch_a, s['objs']),
                                    ('iterative', res['chains'], res['objs'])):
            for c in chains:
                if len(c) < 4:
                    continue
                r = [float(s['resp'][int(round(objs[i]['y'])),
                                     int(round(objs[i]['x']))]) for i in c]
                interior = np.median(r[1:-1])
                if interior > 0:
                    end_resp[label] += [r[0] / interior, r[-1] / interior]
        print(f"  {f.split('/')[-1][:40]:40s} done", flush=True)

    print("\n=== chain orientation against the spectral fibril direction ===")
    report('seed chains (sarcomere.trace inside trace_iterative)',
           all_rows['seeds'])
    report('sarcomere.trace', all_rows['trace'])
    report('trace_iterative', all_rows['iterative'])

    print("\n=== 'noise at the end': stage-1 response at a chain end, "
          "relative to its interior median ===")
    for k, v in end_resp.items():
        if v:
            v = np.array(v)
            print(f"  {k:12s} median {np.median(v):.3f}   "
                  f"frac below 0.7 {np.mean(v < 0.7):.3f}   "
                  f"frac below 0.5 {np.mean(v < 0.5):.3f}   (n={v.size})")
