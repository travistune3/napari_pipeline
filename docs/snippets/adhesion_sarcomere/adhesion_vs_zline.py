"""Are vinculin adhesions spatially associated with z-lines? (Samarel 2005)

Costameres are vinculin bands that flank the Z lines, spaced 1.8-2.0 um --
against this dataset's measured 1.84 um. If the segmented adhesions are
costameric they should sit closer to detected z-lines than chance.

**The null is the entire methodology.** Adhesions are a peripheral population
and z-lines are interior, so a uniform in-cell null reports a large spurious
"avoidance" that is nothing but cell geometry. Two nulls are run here so the
difference is visible rather than assumed:

  uniform      -- points drawn anywhere in the cell mask
  edge-matched -- each null point drawn from in-cell pixels whose distance to
                  the cell boundary matches that adhesion's, so cell geometry
                  is held fixed and only the z-line relationship is tested

Everything comes from one co-registered 7-channel file, so there is no
registration step: 3 actinin, 4 cell labels, 5 force, 6 adhesion labels.

Usage:  python adhesion_vs_zline.py [n_images_per_genotype]

Results and reasoning: AUDIT §23.
"""
import os
import sys

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import measure

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "myofibril_iterative"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))
import harness as C                                    # noqa: E402
from harness import sarc                               # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
TOL_UM = 0.25            # how tightly the edge-matched null matches
rng = np.random.default_rng(0)


def zlines(act, cells):
    resp, _ang, _r = sarc.stage1(act, C.PX, kind='hybrid')
    zl = sarc._threshold(resp, cells, C.PX, sarc.RIDGE_DEFAULT_THRESHOLD,
                         None, 0.05)
    return sarc.zline_objects(zl, C.PX, intensity=act)[0]


def run():
    print(f"{'image':12s} {'adh':>5s} {'zl':>6s} {'d_edge adh':>11s} "
          f"{'d_edge zl':>10s} {'uniform':>8s} {'edge-matched':>13s}")
    uni, mat = [], []
    for geno in ('WT', 'I61Q'):
        p = os.path.join(C.sd.PROJ, 'output', f'{geno}_segmented.tiff')
        if not os.path.exists(p):
            continue
        st = tifffile.memmap(p, mode='r')
        for i in range(min(N, st.shape[0])):
            pl = np.asarray(st[i])
            act = pl[:, :, 3].astype(np.float32)
            cells = pl[:, :, 4] > 0
            adh = np.asarray(pl[:, :, 6]).astype(np.int32)
            if adh.max() == 0:
                continue
            objs = zlines(act, cells)
            A = np.array([r.centroid for r in measure.regionprops(adh)])
            if len(objs) < 50 or len(A) < 10:
                continue
            Z = np.array([[o['y'], o['x']] for o in objs])
            tree = cKDTree(Z)
            obs = float(np.median(tree.query(A)[0])) * C.PX

            d_edge = ndi.distance_transform_edt(cells)
            lim = np.array(cells.shape) - 1
            ai = np.clip(A.round().astype(int), 0, lim)
            zi = np.clip(Z.round().astype(int), 0, lim)
            da = d_edge[ai[:, 0], ai[:, 1]] * C.PX
            dz = d_edge[zi[:, 0], zi[:, 1]] * C.PX

            ys, xs = np.nonzero(cells)
            de = d_edge[ys, xs] * C.PX
            k = rng.choice(len(ys), size=len(A), replace=False)
            n_uni = float(np.median(tree.query(
                np.column_stack([ys[k], xs[k]]))[0])) * C.PX
            picks = []
            for v in da:
                cand = np.flatnonzero(np.abs(de - v) <= TOL_UM)
                picks.append(rng.choice(cand) if cand.size
                             else rng.integers(len(ys)))
            picks = np.array(picks)
            n_mat = float(np.median(tree.query(
                np.column_stack([ys[picks], xs[picks]]))[0])) * C.PX

            uni.append(obs / max(n_uni, 1e-9))
            mat.append(obs / max(n_mat, 1e-9))
            print(f"{geno}[{i}]{'':6s} {len(A):5d} {len(objs):6d} "
                  f"{np.median(da):10.2f}u {np.median(dz):9.2f}u "
                  f"{uni[-1]:8.2f} {mat[-1]:13.2f}")
    print(f"\n{len(uni)} images.  observed / null, <1 = adhesions sit CLOSER "
          f"to z-lines than chance")
    print(f"  uniform null      {np.median(uni):.2f}   <- cell geometry alone "
          f"produces this")
    print(f"  edge-matched null {np.median(mat):.2f}   <- the number that "
          f"means something")
    print("\nCostameres sit at the cell-substrate interface and this is a MEAN")
    print("PROJECTION over Z, so a negative result here is not yet evidence")
    print("against costameres -- retest on the ventral slices.")


if __name__ == '__main__':
    run()
