"""Prototype of the Cao et al. (2023) z-line + myofibril pipeline.

Stage 1: contrast stretch -> 2-D FFT bandpass annulus -> inverse -> threshold.
Stage 2: rule-based chaining of z-lines into myofibrils.

Written for the AUDIT 18.4 diagnostics, not for the pipeline.  Every constant
is a keyword argument in MICRONS and is scaled by px_um at use, because that is
what the repo's own doctrine requires (AUDIT 15, 17, P30).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
import common

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


def bandpass(img, px_um=common.PX_UM, sl_lo=1.2, sl_hi=2.6, smooth=3):
    """Cao stage 1 up to the inverse FFT.  Returns the filtered image."""
    a = np.asarray(img, float)
    lo, hi = np.percentile(a, [0.3, 99.7])
    a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    n = 1 << int(np.ceil(np.log2(max(a.shape))))     # next power of two
    buf = np.zeros((n, n)); buf[:a.shape[0], :a.shape[1]] = a
    F = np.fft.fftshift(np.fft.fft2(buf))
    c = n // 2
    y, x = np.ogrid[:n, :n]
    r = np.sqrt((y - c) ** 2 + (x - c) ** 2)
    R = 1.0 / px_um                                   # pixels per micron
    r_hi = n / (R * sl_lo)                            # short SL -> large radius
    r_lo = n / (R * sl_hi)
    m = ((r >= r_lo) & (r <= r_hi)).astype(float)
    for _ in range(smooth):
        m = ndi.percentile_filter(m, 50, size=3)
    out = np.real(np.fft.ifft2(np.fft.ifftshift(F * m)))
    return out[:a.shape[0], :a.shape[1]], (r_lo, r_hi)


def zline_mask(img, mask=None, px_um=common.PX_UM, sl_lo=1.2, sl_hi=2.6,
               thresh_pct=92.0, thresh_abs=None, min_area_um2=0.05):
    """Binary z-line mask.  `thresh_pct` is a percentile of the bandpassed
    image inside `mask` -- the tunable that Cao fixed at 21/255 and that D5
    sweeps."""
    bp, radii = bandpass(img, px_um, sl_lo, sl_hi)
    sel = mask.astype(bool) if mask is not None else np.ones(bp.shape, bool)
    if sel.sum() < 100:
        return np.zeros(bp.shape, bool), bp, radii
    # A percentile threshold passes a fixed FRACTION of pixels whatever the
    # input, which is why Cao used an absolute one.  The bandpass already
    # contrast-stretches to 0..1, so an absolute threshold is scale-free and
    # comparable across channels -- which is what D9 needs.
    t = float(thresh_abs) if thresh_abs is not None else np.percentile(bp[sel], thresh_pct)
    zl = (bp >= t) & sel
    zl = morphology.remove_small_objects(zl, max(int(min_area_um2 / px_um ** 2), 2))
    return zl, bp, radii


def zline_objects(zl, px_um=common.PX_UM, round_um=0.71):
    """Cao stage 2 step 2-3: open with a 3x3 cross, then per-object centroid,
    orientation and a round/flat label."""
    op = ndi.binary_opening(zl, CROSS)
    lab = measure.label(op)
    objs = []
    round_px = round_um / px_um
    for p in measure.regionprops(lab):
        if p.area < 3:
            continue
        cy, cx = p.centroid
        objs.append(dict(y=cy, x=cx, area=p.area,
                         # regionprops orientation is CCW from the row axis;
                         # convert to a 0-180 axis angle in image coordinates
                         ang=float(np.degrees(p.orientation) % 180.0),
                         major=float(p.axis_major_length),
                         round=bool(p.axis_major_length < round_px)))
    return objs, op


def _adiff(a, b):
    """Smallest difference between two axial (mod 180) angles."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def trace(objs, px_um=common.PX_UM, d_lo_um=1.2, d_hi_um=2.6,
          max_ang_diff=30.0, min_bend=135.0, perp_lo=45.0, perp_hi=135.0,
          crowd_thresh=7, sl_um=1.84, shape=None):
    """Cao stage 2: connect z-lines into myofibrils.

    Returns (chains, sarcomeres) where a chain is an ordered list of object
    indices and a sarcomere is (i, j, length_um).
    """
    n = len(objs)
    if n < 2:
        return [], []
    P = np.array([[o['y'], o['x']] for o in objs])
    A = np.array([o['ang'] for o in objs])
    rnd = np.array([o['round'] for o in objs])
    d_lo, d_hi = d_lo_um / px_um, d_hi_um / px_um

    # crowded regions: Cao convolves the centroid mask with a disk of 1.5*SL
    crowded = np.zeros(n, bool)
    if shape is not None:
        cm = np.zeros(shape, np.float32)
        for k, (yy, xx) in enumerate(P):
            cm[int(round(yy)), int(round(xx))] += 1
        rad = 1.5 * sl_um / px_um
        yy, xx = np.ogrid[-int(rad):int(rad) + 1, -int(rad):int(rad) + 1]
        disk = (yy ** 2 + xx ** 2 <= rad ** 2).astype(np.float32)
        dens = ndi.convolve(cm, disk, mode='constant')
        crowded = np.array([dens[int(round(y)), int(round(x))] > crowd_thresh
                            for y, x in P])

    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    cand = []
    for i, j in tree.query_pairs(d_hi):
        d = float(np.hypot(*(P[i] - P[j])))
        if d < d_lo:
            continue
        if not (rnd[i] or rnd[j]) and _adiff(A[i], A[j]) > max_ang_diff:
            continue
        v = P[j] - P[i]
        conn = float(np.degrees(np.arctan2(v[0], v[1])) % 180.0)
        # sarcomere axis should be roughly perpendicular to the z-lines
        perp = []
        for k in (i, j):
            if rnd[k]:
                continue
            perp.append(_adiff(conn, A[k]))
        if (crowded[i] or crowded[j]) and perp:
            if not all(perp_lo <= 90 + (p - 90) <= perp_hi for p in perp):
                pass
            if any(p < (perp_lo - 0.0) for p in perp):
                continue
        cost = (np.mean(perp) if perp else 45.0)
        cand.append((-cost, d, i, j, conn))
    cand.sort()                                  # most perpendicular first

    deg = np.zeros(n, int)
    nbr = [[] for _ in range(n)]
    comp = list(range(n))

    def find(a):
        while comp[a] != a:
            comp[a] = comp[comp[a]]; a = comp[a]
        return a

    def bend_ok(k, new):
        """Angle at k between its existing sarcomere and the proposed one."""
        if not nbr[k]:
            return True
        for o in nbr[k]:
            v1 = P[o] - P[k]; v2 = P[new] - P[k]
            cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
            if np.degrees(np.arccos(np.clip(cosang, -1, 1))) < min_bend:
                return False
        return True

    for _, d, i, j, conn in cand:
        if deg[i] >= 2 or deg[j] >= 2:
            continue
        if find(i) == find(j):
            continue
        if not (bend_ok(i, j) and bend_ok(j, i)):
            continue
        nbr[i].append(j); nbr[j].append(i)
        deg[i] += 1; deg[j] += 1
        comp[find(i)] = find(j)

    seen = set(); chains = []
    for s in range(n):
        if deg[s] == 1 and s not in seen:
            path = [s]; seen.add(s); prev, cur = None, s
            while True:
                nx = [k for k in nbr[cur] if k != prev]
                if not nx:
                    break
                prev, cur = cur, nx[0]
                if cur in seen:
                    break
                path.append(cur); seen.add(cur)
            if len(path) > 1:
                chains.append(path)
    sarc = []
    for ch in chains:
        for a, b in zip(ch[:-1], ch[1:]):
            sarc.append((a, b, float(np.hypot(*(P[a] - P[b]))) * px_um))
    return chains, sarc


def run(img, mask, px_um=common.PX_UM, **kw):
    """Full prototype: image -> (zline mask, objects, chains, sarcomeres)."""
    sk = {k: kw.pop(k) for k in ('sl_lo', 'sl_hi', 'thresh_pct', 'thresh_abs') if k in kw}
    zl, bp, radii = zline_mask(img, mask, px_um, **sk)
    objs, op = zline_objects(zl, px_um)
    chains, sarc = trace(objs, px_um, shape=img.shape, **kw)
    return dict(zl=zl, bp=bp, radii=radii, objs=objs, chains=chains, sarc=sarc)
