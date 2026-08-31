"""Patch-wise local periodicity + structure tensor, shared by D2, D3, D7."""
import numpy as np, common
from scipy.ndimage import gaussian_filter

PATCH, STRIDE = 64, 32
LAM_LO, LAM_HI = 1.0, 3.0        # um, annulus searched for a local period


def structure_tensor(img, sigma_grad=1.0, sigma_int=6.0):
    """Coherence and orientation of the local intensity field."""
    a = np.asarray(img, float)
    gy, gx = np.gradient(gaussian_filter(a, sigma_grad))
    Jxx = gaussian_filter(gx * gx, sigma_int)
    Jyy = gaussian_filter(gy * gy, sigma_int)
    Jxy = gaussian_filter(gx * gy, sigma_int)
    tr = Jxx + Jyy
    d = np.sqrt(np.maximum((Jxx - Jyy) ** 2 + 4 * Jxy ** 2, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        coh = np.where(tr > 0, d / tr, 0.0)          # 0 isotropic .. 1 fully oriented
    ang = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)       # gradient direction
    return coh, ang, tr


def patch_period(patch, px_um=common.PX_UM, pad=4, lo_um=0.8, hi_um=4.0):
    """Dominant wavelength + direction in one patch, from its 2-D FFT.

    The raw patch spectrum is dominated by 1/f, so a plain argmax over an
    annulus just returns the annulus edge.  Power is therefore divided by its
    own radial mean profile before the search, which removes the isotropic
    background and leaves only directional structure.  The patch is zero-padded
    x`pad` so the peak can be located between radial bins, and the peak radius
    is refined by parabolic interpolation.

    Returns (lambda_um, angle_deg, quality, interior) where quality is the
    normalised peak height (1.0 = no excess over the isotropic background) and
    `interior` is False if the peak sits on the edge of the searched band,
    which means the band, not the data, chose the answer.
    """
    n0 = patch.shape[0]
    a = np.asarray(patch, float)
    if not np.isfinite(a).all() or a.std() == 0:
        return np.nan, np.nan, np.nan, False
    a = a - a.mean()
    w = np.outer(np.hanning(n0), np.hanning(n0))
    n = n0 * pad
    buf = np.zeros((n, n))
    o = (n - n0) // 2
    buf[o:o + n0, o:o + n0] = a * w
    F = np.fft.fftshift(np.fft.fft2(buf))
    P = F.real ** 2 + F.imag ** 2
    c = n // 2
    y, x = np.ogrid[:n, :n]
    ky, kx = (y - c), (x - c)
    r = np.sqrt(ky ** 2 + kx ** 2)
    ri = r.astype(int)
    # Ring MEDIAN, not mean: a coherent peak occupies a few pixels of its ring,
    # so a mean is inflated by the peak itself and divides it back down -- the
    # bug that made a clean synthetic sine unrecoverable.
    nr = int(ri.max()) + 1
    order = np.argsort(ri.ravel(), kind="stable")
    pv_sorted = P.ravel()[order]
    edges = np.searchsorted(ri.ravel()[order], np.arange(nr + 1))
    prof = np.array([np.median(pv_sorted[edges[j]:edges[j + 1]])
                     if edges[j + 1] > edges[j] else 0.0 for j in range(nr)])
    prof = np.maximum(prof, 1e-30)
    Pn = P / prof[ri]                      # isotropic background removed
    # r in padded pixels <-> wavelength in um:  lam = n0*px_um*pad/r ... but the
    # padded transform has n samples over n0 real pixels, so lam = n*px/r * (n0/n)
    with np.errstate(divide="ignore"):
        lam = np.where(r > 0, (n0 * px_um) * pad / np.maximum(r, 1e-9), np.inf)
    ann = (lam >= lo_um) & (lam <= hi_um)
    if ann.sum() < 8:
        return np.nan, np.nan, np.nan, False
    vals = Pn[ann]
    idx = np.argwhere(ann)
    i = int(np.argmax(vals))
    dy, dx = idx[i][0] - c, idx[i][1] - c
    rp = float(np.hypot(dy, dx))
    # parabolic refinement along the radial direction
    rr = np.array([rp - 1, rp, rp + 1])
    ur = np.array([dy, dx]) / max(rp, 1e-9)
    pv = []
    for rad in rr:
        yy, xx = int(round(c + ur[0] * rad)), int(round(c + ur[1] * rad))
        pv.append(Pn[yy, xx] if (0 <= yy < n and 0 <= xx < n) else 0.0)
    pv = np.array(pv, float)
    den = (pv[0] - 2 * pv[1] + pv[2])
    shift = 0.5 * (pv[0] - pv[2]) / den if den != 0 else 0.0
    shift = float(np.clip(shift, -0.5, 0.5))
    r_ref = rp + shift
    lam_ref = (n0 * px_um) * pad / max(r_ref, 1e-9)
    interior = bool(lo_um * 1.02 < lam_ref < hi_um * 0.98)
    return (float(lam_ref),
            float(np.degrees(np.arctan2(dy, dx)) % 180.0),
            float(vals[i]), interior)


def patch_grid(img, mask, min_cov=0.8):
    """Yield (r, c, lambda, angle, quality, coverage) over a strided grid."""
    h, w = img.shape
    out = []
    for r in range(0, h - PATCH + 1, STRIDE):
        for c in range(0, w - PATCH + 1, STRIDE):
            sub_m = mask[r:r + PATCH, c:c + PATCH]
            cov = sub_m.mean()
            if cov < min_cov:
                continue
            lam, ang, q = patch_period(img[r:r + PATCH, c:c + PATCH])
            out.append((r, c, lam, ang, q, cov))
    return out


def circ_dispersion(angles_deg):
    """Dispersion of axial (mod 180) angles: 0 = aligned, 1 = uniform."""
    a = np.asarray(angles_deg, float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return np.nan
    th = np.radians(a * 2.0)
    R = np.hypot(np.cos(th).mean(), np.sin(th).mean())
    return float(1.0 - R)


def patch_period_radial(patch, px_um=common.PX_UM, pad=4,
                        lo_um=1.0, hi_um=3.0, fit_lo_um=0.6, fit_hi_um=8.0):
    """Local period by radial-spectrum excess over a power-law background.

    Same statistic as D1 at image scale: fit log P = a log k + b outside the
    sarcomere band and report the largest P/P_fit inside it.  Orientation is
    collapsed by the radial average, so this is agnostic to how the patch is
    rotated -- which is the property Peterson's line-oriented estimator lacks
    (AUDIT 18.3).  Returns (lambda_um, prominence).
    """
    n0 = patch.shape[0]
    a = np.asarray(patch, float)
    if not np.isfinite(a).all() or a.std() == 0:
        return np.nan, np.nan
    a = a - a.mean()
    w = np.outer(np.hanning(n0), np.hanning(n0))
    n = n0 * pad
    buf = np.zeros((n, n)); o = (n - n0) // 2
    buf[o:o + n0, o:o + n0] = a * w
    F = np.fft.fftshift(np.fft.fft2(buf))
    P = F.real ** 2 + F.imag ** 2
    c = n // 2
    yy, xx = np.ogrid[:n, :n]
    ri = np.sqrt((yy - c) ** 2 + (xx - c) ** 2).astype(int)
    nb = np.bincount(ri.ravel(), weights=P.ravel())
    cn = np.bincount(ri.ravel())
    k = np.arange(len(nb))[cn > 0]
    Pr = (nb[cn > 0] / cn[cn > 0])
    # k here is in padded bins; wavelength = n*px/k
    lam = np.where(k > 0, n * px_um / np.maximum(k, 1e-9), np.inf)
    fit = (lam >= fit_lo_um) & (lam <= fit_hi_um) & (Pr > 0)
    band = (lam >= lo_um) & (lam <= hi_um)
    base = fit & ~band
    if base.sum() < 8 or band.sum() < 3:
        return np.nan, np.nan
    cf = np.polyfit(np.log(k[base]), np.log(Pr[base]), 1)
    ratio = Pr[band] / np.exp(np.polyval(cf, np.log(k[band])))
    i = int(np.argmax(ratio))
    return float(lam[band][i]), float(ratio[i])
