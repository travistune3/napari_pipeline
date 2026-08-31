"""Shared harness for the §18 sarcomere diagnostics (D1-D9)."""
import os, glob, json
import numpy as np, tifffile

PROJ = "/mnt/d/OneDrive - UW/Documents/GitHub/napari_pipeline/project_folder_fall_2025"
# Projections are expensive to recompute, so they are cached beside this file
# unless SARC_CACHE points somewhere else.  Created on demand.
CACHE = os.environ.get(
    "SARC_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"))
os.makedirs(CACHE, exist_ok=True)
PX_UM = 0.18
CH_ACTININ_RAW = 4          # raw stack channel index (CM layout)
CH_COLLAGEN_RAW = 3
# 7-channel output: 0 collagen, 1 ecm_mask, 2 ecm_skel, 3 actinin,
# 4 cell labels, 5 force, 6 adhesion labels
OUT_ACTININ, OUT_CELLS = 3, 4


def image_list():
    fs = sorted(glob.glob(os.path.join(PROJ, "images", "*", "*.tif")))
    return [f for f in fs if os.path.getsize(f) > 0]


def manifest():
    """basename -> (genotype, mouse_id, slice_index)"""
    import csv
    out = {}
    for m in glob.glob(os.path.join(PROJ, "output", "*_segmented.manifest.csv")):
        geno = os.path.basename(m).split("_segmented")[0]
        with open(m) as fh:
            for row in csv.DictReader(fh):
                out[os.path.basename(row["filename"])] = (
                    geno, row.get("mouse_id", "?"), int(row["slice_index"]))
    return out


_SEG = {}


def _seg_slice(geno, idx):
    """One (H, W, 7) slice of a genotype's segmented stack, memmapped."""
    if geno not in _SEG:
        p = os.path.join(PROJ, "output", f"{geno}_segmented.tiff")
        _SEG[geno] = tifffile.memmap(p, mode="r")
    return np.asarray(_SEG[geno][idx])


def cell_labels(basename):
    """Cell label image from the shipped 7-channel stack, or None."""
    man = manifest()
    if basename not in man:
        return None
    geno, _, idx = man[basename]
    return _seg_slice(geno, idx)[:, :, OUT_CELLS]


def shipped_actinin(basename):
    man = manifest()
    if basename not in man:
        return None
    geno, _, idx = man[basename]
    return _seg_slice(geno, idx)[:, :, OUT_ACTININ]


def _bg_sub(img):
    """Mode-based background subtraction, as projection._bg_subtract does."""
    a = np.asarray(img, dtype=np.float64)
    vals, counts = np.unique(a.astype(np.int32), return_counts=True)
    mode = float(vals[np.argmax(counts)])
    return np.clip(a - mode, 0, None)


def _lapvar(sl):
    from scipy.ndimage import laplace
    return float(laplace(sl.astype(np.float32)).var())


def projections(path, channel=CH_ACTININ_RAW):
    """Four projection variants of one raw channel, cached.

    mean     -- mean over Z (what the pipeline does since P3)
    max      -- max over Z
    sharpest -- the single slice with the highest Laplacian variance
    trim     -- mean over slices whose Laplacian variance >= 20% of the max
    """
    key = f"{os.path.basename(path)}.c{channel}.npz"
    cp = os.path.join(CACHE, key)
    if os.path.exists(cp):
        z = np.load(cp)
        return {k: z[k] for k in z.files}
    with tifffile.TiffFile(path) as t:
        vol = t.series[0].asarray()          # (Z, C, H, W)
    v = np.stack([_bg_sub(vol[z, channel]) for z in range(vol.shape[0])]
                 ).astype(np.float32)
    lv = np.array([_lapvar(v[z]) for z in range(v.shape[0])])
    keep = lv >= 0.2 * lv.max()
    out = {"mean": v.mean(0), "max": v.max(0),
           "sharpest": v[int(np.argmax(lv))], "trim": v[keep].mean(0),
           "lapvar": lv.astype(np.float32),
           "nz": np.array([v.shape[0]]), "n_keep": np.array([int(keep.sum())])}
    np.savez_compressed(cp, **out)
    return out


def radial_power(img, mask=None, window=True):
    """Orientation-agnostic radial power spectrum.

    Returns (k, P) with k in cycles per image width.  Pixels outside `mask`
    are replaced by the in-mask mean so the masked-out region contributes no
    edge; a Hann window then suppresses the image-boundary discontinuity.
    """
    a = np.asarray(img, dtype=np.float64)
    if mask is not None:
        m = mask.astype(bool)
        if m.sum() < 100:
            return None, None
        a = np.where(m, a, a[m].mean())
    a = a - a.mean()
    if window:
        h, w = a.shape
        a = a * np.outer(np.hanning(h), np.hanning(w))
    F = np.fft.fftshift(np.fft.fft2(a))
    P = (F.real ** 2 + F.imag ** 2)
    h, w = P.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((y - cy) ** 2 * (w / h) ** 2 + (x - cx) ** 2).astype(int)
    nb = np.bincount(r.ravel(), weights=P.ravel())
    cn = np.bincount(r.ravel())
    k = np.arange(len(nb))
    good = cn > 0
    return k[good], (nb[good] / cn[good])


def k_to_um(k, n=1024, px_um=PX_UM):
    with np.errstate(divide="ignore"):
        return np.where(k > 0, n / np.maximum(k, 1e-9) * px_um, np.inf)


def band_prominence(k, P, lo_um=1.2, hi_um=2.4, fit_lo_um=0.7, fit_hi_um=8.0,
                    n=1024, px_um=PX_UM):
    """Peak height in the sarcomere band over a power-law fit of the rest.

    Fit log P = a log k + b on [fit_lo, fit_hi] um EXCLUDING the band, then
    report max(P / P_fit) inside the band and the wavelength where it occurs.
    """
    lam = k_to_um(k, n=n, px_um=px_um)
    fit = (lam >= fit_lo_um) & (lam <= fit_hi_um) & (P > 0)
    band = (lam >= lo_um) & (lam <= hi_um)
    base = fit & ~band
    if base.sum() < 20 or band.sum() < 3:
        return np.nan, np.nan
    c = np.polyfit(np.log(k[base]), np.log(P[base]), 1)
    pred = np.exp(np.polyval(c, np.log(k[band])))
    ratio = P[band] / pred
    i = int(np.argmax(ratio))
    return float(ratio[i]), float(lam[band][i])
