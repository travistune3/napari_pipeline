"""Screen candidate coverage-robust ECM architecture metrics on the CF v15 stacks.

The 8 skeleton metrics currently in the registry are near-deterministic functions
of ECM coverage (|rho| up to 0.87), so they measure how much of the field is
called matrix rather than how that matrix is arranged. This screens replacements
computed from the ECM *intensity* image (channel 0) rather than the binary mask.

Selection criteria, fixed in advance:
  (a) LOW |rho| vs coverage           -- it must not just be re-measuring coverage
  (b) HIGH between-mouse reliability  -- it must be measuring something stable
Explicitly NOT selected on group separation; that would be choosing the
instrument by the answer it gives.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import stats, ndimage
from skimage.feature import graycomatrix, graycoprops

REPO = Path(__file__).resolve().parents[2]
PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / 'project_folder_bella_summer_2026'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJ / 'output_v15'
sys.path.insert(0, str(REPO))
from napari_pipeline.ui.stats import _read_manifest


def structure_tensor_metrics(img, sigma=2.0, rho_sigma=6.0):
    """Coherence and orientation dispersion from the 2-D structure tensor.

    Coherence = (l1-l2)/(l1+l2), 0 = isotropic, 1 = perfectly aligned. It is a
    ratio of local eigenvalues, so scaling the image does not move it and
    neither does how much of the field is occupied.
    """
    img = img.astype(np.float64)
    gy, gx = np.gradient(ndimage.gaussian_filter(img, sigma))
    Jxx = ndimage.gaussian_filter(gx * gx, rho_sigma)
    Jyy = ndimage.gaussian_filter(gy * gy, rho_sigma)
    Jxy = ndimage.gaussian_filter(gx * gy, rho_sigma)

    tmp = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2)
    l1 = 0.5 * (Jxx + Jyy + tmp)
    l2 = 0.5 * (Jxx + Jyy - tmp)
    denom = l1 + l2
    coh = np.where(denom > 0, (l1 - l2) / np.maximum(denom, 1e-12), 0.0)

    # Weight by gradient energy: orientation is meaningless in flat regions.
    w = denom
    wsum = w.sum()
    if wsum <= 0:
        return dict(coherence=np.nan, orient_dispersion=np.nan)

    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
    # Circular variance on the doubled angle (orientation is mod pi).
    C = (w * np.cos(2 * theta)).sum() / wsum
    S = (w * np.sin(2 * theta)).sum() / wsum
    R = np.hypot(C, S)
    return dict(coherence=float((w * coh).sum() / wsum),
                orient_dispersion=float(1.0 - R))


def glcm_metrics(img, levels=32, distances=(5,)):
    """Haralick texture on the intensity image, quantised per image.

    Per-image quantisation to its own 1-99 percentile range makes these
    invariant to overall brightness, which differs between acquisitions.
    """
    lo, hi = np.percentile(img, [1, 99])
    if hi <= lo:
        return dict(glcm_contrast=np.nan, glcm_correlation=np.nan,
                    glcm_homogeneity=np.nan)
    q = np.clip((img - lo) / (hi - lo), 0, 1)
    q = (q * (levels - 1)).astype(np.uint8)
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    g = graycomatrix(q, distances=list(distances), angles=angles,
                     levels=levels, symmetric=True, normed=True)
    return dict(glcm_contrast=float(graycoprops(g, 'contrast').mean()),
                glcm_correlation=float(graycoprops(g, 'correlation').mean()),
                glcm_homogeneity=float(graycoprops(g, 'homogeneity').mean()))


def fft_anisotropy(img):
    """Angular concentration of the 2-D power spectrum.

    A fibrous, aligned matrix puts power into a narrow band of orientations; an
    isotropic one spreads it. Computed on the mean-subtracted, windowed image so
    the DC term and edge effects do not dominate.
    """
    a = img.astype(np.float64)
    a = a - a.mean()
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    P = np.abs(np.fft.fftshift(np.fft.fft2(a * win))) ** 2

    yy, xx = np.mgrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    r = np.hypot(yy - cy, xx - cx)
    # Mid-band only: very low r is illumination, very high r is noise.
    band = (r > 8) & (r < min(h, w) / 4.0)
    ang = np.arctan2(yy - cy, xx - cx)
    P_b, ang_b = P[band], ang[band]
    tot = P_b.sum()
    if tot <= 0:
        return dict(fft_anisotropy=np.nan)
    C = (P_b * np.cos(2 * ang_b)).sum() / tot
    S = (P_b * np.sin(2 * ang_b)).sum() / tot
    return dict(fft_anisotropy=float(np.hypot(C, S)))


def gap_metrics(mask):
    """Structure of the holes, which is what survives when coverage is high.

    For a near-confluent mask the informative structure is the gaps, not the
    medial axis of the occupied part. Reported as a fraction of the background
    so it does not trivially track coverage.
    """
    bg = ~mask
    if bg.sum() == 0:
        return dict(gap_mean_size=0.0, gap_size_cv=np.nan, gap_count_norm=0.0)
    lab, n = ndimage.label(bg)
    if n == 0:
        return dict(gap_mean_size=0.0, gap_size_cv=np.nan, gap_count_norm=0.0)
    sizes = np.bincount(lab.ravel())[1:].astype(float)
    return dict(gap_mean_size=float(sizes.mean()),
                gap_size_cv=float(sizes.std() / sizes.mean()) if sizes.mean() > 0 else np.nan,
                gap_count_norm=float(n / bg.sum() * 1e4))


rows = []
for seg in sorted(OUT.glob('*_segmented.tiff')):
    genotype = seg.name.replace('_segmented.tiff', '')
    arr = tifffile.imread(seg)
    man = _read_manifest(seg, arr.shape[0])
    for i in range(arr.shape[0]):
        inten = arr[i, :, :, 0]
        mask = arr[i, :, :, 1] > 0
        rec = dict(genotype=genotype, slice_index=i,
                   coverage=float(mask.mean()))
        if man is not None and i < len(man):
            rec['source_file'] = man[i].get('filename')
            rec['mouse_id'] = man[i].get('mouse_id')
        rec.update(structure_tensor_metrics(inten))
        rec.update(glcm_metrics(inten))
        rec.update(fft_anisotropy(inten))
        rec.update(gap_metrics(mask))
        rows.append(rec)
        print('.', end='', flush=True)
    del arr
print()

df = pd.DataFrame(rows)
df.to_csv(Path(__file__).parent / 'ecm_candidates.csv', index=False)

METRICS = ['coherence', 'orient_dispersion', 'glcm_contrast', 'glcm_correlation',
           'glcm_homogeneity', 'fft_anisotropy', 'gap_mean_size', 'gap_size_cv',
           'gap_count_norm']

print(f'\n{len(df)} images\n')
print('%-20s %8s %9s %12s' % ('metric', 'rho_cov', 'p', 'reliability'))
print('-' * 52)
for m in METRICS:
    v = pd.to_numeric(df[m], errors='coerce')
    ok = v.notna()
    if ok.sum() < 10:
        print('%-20s   all-NaN' % m)
        continue
    r = stats.spearmanr(df['coverage'][ok], v[ok])
    # Reliability: between-mouse variance as a share of total (ICC-like).
    sub = df.loc[ok, ['mouse_id', m]].dropna()
    grand = sub[m].mean()
    gm = sub.groupby('mouse_id')[m].agg(['mean', 'count'])
    ssb = (gm['count'] * (gm['mean'] - grand) ** 2).sum()
    sst = ((sub[m] - grand) ** 2).sum()
    rel = ssb / sst if sst > 0 else np.nan
    print('%-20s %+8.3f %9.2g %12.3f' % (m, r.statistic, r.pvalue, rel))

print('\nFor comparison, the incumbent skeleton metrics on the same images:')
ecm = pd.read_csv(OUT / 'ecm.csv')
ecm['coverage'] = ecm['ecm_area'] / (1022 * 1022)
for m in ['mean_fiber_width', 'branch_density', 'mean_branch_length',
          'skeleton_length', 'dead_end_ratio']:
    if m not in ecm.columns:
        continue
    v = pd.to_numeric(ecm[m], errors='coerce')
    ok = v.notna()
    r = stats.spearmanr(ecm['coverage'][ok], v[ok])
    sub = ecm.loc[ok, ['mouse_id', m]].dropna()
    grand = sub[m].mean()
    gm = sub.groupby('mouse_id')[m].agg(['mean', 'count'])
    ssb = (gm['count'] * (gm['mean'] - grand) ** 2).sum()
    sst = ((sub[m] - grand) ** 2).sum()
    rel = ssb / sst if sst > 0 else np.nan
    print('%-20s %+8.3f %9.2g %12.3f' % (m, r.statistic, r.pvalue, rel))
