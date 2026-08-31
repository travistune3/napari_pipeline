"""D2 - what is the sarcomere length?   D3 - how misaligned is the data?"""
import os, numpy as np, csv, common, patches
from scipy.ndimage import label

PROM_MIN = 5.0          # 1/f null: median 2.0, p95 3.5, max 4.2 (80 draws)
COH_HI   = 0.5
man = common.manifest()
prows, crows = [], []
for i, f in enumerate(common.image_list()):
    b = os.path.basename(f); geno, mouse, _ = man[b]
    img = common.projections(f)["mean"]
    mask = common.cell_labels(b) > 0
    coh, ang, tr = patches.structure_tensor(img)
    ci = coh[mask]
    hi = (coh > COH_HI) & mask
    lab, n = label(hi)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([])
    big = sizes[sizes >= 1600]                      # >= 40x40 px ~ 4 sarcomeres
    pg = []
    h, w = img.shape
    for r in range(0, h - patches.PATCH + 1, patches.STRIDE):
        for c in range(0, w - patches.PATCH + 1, patches.STRIDE):
            sm = mask[r:r + patches.PATCH, c:c + patches.PATCH]
            if sm.mean() < 0.8:
                continue
            lam, prom = patches.patch_period_radial(
                img[r:r + patches.PATCH, c:c + patches.PATCH])
            pc = float(coh[r:r + patches.PATCH, c:c + patches.PATCH].mean())
            pa = float(np.degrees(np.angle(np.mean(np.exp(
                2j * ang[r:r + patches.PATCH, c:c + patches.PATCH])))) / 2 % 180)
            pg.append((r, c, lam, prom, pc, pa))
    lam = np.array([p[2] for p in pg], float)
    prom = np.array([p[3] for p in pg], float)
    pang = np.array([p[5] for p in pg], float)
    good = np.isfinite(prom) & (prom >= PROM_MIN)
    crows.append(dict(
        file=b, geno=geno, mouse=mouse, cell_frac=float(mask.mean()),
        coh_median=float(np.median(ci)) if ci.size else np.nan,
        coh_p90=float(np.percentile(ci, 90)) if ci.size else np.nan,
        hi_coh_frac=float(hi.sum() / max(mask.sum(), 1)),
        n_big_domains=int(big.size),
        big_domain_area_frac=float(big.sum() / max(mask.sum(), 1)),
        max_domain_px=int(sizes.max()) if sizes.size else 0,
        n_patches=len(pg), n_good=int(good.sum()),
        good_frac=float(good.mean()) if len(pg) else np.nan,
        prom_median=float(np.median(prom[np.isfinite(prom)])) if len(pg) else np.nan,
        lam_median=float(np.median(lam[good])) if good.any() else np.nan,
        lam_iqr=float(np.subtract(*np.percentile(lam[good], [75, 25]))) if good.sum() > 3 else np.nan,
        ang_disp_all=patches.circ_dispersion(pang),
        ang_disp_good=patches.circ_dispersion(pang[good])))
    for (r, c, l, p, pc, pa) in pg:
        prows.append(dict(file=b, geno=geno, mouse=mouse, r=r, c=c,
                          lam=l, prom=p, coh=pc, ang=pa))
    q = crows[-1]
    print(f"[{i+1}/41] {b} coh={q['coh_median']:.3f} hiCoh={q['hi_coh_frac']:.3f} "
          f"bigDom={q['n_big_domains']:2d} good={q['n_good']:3d}/{q['n_patches']:3d} "
          f"lam={q['lam_median'] if q['lam_median']==q['lam_median'] else float('nan'):.2f} "
          f"disp={q['ang_disp_good']:.3f}", flush=True)

for name, rows in (("d3_images.csv", crows), ("d2_patches.csv", prows)):
    with open(name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("\nwrote d3_images.csv, d2_patches.csv")
