"""D9 - negative controls.  Channels that cannot contain sarcomeres must not
produce sarcomeres."""
import os, glob, csv, numpy as np, tifffile, warnings, common, detector, patches
warnings.filterwarnings("ignore")

CF = "/mnt/d/OneDrive - UW/Documents/GitHub/napari_pipeline/project_folder_bella_summer_2026"
CF_PX, CF_ACTIN = 0.2167, 2      # CF ch2 is actin (stress fibres), not actinin

man = common.manifest()
by_mouse = {}
for f in common.image_list():
    by_mouse.setdefault(man[os.path.basename(f)][1], []).append(f)
sub = [f for m in sorted(by_mouse) for f in by_mouse[m][:3]]

CASES = [("CM actinin  (positive)", common.CH_ACTININ_RAW, common.PX_UM),
         ("CM collagen (negative)", common.CH_COLLAGEN_RAW, common.PX_UM),
         ("CM clover   (negative)", 0, common.PX_UM),
         ("CM ruby     (negative)", 2, common.PX_UM)]

rows = []
for name, ch, px in CASES:
    prom, lam, nz, nch, sl, cl = [], [], [], [], [], []
    for f in sub:
        b = os.path.basename(f)
        pr = common.projections(f, channel=ch)
        img = pr["mean"]
        mask = common.cell_labels(b) > 0
        k, P = common.radial_power(img, mask)
        p, l = common.band_prominence(k, P)
        prom.append(p); lam.append(l)
        r = detector.run(img, mask, px_um=px)
        nz.append(len(r["objs"])); nch.append(len(r["chains"]))
        L = [s[2] for s in r["sarc"]]
        sl.append(np.median(L) if L else np.nan)
        cl.append(np.mean([len(c) for c in r["chains"]]) if r["chains"] else np.nan)
    rows.append(dict(case=name, n=len(sub), prom=np.nanmedian(prom), lam=np.nanmedian(lam),
                     zlines=np.median(nz), chains=np.median(nch),
                     sl=np.nanmedian(sl), chainlen=np.nanmedian(cl)))
    print(f"{name:24s} prom {rows[-1]['prom']:5.2f} @ {rows[-1]['lam']:.2f}um | "
          f"objs {rows[-1]['zlines']:6.0f} chains {rows[-1]['chains']:5.0f} "
          f"medSL {rows[-1]['sl']:.2f} meanChainLen {rows[-1]['chainlen']:.2f}", flush=True)

# CF: different pixel size, no actinin at all
cf_files = sorted(glob.glob(os.path.join(CF, "images", "*", "*.tif")))[:6]
prom, lam, nz, nch, sl, cl = [], [], [], [], [], []
for f in cf_files:
    with tifffile.TiffFile(f) as t:
        vol = t.series[0].asarray()
    v = np.stack([common._bg_sub(vol[z, CF_ACTIN]) for z in range(vol.shape[0])])
    img = v.mean(0)
    mask = np.ones(img.shape, bool)
    k, P = common.radial_power(img, mask)
    p, l = common.band_prominence(k, P)
    prom.append(p); lam.append(l)
    r = detector.run(img, mask, px_um=CF_PX)
    nz.append(len(r["objs"])); nch.append(len(r["chains"]))
    L = [s[2] for s in r["sarc"]]
    sl.append(np.median(L) if L else np.nan)
    cl.append(np.mean([len(c) for c in r["chains"]]) if r["chains"] else np.nan)
rows.append(dict(case="CF actin    (negative)", n=len(cf_files), prom=np.nanmedian(prom),
                 lam=np.nanmedian(lam), zlines=np.median(nz), chains=np.median(nch),
                 sl=np.nanmedian(sl), chainlen=np.nanmedian(cl)))
print(f"{'CF actin    (negative)':24s} prom {rows[-1]['prom']:5.2f} @ {rows[-1]['lam']:.2f}um | "
      f"objs {rows[-1]['zlines']:6.0f} chains {rows[-1]['chains']:5.0f} "
      f"medSL {rows[-1]['sl']:.2f} meanChainLen {rows[-1]['chainlen']:.2f}")

with open("d9_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
