"""D9b - negative controls with an ABSOLUTE threshold, as Cao used.

A percentile threshold passes a fixed fraction of pixels whatever the input, so
D9's first pass could not separate "the method finds structure everywhere" from
"my prototype's threshold guarantees it".  Here the threshold is calibrated on
CM actinin and then applied unchanged to channels that contain no sarcomeres.
"""
import os, glob, csv, numpy as np, tifffile, warnings, common, detector
warnings.filterwarnings("ignore")
CF = "/mnt/d/OneDrive - UW/Documents/GitHub/napari_pipeline/project_folder_bella_summer_2026"
CF_PX, CF_ACTIN = 0.2167, 2

man = common.manifest()
by_mouse = {}
for f in common.image_list():
    by_mouse.setdefault(man[os.path.basename(f)][1], []).append(f)
sub = [f for m in sorted(by_mouse) for f in by_mouse[m][:3]]

# --- calibrate the absolute threshold on CM actinin (the positive channel) ---
ts = []
for f in sub:
    b = os.path.basename(f)
    img = common.projections(f, channel=common.CH_ACTININ_RAW)["mean"]
    mask = common.cell_labels(b) > 0
    bp, _ = detector.bandpass(img, common.PX_UM)
    ts.append(np.percentile(bp[mask], 92.0))
T = float(np.median(ts))
print(f"absolute threshold calibrated on CM actinin: {T:.5f} "
      f"(per-image spread {np.min(ts):.5f}-{np.max(ts):.5f})\n")

def evaluate(name, imgs_masks, px):
    nz, nch, sl, cl, frac = [], [], [], [], []
    for img, mask in imgs_masks:
        r = detector.run(img, mask, px_um=px, thresh_abs=T)
        nz.append(len(r["objs"])); nch.append(len(r["chains"]))
        frac.append(float(r["zl"].sum()) / max(mask.sum(), 1))
        L = [s[2] for s in r["sarc"]]
        sl.append(np.median(L) if L else np.nan)
        cl.append(np.mean([len(c) for c in r["chains"]]) if r["chains"] else np.nan)
    row = dict(case=name, zl_area_frac=float(np.median(frac)), objs=float(np.median(nz)),
               chains=float(np.median(nch)), medSL=float(np.nanmedian(sl)),
               chainlen=float(np.nanmedian(cl)))
    print(f"{name:24s} zlFrac {row['zl_area_frac']:.4f}  objs {row['objs']:7.0f}  "
          f"chains {row['chains']:6.0f}  medSL {row['medSL']:.2f}  chainLen {row['chainlen']:.2f}", flush=True)
    return row

rows = []
for name, ch in (("CM actinin  (positive)", common.CH_ACTININ_RAW),
                 ("CM collagen (negative)", common.CH_COLLAGEN_RAW),
                 ("CM clover   (negative)", 0), ("CM ruby     (negative)", 2)):
    ims = [(common.projections(f, channel=ch)["mean"],
            common.cell_labels(os.path.basename(f)) > 0) for f in sub]
    rows.append(evaluate(name, ims, common.PX_UM))

# CF actin: no actinin in this dataset at all; own pixel size and cell masks
import csv as _csv
cf_files = sorted(glob.glob(os.path.join(CF, "images", "*", "*.tif")))[:6]
segs = {}
def cf_cells(path):
    b = os.path.basename(path)
    for m in glob.glob(os.path.join(CF, "output", "*_segmented.manifest.csv")):
        geno = os.path.basename(m).split("_segmented")[0]
        with open(m) as fh:
            for row in _csv.DictReader(fh):
                if os.path.basename(row["filename"]) == b:
                    p = os.path.join(CF, "output", f"{geno}_segmented.tiff")
                    if p not in segs:
                        segs[p] = tifffile.memmap(p, mode="r")
                    return np.asarray(segs[p][int(row["slice_index"])])[:, :, common.OUT_CELLS] > 0
    return None
ims = []
for f in cf_files:
    with tifffile.TiffFile(f) as t:
        vol = t.series[0].asarray()
    img = np.stack([common._bg_sub(vol[z, CF_ACTIN]) for z in range(vol.shape[0])]).mean(0)
    m = cf_cells(f)
    ims.append((img, m if m is not None else np.ones(img.shape, bool)))
rows.append(evaluate("CF actin    (negative)", ims, CF_PX))

with open("d9b_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
