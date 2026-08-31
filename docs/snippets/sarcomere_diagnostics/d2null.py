"""Negative control for D2: the same patch-level period estimator, run on
channels that contain no sarcomeres."""
import os, glob, csv, numpy as np, tifffile, warnings, common, patches
warnings.filterwarnings("ignore")
CF = "/mnt/d/OneDrive - UW/Documents/GitHub/napari_pipeline/project_folder_bella_summer_2026"
man = common.manifest()
by_mouse = {}
for f in common.image_list():
    by_mouse.setdefault(man[os.path.basename(f)][1], []).append(f)
sub = [f for m in sorted(by_mouse) for f in by_mouse[m][:3]]

def scan(img, mask, px):
    lam, prom = [], []
    for r in range(0, img.shape[0] - patches.PATCH + 1, patches.STRIDE):
        for c in range(0, img.shape[1] - patches.PATCH + 1, patches.STRIDE):
            if mask[r:r+patches.PATCH, c:c+patches.PATCH].mean() < 0.8: continue
            l, p = patches.patch_period_radial(img[r:r+patches.PATCH, c:c+patches.PATCH], px_um=px)
            lam.append(l); prom.append(p)
    return np.array(lam, float), np.array(prom, float)

print(f"{'channel':26s} {'patches':>8} {'above null':>11} {'%':>6} {'lam med':>8} {'lam IQR':>13}")
rows=[]
for ch, name in ((common.CH_ACTININ_RAW, "CM actinin  (positive)"),
                 (common.CH_COLLAGEN_RAW, "CM collagen (negative)"),
                 (0, "CM clover   (negative)"), (2, "CM ruby     (negative)")):
    L, P = [], []
    for f in sub:
        img = common.projections(f, channel=ch)["mean"]
        m = common.cell_labels(os.path.basename(f)) > 0
        l, p = scan(img, m, common.PX_UM); L.append(l); P.append(p)
    L = np.concatenate(L); P = np.concatenate(P); g = P >= 5.0
    rows.append((name, len(L), int(g.sum()), 100*g.mean(),
                 np.median(L[g]) if g.any() else np.nan,
                 np.percentile(L[g], [25,75]) if g.sum()>3 else [np.nan]*2))
    print(f"{name:26s} {len(L):8d} {int(g.sum()):11d} {100*g.mean():6.1f} "
          f"{rows[-1][4]:8.2f} {rows[-1][5][0]:6.2f}-{rows[-1][5][1]:.2f}", flush=True)

segs={}
def cf_cells(path):
    b=os.path.basename(path)
    for m in glob.glob(os.path.join(CF,"output","*_segmented.manifest.csv")):
        geno=os.path.basename(m).split("_segmented")[0]
        with open(m) as fh:
            for row in csv.DictReader(fh):
                if os.path.basename(row["filename"])==b:
                    p=os.path.join(CF,"output",f"{geno}_segmented.tiff")
                    if p not in segs: segs[p]=tifffile.memmap(p,mode="r")
                    return np.asarray(segs[p][int(row["slice_index"])])[:,:,common.OUT_CELLS]>0
    return None
for ch, name in ((2,"CF actin    (negative)"), (0,"CF clover   (negative)")):
    L,P=[],[]
    for f in sorted(glob.glob(os.path.join(CF,"images","*","*.tif")))[:6]:
        with tifffile.TiffFile(f) as t: vol=t.series[0].asarray()
        img=np.stack([common._bg_sub(vol[z,ch]) for z in range(vol.shape[0])]).mean(0)
        m=cf_cells(f)
        if m is None or m.sum()<1000: continue
        l,p=scan(img,m,0.2167); L.append(l); P.append(p)
    L=np.concatenate(L); P=np.concatenate(P); g=P>=5.0
    print(f"{name:26s} {len(L):8d} {int(g.sum()):11d} {100*g.mean():6.1f} "
          f"{np.median(L[g]) if g.any() else float('nan'):8.2f} "
          f"{np.percentile(L[g],25) if g.sum()>3 else float('nan'):6.2f}-"
          f"{np.percentile(L[g],75) if g.sum()>3 else float('nan'):.2f}", flush=True)
