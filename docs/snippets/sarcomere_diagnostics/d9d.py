"""Fair CF control: same restriction to cell masks as the CM measurement."""
import os, glob, csv, numpy as np, tifffile, warnings, common
warnings.filterwarnings("ignore")
CF = "/mnt/d/OneDrive - UW/Documents/GitHub/napari_pipeline/project_folder_bella_summer_2026"
segs = {}
def cf_cells(path):
    b = os.path.basename(path)
    for m in glob.glob(os.path.join(CF, "output", "*_segmented.manifest.csv")):
        geno = os.path.basename(m).split("_segmented")[0]
        with open(m) as fh:
            for row in csv.DictReader(fh):
                if os.path.basename(row["filename"]) == b:
                    p = os.path.join(CF, "output", f"{geno}_segmented.tiff")
                    if p not in segs: segs[p] = tifffile.memmap(p, mode="r")
                    return np.asarray(segs[p][int(row["slice_index"])])[:, :, common.OUT_CELLS] > 0
    return None
res = {}
for ch, name in ((2, "CF actin"), (0, "CF clover"), (1, "CF DAPI")):
    out = []
    for f in sorted(glob.glob(os.path.join(CF, "images", "*", "*.tif")))[:6]:
        with tifffile.TiffFile(f) as t: vol = t.series[0].asarray()
        img = np.stack([common._bg_sub(vol[z, ch]) for z in range(vol.shape[0])]).mean(0)
        m = cf_cells(f)
        if m is None or m.sum() < 1000: continue
        k, P = common.radial_power(img, m)
        out.append(common.band_prominence(k, P, n=img.shape[1], px_um=0.2167))
    a = np.array(out)
    res[name] = (np.median(a[:, 0]), np.median(a[:, 1]))
    print(f"{name:12s} (inside CF cell masks, n={len(a)}): prominence {res[name][0]:.2f} at {res[name][1]:.2f} um")
print("\nCM, inside cell masks, same statistic:")
print("  CM actinin 2.32 @1.81 | clover 1.61 @2.04 | ruby 1.23 @1.93 | collagen 1.03 @2.18")
