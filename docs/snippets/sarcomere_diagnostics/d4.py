"""D4 - how much does actinin saturation intrude on the detected z-lines?"""
import os, csv, numpy as np, tifffile, common, detector

rows = []
man = common.manifest()
for i, f in enumerate(common.image_list()):
    b = os.path.basename(f); geno, mouse, _ = man[b]
    cp = os.path.join(common.CACHE, b + ".sat.npy")
    if os.path.exists(cp):
        sat = np.load(cp)
    else:
        with tifffile.TiffFile(f) as t:
            vol = t.series[0].asarray()
        sat = (vol[:, common.CH_ACTININ_RAW] >= 65535).any(0)
        np.save(cp, sat)
    mask = common.cell_labels(b) > 0
    img = common.projections(f)["mean"]
    r = detector.run(img, mask)
    zl = r["zl"]
    objs = r["objs"]
    # per-object saturation
    from skimage import measure
    lab = measure.label(zl)
    sat_obj = 0
    for p in measure.regionprops(lab, intensity_image=sat.astype(np.float32)):
        if p.intensity_max > 0:
            sat_obj += 1
    rows.append(dict(file=b, geno=geno, mouse=mouse,
                     sat_frac_image=float(sat.mean()),
                     sat_frac_in_cells=float(sat[mask].mean()) if mask.any() else np.nan,
                     sat_frac_in_zlines=float(sat[zl].mean()) if zl.any() else np.nan,
                     enrichment=float(sat[zl].mean() / max(sat[mask].mean(), 1e-12)) if zl.any() and mask.any() else np.nan,
                     n_objs=len(objs), n_obj_touching_sat=sat_obj,
                     frac_obj_touching_sat=sat_obj / max(len(objs), 1),
                     round_frac=float(np.mean([o["round"] for o in objs])) if objs else np.nan))
    print(f"[{i+1}/41] {b} sat_img={rows[-1]['sat_frac_image']:.5f} "
          f"sat_zl={rows[-1]['sat_frac_in_zlines']:.5f} "
          f"enrich={rows[-1]['enrichment']:.2f} objTouch={rows[-1]['frac_obj_touching_sat']:.4f} "
          f"round={rows[-1]['round_frac']:.3f}", flush=True)

with open("d4_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

import numpy as np
def s(k): return np.array([r[k] for r in rows], float)
print("\n=== D4 summary ===")
for k in ["sat_frac_image","sat_frac_in_cells","sat_frac_in_zlines","enrichment",
          "frac_obj_touching_sat","round_frac"]:
    v = s(k); print(f"  {k:24s} median {np.nanmedian(v):.5f}  max {np.nanmax(v):.5f}")
print(f"  images with any saturation: {(s('sat_frac_image')>0).sum()}/41")
r_ = np.corrcoef(s('sat_frac_in_zlines'), s('round_frac'))[0,1]
print(f"  corr(sat in z-lines, round-object fraction) = {r_:+.3f}")
