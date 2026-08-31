"""D6 - prepare the annotation crop set.  The scoring step needs humans."""
import os, glob, csv, numpy as np, warnings, common, detector
from skimage import io as skio
warnings.filterwarnings("ignore")
os.makedirs("d6_crops", exist_ok=True)
man = common.manifest()
by_mouse = {}
for f in common.image_list():
    by_mouse.setdefault(man[os.path.basename(f)][1], []).append(f)
rng = np.random.RandomState(0)
rows = []
n = 0
for m in sorted(by_mouse):
    for f in by_mouse[m][:3]:
        b = os.path.basename(f)
        img = common.projections(f)["mean"]; mask = common.cell_labels(b) > 0
        r = detector.run(img, mask, thresh_abs=0.11284)
        ys, xs = np.where(mask)
        for _ in range(60):
            if n >= 10: break
            cy, cx = ys[rng.randint(len(ys))], xs[rng.randint(len(xs))]
            y0 = int(np.clip(cy - 128, 0, img.shape[0] - 256))
            x0 = int(np.clip(cx - 128, 0, img.shape[1] - 256))
            sub = mask[y0:y0+256, x0:x0+256]
            if sub.mean() < 0.7: continue
            crop = img[y0:y0+256, x0:x0+256]
            lo, hi = np.percentile(crop, [1, 99.5])
            u8 = np.clip((crop - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
            skio.imsave(f"d6_crops/crop{n:02d}_raw.png", u8, check_contrast=False)
            ov = np.dstack([u8, u8, u8])
            zc = r["zl"][y0:y0+256, x0:x0+256]
            ov[zc] = [255, 40, 40]
            skio.imsave(f"d6_crops/crop{n:02d}_auto.png", ov, check_contrast=False)
            rows.append(dict(crop=f"crop{n:02d}", file=b, mouse=m, y0=y0, x0=x0,
                             auto_rois=int(zc.sum() > 0 and __import__("skimage").measure.label(zc).max())))
            n += 1
            break
with open("d6_crops/index.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} crops of 256x256 px written to d6_crops/ "
      f"({sum(r['auto_rois'] for r in rows)} automatic ROIs total, "
      f"median {int(np.median([r['auto_rois'] for r in rows]))} per crop)")
print("Scoring requires two independent human annotators; not run.")
