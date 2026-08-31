"""D1 - is the striation resolvable in the projection at all?"""
import os, json, numpy as np, common

VARIANTS = ["mean", "max", "sharpest", "trim", "pipeline"]
rows = []
man = common.manifest()
for i, f in enumerate(common.image_list()):
    b = os.path.basename(f)
    geno, mouse, _ = man[b]
    pr = common.projections(f)
    cells = common.cell_labels(b)
    mask = cells > 0
    imgs = {k: pr[k] for k in VARIANTS[:4]}
    imgs["pipeline"] = common.shipped_actinin(b)
    r = {"file": b, "geno": geno, "mouse": mouse,
         "nz": int(pr["nz"][0]), "n_keep": int(pr["n_keep"][0]),
         "cell_frac": float(mask.mean())}
    for v in VARIANTS:
        k, P = common.radial_power(imgs[v], mask)
        if k is None:
            r[v + "_prom"] = np.nan; r[v + "_lam"] = np.nan; continue
        prom, lam = common.band_prominence(k, P)
        r[v + "_prom"] = prom; r[v + "_lam"] = lam
    rows.append(r)
    print(f"[{i+1}/41] {b} nz={r['nz']} " +
          " ".join(f"{v}={r[v+'_prom']:.2f}@{r[v+'_lam']:.2f}um" for v in VARIANTS),
          flush=True)

import csv
with open("d1_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("\n=== D1 summary: band prominence (max P/P_fit in 1.2-2.4 um) ===")
for v in VARIANTS:
    a = np.array([r[v + "_prom"] for r in rows], float)
    l = np.array([r[v + "_lam"] for r in rows], float)
    print(f"{v:9s} median {np.nanmedian(a):6.2f}  p90 {np.nanpercentile(a,90):6.2f}  "
          f"max {np.nanmax(a):6.2f}  n>1.5x {(a>1.5).sum():2d}/41  "
          f"median peak lambda {np.nanmedian(l):.2f} um")
