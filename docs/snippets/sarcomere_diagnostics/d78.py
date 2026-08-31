"""D7 - do the two instruments agree?   D8 - is sarcomere length depth-invariant?"""
import os, csv, numpy as np, tifffile, warnings, common, detector, patches
warnings.filterwarnings("ignore")

man = common.manifest()
files = common.image_list()

# ---------------- D7: chain-derived SL vs patch-radial SL, per cell ----------
rows = []
for i, f in enumerate(files):
    b = os.path.basename(f); geno, mouse, _ = man[b]
    img = common.projections(f)["mean"]
    cells = common.cell_labels(b)
    mask = cells > 0
    r = detector.run(img, mask)
    P = np.array([[o["y"], o["x"]] for o in r["objs"]]) if r["objs"] else np.zeros((0, 2))
    lab_of = (cells[np.clip(P[:, 0].astype(int), 0, cells.shape[0] - 1),
                    np.clip(P[:, 1].astype(int), 0, cells.shape[1] - 1)]
              if len(P) else np.zeros(0))
    per_cell_chain = {}
    for (a, bb, L) in r["sarc"]:
        cid = lab_of[a]
        if cid > 0:
            per_cell_chain.setdefault(int(cid), []).append(L)
    # patch instrument, per cell
    per_cell_patch = {}
    coh, ang, _ = patches.structure_tensor(img)
    for rr in range(0, img.shape[0] - patches.PATCH + 1, patches.STRIDE):
        for cc in range(0, img.shape[1] - patches.PATCH + 1, patches.STRIDE):
            sub = cells[rr:rr + patches.PATCH, cc:cc + patches.PATCH]
            if (sub > 0).mean() < 0.8:
                continue
            vals, cnts = np.unique(sub[sub > 0], return_counts=True)
            cid = int(vals[np.argmax(cnts)])
            lam, prom = patches.patch_period_radial(img[rr:rr + patches.PATCH, cc:cc + patches.PATCH])
            if np.isfinite(prom) and prom >= 5.0:
                per_cell_patch.setdefault(cid, []).append(lam)
    for cid in set(per_cell_chain) | set(per_cell_patch):
        ch = per_cell_chain.get(cid, []); pt = per_cell_patch.get(cid, [])
        rows.append(dict(file=b, geno=geno, mouse=mouse, cell=cid,
                         n_sarc=len(ch), n_patch=len(pt),
                         sl_chain=float(np.median(ch)) if ch else np.nan,
                         sl_patch=float(np.median(pt)) if pt else np.nan,
                         coh=float(np.median(coh[cells == cid]))))
    if (i + 1) % 10 == 0:
        print(f"  D7 {i+1}/41", flush=True)

with open("d7_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

import pandas as pd
d = pd.DataFrame(rows)
both = d.dropna(subset=["sl_chain", "sl_patch"])
both = both[(both.n_sarc >= 5) & (both.n_patch >= 3)]
print("\n=== D7: two instruments on the same cells ===")
print(f"  cells with both instruments (>=5 sarcomeres, >=3 patches): {len(both)} of {len(d)}")
if len(both) > 3:
    from scipy import stats
    diff = both.sl_chain - both.sl_patch
    print(f"  chain  median {both.sl_chain.median():.3f} um")
    print(f"  patch  median {both.sl_patch.median():.3f} um")
    print(f"  difference  median {diff.median():+.3f}  IQR {diff.quantile(.25):+.3f}..{diff.quantile(.75):+.3f}")
    print(f"  Spearman rho = {stats.spearmanr(both.sl_chain, both.sl_patch).statistic:+.3f} "
          f"(p = {stats.spearmanr(both.sl_chain, both.sl_patch).pvalue:.3g})")
    print(f"  corr(|difference|, coherence) = {stats.spearmanr(diff.abs(), both.coh).statistic:+.3f}")

# ---------------- D8: truncate every stack to 10 centre slices --------------
print("\n=== D8: depth invariance (all stacks truncated to 10 centre slices) ===")
rows8 = []
for i, f in enumerate(files):
    b = os.path.basename(f); geno, mouse, _ = man[b]
    cp = os.path.join(common.CACHE, b + ".trunc10.npy")
    if os.path.exists(cp):
        img_t = np.load(cp)
    else:
        with tifffile.TiffFile(f) as t:
            vol = t.series[0].asarray()
        nz = vol.shape[0]; s = max((nz - 10) // 2, 0)
        v = np.stack([common._bg_sub(vol[z, common.CH_ACTININ_RAW])
                      for z in range(s, min(s + 10, nz))]).astype(np.float32)
        img_t = v.mean(0); np.save(cp, img_t)
    img_f = common.projections(f)["mean"]
    mask = common.cell_labels(b) > 0
    nz = int(common.projections(f)["nz"][0])
    out = {}
    for tag, im in (("full", img_f), ("trunc", img_t)):
        r = detector.run(im, mask)
        L = [s[2] for s in r["sarc"]]
        k, P = common.radial_power(im, mask)
        pr, lm = common.band_prominence(k, P)
        out[tag] = (np.median(L) if L else np.nan, len(r["objs"]), len(r["chains"]), pr, lm)
    rows8.append(dict(file=b, mouse=mouse, nz=nz,
                      sl_full=out["full"][0], sl_trunc=out["trunc"][0],
                      obj_full=out["full"][1], obj_trunc=out["trunc"][1],
                      lam_full=out["full"][4], lam_trunc=out["trunc"][4],
                      prom_full=out["full"][3], prom_trunc=out["trunc"][3]))
    if (i + 1) % 10 == 0:
        print(f"  D8 {i+1}/41", flush=True)

with open("d8_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows8[0].keys())); w.writeheader(); w.writerows(rows8)
d8 = pd.DataFrame(rows8)
from scipy import stats
print(f"  median SL  full {d8.sl_full.median():.3f}  truncated {d8.sl_trunc.median():.3f} um")
print(f"  median |full - trunc| = {(d8.sl_full - d8.sl_trunc).abs().median():.4f} um  "
      f"p95 {(d8.sl_full - d8.sl_trunc).abs().quantile(.95):.4f}")
print(f"  spectral peak lambda: full {d8.lam_full.median():.3f}  trunc {d8.lam_trunc.median():.3f}")
print(f"  SL vs original n_z, full stacks : rho {stats.spearmanr(d8.nz, d8.sl_full).statistic:+.3f} "
      f"(p {stats.spearmanr(d8.nz, d8.sl_full).pvalue:.3g})")
print(f"  SL vs original n_z, truncated   : rho {stats.spearmanr(d8.nz, d8.sl_trunc).statistic:+.3f} "
      f"(p {stats.spearmanr(d8.nz, d8.sl_trunc).pvalue:.3g})")
print(f"  full-vs-trunc rank agreement    : rho {stats.spearmanr(d8.sl_full, d8.sl_trunc).statistic:+.3f}")
print(f"  z-line objects: full {d8.obj_full.median():.0f}  trunc {d8.obj_trunc.median():.0f}")
