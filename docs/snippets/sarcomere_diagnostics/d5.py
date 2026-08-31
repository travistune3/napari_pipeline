"""D5 - does the answer depend on the tuning constants?"""
import os, numpy as np, csv, common, detector, warnings
warnings.filterwarnings("ignore")

man = common.manifest()
files = common.image_list()
# 12 images, three per mouse
by_mouse = {}
for f in files:
    by_mouse.setdefault(man[os.path.basename(f)][1], []).append(f)
sub = [f for m in sorted(by_mouse) for f in by_mouse[m][:3]]
print("subset:", len(sub), "images,", len(by_mouse), "mice\n")

cache = {}
def load(f):
    b = os.path.basename(f)
    if b not in cache:
        cache[b] = (common.projections(f)["mean"], common.cell_labels(b) > 0)
    return cache[b]

def measure(sl_lo, sl_hi, thr, d_lo, d_hi):
    nz, nc, sl, frac = [], [], [], []
    for f in sub:
        img, mask = load(f)
        r = detector.run(img, mask, sl_lo=sl_lo, sl_hi=sl_hi, thresh_pct=thr,
                         d_lo_um=d_lo, d_hi_um=d_hi)
        nz.append(len(r["objs"])); nc.append(len(r["chains"]))
        frac.append(float(r["zl"].sum()) / max(mask.sum(), 1))
        L = [s[2] for s in r["sarc"]]
        sl.append(np.median(L) if L else np.nan)
    return (np.median(nz), np.median(nc), np.nanmedian(sl), np.median(frac))

rows = []
print("=== Sweep A: threshold percentile (band 1.2-2.6, gate 1.2-2.6) ===")
print(f"{'thr%':>6} {'z-lines':>9} {'chains':>8} {'medSL um':>9} {'zl frac':>8}")
for thr in (85, 88, 90, 92, 94, 96, 98):
    z, c, s, fr = measure(1.2, 2.6, thr, 1.2, 2.6)
    rows.append(dict(sweep="A", param=thr, zlines=z, chains=c, sl=s, zlfrac=fr))
    print(f"{thr:6.0f} {z:9.0f} {c:8.0f} {s:9.3f} {fr:8.4f}")

print("\n=== Sweep B: bandpass band (thr 92, gate 1.2-2.6) ===")
print(f"{'band um':>10} {'z-lines':>9} {'chains':>8} {'medSL um':>9} {'zl frac':>8}")
for lo, hi in ((1.0, 3.0), (1.2, 2.6), (1.4, 2.4), (1.6, 2.2), (1.2, 2.0)):
    z, c, s, fr = measure(lo, hi, 92, 1.2, 2.6)
    rows.append(dict(sweep="B", param=f"{lo}-{hi}", zlines=z, chains=c, sl=s, zlfrac=fr))
    print(f"{lo:.1f}-{hi:.1f}".rjust(10) + f" {z:9.0f} {c:8.0f} {s:9.3f} {fr:8.4f}")

print("\n=== Sweep C: chaining distance gate (band 1.2-2.6, thr 92) ===")
print(f"{'gate um':>10} {'z-lines':>9} {'chains':>8} {'medSL um':>9} {'mid um':>7}")
for lo, hi in ((1.0, 3.0), (1.2, 2.6), (1.4, 2.4), (1.6, 2.2), (1.25, 2.32), (0.9, 3.5)):
    z, c, s, fr = measure(1.2, 2.6, 92, lo, hi)
    rows.append(dict(sweep="C", param=f"{lo}-{hi}", zlines=z, chains=c, sl=s, zlfrac=fr))
    print(f"{lo:.2f}-{hi:.2f}".rjust(10) + f" {z:9.0f} {c:8.0f} {s:9.3f} {(lo+hi)/2:7.3f}")

with open("d5_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
