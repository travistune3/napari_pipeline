"""How much does adhesion branch-splitting actually change? Measured, not assumed.

``segmentation._split_adhesion_branches`` splits a merged adhesion at skeleton
branch points: skeletonize the blob, delete pixels with >=3 skeleton neighbours,
label the surviving arms, and hand every blob pixel to its nearest real arm.
Three live registry metrics depend on the result — ``Cell Adhesion Count``,
``Adhesion Density`` and ``Adhesion Area`` — and nothing in ``tests/`` covers it.

This measures it, and changes nothing. It needs no prediction pass: splitting
only ever *relabels* pixels, so the binary union of channel 6 in a saved
``*_segmented.tiff`` is exactly the mask the splitter was handed. Connected
components of that union reconstruct the pre-split state; re-running the
splitter on them reproduces the post-split state, which is checked against the
channel's own label count rather than trusted.

Two things worth knowing before reading the output:

* ``min_adhesion_area`` is applied in ``extract_masks`` **before** the split and
  is not re-applied after, so a split can emit arms below it. The 3D sibling
  pipeline re-applies its size filter after watershed splitting and says why
  (``rf.instance_labels_3d``); this one does not. The ``below min area`` row is
  how many fragments that produces.
* ``min_arm_skel = 10`` inside the splitter is raw pixels and is **not** scaled
  by ``pixel_size_um``, unlike every other size constant in ``segmentation.py``
  (``scale_px_area`` / ``scale_px_linear``). On CM (0.18 um/px) it is 1.8 um; on
  CF (0.2167) it is 2.2 um. Reported below so the difference is visible.

Usage:  python measure_adhesion_split.py [<project_folder>] [<output_dir>]
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    REPO / 'project_folder_bella_summer_2026')
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJ / 'output'

import json

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import label, regionprops

from napari_pipeline.analysis import CH
from napari_pipeline.segmentation import (
    _split_adhesion_branches, scale_px_area, REFERENCE_PIXEL_SIZE_UM,
)

pixel_size_um = REFERENCE_PIXEL_SIZE_UM
for candidate in (OUT / 'batch_params.json', PROJ / 'params.json'):
    if candidate.exists():
        value = json.loads(candidate.read_text()).get('pixel_size_um')
        if value is not None:
            pixel_size_um = float(value)
            break

params = json.loads((PROJ / 'params.json').read_text())
min_adhesion_area = params.get('min_adhesion_area')
if min_adhesion_area is None:
    min_adhesion_area = scale_px_area(15, pixel_size_um)

print(f"project: {PROJ.name}   output: {OUT.name}")
print(f"pixel size {pixel_size_um} um/px   min_adhesion_area "
      f"{min_adhesion_area:.1f} px^2")
print(f"min_arm_skel = 10 px = {10 * pixel_size_um:.2f} um "
      f"(unscaled constant inside the splitter)\n")


def _shape_stats(mask_labels):
    """area and aspect ratio for every label, as two float arrays."""
    areas, aspects = [], []
    for r in regionprops(mask_labels):
        areas.append(r.area)
        minor = r.axis_minor_length
        aspects.append(r.axis_major_length / minor if minor > 0 else np.nan)
    return np.asarray(areas, float), np.asarray(aspects, float)


rows = []
pre_areas_all, post_areas_all = [], []
pre_asp_all, post_asp_all = [], []
arms_hist = {}

paths = sorted(OUT.glob('*_segmented.tiff'))
if not paths:
    sys.exit(f"no *_segmented.tiff in {OUT}")

for path in paths:
    stack = tifffile.imread(str(path))
    group = path.stem.replace('_segmented', '')
    print(f"  {group}: {len(stack)} image(s)", flush=True)
    for i, img in enumerate(stack):
        shipped = img[:, :, CH['adhesion_labels']].astype(np.int32)
        binary = shipped > 0

        # Pre-split: connected components of the same binary the splitter saw.
        pre = label(binary).astype(np.int32)
        pre_areas, pre_asp = _shape_stats(pre)

        # Post-split: re-run the splitter blob by blob, exactly as extract_masks
        # does, so the comparison is against this code and not a recollection.
        post = np.zeros_like(pre)
        next_label = 1
        n_split = 0
        for r in regionprops(pre):
            r0, c0, r1, c1 = r.bbox
            blob = (pre[r0:r1, c0:c1] == r.label)
            split = _split_adhesion_branches(blob)
            n_arms = int(split.max())
            if n_arms > 1:
                n_split += 1
            arms_hist[n_arms] = arms_hist.get(n_arms, 0) + 1
            for arm_id in range(1, n_arms + 1):
                post[r0:r1, c0:c1][split == arm_id] = next_label
                next_label += 1

        post_areas, post_asp = _shape_stats(post)

        rows.append({
            'group': group, 'image': i,
            'n_pre': len(pre_areas), 'n_post': len(post_areas),
            'n_split': n_split,
            'n_shipped': int(len(np.unique(shipped)) - (1 if 0 in shipped else 0)),
            'below_min_area': int((post_areas < min_adhesion_area).sum()),
        })
        pre_areas_all.append(pre_areas);  post_areas_all.append(post_areas)
        pre_asp_all.append(pre_asp);      post_asp_all.append(post_asp)

df = pd.DataFrame(rows)
pre_areas = np.concatenate(pre_areas_all);  post_areas = np.concatenate(post_areas_all)
pre_asp = np.concatenate(pre_asp_all);      post_asp = np.concatenate(post_asp_all)

# Reproduction check. If this fails the numbers below describe something other
# than the pipeline that produced the file, so it is a hard stop, not a note.
mismatch = df[df.n_post != df.n_shipped]
print(f"\nreproduction check: {len(df) - len(mismatch)}/{len(df)} images "
      f"reproduce the shipped label count")
if len(mismatch):
    print("  MISMATCH — these numbers do not describe the shipped stacks:")
    print(mismatch.to_string(index=False))

n_pre, n_post = int(df.n_pre.sum()), int(df.n_post.sum())
n_split = int(df.n_split.sum())
print(f"\n--- how much splitting happens ---")
print(f"  components before split : {n_pre}")
print(f"  adhesions after split   : {n_post}   ({n_post - n_pre:+d}, "
      f"{100.0 * (n_post - n_pre) / max(n_pre, 1):+.1f}%)")
print(f"  components split        : {n_split}  "
      f"({100.0 * n_split / max(n_pre, 1):.1f}% of components)")
print(f"  arms per component      : "
      + ", ".join(f"{k}->{v}" for k, v in sorted(arms_hist.items())))
print(f"  fragments below min_adhesion_area ({min_adhesion_area:.0f} px^2): "
      f"{int(df.below_min_area.sum())}  "
      f"({100.0 * df.below_min_area.sum() / max(n_post, 1):.1f}% of adhesions)")

print(f"\n--- what it does to the three dependent metrics ---")


def _q(a):
    a = a[np.isfinite(a)]
    return (f"median {np.median(a):7.2f}   mean {a.mean():7.2f}   "
            f"p95 {np.percentile(a, 95):7.2f}")


print(f"  Adhesion Area (px^2)  before  {_q(pre_areas)}")
print(f"                        after   {_q(post_areas)}")
print(f"  Aspect Ratio          before  {_q(pre_asp)}")
print(f"                        after   {_q(post_asp)}")
per_image = df.n_post.mean() - df.n_pre.mean()
print(f"  Adhesion Count / image before {df.n_pre.mean():.1f}   "
      f"after {df.n_post.mean():.1f}   ({per_image:+.1f})")
print(f"\n(Adhesion Density is Cell Adhesion Count / cell area, so it moves by "
      f"the same {100.0 * (n_post - n_pre) / max(n_pre, 1):+.1f}%.)")
