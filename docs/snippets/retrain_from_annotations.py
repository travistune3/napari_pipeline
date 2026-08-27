"""Retrain the pixel classifier: same human annotations, re-projected inputs.

Painted annotations are labels on *pixels*, so they survive a projection
change; only the feature inputs need recomputing. Use this whenever
PixelClassifier._VERSION is bumped for a projection change, instead of
re-painting by hand.

Usage:  python retrain_from_annotations.py [<project_folder>] [<output.pkl>]

Defaults to project_folder_bella_summer_2026 in this repo. Standalone: run it
with the repo root on sys.path (this file adds it automatically).
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    REPO / 'project_folder_bella_summer_2026')
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJ / 'classifier.pkl'
LUT = REPO / 'napari_pipeline' / 'Fret_LUT' / 'Clover_mRuby2_GGSGGS7_force_new.txt'
import joblib
import numpy as np
import tifffile

from napari_pipeline.fret import load_force_lut, channel_map_from_params
from napari_pipeline.projection import project_channels
from napari_pipeline.pixel_classifier import (
    PixelClassifier, DEFAULT_PIXEL_SIZE_UM,
)


params = json.loads((PROJ / 'params.json').read_text())
lut_eff, lut_force = load_force_lut(LUT)
fret_params = {k: params[k] for k in ('abt', 'dbt', 'G', 'venus_thres', 'leave_neg')}
# Projects predating the channel-map UI have no 'channels' key; fall back to
# the default (cardiomyocyte) layout rather than failing.
channel_map = channel_map_from_params(params)

old = joblib.load(PROJ / 'classifier.pkl')
# The project's params.json is the authority on pixel size; very old models
# stored none at all.
pixel_size_um = float(params.get('pixel_size_um')
                      or old.get('pixel_size_um')
                      or DEFAULT_PIXEL_SIZE_UM)
print(f"old model: v{old['version']}, {len(old['annotations'])} annotated "
      f"image(s); retraining at pixel_size_um={pixel_size_um}")

# Stored keys are absolute paths from the acquisition machine; match on name.
by_name = {p.name: p for p in (PROJ / 'images').glob('*/*.tif')}

# Several stored keys can point at the same image (e.g. the same file
# annotated in two sessions under different absolute paths). Merge their
# labels instead of letting the last one win, which would silently discard
# whole classes.
merged_ann = {}
for key, ann in old['annotations'].items():
    name = key.replace('\\', '/').split('/')[-1]
    src = by_name.get(name)
    if src is None:
        print(f"  SKIP {name}: raw file not found in this project")
        continue
    prev = merged_ann.get(src)
    merged_ann[src] = ann if prev is None else np.where(prev > 0, prev, ann)

clf = PixelClassifier(pixel_size_um=pixel_size_um)
for src, ann in merged_ann.items():
    name = src.name
    print(f"  re-projecting {name} ...", flush=True)
    raw = tifffile.imread(str(src))
    pr = project_channels(
        raw, fret_params, lut_eff, lut_force,
        channel_map=channel_map,
        background_subtract=params.get('background_subtract', True),
        apply_post_correction=params.get('post_correction', False),
        collagen_suppress=params.get('collagen_suppress', False),
        force_ceiling_pn=params.get('force_ceiling_pn', 7.0))
    clf.add_volume(str(src), pr['collagen'], pr['actinin'],
                   nuclei_2d=pr.get('nuclei'), clover_2d=pr['clover'])
    clf.add_annotations(str(src), ann)
    n = {c: int((ann[:, :, i] > 0).sum()) for i, c in
         enumerate(['ecm', 'cell', 'adhesion'])}
    print(f"    labeled px: {n}")

print(f"\ntraining on {clf.volume_count()} volume(s) ...", flush=True)
result = clf.train()
print('train result:', result)
assert all(result.values()), f"training incomplete: {result}"

out = OUT
if out.exists():
    backup = out.with_name(f"{out.stem}_v{old['version']}_backup.pkl")
    if not backup.exists():
        backup.write_bytes(out.read_bytes())
        print(f"backed up old model -> {backup.name}")
out.parent.mkdir(parents=True, exist_ok=True)
clf.save(out)
print(f"saved v{clf._VERSION} model -> {out}")
