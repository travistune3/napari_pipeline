"""Reproduce the audit's force measurement: new projection vs the force map
already stored in output/*_segmented.tiff, over the *same* adhesion masks.

One image per mouse, as in the audit table (docs/AUDIT.md section 3.6).

Usage:  python check_force.py [<project_folder>]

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
LUT = REPO / 'napari_pipeline' / 'Fret_LUT' / 'Clover_mRuby2_GGSGGS7_force_new.txt'
import numpy as np
import tifffile

from napari_pipeline.fret import load_force_lut
from napari_pipeline.projection import project_channels
from napari_pipeline.batch import parse_mouse_id


params = json.loads((PROJ / 'params.json').read_text())
lut_eff, lut_force = load_force_lut(LUT)
fret_params = {k: params[k] for k in ('abt', 'dbt', 'G', 'venus_thres', 'leave_neg')}
ch_map = params['channels']

rows = []
for seg in sorted((PROJ / 'output').glob('*_segmented.tiff')):
    names = [l.strip() for l in
             seg.with_suffix('.filenames.txt').read_text().splitlines() if l.strip()]
    genotype = seg.name.replace('_segmented.tiff', '')
    stack = tifffile.imread(str(seg), aszarr=False)
    seen = set()
    for idx, name in enumerate(names):
        mouse = parse_mouse_id(name)
        if mouse in seen:
            continue
        seen.add(mouse)
        raw = tifffile.imread(str(PROJ / 'images' / genotype / name))
        out = {}
        for tag, ceiling in (('masked_nocap', 0.0), ('fixed', 7.0)):
            pr = project_channels(
                raw, fret_params, lut_eff, lut_force,
                channel_map=ch_map,
                background_subtract=params.get('background_subtract', True),
                apply_post_correction=params.get('post_correction', False),
                collagen_suppress=params.get('collagen_suppress', False),
                force_ceiling_pn=ceiling)
            out[tag] = pr['force']

        img = stack[idx]
        adh = img[:, :, 6] > 0
        force_old = img[:, :, 5][adh]
        force_old = force_old[force_old > 0]

        rec = {'genotype': genotype, 'mouse': mouse, 'file': name,
               'n_adh_px': int(adh.sum())}
        rec['current_med'] = float(np.median(force_old)) if force_old.size else np.nan
        rec['current_gt10'] = float((force_old > 10).mean() * 100) if force_old.size else np.nan
        rec['current_gt40'] = float((force_old > 40).mean() * 100) if force_old.size else np.nan
        for tag in ('masked_nocap', 'fixed'):
            v = out[tag][adh]
            v = v[np.isfinite(v)]
            rec[f'{tag}_med'] = float(np.median(v)) if v.size else np.nan
            rec[f'{tag}_gt10'] = float((v > 10).mean() * 100) if v.size else np.nan
            rec[f'{tag}_cover'] = float(v.size / max(1, adh.sum()))
        rows.append(rec)
        print(f"{genotype:12s} {mouse:5s} {name:34s} "
              f"cur {rec['current_med']:6.2f} ({rec['current_gt10']:5.1f}% >10pN) | "
              f"masked {rec['masked_nocap_med']:6.2f} ({rec['masked_nocap_gt10']:5.1f}%) | "
              f"fixed {rec['fixed_med']:5.2f} ({rec['fixed_gt10']:4.1f}%) "
              f"cover {rec['fixed_cover']:.2f}", flush=True)

import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(PROJ / 'output' / 'force_check.csv', index=False)
print('\n=== per-mouse medians (one image per mouse, n=%d) ===' % len(df))
for col, label in (('current_med', 'current'),
                   ('masked_nocap_med', '+ mask weights'),
                   ('fixed_med', '+ 7 pN ceiling')):
    v = df[col].dropna()
    print(f"{label:16s} median {np.median(v):5.2f}  SD {v.std(ddof=1):5.2f}  "
          f"range {v.min():.2f}-{v.max():.2f}")
print('\npixels >10 pN, per-image range:')
for col, label in (('current_gt10', 'current'), ('fixed_gt10', 'fixed')):
    v = df[col].dropna()
    print(f"  {label:8s} {v.min():.1f}% - {v.max():.1f}%")
print('\nforce coverage (lowest 4 mice):')
print(df.nsmallest(4, 'fixed_cover')[['mouse', 'genotype', 'fixed_cover']].to_string(index=False))
print('\nall coverage:')
print(df[['mouse', 'fixed_cover']].sort_values('mouse').to_string(index=False))
