"""P22: weighted-mean-of-ratios vs ratio-of-sums for the FRET projection.

Two ways to collapse a Z stack of per-slice FRET into one efficiency map:

  A (current)  mean of the per-slice efficiencies, weighted by the
               background-subtracted acceptor intensity, masked to the voxels
               FRET correction accepted.

  B (ratio of sums)  sum the corrected FRET signal and the donor over the
               accepted voxels, then form one efficiency from the totals:
                   E = (sum Fc / G) / (sum Idd + sum Fc / G)

B is the abundance-weighted population efficiency — what the detector
physically integrates. Algebraically it is also a weighted mean of the
per-slice efficiencies, with weight (Idd_z + Fc_z/G) = total sensor emission
per slice, so the two methods differ *only* in their weighting: direct acceptor
excitation (A) versus total donor+transfer emission (B). For a single-chain 1:1
sensor both track sensor abundance, so they should agree closely — this script
measures whether they actually do.

Runs on one image per mouse and compares inside the existing adhesion masks.
Touches nothing the classifier reads, so no retrain is implied either way.

Usage:  python compare_p22.py [<project_folder>] [<output_dir>]
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    REPO / 'project_folder_bella_summer_2026')
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJ / 'output'
LUT = REPO / 'napari_pipeline' / 'Fret_LUT' / 'Clover_mRuby2_GGSGGS7_force_new.txt'

import numpy as np
import pandas as pd
import tifffile

from napari_pipeline.fret import (
    background_subtract, channel_map_from_params, eff_floor_from_force_ceiling,
    eff_to_force, fret_correct, load_force_lut,
)
from napari_pipeline.projection import _fret_weighted_mean

params = json.loads((PROJ / 'params.json').read_text())
cm = channel_map_from_params(params)
lut_eff, lut_force = load_force_lut(LUT)
fret_params = {k: params[k] for k in ('abt', 'dbt', 'G', 'venus_thres', 'leave_neg')}
G = float(fret_params['G'])
ceiling = float(params.get('force_ceiling_pn', 7.0))
eff_floor = eff_floor_from_force_ceiling(ceiling, lut_eff, lut_force)
bg = bool(params.get('background_subtract', True))


def both_projections(stack):
    """Return (force_A, force_B) for one (Z, C, H, W) stack."""
    nz, _, h, w = stack.shape
    eff_vol = np.zeros((nz, h, w))
    wgt_vol = np.zeros((nz, h, w))
    fc_sum = np.zeros((h, w))
    idd_sum = np.zeros((h, w))

    def prep(img):
        return (background_subtract(img) if bg
                else np.clip(np.asarray(img, dtype=np.float64), 0, None))

    for z in range(nz):
        raw_d, raw_f, raw_a = (stack[z, cm['clover']], stack[z, cm['fret']],
                               stack[z, cm['ruby']])
        sat = (raw_d >= 65535) | (raw_f >= 65535) | (raw_a >= 65535)
        idd, iaa = prep(raw_d), prep(raw_a).astype(np.float64)
        r = fret_correct(idd, prep(raw_f), iaa, lut_eff=lut_eff,
                         lut_force=lut_force, eff_floor=eff_floor,
                         sat_mask=sat, **fret_params)
        valid = r['valid']
        eff_vol[z] = r['eff']
        wgt_vol[z] = np.clip(iaa, 0, None) * valid          # method A weight
        fc_sum += np.where(valid, r['fc'], 0.0)             # method B numerator
        idd_sum += np.where(valid, idd, 0.0)

    eff_a = _fret_weighted_mean(eff_vol, wgt_vol)

    fc_over_g = fc_sum / G if G else fc_sum
    denom = idd_sum + fc_over_g
    with np.errstate(invalid='ignore', divide='ignore'):
        eff_b = np.where(denom != 0, fc_over_g / denom, np.nan)
    # Match fret_correct's leave_neg handling so the comparison is like-for-like.
    if not fret_params['leave_neg']:
        eff_b = np.clip(eff_b, 0, None)
    eff_b = np.where(denom != 0, eff_b, np.nan)

    return (eff_to_force(eff_a, lut_eff, lut_force, eff_floor),
            eff_to_force(eff_b, lut_eff, lut_force, eff_floor))


manifests = sorted(OUT.glob('*_segmented.manifest.csv'))
if not manifests:
    sys.exit(f'no manifests in {OUT} — run the batch first')

rows = []
seen = set()
for man_path in manifests:
    man = pd.read_csv(man_path)
    seg = tifffile.imread(str(man_path).replace('.manifest.csv', '.tiff'))
    for _, rec in man.iterrows():
        mouse = str(rec['mouse_id'])
        if mouse in seen:
            continue                        # one image per mouse
        src = next((PROJ / 'images').glob(f"*/{rec['filename']}"), None)
        if src is None:
            continue
        seen.add(mouse)
        fa, fb = both_projections(tifffile.imread(str(src)))
        adh = seg[int(rec['slice_index'])][:, :, 6] > 0
        both = adh & np.isfinite(fa) & np.isfinite(fb)
        if not both.any():
            continue
        rows.append({
            'mouse': mouse, 'file': rec['filename'], 'group': rec['genotype'],
            'n_px': int(both.sum()),
            'A': float(np.median(fa[both])), 'B': float(np.median(fb[both])),
            'max_abs_diff': float(np.abs(fa[both] - fb[both]).max()),
            'measurable_A': int(np.isfinite(fa[adh]).sum()),
            'measurable_B': int(np.isfinite(fb[adh]).sum()),
        })
        print(f"  {mouse}  A={rows[-1]['A']:.3f}  B={rows[-1]['B']:.3f} pN",
              flush=True)

df = pd.DataFrame(rows).sort_values('mouse')
df['pct_diff'] = 100 * (df['B'] - df['A']) / df['A']

print()
print(df[['mouse', 'group', 'n_px', 'A', 'B', 'pct_diff',
          'measurable_A', 'measurable_B']].to_string(index=False,
                                                     float_format='%.3f'))
print()
print(f"n = {len(df)} mice, one image each")
print(f"  per-mouse median force  A: {df.A.median():.3f} pN   "
      f"B: {df.B.median():.3f} pN")
print(f"  B vs A: median {df.pct_diff.median():+.2f}%,  "
      f"range {df.pct_diff.min():+.2f}% to {df.pct_diff.max():+.2f}%")
print(f"  measurable adhesion px: A {df.measurable_A.sum()}, "
      f"B {df.measurable_B.sum()}")
print()
print("Verdict: a median |difference| under ~5% means the choice does not "
      "matter and P22 can be closed on the current method.")
