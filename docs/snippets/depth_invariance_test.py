"""Is CM's residual ECM-vs-Z correlation (rho=+0.365) an artifact or biology?

Reuses batch._worker_init's process pool instead of running 82 predict cycles
in one process, and prints per-file progress unbuffered.

Design: truncate every CM stack to the same number of Z slices (the dataset
minimum, taken from the centre of each stack), re-project, re-predict, and
re-measure ECM area fraction. Depth is then constant by construction.

  - If the correlation against the ORIGINAL slice count vanishes, the effect was
    driven by how many slices were acquired -> a residual depth artifact that
    P3's mean projection did not remove.
  - If it survives, deeper stacks are of genuinely thicker/denser matrix: the
    operator acquired more slices because there was more to image, and any
    equal-depth sub-volume still shows more matrix. That is biology, not a bug.

Usage:  python depth_invariance_test.py [<project_folder>] [<n_workers>]
"""
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tifffile
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / 'project_folder_fall_2025'
LUT = REPO / 'napari_pipeline' / 'Fret_LUT' / 'Clover_mRuby2_GGSGGS7_force_new.txt'

from napari_pipeline.batch import (
    _pegged_area_params, _worker_init, _WORKER_STATE,
    default_worker_count, scan_raw_data,
)
from napari_pipeline.fret import load_force_lut, channel_map_from_params
from napari_pipeline.projection import project_channels
from napari_pipeline.segmentation import postprocess_pipeline


def _ecm_fraction(stack, params, ch_map, fret_params):
    """ECM area fraction for one (already-loaded) stack, in a worker."""
    clf = _WORKER_STATE['clf']
    proj = project_channels(
        stack, fret_params, _WORKER_STATE['lut_eff'], _WORKER_STATE['lut_force'],
        actin_filter=params.get('actin_filter', 'none'),
        channel_map=ch_map,
        background_subtract=params.get('background_subtract', True),
        force_ceiling_pn=params.get('force_ceiling_pn', 7.0),
    )
    pred = clf.predict(proj['collagen'], proj['actinin'],
                       nuclei_2d=proj.get('nuclei'), clover_2d=proj['clover'])
    mca, maa, ccr = _pegged_area_params(params)
    pp = postprocess_pipeline(
        ecm_pred=pred['ecm'], cell_pred=pred['cell'],
        adhesion_pred=pred.get('adhesion', np.zeros_like(pred['ecm'])),
        actinin=proj['actinin'], collagen=proj['collagen'], force=proj['force'],
        nuclei_2d=proj.get('nuclei'),
        min_cell_area=mca, min_adhesion_area=maa, cell_closing_radius=ccr,
        pixel_size_um=params.get('pixel_size_um'),
    )
    return float((pp['segmented_7ch'][:, :, 1] > 0).mean())


def _one_file(path, filename, n_keep, params, ch_map, fret_params):
    """Full-stack and equal-depth ECM fraction for one image."""
    stack = tifffile.imread(str(path))
    nz = stack.shape[0]
    lo = (nz - n_keep) // 2
    full = _ecm_fraction(stack, params, ch_map, fret_params)
    trunc = _ecm_fraction(stack[lo:lo + n_keep], params, ch_map, fret_params)
    return filename, nz, full, trunc


def main():
    params = json.loads((PROJ / 'params.json').read_text())
    params['seg_model_path'] = str(PROJ / 'classifier.pkl')
    params.setdefault('force_ceiling_pn', 7.0)
    ch_map = channel_map_from_params(params)
    fret_params = {k: params.get(k, d) for k, d in
                   [('abt', 0.0), ('dbt', 0.0), ('G', 1.0),
                    ('venus_thres', 1000), ('leave_neg', False)]}
    lut_eff, lut_force = load_force_lut(LUT)

    files = scan_raw_data(str(PROJ / 'images'))
    depths = {}
    for f in files:
        with tifffile.TiffFile(f['path']) as t:
            depths[f['filename']] = t.series[0].shape[0]
    n_keep = min(depths.values())

    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else default_worker_count()
    print(f"{len(files)} files, Z range {min(depths.values())}-{max(depths.values())}, "
          f"truncating all to {n_keep} centre slices, {n_workers} workers",
          flush=True)

    rows = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
            max_workers=n_workers, initializer=_worker_init,
            initargs=(params['seg_model_path'], lut_eff, lut_force)) as ex:
        futures = {ex.submit(_one_file, f['path'], f['filename'], n_keep,
                             params, ch_map, fret_params): f['filename']
                   for f in files}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                name, nz, full, trunc = fut.result()
            except Exception as exc:                      # keep going, report at end
                print(f"  [{k}/{len(files)}] ERROR {futures[fut]}: {exc}", flush=True)
                continue
            rows.append((name, nz, full, trunc))
            el = time.perf_counter() - t0
            print(f"  [{k}/{len(files)}] {name}  Z={nz:3d}  full={full:.3f}  "
                  f"trunc={trunc:.3f}  ({el:5.1f}s, ~{el / k * (len(files) - k):5.1f}s left)",
                  flush=True)

    if len(rows) < 10:
        print(f"only {len(rows)} files succeeded — not enough to correlate")
        return 1

    z = np.array([r[1] for r in rows], float)
    full = np.array([r[2] for r in rows], float)
    trunc = np.array([r[3] for r in rows], float)
    rf, rt = stats.spearmanr(z, full), stats.spearmanr(z, trunc)

    print("\n" + "=" * 62)
    print(f"n = {len(rows)} images")
    print(f"ECM fraction vs original Z, FULL stacks : rho={rf.statistic:+.3f} p={rf.pvalue:.3g}")
    print(f"ECM fraction vs original Z, TRUNCATED   : rho={rt.statistic:+.3f} p={rt.pvalue:.3g}")
    print(f"median ECM fraction: full={np.median(full):.3f}  trunc={np.median(trunc):.3f}")
    print("=" * 62)
    print("rho collapses -> residual depth artifact; rho survives -> biology.")

    out = Path(__file__).parent / 'cm_depth_test.csv'
    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['filename', 'n_z', 'ecm_frac_full', 'ecm_frac_trunc'])
        w.writerows(sorted(rows))
    print(f"wrote {out}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
