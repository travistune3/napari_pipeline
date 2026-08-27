"""Compute cells.csv / adhesions.csv / ecm.csv from a batch output, headlessly.

The Analysis tab writes these as a side effect of "Load & Compute Batch". This
does the same thing without Qt, so a re-run can be measured from a script and
the numbers compared against a previous run.

Mirrors AnalysisTab._do(): identity columns on every row, metadata.csv joined
on mouse_id, pixel size taken from batch_params.json.

Usage:  python measure_batch.py [<project_folder>] [<output_dir>]
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    REPO / 'project_folder_bella_summer_2026')
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJ / 'output'

import json

import pandas as pd
import tifffile

from napari_pipeline.analysis import measure_adhesions, measure_cells, measure_ecm
from napari_pipeline.segmentation import REFERENCE_PIXEL_SIZE_UM
# ui.stats is deliberately Qt-free; importing analysis_tab here would drag in
# napari and defeat the point of a headless script.
from napari_pipeline.ui.stats import (
    _read_manifest, _read_metadata_csv, provenance_notes,
)

# Same check the Analysis tab runs, same strings — a stale output must not be
# quietly measurable just because nobody is watching a GUI.
for _note in provenance_notes(OUT):
    print(f"[BatchAnalysis] {_note}")

# The measured directory's own batch_params.json is the authority on the pixel
# size, because it records what actually produced those stacks.
pixel_size_um = None
for candidate in (OUT / 'batch_params.json', PROJ / 'params.json'):
    if candidate.exists():
        pixel_size_um = json.loads(candidate.read_text()).get('pixel_size_um')
        if pixel_size_um is not None:
            print(f"pixel size: {pixel_size_um} um/px (from {candidate.name})")
            break
if pixel_size_um is None:
    pixel_size_um = REFERENCE_PIXEL_SIZE_UM
    print(f"pixel size: falling back to {pixel_size_um} um/px")
pixel_size_um = float(pixel_size_um)

paths = sorted(OUT.glob('*_segmented.tiff'))
if not paths:
    sys.exit(f"no *_segmented.tiff in {OUT}")
metadata = _read_metadata_csv(PROJ / 'metadata.csv')

cells_all, adh_all, ecm_all = [], [], []
for path in paths:
    group_name = path.stem.replace('_segmented', '')
    stack = tifffile.imread(str(path))
    records = _read_manifest(path, len(stack))
    print(f"  {group_name}: {len(stack)} image(s)", flush=True)
    for i, img in enumerate(stack):
        rec = records[i]
        ident = {
            'source_file': rec['filename'],
            'mouse_id':    rec['mouse_id'],
            'image_index': i,
            'genotype':    rec.get('genotype', group_name),
            'group':       group_name,
        }
        cells = measure_cells(img, pixel_size_um=pixel_size_um)
        adh = measure_adhesions(img, pixel_size_um=pixel_size_um)
        ecm = measure_ecm(img, pixel_size_um=pixel_size_um)
        for df in (cells, adh):
            for k, v in ident.items():
                df[k] = v
        cells_all.append(cells)
        adh_all.append(adh)
        ecm_all.append({**ecm, **ident})

out = {
    'cells':     pd.concat(cells_all, ignore_index=True),
    'adhesions': pd.concat(adh_all, ignore_index=True),
    'ecm':       pd.DataFrame(ecm_all),
}
if metadata is not None and len(metadata) > 0:
    for key in out:
        out[key] = out[key].merge(metadata, on='mouse_id', how='left')

for name, df in out.items():
    dest = OUT / f'{name}.csv'
    df.to_csv(dest, index=False)
    print(f"wrote {dest.name}: {len(df)} rows x {df.shape[1]} cols")
