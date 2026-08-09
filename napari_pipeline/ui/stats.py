# -*- coding: utf-8 -*-
"""Statistics and batch-metadata helpers for the Analysis tab.

Kept free of Qt so they can be used from a script or a notebook.
"""

import csv
from pathlib import Path

import numpy as np


def _bh_correct(pvals):
    """Benjamini-Hochberg FDR correction. Returns adjusted p-values."""
    n = len(pvals)
    if n == 0:
        return np.array([])
    order = np.argsort(pvals)
    ranked = np.array(pvals)[order]
    adjusted = ranked * n / (np.arange(1, n + 1))
    for i in range(n - 2, -1, -1):
        adjusted[i] = min(adjusted[i], adjusted[i + 1])
    adjusted = np.minimum(adjusted, 1.0)
    result = np.empty(n)
    result[order] = adjusted
    return result


def _metric_xlabel(metric_name):
    """Return axis label string with units, e.g. 'Cell Area (px²)'."""
    from napari_pipeline.analysis import METRIC_META
    unit = METRIC_META.get(metric_name, {}).get('unit', '')
    return f"{metric_name} ({unit})" if unit else metric_name


def _clean_factor(series):
    """Normalize a grouping column: strip, and treat blanks as missing.

    A blank cell in metadata.csv means "this mouse is outside this
    comparison", so it must become NaN rather than a third arm named ''.
    """
    import pandas as pd
    s = series.astype('object').where(series.notna(), None)
    s = pd.Series([str(v).strip() if v is not None else None for v in s],
                  index=series.index)
    return s.replace({'': None, 'nan': None, 'None': None})


def _read_metadata_csv(path):
    """Read the optional <project>/metadata.csv, or None when absent.

    One row per mouse: a mouse_id column plus arbitrary factor columns
    (line, dox, expression, sex, ...). Blank cells stay blank.
    """
    import pandas as pd
    if not Path(path).exists():
        print(f"[BatchAnalysis] No metadata.csv at {path} — "
              f"grouping by folder name only")
        return None
    try:
        df = pd.read_csv(path, dtype=str)
    except (OSError, ValueError) as exc:
        print(f"[BatchAnalysis] Could not read {path}: {exc}")
        return None
    df.columns = [c.strip() for c in df.columns]
    if 'mouse_id' not in df.columns:
        print(f"[BatchAnalysis] {path} has no 'mouse_id' column — ignoring")
        return None
    df['mouse_id'] = df['mouse_id'].astype(str).str.strip()
    df = df.drop_duplicates(subset='mouse_id')
    print(f"[BatchAnalysis] Loaded metadata for {len(df)} mice: "
          f"{', '.join(c for c in df.columns if c != 'mouse_id')}")
    return df


def _read_manifest(seg_path, n_slices):
    """Per-slice identity records for a *_segmented.tiff.

    Prefers the manifest written by run_batch; falls back to the older
    .filenames.txt sidecar (parsing the mouse ID out of the filename), and
    finally to placeholder records so an unlabelled stack still loads.
    """
    from napari_pipeline.batch import parse_mouse_id

    seg_path = Path(seg_path)
    genotype = seg_path.name.replace('_segmented.tiff', '')

    manifest = seg_path.with_suffix('.manifest.csv')
    if manifest.exists():
        with open(manifest, newline='') as f:
            records = list(csv.DictReader(f))
        if len(records) == n_slices:
            return records
        print(f"[BatchAnalysis] {manifest.name} has {len(records)} rows for "
              f"{n_slices} slices — ignoring, re-run the batch")

    legacy = seg_path.with_suffix('.filenames.txt')
    names = []
    if legacy.exists():
        names = [ln.strip() for ln in legacy.read_text().splitlines() if ln.strip()]
        if len(names) != n_slices:
            names = []

    return [{
        'slice_index': str(i),
        'filename':    names[i] if names else f'{genotype}_{i:03d}',
        'mouse_id':    parse_mouse_id(names[i]) if names else 'unknown',
        'genotype':    genotype,
        'field_type':  '',
        'field_num':   '',
    } for i in range(n_slices)]
