# -*- coding: utf-8 -*-
"""Statistics and batch-metadata helpers for the Analysis tab.

Kept free of Qt so they can be used from a script or a notebook.
"""

import csv
import json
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


def provenance_notes(output_dir):
    """Is this batch output still current? Returns human-readable notes.

    Pure: paths in, ``list[str]`` out. No Qt, no printing — the GUI and the
    headless scripts both call this so a staleness warning is one string rather
    than two that drift apart.

    The notes describe **outputs that are silently behind the code**. A fix does
    not reach a file already on disk, so a directory of stacks and CSVs can be
    structurally perfect and still not be what the current pipeline would
    produce. Nothing here is an error: an output made at an older commit is
    often exactly what you want to look at, as long as you know that is what
    you are looking at.
    """
    from napari_pipeline.batch import _git_sha, _file_fingerprint
    from napari_pipeline.pixel_classifier import PixelClassifier

    output_dir = Path(output_dir)
    bp = output_dir / 'batch_params.json'
    if not bp.exists():
        return [f"WARN: {output_dir.name}/ has no batch_params.json — it "
                f"predates provenance recording. There is no way to tell which "
                f"code, classifier or force ceiling produced these outputs; "
                f"re-run the batch if any of that matters."]

    try:
        doc = json.loads(bp.read_text())
    except (OSError, ValueError) as exc:
        return [f"WARN: could not read {bp.name}: {exc}"]

    notes = []
    recorded_sha = doc.get('git_sha')
    current_sha, current_dirty = _git_sha()

    if recorded_sha is None:
        notes.append(
            f"WARN: {bp.name} records no git_sha (written before provenance "
            f"was added). These outputs may predate metric or pipeline changes "
            f"— compare the column list against the current registry before "
            f"trusting a comparison across runs.")
    elif current_sha and recorded_sha != current_sha:
        notes.append(
            f"WARN: these outputs were produced at commit {recorded_sha}, but "
            f"the code is now at {current_sha}. Metrics added or changed since "
            f"then are missing from the CSVs, and any fix since then is not in "
            f"the stacks. Re-run the batch to bring them level.")
    if doc.get('git_dirty'):
        notes.append(
            f"NOTE: the working tree had uncommitted changes when these "
            f"outputs were made, so commit {recorded_sha} does not fully "
            f"describe the code that produced them.")
    elif current_dirty and recorded_sha == current_sha:
        # Only when the run itself was clean: if it was already dirty the note
        # above says the same thing, and two lines for one fact reads as noise.
        notes.append(
            "NOTE: the working tree has uncommitted changes now, so matching "
            "commits do not guarantee the code is identical to the run.")

    recorded_version = doc.get('classifier_version')
    if recorded_version is not None and recorded_version != PixelClassifier._VERSION:
        notes.append(
            f"WARN: these outputs were segmented by a v{recorded_version} "
            f"classifier but the code now requires v{PixelClassifier._VERSION}. "
            f"The projection feeding the features changed in between, so these "
            f"masks are not what the current pipeline would produce — retrain "
            f"and re-run.")

    recorded_clf = doc.get('classifier')
    if isinstance(recorded_clf, dict) and recorded_clf.get('sha256'):
        current_clf = _file_fingerprint(recorded_clf.get('path'))
        if current_clf is None or current_clf.get('sha256') is None:
            notes.append(
                f"NOTE: the classifier that made these outputs "
                f"({Path(recorded_clf['path']).name}) is no longer readable at "
                f"its recorded path, so it cannot be verified.")
        elif current_clf['sha256'] != recorded_clf['sha256']:
            notes.append(
                f"WARN: {Path(recorded_clf['path']).name} has changed since "
                f"these outputs were made (it was retrained or replaced). The "
                f"file name is the same; the model is not. Re-run the batch if "
                f"you need the stacks to match the current model.")

    return notes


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
