# -*- coding: utf-8 -*-
"""
Batch processing and file I/O for the napari pipeline.

Processes multiple raw TIF files through the full pipeline
(smart 2-D projection -> FRET -> segmentation)
and saves genotype-grouped output matching analysis_pipeline.py format.
"""

import os
import re
import traceback
import numpy as np
import tifffile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from .projection import project_channels
from .segmentation import postprocess_pipeline
from .pixel_classifier import PixelClassifier
from .fret import channel_map_from_params


def default_worker_count():
    """Default parallel worker count: physical cores minus 2, min 1.

    Uses psutil when available for an accurate physical-core reading,
    otherwise falls back to halving the logical count (SMT heuristic).
    Reserves 2 cores for the OS and the napari Qt event loop.
    """
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or 1
    except ImportError:
        try:
            physical = max(1, len(os.sched_getaffinity(0)) // 2)
        except AttributeError:
            physical = max(1, (os.cpu_count() or 4) // 2)
    return max(1, physical - 2)


# Per-worker-process state populated by the initializer.
_WORKER_STATE = {}


def _worker_init(model_path, lut_eff, lut_force):
    """Runs once per worker process. Loads classifier + caches LUTs."""
    # Pin scikit-learn / joblib internal pools to 1 thread so the outer
    # ProcessPoolExecutor isn't oversubscribed.
    import napari_pipeline.pixel_classifier as _pc
    _pc._worker_count = lambda: 1

    clf = PixelClassifier.load(model_path)
    for rf in clf._rfs.values():
        rf.n_jobs = 1

    _WORKER_STATE['clf'] = clf
    _WORKER_STATE['lut_eff'] = lut_eff
    _WORKER_STATE['lut_force'] = lut_force


def _process_one(file_info, params):
    """Process one file in a worker process using the pre-loaded classifier."""
    clf = _WORKER_STATE['clf']
    lut_eff = _WORKER_STATE['lut_eff']
    lut_force = _WORKER_STATE['lut_force']

    stack = tifffile.imread(str(file_info['path']))

    fret_params = {
        'abt':         params.get('abt', 0.0),
        'dbt':         params.get('dbt', 0.0),
        'G':           params.get('G', 1.0),
        'venus_thres': params.get('venus_thres', 1000),
        'leave_neg':   params.get('leave_neg', False),
    }

    ch_map = params.get('channel_map') or channel_map_from_params(params)
    projected = project_channels(
        stack, fret_params, lut_eff, lut_force,
        actin_filter=params.get('actin_filter', 'none'),
        filter_params=params.get('filter_params'),
        apply_post_correction=params.get('post_correction', False),
        collagen_suppress=params.get('collagen_suppress', False),
        channel_map=ch_map,
        z_sharpness_trim=params.get('z_sharpness_trim', False),
    )
    collagen = projected['collagen']
    actinin  = projected['actinin']
    force    = projected['force']
    clover   = projected['clover']
    nuclei   = projected.get('nuclei')

    pred = clf.predict(collagen, actinin, nuclei_2d=nuclei, clover_2d=clover)

    pp = postprocess_pipeline(
        ecm_pred=pred['ecm'],
        cell_pred=pred['cell'],
        adhesion_pred=pred.get('adhesion', np.zeros_like(pred['ecm'])),
        actinin=actinin,
        collagen=collagen,
        force=force,
        nuclei_2d=nuclei,
        min_cell_area=params.get('min_cell_area', 5000),
        min_adhesion_area=params.get('min_adhesion_area', 15),
        cell_closing_radius=params.get('cell_closing_radius', 5),
        cell_erode_frac=params.get('cell_erode_frac', 0.6),
    )
    return pp['segmented_7ch']

def scan_raw_data(raw_dir):
    """
    Scan a directory for raw TIF files and parse their filenames.

    Genotype is taken from the immediate parent folder name
    (e.g. images/WT/file.tif  ->  genotype='WT').
    Mouse ID is parsed from the filename when present (for bookkeeping only).

    Parameters
    ----------
    raw_dir : str or Path
        Directory containing one subfolder per genotype, each holding .tif files.

    Returns
    -------
    list[dict]
        Each dict has: path, mouse_id, genotype, field_type, field_num, filename.
        Sorted by genotype then filename.
    """
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.glob('*/*.tif'))

    results = []
    for f in files:
        name = f.name
        # Genotype = subfolder name (e.g. images/WT/ -> 'WT')
        genotype = f.parent.name

        # Mouse ID parsed from filename when it matches _XXXX_XXXX_ pattern
        m = re.search(r'_(\d{4})_\d{4}_', name)
        mouse_id = m.group(1) if m else 'unknown'

        # Parse field type (CS or L) and number
        fm = re.search(r'_(CS|L)(\d+)\.tif$', name, re.IGNORECASE)
        field_type = fm.group(1) if fm else ''
        field_num = int(fm.group(2)) if fm else 0

        results.append({
            'path': f,
            'mouse_id': mouse_id,
            'genotype': genotype,
            'field_type': field_type,
            'field_num': field_num,
            'filename': name,
        })

    results.sort(key=lambda x: (x['genotype'], x['filename']))
    return results


def process_single_file(filepath, params, lut_eff, lut_force, seg_model_path=None):
    """
    Process one raw TIF through the full pipeline.

    Parameters
    ----------
    filepath : str or Path
        Path to raw (Z, 5, H, W) TIF file.
    params : dict
        Pipeline parameters with keys:
        - abt, dbt, G, venus_thres, leave_neg: FRET params
        - actin_filter: 'none', 'percentile', or 'local_otsu'
        - filter_params: dict (filter-specific parameters)
        - min_cell_area: int (cell debris removal threshold, px²)
        - min_adhesion_area: int (adhesion debris removal threshold, px²)
        - cell_closing_radius: int (disk radius for cell mask closing, px)
    lut_eff, lut_force : np.ndarray
        Force lookup table arrays.
    seg_model_path : str or Path, optional
        Path to a saved PixelClassifier (.pkl). Required for segmentation.

    Returns
    -------
    result : np.ndarray
        (H, W, 7) float32 array matching analysis_pipeline.py format.
    """
    stack = tifffile.imread(str(filepath))  # (Z, 5, H, W)

    fret_params = {
        'abt': params.get('abt', 0.0),
        'dbt': params.get('dbt', 0.0),
        'G': params.get('G', 1.0),
        'venus_thres': params.get('venus_thres', 1000),
        'leave_neg': params.get('leave_neg', False),
    }

    ch_map = params.get('channel_map') or channel_map_from_params(params)
    projected = project_channels(
        stack, fret_params, lut_eff, lut_force,
        actin_filter=params.get('actin_filter', 'none'),
        filter_params=params.get('filter_params'),
        apply_post_correction=params.get('post_correction', False),
        collagen_suppress=params.get('collagen_suppress', False),
        channel_map=ch_map,
        z_sharpness_trim=params.get('z_sharpness_trim', False),
    )
    collagen = projected['collagen']
    actinin  = projected['actinin']
    force    = projected['force']
    clover   = projected['clover']
    nuclei   = projected.get('nuclei')

    # Segmentation — Random Forest only
    if seg_model_path is None:
        raise ValueError(
            "seg_model_path is required. Train a classifier "
            "in the Pipeline tab and save it, then run batch."
        )

    clf = PixelClassifier.load(seg_model_path)
    pred = clf.predict(collagen, actinin, nuclei_2d=nuclei, clover_2d=clover)

    pp = postprocess_pipeline(
        ecm_pred=pred['ecm'],
        cell_pred=pred['cell'],
        adhesion_pred=pred.get('adhesion', np.zeros_like(pred['ecm'])),
        actinin=actinin,
        collagen=collagen,
        force=force,
        nuclei_2d=nuclei,
        min_cell_area=params.get('min_cell_area', 5000),
        min_adhesion_area=params.get('min_adhesion_area', 15),
        cell_closing_radius=params.get('cell_closing_radius', 5),
        cell_erode_frac=params.get('cell_erode_frac', 0.6),
    )

    return pp['segmented_7ch']


def run_batch(file_list, params, output_dir, lut_eff, lut_force,
              max_workers=None):
    """
    Process all files in parallel, group by genotype, and save stacked output.

    Generator: yields ``(completed, total)`` after each file finishes so
    callers can drive a progress bar. Returns a dict mapping genotype to
    output file path via ``StopIteration.value`` once drained.

    Parameters
    ----------
    file_list : list[dict]
        Output from scan_raw_data(), filtered to selected files.
    params : dict
        Pipeline parameters (see process_single_file). Must include
        ``seg_model_path`` pointing at a saved classifier.
    output_dir : str or Path
        Directory for output files.
    lut_eff, lut_force : np.ndarray
        Force lookup table arrays.
    max_workers : int, optional
        Number of parallel processes. Defaults to ``default_worker_count()``.

    Yields
    ------
    (completed, total) : tuple[int, int]
        Updated after each file finishes (in completion order).

    Returns
    -------
    dict
        ``{'output_paths': {genotype: Path}, 'errors': [str, ...]}``
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = params.get('seg_model_path')
    if model_path is None:
        raise ValueError(
            "seg_model_path is required. Train a classifier in the "
            "Pipeline tab and save it, then run batch."
        )

    total = len(file_list)
    if total == 0:
        return {'output_paths': {}, 'errors': []}

    if max_workers is None:
        max_workers = default_worker_count()
    max_workers = max(1, min(int(max_workers), total))

    print(f"[batch] {total} files, {max_workers} worker process(es)")

    results_by_path = {}
    errors = []

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_worker_init,
        initargs=(str(model_path), lut_eff, lut_force),
    ) as pool:
        futures = {
            pool.submit(_process_one, fi, params): fi
            for fi in file_list
        }
        completed = 0
        for fut in as_completed(futures):
            fi = futures[fut]
            completed += 1
            try:
                result = fut.result()
                results_by_path[str(fi['path'])] = result
            except Exception as e:
                msg = f"{fi['filename']}: {e}"
                print(f"  ERROR {msg}")
                traceback.print_exc()
                errors.append(msg)
            yield completed, total

    # Reassemble in the caller's original file order for reproducible stacks.
    # Track filenames alongside arrays so the Review tab can identify each slice.
    results_by_genotype = {}
    for fi in file_list:
        r = results_by_path.get(str(fi['path']))
        if r is None:
            continue
        results_by_genotype.setdefault(fi['genotype'], []).append(
            (r, fi['filename']))

    output_paths = {}
    for genotype, entries in results_by_genotype.items():
        arrays = [e[0] for e in entries]
        filenames = [e[1] for e in entries]
        stacked = np.stack(arrays, axis=0)  # (n_images, H, W, 7)
        out_path = output_dir / f'{genotype}_segmented.tiff'
        print(f"Saving {genotype}: {stacked.shape} -> {out_path}")
        tifffile.imwrite(str(out_path), stacked)
        # Sidecar: one source filename per stack slice, in order.
        manifest = out_path.with_suffix('.filenames.txt')
        manifest.write_text('\n'.join(filenames) + '\n')
        output_paths[genotype] = out_path

    if errors:
        print(f"\n{len(errors)} file(s) failed:")
        for msg in errors:
            print(f"  - {msg}")

    return {'output_paths': output_paths, 'errors': errors}
