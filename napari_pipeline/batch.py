# -*- coding: utf-8 -*-
"""
Batch processing and file I/O for the napari pipeline.

Processes multiple raw TIF files through the full pipeline
(smart 2-D projection -> FRET -> segmentation)
and saves genotype-grouped output matching analysis_pipeline.py format.
"""

import csv
import hashlib
import json
import os
import re
import subprocess
import time
import traceback
import numpy as np
import tifffile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from .projection import project_channels
from .segmentation import (
    postprocess_pipeline, REFERENCE_PIXEL_SIZE_UM,
    scale_px_area, scale_px_linear,
)
from .pixel_classifier import PixelClassifier
from .fret import channel_map_from_params


def _pegged_area_params(params):
    """Area/radius postprocess defaults (min_cell_area, min_adhesion_area,
    cell_closing_radius), pegged to the project's pixel_size_um when not
    explicitly overridden in params, so the same physical structure size is
    used regardless of the dataset's um/px."""
    pixel_size_um = params.get('pixel_size_um', REFERENCE_PIXEL_SIZE_UM)
    min_cell_area = params.get('min_cell_area')
    if min_cell_area is None:
        min_cell_area = scale_px_area(5000, pixel_size_um)
    min_adhesion_area = params.get('min_adhesion_area')
    if min_adhesion_area is None:
        min_adhesion_area = scale_px_area(15, pixel_size_um)
    cell_closing_radius = params.get('cell_closing_radius')
    if cell_closing_radius is None:
        cell_closing_radius = scale_px_linear(5, pixel_size_um)
    # disk() needs an int radius: disk(4.15) is a 10x10 footprint with no
    # centre pixel, which shifts the closed cell mask by half a pixel.
    return min_cell_area, min_adhesion_area, int(round(cell_closing_radius))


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

    # Workers only predict — the embedded training volumes and annotations
    # (75-175 MB per worker) are dead weight held for the whole run.
    clf._volumes = {}
    clf._annotations = {}
    clf._feat_cache = {}
    clf._feat_cache_order = []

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
        background_subtract=params.get('background_subtract', True),
        force_ceiling_pn=params.get('force_ceiling_pn', 7.0),
    )
    collagen = projected['collagen']
    actinin  = projected['actinin']
    force    = projected['force']
    clover   = projected['clover']
    nuclei   = projected.get('nuclei')

    pred = clf.predict(collagen, actinin, nuclei_2d=nuclei, clover_2d=clover)

    min_cell_area, min_adhesion_area, cell_closing_radius = _pegged_area_params(params)
    pp = postprocess_pipeline(
        ecm_pred=pred['ecm'],
        cell_pred=pred['cell'],
        adhesion_pred=pred.get('adhesion', np.zeros_like(pred['ecm'])),
        actinin=actinin,
        collagen=collagen,
        force=force,
        nuclei_2d=nuclei,
        min_cell_area=min_cell_area,
        min_adhesion_area=min_adhesion_area,
        cell_closing_radius=cell_closing_radius,
        cell_erode_frac=params.get('cell_erode_frac', 0.6),
        pixel_size_um=params.get('pixel_size_um', REFERENCE_PIXEL_SIZE_UM),
    )
    return pp['segmented_7ch']

# Mouse-ID filename patterns, tried in order. The first capturing group is
# the ID. Both known layouts are covered:
#   20240403_1819_1819_2_CM_CS1.tif   (cardiomyocyte)  -> 1819
#   251014_CF_decm_3387_018.tif       (fibroblast)     -> 3387
# A project can override this with a "mouse_id_regex" key in params.json
# (a single pattern string, or a list of them).
DEFAULT_MOUSE_ID_PATTERNS = [
    r'_(\d{4})_\d{4}_',
    r'_decm_(\d+)_',
]


def read_pixel_size_um(path):
    """
    Read the isotropic XY pixel size (um/px) out of a TIF's own metadata.

    The acquisition software writes it, so it does not need to be typed into
    params.json and cannot be wrong for a subset of files. Two tags are needed:
    XResolution gives pixels-per-unit, and the ImageJ header names the unit —
    the TIFF ResolutionUnit tag reads 1 ("no absolute unit") on these files, so
    it cannot be trusted on its own.

    Returns
    -------
    float or None
        um/px, or None when the file carries no usable resolution metadata.
    """
    try:
        with tifffile.TiffFile(str(path)) as tf:
            ij = tf.imagej_metadata or {}
            tag = tf.pages[0].tags.get('XResolution')
            if tag is None:
                return None
            num, den = tag.value
            if not num:
                return None
            size = den / num           # unit per pixel

            # A resolution needs a unit to mean anything. Never guess one:
            # tifffile writes XResolution=(1,1) when no resolution was set, so
            # a bare "1.0" is the *absence* of a measurement, and treating it
            # as 1 um/px would silently scale every area by ~21x on this data.
            per_um = {
                'micron': 1.0, 'microns': 1.0, 'um': 1.0, '\xb5m': 1.0,
                'micrometer': 1.0, 'micrometre': 1.0,
                'nm': 1e-3, 'nanometer': 1e-3, 'nanometre': 1e-3,
                'mm': 1e3, 'millimeter': 1e3, 'millimetre': 1e3,
                'cm': 1e4, 'centimeter': 1e4, 'centimetre': 1e4,
                'inch': 25400.0, 'in': 25400.0,
            }
            unit = str(ij.get('unit', '')).strip().lower()
            if unit in per_um:
                return float(size) * per_um[unit]

            # No ImageJ unit. Fall back to the TIFF ResolutionUnit tag, which
            # is meaningful only for 2 (inch) and 3 (centimeter); 1 means
            # "no absolute unit" and carries no scale information at all.
            res_unit = tf.pages[0].tags.get('ResolutionUnit')
            code = int(getattr(res_unit, 'value', 1) or 1)
            if code == 2:
                return float(size) * 25400.0
            if code == 3:
                return float(size) * 1e4
            return None
    except Exception:
        return None


def resolve_pixel_size_um(path, params, warn=True):
    """
    Decide the pixel size for one file: the image's own metadata is the
    default, an explicit ``pixel_size_um`` in params.json overrides it.

    An explicit setting always wins — silently overriding what a user typed
    would be worse than the disagreement — but a mismatch above 1% is reported,
    because it usually means params.json was copied from another project.
    """
    from_file = read_pixel_size_um(path)
    explicit = params.get('pixel_size_um')

    if explicit is None:
        if from_file is None:
            print(f"[batch] WARNING: {Path(path).name} has no pixel-size "
                  f"metadata and params.json sets none — falling back to "
                  f"{REFERENCE_PIXEL_SIZE_UM} um/px. All distances and areas "
                  f"will be wrong if that is not the true value.")
            return REFERENCE_PIXEL_SIZE_UM
        return from_file

    if warn and from_file is not None:
        if abs(from_file - float(explicit)) / from_file > 0.01:
            print(f"[batch] WARNING: {Path(path).name} metadata says "
                  f"{from_file:.6f} um/px but params.json says {explicit} — "
                  f"using params.json. Remove 'pixel_size_um' from params.json "
                  f"to trust the image metadata instead.")
    return float(explicit)


def parse_mouse_id(name, patterns=None):
    """Return the mouse ID parsed from a filename, or 'unknown'."""
    if patterns is None:
        patterns = DEFAULT_MOUSE_ID_PATTERNS
    elif isinstance(patterns, str):
        patterns = [patterns]
    for pattern in patterns:
        m = re.search(pattern, name)
        if m:
            return m.group(1)
    return 'unknown'


def scan_raw_data(raw_dir, mouse_id_regex=None):
    """
    Scan a directory for raw TIF files and parse their filenames.

    Genotype is taken from the immediate parent folder name
    (e.g. images/WT/file.tif  ->  genotype='WT').
    Mouse ID is parsed from the filename — it is the statistical unit of
    analysis, so a project whose filenames match none of the default patterns
    should set ``mouse_id_regex`` rather than accept 'unknown' throughout.

    Parameters
    ----------
    raw_dir : str or Path
        Directory containing one subfolder per genotype, each holding .tif files.
    mouse_id_regex : str or list[str] or None
        Pattern(s) whose first capturing group is the mouse ID. Defaults to
        DEFAULT_MOUSE_ID_PATTERNS.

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

        mouse_id = parse_mouse_id(name, mouse_id_regex)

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

    n_unknown = sum(1 for r in results if r['mouse_id'] == 'unknown')
    if n_unknown:
        print(f"[batch] WARNING: {n_unknown}/{len(results)} file(s) have no "
              f"parseable mouse ID. Mouse-level statistics need one — set "
              f"'mouse_id_regex' in params.json to match your filenames.")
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
        - pixel_size_um: float, isotropic pixel size in um (default 0.18).
          Used to peg min_cell_area/min_adhesion_area/cell_closing_radius
          defaults to the same physical size when not explicitly set below.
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

    # The image's own metadata is the authority on pixel size unless
    # params.json overrides it; see resolve_pixel_size_um.
    params = {**params, 'pixel_size_um': resolve_pixel_size_um(filepath, params)}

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
        background_subtract=params.get('background_subtract', True),
        force_ceiling_pn=params.get('force_ceiling_pn', 7.0),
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

    min_cell_area, min_adhesion_area, cell_closing_radius = _pegged_area_params(params)
    pp = postprocess_pipeline(
        ecm_pred=pred['ecm'],
        cell_pred=pred['cell'],
        adhesion_pred=pred.get('adhesion', np.zeros_like(pred['ecm'])),
        actinin=actinin,
        collagen=collagen,
        force=force,
        nuclei_2d=nuclei,
        min_cell_area=min_cell_area,
        min_adhesion_area=min_adhesion_area,
        cell_closing_radius=cell_closing_radius,
        cell_erode_frac=params.get('cell_erode_frac', 0.6),
        pixel_size_um=params.get('pixel_size_um', REFERENCE_PIXEL_SIZE_UM),
    )

    return pp['segmented_7ch']


def _git_sha():
    """Short SHA of the working tree that produced this run, or None.

    ``dirty`` is reported separately: a SHA alone is a claim about the code
    that is false whenever there are uncommitted edits, and an unattended run
    is exactly when nobody notices.
    """
    repo = Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.run(
            ['git', '-C', str(repo), 'rev-parse', '--short', 'HEAD'],
            capture_output=True, text=True, timeout=10,
        )
        if sha.returncode != 0:
            return None, None
        status = subprocess.run(
            ['git', '-C', str(repo), 'status', '--porcelain'],
            capture_output=True, text=True, timeout=10,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return sha.stdout.strip(), dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def _file_fingerprint(path):
    """Identify a file by content, not by name.

    ``classifier.pkl`` is overwritten in place by a retrain, so the path is not
    an identity — two runs naming the same path can have used different models.
    The digest is what makes "were these outputs made with the model I have
    now?" answerable at all.
    """
    if path is None:
        return None
    path = Path(path)
    try:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 22), b''):
                h.update(chunk)
        stat = path.stat()
        return {
            'path':   str(path),
            'sha256': h.hexdigest(),
            'bytes':  stat.st_size,
            'mtime':  time.strftime('%Y-%m-%dT%H:%M:%S',
                                    time.localtime(stat.st_mtime)),
        }
    except OSError:
        return {'path': str(path), 'sha256': None, 'bytes': None, 'mtime': None}


def _write_batch_params(output_dir, params, lut_path, file_list):
    """Record what produced this set of outputs, next to the outputs.

    Without this a stack of *_segmented.tiff files carries no trace of the
    force ceiling, pixel size, or classifier they were made with.

    The code identity matters as much as the parameters. A fix in the code does
    not retroactively fix a file already on disk, so outputs and the analysis
    that reads them can silently disagree about which pipeline they belong to
    — this has already happened once, when a set of CM stacks stayed current
    while the CSVs beside them were eight metric columns behind with nothing to
    say so.
    """
    # Record the size actually used, which for a project that does not set
    # pixel_size_um comes from the image metadata rather than params.json.
    resolved = REFERENCE_PIXEL_SIZE_UM
    if file_list:
        resolved = resolve_pixel_size_um(file_list[0]['path'], params,
                                         warn=False)

    git_sha, git_dirty = _git_sha()
    payload = {
        'timestamp':      time.strftime('%Y-%m-%dT%H:%M:%S'),
        'n_files':        len(file_list),
        'pixel_size_um':  resolved,
        'pixel_size_source': ('params.json' if params.get('pixel_size_um')
                              else 'image metadata'),
        'force_ceiling_pn': params.get('force_ceiling_pn', 7.0),
        'lut_path':       str(lut_path) if lut_path else None,
        # Code identity. classifier_version is the version this run *required*
        # — PixelClassifier.load rejects anything else — so it pins the feature
        # definition even though the model file is fingerprinted separately.
        'git_sha':            git_sha,
        'git_dirty':          git_dirty,
        'classifier_version': PixelClassifier._VERSION,
        'classifier':         _file_fingerprint(params.get('seg_model_path')),
        'params':         params,
    }
    out = Path(output_dir) / 'batch_params.json'
    with open(out, 'w') as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"[batch] Wrote provenance to {out}")


_MANIFEST_FIELDS = ['slice_index', 'filename', 'mouse_id', 'genotype',
                    'field_type', 'field_num']


def _write_manifest(out_path, entries):
    """Write the per-slice identity sidecar for one genotype stack.

    entries : list[dict] -- the scan_raw_data records, in stack-slice order.
    """
    manifest = out_path.with_suffix('.manifest.csv')
    with open(manifest, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_MANIFEST_FIELDS)
        writer.writeheader()
        for i, fi in enumerate(entries):
            writer.writerow({
                'slice_index': i,
                'filename':    fi['filename'],
                'mouse_id':    fi['mouse_id'],
                'genotype':    fi['genotype'],
                'field_type':  fi['field_type'],
                'field_num':   fi['field_num'],
            })
    return manifest


def run_batch(file_list, params, output_dir, lut_eff, lut_force,
              max_workers=None, lut_path=None):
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
    lut_path : str or Path, optional
        Path to the force LUT in use, recorded in ``batch_params.json``.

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
    # Track the full scan record alongside each array so the Review and
    # Analysis tabs can recover which image — and which mouse — a slice is.
    results_by_genotype = {}
    for fi in file_list:
        r = results_by_path.get(str(fi['path']))
        if r is None:
            continue
        results_by_genotype.setdefault(fi['genotype'], []).append((r, fi))

    output_paths = {}
    for genotype, entries in results_by_genotype.items():
        arrays = [e[0] for e in entries]
        infos  = [e[1] for e in entries]

        # np.stack on mismatched shapes raises an opaque error that names no
        # file. Check first and say which images disagree.
        shapes = {a.shape for a in arrays}
        if len(shapes) > 1:
            by_shape = {}
            for arr, fi in entries:
                by_shape.setdefault(arr.shape, []).append(fi['filename'])
            detail = '; '.join(
                f"{shape}: {', '.join(names[:3])}"
                f"{f' (+{len(names) - 3} more)' if len(names) > 3 else ''}"
                for shape, names in by_shape.items())
            raise ValueError(
                f"Genotype '{genotype}' has images of differing sizes, which "
                f"cannot be stacked into one output file — {detail}. Crop or "
                f"re-acquire them to a common size, or process them as "
                f"separate genotype folders.")

        stacked = np.stack(arrays, axis=0)  # (n_images, H, W, 7)
        out_path = output_dir / f'{genotype}_segmented.tiff'
        print(f"Saving {genotype}: {stacked.shape} -> {out_path}")
        tifffile.imwrite(str(out_path), stacked)
        # Sidecar: one source filename per stack slice, in order. Kept for
        # compatibility with outputs written before the manifest existed.
        legacy = out_path.with_suffix('.filenames.txt')
        legacy.write_text('\n'.join(fi['filename'] for fi in infos) + '\n')
        # Full per-slice identity, including the mouse each image came from.
        _write_manifest(out_path, infos)
        output_paths[genotype] = out_path

    _write_batch_params(output_dir, params, lut_path, file_list)

    if errors:
        print(f"\n{len(errors)} file(s) failed:")
        for msg in errors:
            print(f"  - {msg}")

    return {'output_paths': output_paths, 'errors': errors}
