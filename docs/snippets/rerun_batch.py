"""Re-run a whole project headlessly, reusing the exact parameters of the last run.

Reads ``output/batch_params.json`` — written by the previous batch — so the only
thing that differs between the old outputs and the new ones is the code. That is
what makes a before/after comparison of a pipeline change interpretable.

Usage:  python rerun_batch.py [<project_folder>] [<output_dir>]

Defaults to project_folder_bella_summer_2026 and its own output/ directory.
Pass a separate output dir to keep the previous run for comparison.
"""
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    REPO / 'project_folder_bella_summer_2026')
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJ / 'output'
LUT = REPO / 'napari_pipeline' / 'Fret_LUT' / 'Clover_mRuby2_GGSGGS7_force_new.txt'

from napari_pipeline.batch import run_batch, scan_raw_data
from napari_pipeline.fret import load_force_lut

prev = json.loads((PROJ / 'output' / 'batch_params.json').read_text())
params = dict(prev['params'])
# The model is always the project's current one, not whatever the last run used.
params['seg_model_path'] = str(PROJ / 'classifier.pkl')
print(f"reusing params from {prev['timestamp']} ({prev['n_files']} files), "
      f"model = {Path(params['seg_model_path']).name}")

lut_eff, lut_force = load_force_lut(LUT)
files = scan_raw_data(str(PROJ / 'images'),
                      mouse_id_regex=params.get('mouse_id_regex'))
print(f"scanned {len(files)} file(s)")

OUT.mkdir(parents=True, exist_ok=True)
gen = run_batch(files, params, OUT, lut_eff, lut_force, lut_path=LUT)
t0 = time.perf_counter()
t_first = None
try:
    while True:
        done, total = next(gen)
        el = time.perf_counter() - t0
        if t_first is None:
            # Spinning up N worker processes loads the classifier N times,
            # which can take minutes. Charging that to the first file makes a
            # per-file average -- and any ETA built on it -- wildly pessimistic,
            # so the rate is measured from the first completion onward.
            t_first = el
            print(f"  [{done}/{total}] {el:6.1f}s (includes worker startup)",
                  flush=True)
            continue
        rate = (el - t_first) / max(done - 1, 1)
        print(f"  [{done}/{total}] {el:6.1f}s elapsed, "
              f"~{rate * (total - done):5.1f}s left", flush=True)
except StopIteration as stop:
    result = stop.value

print(f"\nwrote: {list(result['output_paths'])}")
if result['errors']:
    print(f"ERRORS ({len(result['errors'])}):")
    for e in result['errors']:
        print('  ', e)
    sys.exit(1)
print("no errors")
