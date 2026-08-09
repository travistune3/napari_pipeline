# -*- coding: utf-8 -*-
"""Paths, layer names, and colours shared across the UI tabs.

PROJECT_DIR is the current working directory: the pipeline is launched from
inside a project folder. The Browse button re-points every tab at a
different folder at runtime via each tab's set_project_dir().
"""

from pathlib import Path

# Ships with the package, so it is found wherever the package is installed.
PACKAGE_DIR = Path(__file__).resolve().parent.parent   # napari_pipeline/
LUT_PATH = PACKAGE_DIR / 'Fret_LUT' / 'Clover_mRuby2_GGSGGS7_force_new.txt'

PROJECT_DIR = Path.cwd()          # run the pipeline from your project folder
RAW_DIR = PROJECT_DIR / 'images'
PARAMS_PATH = PROJECT_DIR / 'params.json'
DEFAULT_OUTPUT_DIR = PROJECT_DIR / 'output'

# Maximum force reported per pixel (pN). Above this the FRET-force LUT is
# read on its near-vertical bottom, where a few counts of noise map to tens
# of pN; those pixels are reported as unmeasurable instead. 0 disables.
DEFAULT_FORCE_CEILING_PN = 7.0

# Layer name mappings
_ANNOT_LAYERS = {
    'ecm': 'Annotate: ECM',
    'cell': 'Annotate: Cell',
    'adhesion': 'Annotate: Adhesion',
}
_PREDICT_LAYERS = {
    'ecm': 'Predict: ECM',
    'cell': 'Predict: Cell',
    'adhesion': 'Predict: Adhesion',
}
# Colors for each class — label 1 = positive (class color), label 2 = negative (red)
_ANNOT_COLORS = {
    'ecm': '#00ff00',       # green
    'cell': '#4488ff',      # blue
    'adhesion': '#ff00ff',  # magenta
}
_ANNOT_NEG_COLOR = '#ff4444'   # red — label 2 = "not this class"
_PREDICT_COLORS = {
    'ecm': '#00ff00',
    'cell': '#4488ff',
    'adhesion': '#ff00ff',
}
