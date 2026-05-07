# -*- coding: utf-8 -*-
"""
Pipeline -- napari-based image analysis application.

Consolidates FRET conversion, force mask generation, and multi-label
segmentation into a single interactive napari viewer with magicgui widgets.

Usage:
    conda activate image_analysis
    python pipeline.py
"""

import sys
import os
import json
import re
import traceback
import warnings
from pathlib import Path
from dataclasses import dataclass, field

# OpenGL env vars — WSL2/Linux only; not needed on macOS or Windows native.
# QT_ENABLE_HIGHDPI_SCALING=0 / QT_SCALE_FACTOR=1 disable Qt's auto scale
# — under WSLg+XWayland the UI scales but mouse coords don't, which
# causes an offset between the visible cursor and click target.
if sys.platform.startswith('linux'):
    os.environ['QT_XCB_GL_INTEGRATION'] = 'xcb_egl'
    os.environ['MESA_GL_VERSION_OVERRIDE'] = '3.3'
    os.environ['QT_ENABLE_HIGHDPI_SCALING'] = '0'
    os.environ['QT_AUTO_SCREEN_SCALE_FACTOR'] = '0'
    os.environ['QT_SCALE_FACTOR'] = '1'

import numpy as np
import tifffile
import napari
from napari.qt.threading import thread_worker

from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QLabel,
    QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox,
    QGroupBox, QFormLayout,
    QListWidget, QListWidgetItem, QProgressBar, QFileDialog,
    QSlider, QLineEdit,
)
from qtpy.QtCore import Qt, QTimer

from napari_pipeline.fret import load_force_lut
from napari_pipeline.projection import project_channels
from napari_pipeline.segmentation import postprocess_pipeline
from napari_pipeline.pixel_classifier import (
    PixelClassifier, CLASS_NAMES,
)
from napari_pipeline.batch import (
    scan_raw_data, run_batch, default_worker_count,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PIPELINE_DIR = Path(__file__).parent
PROJECT_DIR = Path.cwd()          # run the pipeline from your project folder
RAW_DIR = PROJECT_DIR / 'images'
LUT_PATH = PIPELINE_DIR / 'napari_pipeline' / 'Fret_LUT' / 'Clover_mRuby2_GGSGGS7_force_new.txt'
PARAMS_PATH = PROJECT_DIR / 'params.json'
DEFAULT_OUTPUT_DIR = PROJECT_DIR / 'output'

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


# ---------------------------------------------------------------------------
# Pipeline State
# ---------------------------------------------------------------------------
@dataclass
class PipelineState:
    filepath: Path = None
    mouse_id: str = ''
    genotype: str = ''
    raw_stack: np.ndarray = None       # (Z, 5, H, W)
    projected: dict = None              # channel_name -> 2D array
    fret_params: dict = field(default_factory=lambda: {
        'abt': 0.05338, 'dbt': 0.3769, 'G': 1.725, 'venus_thres': 100, 'leave_neg': False
    })
    fc: np.ndarray = None
    eff: np.ndarray = None
    force: np.ndarray = None
    ecm_mask: np.ndarray = None
    ecm_skeleton: np.ndarray = None
    cell_labels: np.ndarray = None
    segmented_7ch: np.ndarray = None


# ---------------------------------------------------------------------------
# Helper: get-or-create napari layer
# ---------------------------------------------------------------------------
def _ensure_image_layer(viewer, name, data, **kwargs):
    """Update an existing image layer or create it."""
    if name in viewer.layers:
        viewer.layers[name].data = data
    else:
        viewer.add_image(data, name=name, **kwargs)


def _ensure_labels_layer(viewer, name, data, color=None, color2=None, **kwargs):
    """Update an existing labels layer or create it.

    Parameters
    ----------
    color : str or None
        Colour for label value 1 (positive).
    color2 : str or None
        Colour for label value 2 (negative), e.g. '#ff4444'.
    """
    cmap = None
    if color is not None:
        from napari.utils.colormaps import DirectLabelColormap
        color_dict = {0: 'transparent', 1: color, None: 'transparent'}
        if color2 is not None:
            color_dict[2] = color2
        cmap = DirectLabelColormap(color_dict=color_dict)
    if name in viewer.layers:
        viewer.layers[name].data = data.astype(np.int32)
        if cmap is not None:
            viewer.layers[name].colormap = cmap
        viewer.layers[name].refresh()
    else:
        extra = {}
        if cmap is not None:
            extra['colormap'] = cmap
        viewer.add_labels(data.astype(np.int32), name=name, **extra, **kwargs)
    return viewer.layers[name]


# ---------------------------------------------------------------------------
# Tab: FRET
# ---------------------------------------------------------------------------
class FretTab(QWidget):
    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self._params_path = PARAMS_PATH
        self._get_extra_params_fn = None
        self._apply_extra_params_fn = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        fret_group = QGroupBox("FRET Parameters")
        fret_layout = QFormLayout(fret_group)

        self.abt_spin = QDoubleSpinBox()
        self.abt_spin.setDecimals(4)
        self.abt_spin.setRange(0, 1)
        self.abt_spin.setValue(0.05338)
        fret_layout.addRow("abt:", self.abt_spin)

        self.dbt_spin = QDoubleSpinBox()
        self.dbt_spin.setDecimals(4)
        self.dbt_spin.setRange(0, 1)
        self.dbt_spin.setValue(0.3769)
        fret_layout.addRow("dbt:", self.dbt_spin)

        self.g_spin = QDoubleSpinBox()
        self.g_spin.setDecimals(4)
        self.g_spin.setRange(0.0001, 100)
        self.g_spin.setValue(1.725)
        fret_layout.addRow("G:", self.g_spin)

        self.venus_spin = QSpinBox()
        self.venus_spin.setRange(0, 65535)
        self.venus_spin.setValue(100)
        fret_layout.addRow("venus_thres:", self.venus_spin)

        self.leave_neg_cb = QCheckBox()
        fret_layout.addRow("leave_neg:", self.leave_neg_cb)

        self.bg_sub_cb = QCheckBox()
        self.bg_sub_cb.setChecked(True)
        fret_layout.addRow("background_subtract:", self.bg_sub_cb)

        param_row = QHBoxLayout()
        self.save_params_btn = QPushButton("Save Parameters")
        self.save_params_btn.clicked.connect(self._save_params)
        self.load_params_btn = QPushButton("Load Parameters")
        self.load_params_btn.clicked.connect(self._load_params)
        param_row.addWidget(self.save_params_btn)
        param_row.addWidget(self.load_params_btn)
        fret_layout.addRow(param_row)

        layout.addWidget(fret_group)

        # -- Channel Configuration --
        ch_group = QGroupBox("Channel Configuration")
        ch_layout = QFormLayout(ch_group)

        def _ch_spin(default, allow_absent=False):
            s = QSpinBox()
            s.setRange(-1 if allow_absent else 0, 9)
            s.setValue(default)
            return s

        self.clover_spin   = _ch_spin(0)
        self.fret_spin     = _ch_spin(1)
        self.ruby_spin     = _ch_spin(2)
        self.ecm_spin      = _ch_spin(3)
        self.actinin_spin  = _ch_spin(4)
        self.nuclei_spin   = _ch_spin(-1, allow_absent=True)
        self.nuclei_spin.setToolTip("-1 = no nuclei channel")

        ch_layout.addRow("Clover channel:", self.clover_spin)
        ch_layout.addRow("FRET channel:", self.fret_spin)
        ch_layout.addRow("Ruby channel:", self.ruby_spin)
        ch_layout.addRow("ECM channel:", self.ecm_spin)
        ch_layout.addRow("Actinin channel:", self.actinin_spin)
        ch_layout.addRow("Nuclei channel (-1=none):", self.nuclei_spin)

        self.ecm_is_real_cb = QCheckBox()
        self.ecm_is_real_cb.setChecked(True)
        self.ecm_is_real_cb.setToolTip(
            "Uncheck when ECM channel is a proxy (e.g. FRET bleedthrough). "
            "Disables collagen-guided suppression.")
        ch_layout.addRow("ECM is real collagen:", self.ecm_is_real_cb)

        self.z_sharpness_trim_cb = QCheckBox()
        self.z_sharpness_trim_cb.setChecked(False)
        self.z_sharpness_trim_cb.setToolTip(
            "Drop leading/trailing Z slices with low Laplacian variance "
            "before projection (removes blurry edges in thick stacks).")
        ch_layout.addRow("Z sharpness trim:", self.z_sharpness_trim_cb)

        layout.addWidget(ch_group)
        layout.addStretch()

    def _get_fret_params(self):
        return {
            'abt': self.abt_spin.value(),
            'dbt': self.dbt_spin.value(),
            'G': self.g_spin.value(),
            'venus_thres': self.venus_spin.value(),
            'leave_neg': self.leave_neg_cb.isChecked(),
        }

    def get_channel_map(self):
        """Return current channel-index dict from UI spinboxes."""
        nuc = self.nuclei_spin.value()
        return {
            'clover':      self.clover_spin.value(),
            'fret':        self.fret_spin.value(),
            'ruby':        self.ruby_spin.value(),
            'ecm':         self.ecm_spin.value(),
            'ecm_is_real': self.ecm_is_real_cb.isChecked(),
            'actinin':     self.actinin_spin.value(),
            'nuclei':      None if nuc < 0 else nuc,
        }

    def _save_params(self):
        params = self._get_fret_params()
        params['background_subtract'] = self.bg_sub_cb.isChecked()
        params['channels'] = self.get_channel_map()
        params['z_sharpness_trim'] = self.z_sharpness_trim_cb.isChecked()
        if self._get_extra_params_fn is not None:
            params.update(self._get_extra_params_fn())
        with open(self._params_path, 'w') as f:
            json.dump(params, f, indent=2)
        self.viewer.status = f"Parameters saved to {self._params_path.name}"

    def _load_params(self):
        if not self._params_path.exists():
            self.viewer.status = "No params.json found"
            return
        with open(self._params_path) as f:
            params = json.load(f)
        self.abt_spin.setValue(params.get('abt', 0.0))
        self.dbt_spin.setValue(params.get('dbt', 0.0))
        self.g_spin.setValue(params.get('G', 1.0))
        self.venus_spin.setValue(params.get('venus_thres', 1000))
        self.leave_neg_cb.setChecked(params.get('leave_neg', False))
        self.bg_sub_cb.setChecked(params.get('background_subtract', True))
        ch = params.get('channels', {})
        if ch:
            self.clover_spin.setValue(ch.get('clover', 0))
            self.fret_spin.setValue(ch.get('fret', 1))
            self.ruby_spin.setValue(ch.get('ruby', 2))
            self.ecm_spin.setValue(ch.get('ecm', 3))
            self.actinin_spin.setValue(ch.get('actinin', 4))
            nuc = ch.get('nuclei', None)
            self.nuclei_spin.setValue(-1 if nuc is None else nuc)
            self.ecm_is_real_cb.setChecked(ch.get('ecm_is_real', True))
        self.z_sharpness_trim_cb.setChecked(params.get('z_sharpness_trim', False))
        if self._apply_extra_params_fn is not None:
            self._apply_extra_params_fn(params)
        self.viewer.status = "Parameters loaded"

    def set_project_dir(self, path):
        self._params_path = path / 'params.json'


# ---------------------------------------------------------------------------
# Tab: Pipeline  (Load + FRET + Segment)
# ---------------------------------------------------------------------------
class SegmentTab(QWidget):
    def __init__(self, viewer, state, lut_eff, lut_force, fret_tab):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self.lut_eff = lut_eff
        self.lut_force = lut_force
        self.fret_tab = fret_tab
        self._raw_dir = RAW_DIR
        self._project_dir = PROJECT_DIR
        self.classifier = PixelClassifier()
        self._model_path = None
        self._annotation_layers = {}   # 'ecm' -> napari Labels layer
        self._prediction_layers = {}   # 'ecm' -> napari Labels layer
        self._current_file_key = None
        self._training = False
        # Review session state
        self._review_files: list = []
        self._review_idx: int = 0
        self._in_review: bool = False
        self._build_ui()
        self._retrain_timer = QTimer(self)
        self._retrain_timer.setSingleShot(True)
        self._retrain_timer.timeout.connect(self._do_retrain)

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # -- A: Image Browser --
        browser_group = QGroupBox("Image Browser")
        browser_layout = QVBoxLayout(browser_group)

        self.file_combo = QComboBox()
        self._refresh_file_list()
        browser_layout.addWidget(self.file_combo)

        btn_row = QHBoxLayout()
        self.load_btn = QPushButton("Load && Project")
        self.load_btn.clicked.connect(self._on_load)
        self.refresh_files_btn = QPushButton("Refresh")
        self.refresh_files_btn.clicked.connect(self._refresh_file_list)
        btn_row.addWidget(self.load_btn)
        btn_row.addWidget(self.refresh_files_btn)
        browser_layout.addLayout(btn_row)

        self.info_label = QLabel("No file loaded")
        self.info_label.setWordWrap(True)
        browser_layout.addWidget(self.info_label)

        self.vol_label = QLabel("Volumes staged: 0")
        browser_layout.addWidget(self.vol_label)

        self.actin_filter_combo = QComboBox()
        self.actin_filter_combo.addItems(["None", "Percentile", "Local Otsu", "Multi-Otsu"])
        self.actin_filter_combo.currentIndexChanged.connect(self._on_actin_filter_changed)
        browser_layout.addWidget(QLabel("Actinin filter:"))
        browser_layout.addWidget(self.actin_filter_combo)

        self.actin_filter_percentile_spin = QSpinBox()
        self.actin_filter_percentile_spin.setRange(0, 99)
        self.actin_filter_percentile_spin.setValue(20)
        self.actin_filter_percentile_spin.setVisible(False)
        browser_layout.addWidget(self.actin_filter_percentile_spin)

        self.actin_filter_radius_spin = QSpinBox()
        self.actin_filter_radius_spin.setRange(5, 200)
        self.actin_filter_radius_spin.setValue(50)
        self.actin_filter_radius_spin.setVisible(False)
        browser_layout.addWidget(self.actin_filter_radius_spin)

        self.post_correction_cb = QCheckBox("2-D post-correction")
        self.post_correction_cb.setChecked(True)
        self.post_correction_cb.setToolTip(
            "After projection, run a second alpha correction on the 2-D "
            "projected images to remove residual ECM bleed-through.")
        browser_layout.addWidget(self.post_correction_cb)

        self.collagen_suppress_cb = QCheckBox("Collagen-guided suppress")
        self.collagen_suppress_cb.setToolTip(
            "Suppress actinin in bright ECM regions not covered by cell signal. "
            "Cell-over-ECM areas are protected.")
        browser_layout.addWidget(self.collagen_suppress_cb)

        layout.addWidget(browser_group)

        # -- C: Annotation --
        annot_group = QGroupBox(
            "Annotation  (select layer, paint with label=1)")
        annot_layout = QVBoxLayout(annot_group)

        self.review_btn = QPushButton("Start Review Session")
        self.review_btn.setToolTip(
            "Load 3 random files per genotype for annotation review")
        self.review_btn.clicked.connect(self._start_review_session)
        annot_layout.addWidget(self.review_btn)

        # Review navigation (hidden until session active)
        self._review_group = QGroupBox("Review Session")
        review_nav = QHBoxLayout(self._review_group)
        self.review_prev_btn = QPushButton("<- Prev")
        self.review_prev_btn.clicked.connect(self._review_prev)
        self.review_progress_label = QLabel("--")
        self.review_progress_label.setAlignment(Qt.AlignCenter)
        self.review_next_btn = QPushButton("Next ->")
        self.review_next_btn.clicked.connect(self._review_next)
        self.review_finish_btn = QPushButton("Finish")
        self.review_finish_btn.clicked.connect(self._finish_review)
        review_nav.addWidget(self.review_prev_btn)
        review_nav.addWidget(self.review_progress_label)
        review_nav.addWidget(self.review_next_btn)
        review_nav.addWidget(self.review_finish_btn)
        self._review_group.setVisible(False)
        annot_layout.addWidget(self._review_group)

        retrain_row = QHBoxLayout()
        self.auto_retrain_cb = QCheckBox("Auto-retrain")
        self.auto_retrain_cb.setChecked(False)
        self.train_now_btn = QPushButton("Train Now")
        self.train_now_btn.clicked.connect(self._do_retrain)
        retrain_row.addWidget(self.auto_retrain_cb)
        retrain_row.addWidget(self.train_now_btn)
        annot_layout.addLayout(retrain_row)

        self.train_status_label = QLabel("Not trained")
        annot_layout.addWidget(self.train_status_label)

        layout.addWidget(annot_group)

        # -- E: Pixel Classifier (model management) --
        clf_group = QGroupBox("Pixel Classifier")
        clf_layout = QFormLayout(clf_group)

        self.min_cell_area_spin = QSpinBox()
        self.min_cell_area_spin.setRange(100, 100000)
        self.min_cell_area_spin.setValue(5000)
        self.min_cell_area_spin.setToolTip("Cell blobs smaller than this (px²) are removed as debris")
        clf_layout.addRow("Min cell area (px²):", self.min_cell_area_spin)

        self.min_adhesion_area_spin = QSpinBox()
        self.min_adhesion_area_spin.setRange(1, 500)
        self.min_adhesion_area_spin.setValue(15)
        self.min_adhesion_area_spin.setToolTip("Adhesion regions smaller than this (px²) are removed")
        clf_layout.addRow("Min adhesion area (px²):", self.min_adhesion_area_spin)

        self.cell_closing_radius_spin = QSpinBox()
        self.cell_closing_radius_spin.setRange(0, 30)
        self.cell_closing_radius_spin.setValue(5)
        self.cell_closing_radius_spin.setToolTip(
            "Radius (px) of the morphological closing applied to the cell "
            "mask before hole-filling. Bridges striation gaps in the "
            "alpha-actinin signal so cells form solid bodies. 0 disables.")
        clf_layout.addRow("Cell closing radius (px):", self.cell_closing_radius_spin)

        self.cell_erode_frac_spin = QDoubleSpinBox()
        self.cell_erode_frac_spin.setRange(0.0, 0.95)
        self.cell_erode_frac_spin.setSingleStep(0.05)
        self.cell_erode_frac_spin.setDecimals(2)
        self.cell_erode_frac_spin.setValue(0.60)
        self.cell_erode_frac_spin.setToolTip(
            "Fused-cell split aggressiveness. Erodes each cell blob by "
            "this fraction of its own inscribed radius; lobes that survive "
            "are treated as separate cells. Lower = more aggressive "
            "splitting of dumbbell-shaped blobs. 0 disables splitting.")
        clf_layout.addRow("Cell split erode frac:", self.cell_erode_frac_spin)

        self.process_all_btn = QPushButton("Segment Image")
        self.process_all_btn.setToolTip(
            "Run the full segmentation on the currently loaded image: "
            "predict, extract masks, apply force threshold, and assemble "
            "the 7-channel output.")
        self.process_all_btn.clicked.connect(self._on_process_all)
        clf_layout.addRow(self.process_all_btn)

        model_row = QHBoxLayout()
        self.save_model_btn = QPushButton("Save Model")
        self.save_model_btn.clicked.connect(self._on_save_model)
        self.load_model_btn = QPushButton("Load Model")
        self.load_model_btn.clicked.connect(self._on_load_model)
        model_row.addWidget(self.save_model_btn)
        model_row.addWidget(self.load_model_btn)
        clf_layout.addRow(model_row)

        self.model_path_label = QLabel("No model saved")
        clf_layout.addRow(self.model_path_label)

        layout.addWidget(clf_group)

        layout.addStretch()

    # ------------------------------------------------------------------
    # File list
    # ------------------------------------------------------------------

    def _refresh_file_list(self):
        self.file_combo.clear()
        if self._raw_dir.exists():
            for f in sorted(self._raw_dir.glob('*/*.tif')):
                self.file_combo.addItem(f.name, str(f))

    def set_project_dir(self, path):
        self._project_dir = path
        self._raw_dir = path / 'images'
        self._refresh_file_list()

    def _on_actin_filter_changed(self, index):
        """Show/hide filter parameter spinboxes."""
        self.actin_filter_percentile_spin.setVisible(index == 1)
        self.actin_filter_radius_spin.setVisible(index == 2)

    def _get_actin_filter(self):
        """Return (filter_str, filter_params_dict) from current UI state."""
        index = self.actin_filter_combo.currentIndex()
        if index == 0:
            return 'none', {}
        if index == 1:
            return 'percentile', {'percentile': self.actin_filter_percentile_spin.value()}
        if index == 2:
            return 'local_otsu', {'radius': self.actin_filter_radius_spin.value()}
        return 'multiotsu', {}

    def _get_actin_filter_as_params(self):
        actin_filter, filter_params = self._get_actin_filter()
        return {
            'actin_filter':      actin_filter,
            'filter_params':     filter_params,
            'post_correction':   self.post_correction_cb.isChecked(),
            'collagen_suppress': self.collagen_suppress_cb.isChecked(),
        }

    def _set_actin_filter_from_params(self, params):
        actin_filter = params.get('actin_filter', 'none')
        self.actin_filter_combo.setCurrentIndex(
            {'none': 0, 'percentile': 1, 'local_otsu': 2,
             'multiotsu': 3}.get(actin_filter, 0))
        fp = params.get('filter_params', {})
        if 'percentile' in fp:
            self.actin_filter_percentile_spin.setValue(fp['percentile'])
        if 'radius' in fp:
            self.actin_filter_radius_spin.setValue(fp['radius'])
        self.post_correction_cb.setChecked(params.get('post_correction', True))
        self.collagen_suppress_cb.setChecked(params.get('collagen_suppress', False))

    # ------------------------------------------------------------------
    # Layer management helpers
    # ------------------------------------------------------------------

    def _create_all_layers(self, H, W, saved_ann=None):
        """
        Create or update all annotation + prediction layers.

        Parameters
        ----------
        H, W : int
        saved_ann : (H, W, 4) uint8 or None
        """
        # Prediction layers (bottom, less opaque)
        for name in ['ecm', 'cell', 'adhesion']:
            layer_name = _PREDICT_LAYERS[name]
            data = np.zeros((H, W), dtype=np.int32)
            layer = _ensure_labels_layer(
                self.viewer, layer_name, data,
                color=_PREDICT_COLORS[name], opacity=0.3)
            self._prediction_layers[name] = layer

        # Annotation layers (top, more opaque)
        # Label 1 = positive (class color), label 2 = negative (red)
        for ch_idx, key in enumerate(['ecm', 'cell', 'adhesion']):
            layer_name = _ANNOT_LAYERS[key]
            if saved_ann is not None:
                data = saved_ann[:, :, ch_idx].astype(np.int32)
            else:
                data = np.zeros((H, W), dtype=np.int32)
            layer = _ensure_labels_layer(
                self.viewer, layer_name, data,
                color=_ANNOT_COLORS[key], color2=_ANNOT_NEG_COLOR, opacity=0.6)
            self._annotation_layers[key] = layer

        self._connect_paint_events()

    def _connect_paint_events(self):
        """Connect paint events on all annotation layers."""
        for key, layer in self._annotation_layers.items():
            # Disconnect first to avoid duplicate connections
            for ev_name in ('paint', 'labels_update', 'data'):
                ev = getattr(layer.events, ev_name, None)
                if ev is not None:
                    try:
                        ev.disconnect(self._on_annotation_painted)
                    except (ValueError, TypeError):
                        pass  # wasn't connected

            # Connect -- try paint/labels_update first (fires during brush),
            # data always fires on programmatic changes.
            for ev_name in ('paint', 'labels_update'):
                ev = getattr(layer.events, ev_name, None)
                if ev is not None:
                    ev.connect(self._on_annotation_painted)
            layer.events.data.connect(self._on_annotation_painted)

    def _collect_annotations_2d(self):
        """Collect annotation layers into a (H, W, 3) array.

        Each channel corresponds to one class (ECM=0, Cell=1, Adhesion=2).
        Label values: 1 = positive, 2 = negative, 0 = unlabeled.
        """
        layers = self._annotation_layers
        if not layers:
            return None
        sample = next(iter(layers.values()))
        H, W = sample.data.shape
        out = np.zeros((H, W, 3), dtype=np.uint8)
        for ch_idx, key in enumerate(['ecm', 'cell', 'adhesion']):
            layer = layers.get(key)
            if layer is not None:
                out[:, :, ch_idx] = layer.data.astype(np.uint8)
        return out

    def _save_current_annotations(self):
        """Save current annotation layers into the classifier."""
        if not self._annotation_layers or self._current_file_key is None:
            return
        ann_2d = self._collect_annotations_2d()
        if ann_2d is None:
            return
        self.classifier.add_annotations(self._current_file_key, ann_2d)

    # ------------------------------------------------------------------
    # Load file
    # ------------------------------------------------------------------

    def _on_load(self):
        idx = self.file_combo.currentIndex()
        if idx < 0:
            return

        filepath = Path(self.file_combo.currentData())
        new_key = str(filepath)

        # Save current annotations before switching
        self._save_current_annotations()

        self._current_file_key = new_key
        self.load_btn.setEnabled(False)
        self.load_btn.setText("Loading...")

        fret_params = self.fret_tab._get_fret_params()
        self.state.fret_params = fret_params
        lut_eff = self.lut_eff
        lut_force = self.lut_force
        classifier = self.classifier
        actin_filter, filter_params = self._get_actin_filter()
        post_correction   = self.post_correction_cb.isChecked()
        collagen_suppress = self.collagen_suppress_cb.isChecked()
        channel_map       = self.fret_tab.get_channel_map()
        z_sharpness_trim  = self.fret_tab.z_sharpness_trim_cb.isChecked()

        @thread_worker
        def _do_load():
            stack = tifffile.imread(str(filepath))
            result = project_channels(stack, fret_params, lut_eff, lut_force,
                                      actin_filter=actin_filter,
                                      filter_params=filter_params,
                                      apply_post_correction=post_correction,
                                      collagen_suppress=collagen_suppress,
                                      channel_map=channel_map,
                                      z_sharpness_trim=z_sharpness_trim)
            col   = result['collagen'].astype(np.float32)
            actin = result['actinin'].astype(np.float32)
            nuclei = result.get('nuclei')
            nuclei = nuclei.astype(np.float32) if nuclei is not None else None
            classifier.add_volume(new_key, col, actin,
                                  nuclei_2d=nuclei, clover_2d=result['clover'])
            return stack, result, col, actin, nuclei

        worker = _do_load()

        def _on_done(payload):
            try:
                stack, result, col, actin, nuclei = payload
                self.load_btn.setEnabled(True)
                self.load_btn.setText("Load && Project")

                m = re.search(r'_(\d{4})_\d{4}_', filepath.name)
                self.state.filepath = filepath
                self.state.mouse_id = m.group(1) if m else 'unknown'
                self.state.genotype = filepath.parent.name
                self.state.raw_stack = stack
                self.state.projected = {'collagen': col, 'actinin': actin}
                if nuclei is not None:
                    self.state.projected['nuclei'] = nuclei
                self.state.fc = result['fc']
                self.state.eff = result['eff']
                self.state.force = result['force']
                self.state.clover = result['clover']

                self.info_label.setText(
                    f"Mouse: {self.state.mouse_id} | "
                    f"Genotype: {self.state.genotype} | "
                    f"Z-slices: {stack.shape[0]}"
                )
                self.vol_label.setText(
                    f"Volumes staged: {self.classifier.volume_count()}")

                # 2-D projected images
                for name, data, cmap in [
                        ('Collagen', col, 'gray'),
                        ('Actinin',  actin, 'cyan')]:
                    _ensure_image_layer(
                        self.viewer, name, data,
                        colormap=cmap, blending='additive', visible=True)

                if nuclei is not None:
                    _ensure_image_layer(
                        self.viewer, 'Nuclei', nuclei,
                        colormap='blue', blending='additive', visible=True)

                # FRET results
                _ensure_image_layer(
                    self.viewer, 'Force', result['force'].astype(np.float32),
                    colormap='magma', blending='additive', visible=True)

                # Annotation + prediction layers
                _, _, H, W = stack.shape
                saved_ann = self.classifier.get_annotations(new_key)
                self._create_all_layers(H, W, saved_ann=saved_ann)

                # Show predictions if classifier is trained
                if self.classifier.is_trained:
                    pred = self.classifier.predict(
                        col, actin,
                        nuclei_2d=self.state.projected.get('nuclei'),
                        clover_2d=self.state.clover,
                        path_key=new_key)
                    self._show_predictions(pred)

                self.viewer.status = (
                    f"Loaded {filepath.name} -- select an Annotate layer "
                    "and paint with label=1")
            except Exception as exc:
                traceback.print_exc()
                self.viewer.status = f"Error after load: {exc}"

        def _on_error(exc):
            self.load_btn.setEnabled(True)
            self.load_btn.setText("Load && Project")
            print(f"[Pipeline] Load error: {exc}")
            self.viewer.status = f"Load error: {exc}"

        worker.returned.connect(_on_done)
        worker.errored.connect(_on_error)
        worker.start()

    # ------------------------------------------------------------------
    # Paint event handler
    # ------------------------------------------------------------------

    def _on_annotation_painted(self, event=None):
        """Fired on paint stroke in any annotation layer."""
        if self._current_file_key is None:
            return
        if not self._annotation_layers:
            return

        # Collect and save annotations
        self._save_current_annotations()

        # Update status
        ann_2d = self._collect_annotations_2d()
        if ann_2d is not None:
            n_ecm = (ann_2d[:, :, 0] > 0).sum()
            n_cell = (ann_2d[:, :, 1] > 0).sum()
            n_adh = (ann_2d[:, :, 2] > 0).sum()
            self.train_status_label.setText(
                f"ECM:{n_ecm} Cell:{n_cell} Adh:{n_adh} px")

        if self.auto_retrain_cb.isChecked():
            self._retrain_timer.start(1500)

    # ------------------------------------------------------------------
    # Review session
    # ------------------------------------------------------------------

    def _start_review_session(self):
        """Pick 3 files per genotype and begin cycling through them."""
        import random
        review_files = []
        for geno_dir in sorted(self._raw_dir.iterdir()):
            if not geno_dir.is_dir():
                continue
            tifs = sorted(geno_dir.glob('*.tif'))
            sample = random.sample(tifs, min(3, len(tifs)))
            review_files.extend(sample)

        if not review_files:
            self.viewer.status = "No TIF files found in images subfolders"
            return

        self._review_files = review_files
        self._review_idx = 0
        self._in_review = True
        self._review_group.setVisible(True)
        self.review_btn.setEnabled(False)
        self._advance_review_to(0)

    def _advance_review_to(self, idx):
        """Save current labels and load the review file at idx."""
        self._save_current_annotations()

        self._review_idx = idx
        n = len(self._review_files)
        filepath = self._review_files[idx]

        geno = filepath.parent.name

        self.review_progress_label.setText(f"File {idx + 1}/{n} -- {geno}")
        self.review_prev_btn.setEnabled(idx > 0)
        self.review_next_btn.setEnabled(idx < n - 1)

        new_key = str(filepath)
        self._current_file_key = new_key

        lut_eff   = self.lut_eff
        lut_force = self.lut_force
        classifier = self.classifier
        viewer    = self.viewer
        fret_params = self.state.fret_params.copy()
        actin_filter, filter_params = self._get_actin_filter()
        post_correction   = self.post_correction_cb.isChecked()
        collagen_suppress = self.collagen_suppress_cb.isChecked()
        channel_map       = self.fret_tab.get_channel_map()
        z_sharpness_trim  = self.fret_tab.z_sharpness_trim_cb.isChecked()

        self.review_next_btn.setEnabled(False)
        self.review_prev_btn.setEnabled(False)

        @thread_worker
        def _do_review_load():
            import tifffile as _tf
            stack  = _tf.imread(str(filepath))
            result = project_channels(stack, fret_params, lut_eff, lut_force,
                                      actin_filter=actin_filter,
                                      filter_params=filter_params,
                                      apply_post_correction=post_correction,
                                      collagen_suppress=collagen_suppress,
                                      channel_map=channel_map,
                                      z_sharpness_trim=z_sharpness_trim)
            col_2d   = result['collagen'].astype(np.float32)
            actin_2d = result['actinin'].astype(np.float32)
            nuclei_2d = result.get('nuclei')
            nuclei_2d = nuclei_2d.astype(np.float32) if nuclei_2d is not None else None
            classifier.add_volume(new_key, col_2d, actin_2d,
                                  nuclei_2d=nuclei_2d, clover_2d=result['clover'])
            return stack, result, col_2d, actin_2d, nuclei_2d

        worker = _do_review_load()

        def _on_done(payload):
            stack, result, col_2d, actin_2d, nuclei_2d = payload
            self.state.raw_stack = stack
            self.state.projected = {'collagen': col_2d, 'actinin': actin_2d}
            if nuclei_2d is not None:
                self.state.projected['nuclei'] = nuclei_2d
            self.state.force = result['force']
            self.state.clover = result['clover']

            _, _, H, W = stack.shape

            for lname, ldata, cmap in [
                    ('Collagen', col_2d,           'gray'),
                    ('Actinin',  actin_2d,          'cyan'),
                    ('Force',    result['force'],   'magma')]:
                _ensure_image_layer(
                    viewer, lname, ldata.astype(np.float32),
                    colormap=cmap, blending='additive', visible=True)

            if nuclei_2d is not None:
                _ensure_image_layer(
                    viewer, 'Nuclei', nuclei_2d,
                    colormap='blue', blending='additive', visible=True)

            # Restore or create annotation + prediction layers
            saved_ann = classifier.get_annotations(new_key)
            self._create_all_layers(H, W, saved_ann=saved_ann)

            # Show predictions if trained
            if classifier.is_trained:
                pred = classifier.predict(
                    col_2d, actin_2d,
                    nuclei_2d=self.state.projected.get('nuclei'),
                    clover_2d=self.state.clover,
                    path_key=new_key)
                self._show_predictions(pred)

            # Re-enable nav buttons
            cur = self._review_idx
            n   = len(self._review_files)
            self.review_prev_btn.setEnabled(cur > 0)
            self.review_next_btn.setEnabled(cur < n - 1)
            self.vol_label.setText(
                f"Volumes staged: {classifier.volume_count()}")
            viewer.status = f"Review {cur + 1}/{n}: {filepath.name}"

        def _on_error(exc):
            self.review_prev_btn.setEnabled(self._review_idx > 0)
            self.review_next_btn.setEnabled(
                self._review_idx < len(self._review_files) - 1)
            print(f"[Pipeline] Review load error: {exc}")
            viewer.status = f"Review load error: {exc}"

        worker.returned.connect(_on_done)
        worker.errored.connect(_on_error)
        worker.start()

    def _review_next(self):
        if self._review_idx < len(self._review_files) - 1:
            self._advance_review_to(self._review_idx + 1)

    def _review_prev(self):
        if self._review_idx > 0:
            self._advance_review_to(self._review_idx - 1)

    def _finish_review(self):
        """Save final file's labels and close review mode."""
        self._save_current_annotations()
        self._in_review = False
        self._review_group.setVisible(False)
        self.review_btn.setEnabled(True)
        self.vol_label.setText(
            f"Volumes staged: {self.classifier.volume_count()}")
        self.viewer.status = (
            f"Review complete -- {len(self._review_files)} files staged. "
            "Click 'Train Now' to fit the classifier."
        )

    # ------------------------------------------------------------------
    # Training & prediction
    # ------------------------------------------------------------------

    def _do_retrain(self):
        """Retrain 3D classifier (parallelized) and update prediction layers."""
        if self._training or self.state.raw_stack is None:
            if self._training:
                self.viewer.status = "Training already in progress..."
            return

        # Sync current labels before training
        self._save_current_annotations()

        self._training = True
        self.train_now_btn.setEnabled(False)
        self.train_now_btn.setText("Training...")
        classifier = self.classifier
        col_2d     = self.state.projected['collagen']
        actin_2d   = self.state.projected['actinin']
        nuclei_2d  = self.state.projected.get('nuclei')
        cur_key    = self._current_file_key
        clover_2d  = self.state.clover

        @thread_worker
        def _do_train():
            result = classifier.train()
            if not any(result.values()):
                return result, None
            pred = classifier.predict(
                col_2d, actin_2d,
                nuclei_2d=nuclei_2d, clover_2d=clover_2d, path_key=cur_key)
            return result, pred

        worker = _do_train()

        def _on_done(payload):
            self._training = False
            self.train_now_btn.setEnabled(True)
            self.train_now_btn.setText("Train Now")
            train_result, pred = payload

            trained = [n for n, ok in train_result.items() if ok]
            failed  = [n for n, ok in train_result.items() if not ok]

            if not trained:
                self.train_status_label.setText(
                    "Training failed -- paint >=2 classes "
                    "(e.g. ECM + Background)")
                self.viewer.status = (
                    "Training failed: need positive and negative examples. "
                    "Paint at least one foreground class + background.")
                return

            status = f"Trained: {', '.join(trained)}"
            if failed:
                status += f" | Not enough data: {', '.join(failed)}"
            self.train_status_label.setText(status)

            if pred is not None:
                self._show_predictions(pred)
                self.viewer.status = f"Predictions updated ({', '.join(trained)})"

        def _on_error(exc):
            self._training = False
            self.train_now_btn.setEnabled(True)
            self.train_now_btn.setText("Train Now")
            print(f"[Pipeline] Train error: {exc}")
            self.viewer.status = f"Train error: {exc}"

        worker.returned.connect(_on_done)
        worker.errored.connect(_on_error)
        worker.start()

    def _show_predictions(self, pred_2d_dict):
        """Update the 3 prediction layers from a dict of (H, W) masks."""
        for name in CLASS_NAMES:
            mask = pred_2d_dict.get(name)
            if mask is None:
                continue
            layer = self._prediction_layers.get(name)
            if layer is not None:
                layer.data = mask.astype(np.int32)
                layer.refresh()

    def _show_mask_layers(self, masks):
        """Display ECM mask, skeleton, cell labels, and adhesion labels."""
        for name, data, kind, cmap, opacity in [
            ('ECM mask',       masks['ecm_mask'],       'image',  'red',     0.4),
            ('ECM skeleton',   masks['ecm_skeleton'],   'image',  'yellow',  0.7),
            ('Cell labels',    masks['cell_labels'],    'labels', None,      0.5),
            ('Adhesion labels', masks['adhesion_labels'], 'labels', None,    0.5),
        ]:
            if kind == 'labels':
                _ensure_labels_layer(self.viewer, name, data, opacity=opacity)
            else:
                _ensure_image_layer(
                    self.viewer, name, data.astype(np.float32),
                    colormap=cmap, blending='additive', opacity=opacity,
                    visible=(name in ('ECM mask', 'Adhesion labels')))

    # ------------------------------------------------------------------
    # Segment Image (one-click post-classification pipeline)
    # ------------------------------------------------------------------

    def _on_process_all(self):
        """One-click: predict -> extract masks -> assemble 7ch output."""
        if not self.classifier.is_trained:
            self.viewer.status = "Train classifier first"
            return
        if self.state.raw_stack is None or self.state.force is None:
            self.viewer.status = "Load a file first"
            return

        self.process_all_btn.setEnabled(False)
        self.process_all_btn.setText("Segmenting...")

        col_2d     = self.state.projected['collagen']
        actin_2d   = self.state.projected['actinin']
        nuclei_2d  = self.state.projected.get('nuclei')
        actinin    = self.state.projected['actinin']
        collagen   = self.state.projected.get('collagen', np.zeros_like(actinin))
        force      = self.state.force
        cur_key    = self._current_file_key
        classifier = self.classifier
        clover_2d        = self.state.clover
        min_cell_area    = self.min_cell_area_spin.value()
        min_adh_area     = self.min_adhesion_area_spin.value()
        closing_radius   = self.cell_closing_radius_spin.value()
        erode_frac       = self.cell_erode_frac_spin.value()

        @thread_worker
        def _do_process():
            pred = classifier.predict(
                col_2d, actin_2d, nuclei_2d=nuclei_2d,
                clover_2d=clover_2d, path_key=cur_key)
            return postprocess_pipeline(
                ecm_pred=pred['ecm'],
                cell_pred=pred['cell'],
                adhesion_pred=pred.get(
                    'adhesion', np.zeros_like(pred['ecm'])),
                actinin=actinin,
                collagen=collagen,
                force=force,
                nuclei_2d=nuclei_2d,
                min_cell_area=min_cell_area,
                min_adhesion_area=min_adh_area,
                cell_closing_radius=closing_radius,
                cell_erode_frac=erode_frac,
            )

        worker = _do_process()

        def _on_done(result):
            self.process_all_btn.setEnabled(True)
            self.process_all_btn.setText("Segment Image")

            self.state.ecm_mask = result['ecm_mask']
            self.state.ecm_skeleton = result['ecm_skeleton']
            self.state.cell_labels = result['cell_labels']
            self.state.segmented_7ch = result['segmented_7ch']

            self._show_mask_layers(result)

            n_cells = int(result['cell_labels'].max())
            n_adh = int(result['adhesion_labels'].max())
            self.viewer.status = (
                f"Segmentation complete: {n_cells} cells, {n_adh} adhesions, "
                f"7-ch output ready")

        def _on_error(exc):
            self.process_all_btn.setEnabled(True)
            self.process_all_btn.setText("Segment Image")
            print(f"[Pipeline] Segment Image error: {exc}")
            self.viewer.status = f"Segment Image error: {exc}"

        worker.returned.connect(_on_done)
        worker.errored.connect(_on_error)
        worker.start()

    # ------------------------------------------------------------------
    # Model save / load
    # ------------------------------------------------------------------

    def _on_save_model(self):
        default = self._model_path or str(self._project_dir / 'classifier.pkl')
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Classifier Model",
            default,
            "Pickle files (*.pkl)")
        if path:
            self.classifier.save(path)
            self._model_path = path
            self.model_path_label.setText(Path(path).name)
            self.viewer.status = f"Model saved: {Path(path).name}"

    def _on_load_model(self):
        default = self._model_path or str(self._project_dir / 'classifier.pkl')
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Classifier Model", default,
            "Pickle files (*.pkl)")
        if not path:
            return
        try:
            self.classifier = PixelClassifier.load(path)
        except ValueError as e:
            self.viewer.status = str(e)
            warnings.warn(str(e))
            return

        self._model_path = path
        self.model_path_label.setText(Path(path).name)
        trained = sorted(self.classifier.trained_classes)
        n_imgs = len(self.classifier.annotation_keys())
        self.train_status_label.setText(
            f"Loaded: {', '.join(trained) or 'none'} "
            f"({n_imgs} image(s))")
        self.viewer.status = f"Model loaded: {Path(path).name}"

        if self.state.projected is not None and self.classifier.is_trained:
            col_2d   = self.state.projected['collagen']
            actin_2d = self.state.projected['actinin']
            pred = self.classifier.predict(
                col_2d, actin_2d,
                nuclei_2d=self.state.projected.get('nuclei'),
                clover_2d=self.state.clover,
                path_key=self._current_file_key)
            self._show_predictions(pred)



# ---------------------------------------------------------------------------
# Tab 3: Batch
# ---------------------------------------------------------------------------
class BatchTab(QWidget):
    def __init__(self, viewer, state, lut_eff, lut_force, segment_tab):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self.lut_eff = lut_eff
        self.lut_force = lut_force
        self.segment_tab = segment_tab
        # Wired in by setup_tabs after SegReviewTab is created; auto-refreshed
        # on successful batch completion so newly written *_segmented.tiff
        # files (and their filename sidecars) appear without manual reload.
        self.review_tab = None
        self._raw_dir = RAW_DIR
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # -- File list --
        files_group = QGroupBox("Files")
        files_layout = QVBoxLayout(files_group)

        btn_row = QHBoxLayout()
        self.select_all_btn = QPushButton("Select All")
        self.select_all_btn.clicked.connect(self._select_all)
        self.deselect_all_btn = QPushButton("Deselect All")
        self.deselect_all_btn.clicked.connect(self._deselect_all)
        self.refresh_files_btn = QPushButton("Refresh")
        self.refresh_files_btn.clicked.connect(self._refresh_files)
        btn_row.addWidget(self.select_all_btn)
        btn_row.addWidget(self.deselect_all_btn)
        btn_row.addWidget(self.refresh_files_btn)
        files_layout.addLayout(btn_row)

        self.file_list = QListWidget()
        files_layout.addWidget(self.file_list)

        layout.addWidget(files_group)

        # -- Output settings --
        out_group = QGroupBox("Output Settings")
        out_layout = QFormLayout(out_group)

        dir_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit(str(DEFAULT_OUTPUT_DIR))
        dir_row.addWidget(self.output_dir_edit)
        self.browse_btn = QPushButton("Browse...")
        self.browse_btn.clicked.connect(self._browse_output)
        dir_row.addWidget(self.browse_btn)
        out_layout.addRow("Output dir:", dir_row)

        self.params_label = QLabel("(parameters from FRET + Segmentation tabs)")
        self.params_label.setWordWrap(True)
        out_layout.addRow("Parameters:", self.params_label)

        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, 128)
        self.workers_spin.setValue(default_worker_count())
        self.workers_spin.setToolTip(
            "Parallel worker processes. Defaults to physical cores minus 2 "
            "(leaves headroom for the OS and the napari UI). Lower this if "
            "running on a memory-constrained machine.")
        out_layout.addRow("Workers:", self.workers_spin)

        layout.addWidget(out_group)

        # -- Run batch --
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.run_batch_btn = QPushButton("Run Batch")
        self.run_batch_btn.clicked.connect(self._on_run_batch)
        layout.addWidget(self.run_batch_btn)

        layout.addStretch()
        self._refresh_files()

    def _refresh_files(self):
        self.file_list.clear()
        self._file_data = scan_raw_data(self._raw_dir) if self._raw_dir.exists() else []

        current_genotype = None
        for info in self._file_data:
            if info['genotype'] != current_genotype:
                current_genotype = info['genotype']
                header = QListWidgetItem(f"--- {current_genotype} ---")
                header.setFlags(Qt.ItemFlag(0))
                self.file_list.addItem(header)

            item = QListWidgetItem(info['filename'])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.file_list.addItem(item)

    def _select_all(self):
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if item.flags() & Qt.ItemIsUserCheckable:
                item.setCheckState(Qt.Checked)

    def _deselect_all(self):
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if item.flags() & Qt.ItemIsUserCheckable:
                item.setCheckState(Qt.Unchecked)

    def set_project_dir(self, path):
        self._raw_dir = path / 'images'
        self.output_dir_edit.setText(str(path / 'output'))
        self._refresh_files()

    def _browse_output(self):
        d = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", str(DEFAULT_OUTPUT_DIR))
        if d:
            self.output_dir_edit.setText(d)

    def _get_selected_files(self):
        selected_names = set()
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if (item.flags() & Qt.ItemIsUserCheckable and
                    item.checkState() == Qt.Checked):
                selected_names.add(item.text())
        return [f for f in self._file_data if f['filename'] in selected_names]

    def _gather_params(self):
        """Collect all pipeline parameters from the combined tab."""
        st = self.segment_tab
        actin_filter, filter_params = st._get_actin_filter()
        params = {
            'actin_filter':       actin_filter,
            'filter_params':      filter_params,
            'post_correction':    st.post_correction_cb.isChecked(),
            'collagen_suppress':  st.collagen_suppress_cb.isChecked(),
            **st.fret_tab._get_fret_params(),
            'background_subtract': st.fret_tab.bg_sub_cb.isChecked(),
            'channel_map':        st.fret_tab.get_channel_map(),
            'z_sharpness_trim':   st.fret_tab.z_sharpness_trim_cb.isChecked(),
            'seg_model_path': st._model_path,
            'min_cell_area':       st.min_cell_area_spin.value(),
            'min_adhesion_area':   st.min_adhesion_area_spin.value(),
            'cell_closing_radius': st.cell_closing_radius_spin.value(),
            'cell_erode_frac':     st.cell_erode_frac_spin.value(),
        }
        return params

    def showEvent(self, event):
        super().showEvent(event)
        params = self._gather_params()
        model_name = (Path(params['seg_model_path']).name
                      if params['seg_model_path']
                      else 'none -- load a model first')
        summary = (
            f"Method: RF — {model_name}\n"
            f"Actinin filter: {params['actin_filter']}\n"
            f"FRET: abt={params['abt']}, dbt={params['dbt']}, "
            f"G={params['G']}\n"
            f"Min cell area: {params['min_cell_area']} px²"
        )
        self.params_label.setText(summary)

    def _on_run_batch(self):
        selected = self._get_selected_files()
        if not selected:
            self.viewer.status = "No files selected"
            return

        params = self._gather_params()
        output_dir = self.output_dir_edit.text()
        max_workers = self.workers_spin.value()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(len(selected))
        self.run_batch_btn.setEnabled(False)
        self.run_batch_btn.setText("Running...")

        lut_eff = self.lut_eff
        lut_force = self.lut_force

        @thread_worker
        def _do_batch():
            for completed, total in run_batch(
                    selected, params, output_dir,
                    lut_eff, lut_force,
                    max_workers=max_workers):
                yield completed

        worker = _do_batch()

        def _on_yield(progress):
            self.progress_bar.setValue(progress)

        def _on_done():
            self.run_batch_btn.setEnabled(True)
            self.run_batch_btn.setText("Run Batch")
            self.viewer.status = "Batch processing complete"
            napari.utils.notifications.show_info("Batch processing complete!")
            if self.review_tab is not None:
                self.review_tab._refresh_file_combo(reload=True)

        def _on_error(exc):
            self.run_batch_btn.setEnabled(True)
            self.run_batch_btn.setText("Run Batch")
            print(f"[Pipeline] Batch error: {exc}")
            self.viewer.status = f"Batch error: {exc}"

        worker.yielded.connect(_on_yield)
        worker.returned.connect(lambda: _on_done())
        worker.errored.connect(_on_error)
        worker.start()


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Tab 3: Analysis
# ---------------------------------------------------------------------------
class AnalysisTab(QWidget):
    """Batch analysis — group comparison."""

    def __init__(self, viewer, state):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self._groups = {}  # {name: {'cells': df, 'adhesions': df, 'ecm': df}}
        self._batch_output_dir = DEFAULT_OUTPUT_DIR
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # -- Batch Comparison --
        batch_group = QGroupBox("Batch Comparison")
        batch_layout = QVBoxLayout(batch_group)

        dir_row = QHBoxLayout()
        self.batch_dir_label = QLabel(str(DEFAULT_OUTPUT_DIR))
        self.batch_dir_label.setWordWrap(True)
        dir_row.addWidget(self.batch_dir_label, 1)
        self.batch_dir_btn = QPushButton("Browse")
        self.batch_dir_btn.clicked.connect(self._on_browse_batch_dir)
        dir_row.addWidget(self.batch_dir_btn)
        batch_layout.addLayout(dir_row)

        self.load_batch_btn = QPushButton("Load & Compute Batch")
        self.load_batch_btn.clicked.connect(self._on_load_batch)
        batch_layout.addWidget(self.load_batch_btn)

        self.batch_status_label = QLabel("No batch loaded")
        self.batch_status_label.setWordWrap(True)
        batch_layout.addWidget(self.batch_status_label)

        batch_metric_form = QFormLayout()
        self.batch_metric_combo = QComboBox()
        from napari_pipeline.analysis import METRIC_REGISTRY
        self.batch_metric_combo.addItems(sorted(METRIC_REGISTRY.keys()))
        batch_sep_idx = self.batch_metric_combo.count()
        self.batch_metric_combo.addItem('─── Relational Plots ───')
        self.batch_metric_combo.model().item(batch_sep_idx).setEnabled(False)
        self.batch_metric_combo.addItems(['Force vs Distance', 'Force vs Adhesion Area'])
        batch_metric_form.addRow("Metric:", self.batch_metric_combo)

        batch_layout.addLayout(batch_metric_form)

        batch_btn_row = QHBoxLayout()
        self.plot_batch_btn = QPushButton("Plot Batch")
        self.plot_batch_btn.clicked.connect(self._on_plot_batch)
        self.plot_batch_btn.setEnabled(False)
        batch_btn_row.addWidget(self.plot_batch_btn)

        batch_layout.addLayout(batch_btn_row)

        self.metric_desc_label = QLabel("")
        self.metric_desc_label.setWordWrap(True)
        self.metric_desc_label.setStyleSheet("color: gray; font-style: italic;")
        batch_layout.addWidget(self.metric_desc_label)

        layout.addWidget(batch_group)

        # -- Metric Ranking --
        rank_group = QGroupBox("Metric Ranking")
        rank_layout = QVBoxLayout(rank_group)

        self.rank_btn = QPushButton("Rank All Metrics")
        self.rank_btn.clicked.connect(self._on_rank_metrics)
        self.rank_btn.setEnabled(False)
        self.rank_btn.setToolTip(
            "Compute Mann-Whitney U for every metric, apply Benjamini-Hochberg "
            "FDR correction, and rank by adjusted p-value.")
        rank_layout.addWidget(self.rank_btn)

        from qtpy.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView
        self.rank_table = QTableWidget(0, 5)
        self.rank_table.setHorizontalHeaderLabels(
            ['Metric', 'Adj. p (BH)', 'r (effect)', 'WT median', 'I61Q median'])
        self.rank_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch)
        self.rank_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.rank_table.setAlternatingRowColors(False)
        self.rank_table.setStyleSheet(
            "QTableWidget { color: white; background-color: #1f1f1f; "
            "gridline-color: #3a3a3a; }"
            "QTableWidget::item:alternate { background-color: #2a2a2a; }"
            "QTableWidget::item:selected { background-color: #0078d4; color: white; }"
            "QHeaderView::section { background-color: #2d2d2d; color: white; "
            "border: 1px solid #3a3a3a; padding: 2px; }"
        )
        self.rank_table.setMinimumHeight(200)
        rank_layout.addWidget(self.rank_table)

        layout.addWidget(rank_group)
        layout.addStretch()

    # ------------------------------------------------------------------
    # Embedded plot dock helpers
    # ------------------------------------------------------------------

    def _ensure_plot_dock(self, dock_name):
        """Lazily create a napari bottom dock with FigureCanvas + toolbar.

        Returns (Figure, FigureCanvas).  Subsequent calls return the same
        objects so callers can clear and redraw in place.  When the user
        closes the dock the destroyed signal clears the cache so the next
        call recreates it fresh.
        """
        key = '_plt_' + dock_name.replace(' ', '_')

        if not hasattr(self, key):
            from matplotlib.backends.backend_qtagg import (
                FigureCanvasQTAgg as FigureCanvas,
                NavigationToolbar2QT,
            )
            from matplotlib.figure import Figure

            container = QWidget()
            vbox = QVBoxLayout(container)
            vbox.setContentsMargins(0, 0, 0, 0)
            fig = Figure(figsize=(8, 4))
            canvas = FigureCanvas(fig)
            toolbar = NavigationToolbar2QT(canvas, container)
            vbox.addWidget(toolbar)
            vbox.addWidget(canvas)
            dock = self.viewer.window.add_dock_widget(
                container, name=dock_name, area='bottom')
            dock.destroyed.connect(lambda: self.__dict__.pop(key, None))
            setattr(self, key, (fig, canvas))
        return getattr(self, key)

    # ------------------------------------------------------------------
    # Single-image plotting
    # ------------------------------------------------------------------

    def _draw_hist_kde(self, ax, data_groups, labels, colors, stats_text):
        """Histogram + KDE overlay for one or more groups.

        Uses seaborn histplot with kde=True so histogram bars and the smooth
        KDE curve share the same density scale. Works for both single-image
        (one group) and batch comparison (two groups).
        """
        import seaborn as sns
        non_negative = all(
            len(d) > 0 and d.min() >= 0 for d in data_groups if len(d) > 0)
        for data, label, color in zip(data_groups, labels, colors):
            if len(data) < 2:
                continue
            sns.histplot(
                data=data, kde=True, stat='density',
                bins=30, color=color, label=label,
                alpha=0.35, edgecolor='none',
                line_kws={'linewidth': 1.5},
                ax=ax,
            )
        if non_negative:
            ax.set_xlim(left=0)
        ax.set_ylabel('Density', fontsize=8)
        if len(data_groups) > 1:
            ax.legend(fontsize=8)
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
                ha='right', va='top', fontsize=7,
                bbox=dict(boxstyle='round', fc='white', alpha=0.85))

    def _draw_angle_hist(self, ax, data_groups, labels, colors, stats_text):
        """Polar rose diagram for alignment angles in degrees (range 0–90°).

        Each bar spans 10°.  For a uniform distribution the bar height would
        be 1/9 ≈ 0.111; deviation shows preference for aligned vs perpendicular.
        A dashed reference ring marks the uniform level.
        """
        n_bins = 9
        bin_edges = np.linspace(0, np.pi / 2, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        bar_width = (np.pi / 2) / n_bins

        non_empty = [(d, l, c) for d, l, c in zip(data_groups, labels, colors)
                     if len(d) > 0]
        n_groups = len(non_empty)
        sub_width = bar_width * 0.88 / max(n_groups, 1)

        for i, (data, label, color) in enumerate(non_empty):
            angles_rad = np.radians(data)
            counts, _ = np.histogram(angles_rad, bins=bin_edges)
            total = counts.sum()
            freqs = counts / total if total > 0 else counts.astype(float)
            offset = (i - n_groups / 2 + 0.5) * sub_width
            ax.bar(bin_centers + offset, freqs, width=sub_width,
                   alpha=0.75, color=color, label=label,
                   edgecolor='white', linewidth=0.5)

        # Dashed ring at uniform reference level
        uniform_level = 1.0 / n_bins
        theta = np.linspace(0, np.pi / 2, 200)
        ax.plot(theta, np.full_like(theta, uniform_level),
                'k--', linewidth=0.8, alpha=0.6, label='uniform')

        ax.set_thetamin(0)
        ax.set_thetamax(90)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        tick_angles = np.array([0, np.pi / 6, np.pi / 3, np.pi / 2])
        ax.set_xticks(tick_angles)
        ax.set_xticklabels(['0°\naligned', '30°', '60°', '90°\nperp.'],
                           fontsize=6)
        if n_groups > 0:
            ax.legend(fontsize=6, loc='lower right',
                      bbox_to_anchor=(1.25, -0.05))

    def _draw_count_bar(self, ax, data_groups, labels, colors, stats_text):
        """Grouped bar chart of normalised frequency for discrete integer data."""
        non_empty = [(d, l, c) for d, l, c in zip(data_groups, labels, colors)
                     if len(d) > 0]
        if not non_empty:
            return
        all_vals = np.concatenate([d for d, *_ in non_empty])
        categories = np.arange(int(np.nanmin(all_vals)),
                               int(np.nanmax(all_vals)) + 1)
        n_groups = len(non_empty)
        width = 0.8 / n_groups

        for i, (data, label, color) in enumerate(non_empty):
            freqs = np.array([(data == cat).sum() / len(data)
                              for cat in categories])
            offset = (i - n_groups / 2 + 0.5) * width
            ax.bar(categories + offset, freqs, width=width * 0.92,
                   alpha=0.75, color=color, label=label,
                   edgecolor='white', linewidth=0.5)

        ax.set_xticks(categories)
        ax.set_ylabel('Fraction', fontsize=8)
        if n_groups > 1:
            ax.legend(fontsize=7)
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
                ha='right', va='top', fontsize=7,
                bbox=dict(boxstyle='round', fc='white', alpha=0.85))

    def _draw_force_vs_distance(self, fig, adh_dfs, labels, colors,
                                bin_width=5, max_dist=200):
        """Three-panel scatter + binned mean±SEM: force vs ECM, skeleton, cell distance.

        ECM and cell distances are signed (negative = inside structure, 0 = boundary,
        positive = outside).  Skeleton distance is unsigned (0 on centerline).
        Bin range is derived from the data so negative values are shown automatically.
        Scatter uses downsampled points (≤3000 per group) with rasterization.
        """
        dist_cols   = ['dist_to_ecm',       'dist_to_skeleton', 'dist_to_cell']
        dist_labels = ['ECM boundary (px)',  'ECM skeleton (px)', 'Cell boundary (px)']

        rng = np.random.default_rng(0)
        MAX_SCATTER = 3000

        for panel_idx, (dist_col, dist_label) in enumerate(
                zip(dist_cols, dist_labels)):
            ax = fig.add_subplot(1, 3, panel_idx + 1)

            # Collect all distance values to determine bin range for this panel.
            all_dists = np.concatenate([
                df[dist_col].dropna().values
                for df in adh_dfs if df is not None and len(df) > 0
                and dist_col in df.columns
            ]) if any(df is not None and len(df) > 0 for df in adh_dfs) else np.array([0.0])

            # Snap lower bound to bin_width; never go below actual data minimum.
            raw_min  = float(all_dists.min()) if len(all_dists) else 0.0
            min_dist = np.floor(raw_min / bin_width) * bin_width
            bins        = np.arange(min_dist, max_dist + bin_width, bin_width)
            bin_centers = bins[:-1] + bin_width / 2

            for df, label, color in zip(adh_dfs, labels, colors):
                if df is None or len(df) == 0:
                    continue
                valid = df[['mean_force', dist_col]].dropna()
                if len(valid) == 0:
                    continue
                dists  = valid[dist_col].values
                forces = valid['mean_force'].values

                # --- scatter: downsample for display, rasterize for speed ---
                n = len(dists)
                idx = (rng.choice(n, MAX_SCATTER, replace=False)
                       if n > MAX_SCATTER else np.arange(n))
                ax.scatter(dists[idx], forces[idx],
                           alpha=0.12, s=3, c=color,
                           edgecolors='none', rasterized=True, zorder=1)

                # --- binned mean ± SEM from full data ---
                means, sems, valid_bc = [], [], []
                for b0, b1, bc in zip(bins[:-1], bins[1:], bin_centers):
                    mask = (dists >= b0) & (dists < b1)
                    n_bin = mask.sum()
                    if n_bin >= 3:
                        f = forces[mask]
                        means.append(f.mean())
                        sems.append(f.std() / np.sqrt(n_bin))
                        valid_bc.append(bc)

                if valid_bc:
                    ax.errorbar(valid_bc, means, yerr=sems,
                                marker='o', markersize=4, capsize=3,
                                color=color, label=label,
                                linewidth=1.5, elinewidth=0.8, zorder=3)

            # Mark the structure boundary for signed-distance panels.
            if min_dist < 0:
                ax.axvline(0, color='gray', linewidth=0.8, linestyle='--',
                           zorder=2, label='boundary')

            ax.set_xlabel(f'Distance to {dist_label}', fontsize=8)
            if panel_idx == 0:
                ax.set_ylabel('Adhesion Mean Force (pN)', fontsize=8)
            ax.set_title(f'Force vs {dist_label.split(" ")[0]} distance',
                         fontsize=9)
            ax.set_xlim(left=min_dist, right=max_dist)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=7)

    def _draw_boxplot(self, ax, data_groups, labels, colors, stats_text):
        nonempty = [(d, l, c) for d, l, c in zip(data_groups, labels, colors)
                    if len(d) > 0]
        positions = list(range(1, len(nonempty) + 1))
        bp = ax.boxplot(
            [d for d, *_ in nonempty],
            positions=positions, widths=0.5,
            patch_artist=True, showfliers=False,
            tick_labels=[l for _, l, _ in nonempty],
        )
        scatter_colors = ['steelblue', 'darkorange', 'seagreen']
        for i, (patch, (data, _, color)) in enumerate(zip(bp['boxes'], nonempty)):
            patch.set_facecolor(color)
            n_plot = min(len(data), 3000)
            d_plot = (data[np.random.choice(len(data), n_plot, replace=False)]
                      if len(data) > n_plot else data)
            x = np.random.normal(positions[i], 0.05, size=len(d_plot))
            ax.scatter(x, d_plot, alpha=0.3, s=4,
                       c=scatter_colors[i % len(scatter_colors)],
                       edgecolors='none', rasterized=True)
        ax.text(0.5, 0.97, stats_text, transform=ax.transAxes,
                ha='center', va='top', fontsize=7,
                bbox=dict(boxstyle='round', fc='white', alpha=0.85))

    # ------------------------------------------------------------------
    # Batch comparison
    # ------------------------------------------------------------------

    def set_project_dir(self, path):
        self._batch_output_dir = path / 'output'
        self.batch_dir_label.setText(str(self._batch_output_dir))

    def _on_browse_batch_dir(self):
        from qtpy.QtWidgets import QFileDialog
        d = QFileDialog.getExistingDirectory(
            self, "Select batch output directory",
            str(self._batch_output_dir))
        if d:
            self._batch_output_dir = Path(d)
            self.batch_dir_label.setText(str(self._batch_output_dir))

    def _on_load_batch(self):
        found = sorted(self._batch_output_dir.glob('*_segmented.tiff'))
        if not found:
            self.batch_status_label.setText(
                "No *_segmented.tiff files found in the output folder")
            return
        if len(found) < 2:
            self.batch_status_label.setText(
                f"Warning: only 1 file found ({found[0].name}). "
                "Load anyway for single-group inspection.")

        group_names = [p.name.replace('_segmented.tiff', '') for p in found]
        path_strs   = [str(p) for p in found]

        self.load_batch_btn.setEnabled(False)
        self.batch_status_label.setText(
            f"Loading {', '.join(group_names)}…")

        @thread_worker
        def _do():
            import tifffile
            import pandas as pd
            from napari_pipeline.analysis import (
                measure_cells, measure_adhesions, measure_ecm,
            )

            def _process_stack(path):
                stack = tifffile.imread(path)   # (N, H, W, 7)
                cells_list, adh_list, ecm_rows = [], [], []
                for img in stack:
                    cells_list.append(measure_cells(img))
                    adh_list.append(measure_adhesions(img))
                    ecm_rows.append(measure_ecm(img))
                cells_df = pd.concat(cells_list, ignore_index=True)
                adh_df   = pd.concat(adh_list,   ignore_index=True)
                ecm_df   = pd.DataFrame(ecm_rows)
                return cells_df, adh_df, ecm_df

            results = {}
            for name, path in zip(group_names, path_strs):
                cells_df, adh_df, ecm_df = _process_stack(path)
                results[name] = {'cells': cells_df, 'adhesions': adh_df, 'ecm': ecm_df}
            return results

        worker = _do()

        def _on_done(result):
            self.load_batch_btn.setEnabled(True)
            self._groups = result
            lines = []
            for name, g in self._groups.items():
                lines.append(
                    f"{name}: {len(g['ecm'])} images, "
                    f"{len(g['cells'])} cells, {len(g['adhesions'])} adhesions")
            self.batch_status_label.setText('\n'.join(lines))
            self.plot_batch_btn.setEnabled(True)
            self.rank_btn.setEnabled(True)
            self._on_rank_metrics()

        def _on_error(exc):
            self.load_batch_btn.setEnabled(True)
            self.batch_status_label.setText(f"Error: {exc}")
            print(f"[BatchAnalysis] {exc}")

        worker.returned.connect(_on_done)
        worker.errored.connect(_on_error)
        worker.start()

    def _get_batch_series(self, metric_name, group_name):
        """Return (data_array, label) for a metric and a group name string."""
        from napari_pipeline.analysis import METRIC_REGISTRY
        source, column = METRIC_REGISTRY[metric_name]
        g = self._groups.get(group_name)
        if g is None:
            return np.array([]), group_name
        df = g[source]
        if df is None or column not in df.columns:
            return np.array([]), group_name
        return df[column].dropna().values, group_name

    def _batch_stats_text(self, data_list, label_list):
        from scipy import stats as scipy_stats
        lines = []
        for data, label in zip(data_list, label_list):
            if len(data) == 0:
                lines.append(f"{label}: no data")
            else:
                lines.append(f"{label} n={len(data)} med={np.median(data):.3f}")
        valid = [d for d in data_list if len(d) >= 2]
        if len(valid) == 2:
            _, p_val = scipy_stats.mannwhitneyu(valid[0], valid[1], alternative='two-sided')
            lines.append(f"p={p_val:.3g}" if p_val >= 0.001 else "p<0.001")
        elif len(valid) > 2:
            _, p_val = scipy_stats.kruskal(*valid)
            lines.append(f"KW p={p_val:.3g}" if p_val >= 0.001 else "KW p<0.001")
        return '\n'.join(lines)

    _GROUP_PALETTE = [
        'steelblue', 'darkorange', 'seagreen', 'mediumpurple',
        'crimson', 'sienna', 'deeppink', 'teal',
    ]
    _BOX_PALETTE = [
        'lightblue', 'lightsalmon', 'lightgreen', 'plum',
        'lightcoral', 'wheat', 'lightpink', 'paleturquoise',
    ]

    def _plot_metric_batch(self, metric_name):
        from napari_pipeline.analysis import METRIC_PLOT_TYPE

        group_names = list(self._groups.keys())
        data_list, label_list = [], []
        for name in group_names:
            d, lbl = self._get_batch_series(metric_name, name)
            data_list.append(d)
            label_list.append(lbl)

        if all(len(d) == 0 for d in data_list):
            self.viewer.status = f"No batch data for {metric_name}"
            return

        n = len(group_names)
        colors     = self._GROUP_PALETTE[:n]
        box_colors = self._BOX_PALETTE[:n]
        plot_kind  = METRIC_PLOT_TYPE.get(metric_name, 'hist_kde')
        stats_box  = self._batch_stats_text(data_list, label_list)
        xlabel     = _metric_xlabel(metric_name)
        title      = f'{metric_name} — {" vs ".join(label_list)}'

        fig, canvas = self._ensure_plot_dock('Batch Comparison Plot')
        fig.clear()

        if plot_kind == 'angle_hist':
            ax = fig.add_subplot(1, 1, 1, projection='polar')
            self._draw_angle_hist(ax, data_list, label_list, colors, stats_box)
        elif plot_kind == 'count_bar':
            ax = fig.add_subplot(1, 1, 1)
            self._draw_count_bar(ax, data_list, label_list, colors, stats_box)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel('Fraction', fontsize=8)
            ax.set_title(title, fontsize=9)
        elif plot_kind == 'strip_box':
            ax = fig.add_subplot(1, 1, 1)
            self._draw_boxplot(ax, data_list, label_list, box_colors, stats_box)
            ax.set_ylabel(xlabel, fontsize=8)
            ax.set_title(title, fontsize=9)
        else:  # 'hist_kde'
            ax = fig.add_subplot(1, 1, 1)
            self._draw_hist_kde(ax, data_list, label_list, colors, stats_box)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_title(title, fontsize=9)

        fig.tight_layout()
        canvas.draw()

    def _on_rank_metrics(self):
        from scipy import stats as scipy_stats
        from napari_pipeline.analysis import METRIC_REGISTRY, METRIC_META
        from qtpy.QtWidgets import QTableWidgetItem

        group_names = list(self._groups.keys())
        n_groups = len(group_names)

        if n_groups == 0:
            self.viewer.status = "No batch data — load batch first"
            return

        results = []
        for metric_name in METRIC_REGISTRY:
            group_data = {}
            for name in group_names:
                data, _ = self._get_batch_series(metric_name, name)
                group_data[name] = data[np.isfinite(data)]

            valid = {k: v for k, v in group_data.items() if len(v) >= 2}
            if len(valid) < 2:
                continue

            valid_arrays = list(valid.values())
            if len(valid) == 2:
                U, p_raw = scipy_stats.mannwhitneyu(
                    valid_arrays[0], valid_arrays[1], alternative='two-sided')
                r = 1.0 - (2.0 * U) / (len(valid_arrays[0]) * len(valid_arrays[1]))
            else:
                _, p_raw = scipy_stats.kruskal(*valid_arrays)
                r = float('nan')

            results.append({
                'name':    metric_name,
                'p_raw':   p_raw,
                'r':       r,
                'medians': {
                    k: float(np.median(v)) if len(v) > 0 else float('nan')
                    for k, v in group_data.items()
                },
                'unit':    METRIC_META.get(metric_name, {}).get('unit', ''),
            })

        if not results:
            self.viewer.status = "No batch data — load batch first"
            return

        p_adj = _bh_correct([res['p_raw'] for res in results])
        for res, pa in zip(results, p_adj):
            res['p_adj'] = pa

        results.sort(key=lambda x: x['p_adj'])

        # Dynamic columns: Metric, Adj. p (BH), r (effect), one median col per group
        from qtpy.QtGui import QColor
        n_cols = 3 + n_groups
        self.rank_table.setColumnCount(n_cols)
        headers = ['Metric', 'Adj. p (BH)', 'r (effect)'] + [
            f'{g} median' for g in group_names]
        self.rank_table.setHorizontalHeaderLabels(headers)

        self.rank_table.setRowCount(len(results))
        for row_idx, res in enumerate(results):
            unit_str  = f" ({res['unit']})" if res['unit'] else ''
            p_adj_val = res['p_adj']
            if p_adj_val < 0.001:
                p_str = "<0.001 ***"
            elif p_adj_val < 0.01:
                p_str = f"{p_adj_val:.3f} **"
            elif p_adj_val < 0.05:
                p_str = f"{p_adj_val:.3f} *"
            else:
                p_str = f"{p_adj_val:.3f}"

            r_val = res['r']
            r_str = f"{r_val:.3f}" if not np.isnan(r_val) else '—'

            row_bg = QColor('#2a2a2a') if row_idx % 2 else QColor('#1f1f1f')
            items = (
                [QTableWidgetItem(res['name']),
                 QTableWidgetItem(p_str),
                 QTableWidgetItem(r_str)] +
                [QTableWidgetItem(
                    f"{res['medians'].get(g, float('nan')):.3g}{unit_str}")
                 for g in group_names]
            )
            for col, item in enumerate(items):
                item.setBackground(row_bg)
                self.rank_table.setItem(row_idx, col, item)

        self.viewer.status = f"Ranked {len(results)} metrics by BH-adjusted p-value"

    def _on_plot_batch(self):
        name = self.batch_metric_combo.currentText()
        from napari_pipeline.analysis import METRIC_META
        desc = METRIC_META.get(name, {}).get('description', '')
        self.metric_desc_label.setText(desc)
        if name == 'Force vs Distance':
            self._plot_force_vs_distance()
        elif name == 'Force vs Adhesion Area':
            self._plot_force_vs_area()
        else:
            self._plot_metric_batch(name)

    # ------------------------------------------------------------------
    # Relational plots: Force vs Distance, Force vs Area
    # ------------------------------------------------------------------

    def _draw_force_vs_area(self, fig, adh_dfs, labels, colors, n_bins=20):
        """Scatter (downsampled) + binned mean±SEM: mean force vs adhesion area.

        Bins are spaced linearly up to the 99th-percentile area to avoid a few
        very large outliers stretching the x-axis.
        """
        ax = fig.add_subplot(1, 1, 1)
        rng = np.random.default_rng(0)
        MAX_SCATTER = 3000

        all_areas = np.concatenate([
            df['area'].dropna().values for df in adh_dfs
            if df is not None and len(df) > 0
        ])
        max_area = float(np.percentile(all_areas, 99)) if len(all_areas) > 0 else 1.0
        bins = np.linspace(0, max_area, n_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2

        for df, label, color in zip(adh_dfs, labels, colors):
            if df is None or len(df) == 0:
                continue
            valid = df[['area', 'mean_force']].dropna()
            if len(valid) == 0:
                continue
            areas  = valid['area'].values
            forces = valid['mean_force'].values

            n = len(areas)
            idx = (rng.choice(n, MAX_SCATTER, replace=False)
                   if n > MAX_SCATTER else np.arange(n))
            ax.scatter(areas[idx], forces[idx],
                       alpha=0.12, s=3, c=color,
                       edgecolors='none', rasterized=True, zorder=1)

            means, sems, valid_bc = [], [], []
            for b0, b1, bc in zip(bins[:-1], bins[1:], bin_centers):
                mask = (areas >= b0) & (areas < b1)
                n_bin = mask.sum()
                if n_bin >= 3:
                    f = forces[mask]
                    means.append(f.mean())
                    sems.append(f.std() / np.sqrt(n_bin))
                    valid_bc.append(bc)
            if valid_bc:
                ax.errorbar(valid_bc, means, yerr=sems,
                            marker='o', markersize=4, capsize=3,
                            color=color, label=label,
                            linewidth=1.5, elinewidth=0.8, zorder=3)

        ax.set_xlabel('Adhesion Area (px²)', fontsize=9)
        ax.set_ylabel('Adhesion Mean Force (pN)', fontsize=9)
        ax.set_title('Force vs Adhesion Area', fontsize=10)
        ax.set_xlim(left=0, right=max_area)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=8)

    def _plot_force_vs_distance(self):
        items = [(name, g['adhesions']) for name, g in self._groups.items()
                 if g['adhesions'] is not None and len(g['adhesions']) > 0]
        if not items:
            self.viewer.status = "No batch data — Load Batch first"
            return
        labels = [i[0] for i in items]
        dfs    = [i[1] for i in items]
        colors = self._GROUP_PALETTE[:len(dfs)]
        title  = 'Force vs Distance — ' + ' vs '.join(labels)

        fig, canvas = self._ensure_plot_dock('Relational Plot')
        fig.clear()
        fig.set_size_inches(15, 4)
        self._draw_force_vs_distance(fig, dfs, labels, colors)
        fig.suptitle(title, fontsize=10, y=1.01)
        fig.tight_layout()
        canvas.draw()

    def _plot_force_vs_area(self):
        items = [(name, g['adhesions']) for name, g in self._groups.items()
                 if g['adhesions'] is not None and len(g['adhesions']) > 0]
        if not items:
            self.viewer.status = "No batch data — Load Batch first"
            return
        labels = [i[0] for i in items]
        dfs    = [i[1] for i in items]
        colors = self._GROUP_PALETTE[:len(dfs)]
        title  = 'Force vs Adhesion Area — ' + ' vs '.join(labels)

        fig, canvas = self._ensure_plot_dock('Relational Plot')
        fig.clear()
        fig.set_size_inches(7, 5)
        self._draw_force_vs_area(fig, dfs, labels, colors)
        fig.suptitle(title, fontsize=10, y=1.01)
        fig.tight_layout()
        canvas.draw()


# ---------------------------------------------------------------------------
# Tab: Segmentation Review
# ---------------------------------------------------------------------------
class SegReviewTab(QWidget):
    """
    Browse a *_segmented.tiff batch output and step through images one by one.

    Displays all 7 channels as napari layers prefixed with "[Review]" so they
    don't conflict with the live-pipeline layers.  Navigation is via
    Prev/Next buttons or the slider; layers update instantly from the
    already-loaded array.
    """

    # 7-channel indices (matches assemble_output in segmentation.py)
    _CH_COLLAGEN  = 0
    _CH_ECM_MASK  = 1
    _CH_ECM_SKEL  = 2
    _CH_ACTININ   = 3
    _CH_CELL_LBL  = 4
    _CH_FORCE     = 5
    _CH_ADH_LBL   = 6

    _LAYER_NAMES = [
        '[Review] Collagen',
        '[Review] Actinin',
        '[Review] Force',
        '[Review] ECM mask',
        '[Review] ECM skeleton',
        '[Review] Cell labels',
        '[Review] Adhesion labels',
    ]

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self._stack = None          # (N, H, W, 7) float32, loaded on demand
        self._filenames: list[str] = []   # source .tif name per stack slice
        self._n_images = 0
        self._current_idx = 0
        self._output_dir = DEFAULT_OUTPUT_DIR
        # Wired in by setup_tabs so "Edit in Segmentation" can switch tabs
        # and kick off load/project on the current image.
        self.segment_tab = None
        self.tabs = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # -- Output folder --
        dir_group = QGroupBox("Output Folder")
        dir_row = QHBoxLayout(dir_group)
        self.dir_label = QLabel(str(self._output_dir))
        self.dir_label.setWordWrap(True)
        dir_row.addWidget(self.dir_label, 1)
        self.browse_dir_btn = QPushButton("Browse...")
        self.browse_dir_btn.clicked.connect(self._on_browse_dir)
        dir_row.addWidget(self.browse_dir_btn)
        layout.addWidget(dir_group)

        # -- File picker --
        file_group = QGroupBox("Segmented File")
        file_layout = QVBoxLayout(file_group)

        file_row = QHBoxLayout()
        self.file_combo = QComboBox()
        self.file_combo.currentIndexChanged.connect(self._on_file_changed)
        file_row.addWidget(self.file_combo, 1)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(lambda: self._refresh_file_combo(reload=True))
        file_row.addWidget(self.refresh_btn)
        file_layout.addLayout(file_row)

        self.load_label = QLabel("No file loaded")
        self.load_label.setWordWrap(True)
        file_layout.addWidget(self.load_label)
        layout.addWidget(file_group)

        # -- Navigation --
        nav_group = QGroupBox("Navigate")
        nav_layout = QVBoxLayout(nav_group)

        btn_row = QHBoxLayout()
        self.prev_btn = QPushButton("<- Prev")
        self.prev_btn.clicked.connect(self._on_prev)
        self.prev_btn.setEnabled(False)
        self.index_label = QLabel("-- / --")
        self.index_label.setAlignment(Qt.AlignCenter)
        self.next_btn = QPushButton("Next ->")
        self.next_btn.clicked.connect(self._on_next)
        self.next_btn.setEnabled(False)
        btn_row.addWidget(self.prev_btn)
        btn_row.addWidget(self.index_label, 1)
        btn_row.addWidget(self.next_btn)
        nav_layout.addLayout(btn_row)

        self.nav_slider = QSlider(Qt.Horizontal)
        self.nav_slider.setMinimum(0)
        self.nav_slider.setMaximum(0)
        self.nav_slider.valueChanged.connect(self._on_slider)
        nav_layout.addWidget(self.nav_slider)

        self.current_name_label = QLabel("")
        self.current_name_label.setWordWrap(True)
        self.current_name_label.setToolTip(
            "Source filename for the currently displayed image. "
            "Load this file in the Segmentation tab to re-run or retrain.")
        nav_layout.addWidget(self.current_name_label)

        self.edit_in_segment_btn = QPushButton("Edit in Segmentation tab")
        self.edit_in_segment_btn.setToolTip(
            "Switch to the Segmentation tab and run Load + Project on the "
            "image currently shown here.")
        self.edit_in_segment_btn.clicked.connect(self._on_edit_in_segment)
        self.edit_in_segment_btn.setEnabled(False)
        nav_layout.addWidget(self.edit_in_segment_btn)

        layout.addWidget(nav_group)

        # -- Layer toggles --
        vis_group = QGroupBox("Show Layers")
        vis_layout = QFormLayout(vis_group)

        self.show_raw_cb = QCheckBox()
        self.show_raw_cb.setChecked(True)
        self.show_raw_cb.stateChanged.connect(self._update_visibility)
        vis_layout.addRow("Collagen / Actinin / Force:", self.show_raw_cb)

        self.show_ecm_cb = QCheckBox()
        self.show_ecm_cb.setChecked(True)
        self.show_ecm_cb.stateChanged.connect(self._update_visibility)
        vis_layout.addRow("ECM mask + skeleton:", self.show_ecm_cb)

        self.show_cells_cb = QCheckBox()
        self.show_cells_cb.setChecked(True)
        self.show_cells_cb.stateChanged.connect(self._update_visibility)
        vis_layout.addRow("Cell labels:", self.show_cells_cb)

        self.show_adhesions_cb = QCheckBox()
        self.show_adhesions_cb.setChecked(True)
        self.show_adhesions_cb.stateChanged.connect(self._update_visibility)
        vis_layout.addRow("Adhesion labels:", self.show_adhesions_cb)

        layout.addWidget(vis_group)
        layout.addStretch()

        self._refresh_file_combo(reload=False)

    # ------------------------------------------------------------------
    # Visibility: hide review layers when this tab is not active
    # ------------------------------------------------------------------

    def _remove_review_layers(self):
        for name in self._LAYER_NAMES:
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)

    # ------------------------------------------------------------------
    # File management
    # ------------------------------------------------------------------

    def set_project_dir(self, path):
        self._output_dir = path / 'output'
        self.dir_label.setText(str(self._output_dir))
        self._refresh_file_combo(reload=True)

    def _on_browse_dir(self):
        d = QFileDialog.getExistingDirectory(
            self, "Select output directory", str(self._output_dir))
        if d:
            self._output_dir = Path(d)
            self.dir_label.setText(str(self._output_dir))
            self._refresh_file_combo(reload=True)

    def _refresh_file_combo(self, reload=True):
        self.file_combo.blockSignals(True)
        prev_path = self.file_combo.currentData()
        self.file_combo.clear()
        found = sorted(self._output_dir.glob('*_segmented.tiff')) if self._output_dir.exists() else []
        for f in found:
            self.file_combo.addItem(f.name, str(f))
        # Try to restore previous selection
        restored = False
        if prev_path:
            for i in range(self.file_combo.count()):
                if self.file_combo.itemData(i) == prev_path:
                    self.file_combo.setCurrentIndex(i)
                    restored = True
                    break
        self.file_combo.blockSignals(False)
        if self.file_combo.count() == 0:
            self.load_label.setText("No *_segmented.tiff files found")
        elif reload:
            # Always re-read on explicit refresh: the file on disk may have
            # been overwritten by a fresh batch run even if its name hasn't
            # changed, so re-load instead of trusting the cached _stack.
            idx = self.file_combo.currentIndex() if restored else 0
            self._on_file_changed(idx)

    def _on_file_changed(self, _idx):
        path_str = self.file_combo.currentData()
        if not path_str:
            return
        self._load_file(Path(path_str))

    def _load_file(self, path):
        self.load_label.setText(f"Loading {path.name}…")
        self.prev_btn.setEnabled(False)
        self.next_btn.setEnabled(False)
        self.nav_slider.setEnabled(False)

        @thread_worker
        def _do_load():
            return tifffile.imread(str(path))

        worker = _do_load()

        def _on_done(stack):
            if stack.ndim == 3:
                stack = stack[np.newaxis]       # (1, H, W, 7)
            if stack.ndim != 4 or stack.shape[-1] != 7:
                self.load_label.setText(
                    f"Unexpected shape {stack.shape} — expected (N, H, W, 7)")
                return
            self._stack = stack.astype(np.float32)
            self._n_images = stack.shape[0]
            self._current_idx = 0
            # Sidecar with per-slice source filenames (written by run_batch).
            # Older outputs without a sidecar fall back to a blank name list.
            manifest = path.with_suffix('.filenames.txt')
            if manifest.exists():
                names = [ln.strip() for ln in
                         manifest.read_text().splitlines() if ln.strip()]
            else:
                names = []
            if len(names) != self._n_images:
                names = []
            self._filenames = names
            self.nav_slider.setMaximum(max(0, self._n_images - 1))
            self.nav_slider.setValue(0)
            self.nav_slider.setEnabled(self._n_images > 1)
            self.load_label.setText(
                f"Loaded: {self._n_images} image(s)  "
                f"({stack.shape[1]} × {stack.shape[2]} px)")
            self._show_image(0)

        def _on_error(exc):
            self.load_label.setText(f"Error loading file: {exc}")
            print(f"[Review] Load error: {exc}")

        worker.returned.connect(_on_done)
        worker.errored.connect(_on_error)
        worker.start()

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def _on_prev(self):
        if self._current_idx > 0:
            self._go_to(self._current_idx - 1)

    def _on_next(self):
        if self._current_idx < self._n_images - 1:
            self._go_to(self._current_idx + 1)

    def _on_slider(self, value):
        if self._stack is not None and value != self._current_idx:
            self._go_to(value)

    def _go_to(self, idx):
        self._current_idx = idx
        self.nav_slider.blockSignals(True)
        self.nav_slider.setValue(idx)
        self.nav_slider.blockSignals(False)
        self._show_image(idx)

    # ------------------------------------------------------------------
    # Jump to Segmentation tab for the current image
    # ------------------------------------------------------------------

    def _on_edit_in_segment(self):
        """Switch to Segmentation tab and run Load + Project on this image."""
        if self.segment_tab is None or self.tabs is None:
            return
        if not (0 <= self._current_idx < len(self._filenames)):
            self.viewer.status = "No source filename for this slice"
            return
        target_name = self._filenames[self._current_idx]
        combo = self.segment_tab.file_combo
        match_idx = -1
        for i in range(combo.count()):
            # itemText is the .tif filename (see SegmentTab._refresh_file_list).
            if combo.itemText(i) == target_name:
                match_idx = i
                break
        if match_idx < 0:
            self.viewer.status = (
                f"'{target_name}' not found in Segmentation file list — "
                "check that the raw-images folder is set correctly.")
            return
        combo.setCurrentIndex(match_idx)
        self.tabs.setCurrentWidget(self.segment_tab)
        self.segment_tab._on_load()

    # ------------------------------------------------------------------
    # Layer display
    # ------------------------------------------------------------------

    def _show_image(self, idx):
        if self._stack is None:
            return
        # Guard against async loads completing after the user has switched
        # to another tab: [Review] layers must only appear while this tab
        # is the active one. The tab-change handler re-triggers _show_image
        # when the user returns to the Review tab.
        if not self.isVisible():
            return

        img = self._stack[idx]      # (H, W, 7)

        collagen = img[:, :, self._CH_COLLAGEN]
        ecm_mask = img[:, :, self._CH_ECM_MASK].astype(np.int32)
        ecm_skel = img[:, :, self._CH_ECM_SKEL]
        actinin  = img[:, :, self._CH_ACTININ]
        cell_lbl = img[:, :, self._CH_CELL_LBL].astype(np.int32)
        force    = img[:, :, self._CH_FORCE]
        adh_lbl  = img[:, :, self._CH_ADH_LBL].astype(np.int32)

        # Raw intensity channels
        _ensure_image_layer(self.viewer, '[Review] Collagen', collagen,
                            colormap='gray',  blending='additive')
        _ensure_image_layer(self.viewer, '[Review] Actinin',  actinin,
                            colormap='cyan',  blending='additive')
        _ensure_image_layer(self.viewer, '[Review] Force',    force,
                            colormap='magma', blending='additive')

        # ECM
        _ensure_image_layer(self.viewer, '[Review] ECM skeleton', ecm_skel,
                            colormap='yellow', blending='additive', opacity=0.6)
        # Force ECM mask to red (matches live Segment tab) so it doesn't
        # share napari's default label-1 color with the instance label layers.
        _ensure_labels_layer(self.viewer, '[Review] ECM mask', ecm_mask,
                             color='red')

        # Instance labels
        _ensure_labels_layer(self.viewer, '[Review] Cell labels',     cell_lbl)
        _ensure_labels_layer(self.viewer, '[Review] Adhesion labels', adh_lbl)

        # Update nav UI
        self.index_label.setText(f"{idx + 1} / {self._n_images}")
        self.prev_btn.setEnabled(idx > 0)
        self.next_btn.setEnabled(idx < self._n_images - 1)

        if 0 <= idx < len(self._filenames):
            name = self._filenames[idx]
            self.edit_in_segment_btn.setEnabled(True)
        else:
            name = "(filename manifest missing — rerun batch to regenerate)"
            self.edit_in_segment_btn.setEnabled(False)
        self.current_name_label.setText(f"Source: {name}")

        genotype = (self.file_combo.currentText()
                    .replace('_segmented.tiff', ''))
        self.viewer.status = (
            f"Review — {genotype}  image {idx + 1}/{self._n_images}  {name}")

        self._update_visibility()

    def _update_visibility(self):
        raw_vis = self.show_raw_cb.isChecked()
        ecm_vis = self.show_ecm_cb.isChecked()
        cell_vis = self.show_cells_cb.isChecked()
        adh_vis = self.show_adhesions_cb.isChecked()

        mapping = {
            '[Review] Collagen':        raw_vis,
            '[Review] Actinin':         raw_vis,
            '[Review] Force':           raw_vis,
            '[Review] ECM mask':        ecm_vis,
            '[Review] ECM skeleton':    ecm_vis,
            '[Review] Cell labels':     cell_vis,
            '[Review] Adhesion labels': adh_vis,
        }
        for name, vis in mapping.items():
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = vis


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    lut_eff, lut_force = load_force_lut(LUT_PATH)
    print(f"Loaded force LUT: {len(lut_eff)} entries")

    viewer = napari.Viewer(title='Pipeline')
    state = PipelineState()

    tabs = QTabWidget()

    fret_tab = FretTab(viewer)
    tab1 = SegmentTab(viewer, state, lut_eff, lut_force, fret_tab)
    fret_tab._get_extra_params_fn = tab1._get_actin_filter_as_params
    fret_tab._apply_extra_params_fn = tab1._set_actin_filter_from_params
    tabs.addTab(fret_tab, "FRET")
    tabs.addTab(tab1, "Segmentation")

    tab2 = BatchTab(viewer, state, lut_eff, lut_force, tab1)
    tabs.addTab(tab2, "Batch")

    tab_review = SegReviewTab(viewer)
    tabs.addTab(tab_review, "Review")
    tab2.review_tab = tab_review
    tab_review.segment_tab = tab1
    tab_review.tabs = tabs

    tab3 = AnalysisTab(viewer, state)
    tabs.addTab(tab3, "Analysis")

    review_idx = tabs.indexOf(tab_review)
    # Visibility state of non-[Review] layers, captured when entering the
    # Review tab so we can restore it on exit.
    _pipeline_vis_saved = {}

    def _on_tab_changed(index):
        if index == review_idx:
            # Hide all non-[Review] layers so the Review tab shows only
            # [Review] layers. Remember their prior visibility to restore later.
            _pipeline_vis_saved.clear()
            for layer in viewer.layers:
                if not layer.name.startswith('[Review]'):
                    _pipeline_vis_saved[layer.name] = layer.visible
                    layer.visible = False
            if tab_review._stack is not None:
                tab_review._show_image(tab_review._current_idx)
        else:
            tab_review._remove_review_layers()
            # Restore visibility of pipeline layers we hid on entry.
            for name, vis in _pipeline_vis_saved.items():
                if name in viewer.layers:
                    viewer.layers[name].visible = vis
            _pipeline_vis_saved.clear()

    tabs.currentChanged.connect(_on_tab_changed)

    # Wrap tabs in a container with a project-folder picker header
    container = QWidget()
    cl = QVBoxLayout(container)
    cl.setContentsMargins(4, 4, 4, 0)
    cl.setSpacing(2)

    folder_row = QHBoxLayout()
    folder_label = QLabel(str(PROJECT_DIR))
    folder_label.setWordWrap(True)
    browse_proj_btn = QPushButton("Browse")

    def _on_browse_project():
        d = QFileDialog.getExistingDirectory(None, "Select project folder", str(PROJECT_DIR))
        if d:
            p = Path(d)
            folder_label.setText(str(p))
            for t in [fret_tab, tab1, tab2, tab_review, tab3]:
                t.set_project_dir(p)
            if fret_tab._params_path.exists():
                fret_tab._load_params()

    browse_proj_btn.clicked.connect(_on_browse_project)
    folder_row.addWidget(QLabel("Project:"))
    folder_row.addWidget(folder_label, 1)
    folder_row.addWidget(browse_proj_btn)
    cl.addLayout(folder_row)
    cl.addWidget(tabs)

    viewer.window.add_dock_widget(container, name='Pipeline', area='right')

    if fret_tab._params_path.exists():
        fret_tab._load_params()

    napari.run()

    # Force exit — background thread_workers (training, batch) don't
    # terminate on their own when the Qt event loop stops.
    os._exit(0)


if __name__ == '__main__':
    main()
