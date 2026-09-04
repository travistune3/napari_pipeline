# -*- coding: utf-8 -*-
"""Review tab: step through a batch output stack image by image."""

from pathlib import Path

import numpy as np
import tifffile
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QCheckBox, QGroupBox, QFormLayout, QSlider, QFileDialog,
)

from .constants import DEFAULT_OUTPUT_DIR
from .pages import page_of
from .layers import (
    _ensure_image_layer, _ensure_labels_layer, _force_contrast_limits,
)
from .stats import _read_manifest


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
        self._records: list[dict] = []    # full manifest record per slice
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
            # Per-slice identity: prefer the manifest written by run_batch
            # (filename + mouse ID + field), fall back to the older
            # .filenames.txt sidecar for outputs from before it existed.
            self._records = _read_manifest(path, self._n_images)
            self._filenames = [r['filename'] for r in self._records]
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
        # The tab bar holds each tab wrapped in a scroll area, not the tab
        # itself -- app._page. setCurrentWidget on the unwrapped tab is a
        # silent no-op, which left this button loading the image behind a
        # Review tab that never went away.
        self.tabs.setCurrentWidget(page_of(self.segment_tab))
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
        # Explicit contrast limits: channel 5 carries NaN for unmeasurable
        # pixels, and napari's auto-range yields NaN limits (blank layer,
        # dead contrast slider) as soon as one is present.
        _ensure_image_layer(self.viewer, '[Review] Force',    force,
                            colormap='magma', blending='additive',
                            contrast_limits=_force_contrast_limits(force))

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
        mouse = (self._records[idx].get('mouse_id')
                 if 0 <= idx < len(self._records) else None)
        self.current_name_label.setText(
            f"Source: {name}" + (f"   |   mouse {mouse}" if mouse else ""))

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
