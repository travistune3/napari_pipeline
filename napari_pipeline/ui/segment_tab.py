# -*- coding: utf-8 -*-
"""Segmentation tab: load, project, annotate, train, and segment one image."""

import re
import traceback
import warnings
from pathlib import Path

import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QSpinBox, QDoubleSpinBox, QCheckBox, QGroupBox, QFormLayout, QFileDialog,
)

from napari_pipeline.pixel_classifier import (
    PixelClassifier, CLASS_NAMES,
)
from napari_pipeline.projection import project_channels, read_stack
from napari_pipeline.segmentation import (
    postprocess_pipeline, scale_px_area, scale_px_linear,
)

from .constants import (
    PROJECT_DIR, RAW_DIR,
    _ANNOT_LAYERS, _PREDICT_LAYERS, _ANNOT_COLORS, _ANNOT_NEG_COLOR,
    _PREDICT_COLORS,
)
from .layers import (
    _ensure_image_layer, _ensure_labels_layer, _force_contrast_limits,
)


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
        self.classifier = PixelClassifier(pixel_size_um=fret_tab.get_pixel_size_um())
        self._model_path = None
        self._annotation_layers = {}   # 'ecm' -> napari Labels layer
        self._prediction_layers = {}   # 'ecm' -> napari Labels layer
        # (H, W) the annotation/prediction layers were last built at. The two
        # datasets differ (1022 vs 1024), so "the shape of whichever layer
        # happens to be first" is not a safe stand-in for the image shape.
        self._layer_shape = None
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
        # Save first: the annotations belong to the file that is still loaded.
        self._save_current_annotations()
        self._project_dir = path
        self._raw_dir = path / 'images'
        # Drop the outgoing project's layers and forget which file was loaded.
        # Without this the previous project's annotation layers stay in the
        # viewer while a new image of a different size is loaded on top of
        # them -- the two datasets are 1022x1022 and 1024x1024.
        self._drop_layer_sets()
        self._current_file_key = None
        self._swap_classifier_for_project()
        self._refresh_file_list()

    def _swap_classifier_for_project(self):
        """Point the classifier at the new project, or clear it.

        A model belongs to a project; it does not follow the user between
        them. Carried across a switch, the *other* project's classifier would
        predict on these images at the wrong pixel size, on features it was
        never fitted to, with no indication anything was wrong.
        """
        prev = self._model_path
        unsaved = (prev is None and (self.classifier.is_trained
                                     or self.classifier.annotation_keys()))
        if unsaved:
            msg = ("Switching project: the classifier in memory was never "
                   "saved, so its annotations are being discarded. Save the "
                   "model before switching if you want to keep them.")
            print(f"[segment] {msg}")
            warnings.warn(msg)

        candidate = self._project_dir / 'classifier.pkl'
        self.classifier = PixelClassifier(
            pixel_size_um=self.fret_tab.get_pixel_size_um())
        self._model_path = None
        if candidate.exists():
            try:
                self.classifier = PixelClassifier.load(str(candidate))
                self._model_path = str(candidate)
                self.fret_tab.pixel_size_spin.setValue(
                    self.classifier.pixel_size_um)
                self.viewer.status = f"Loaded {candidate.name} for this project"
            except Exception as e:
                # A stale _VERSION lands here: say so rather than silently
                # falling back to a model from the wrong project. Broad on
                # purpose — an unreadable pickle must not take the project
                # switch (and the viewer) down with it.
                print(f"[segment] {candidate} not loaded: {e}")
                self.viewer.status = f"{candidate.name} not loaded: {e}"
        self.model_path_label.setText(
            Path(self._model_path).name if self._model_path else "none")
        trained = sorted(self.classifier.trained_classes)
        self.train_status_label.setText(
            f"Loaded: {', '.join(trained) or 'none'} "
            f"({len(self.classifier.annotation_keys())} image(s))")

    def _on_pixel_size_changed(self, old_value, new_value):
        """Peg the classifier's feature scale and the area/radius defaults
        below to the new pixel size, preserving physical (um-based) sizes."""
        self.classifier.pixel_size_um = new_value
        # Any cached features were computed at the old pixel size — stale now.
        self.classifier._feat_cache.clear()
        self.classifier._feat_cache_order.clear()

        self.min_cell_area_spin.setValue(
            round(scale_px_area(self.min_cell_area_spin.value(), new_value,
                                 reference_pixel_size_um=old_value)))
        self.min_adhesion_area_spin.setValue(
            round(scale_px_area(self.min_adhesion_area_spin.value(), new_value,
                                 reference_pixel_size_um=old_value)))
        self.cell_closing_radius_spin.setValue(
            round(scale_px_linear(self.cell_closing_radius_spin.value(), new_value,
                                   reference_pixel_size_um=old_value)))
        self.viewer.status = (
            f"Pixel size changed {old_value:.4f} -> {new_value:.4f} um/px; "
            f"rescaled area/radius defaults and cleared feature cache")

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

    def _drop_layer_sets(self):
        """Remove the annotation and prediction layers and forget them."""
        for layer in (list(self._annotation_layers.values())
                      + list(self._prediction_layers.values())):
            if layer.name in self.viewer.layers:
                self.viewer.layers.remove(layer.name)
        self._annotation_layers = {}
        self._prediction_layers = {}
        self._layer_shape = None

    def _create_all_layers(self, H, W, saved_ann=None):
        """
        Create or update all annotation + prediction layers.

        Parameters
        ----------
        H, W : int
        saved_ann : (H, W, 3) uint8 or None
            Ignored, with a message, if its height/width are not (H, W).
        """
        if saved_ann is not None and tuple(saved_ann.shape[:2]) != (H, W):
            print(f"[segment] stored annotations are {saved_ann.shape[:2]} but "
                  f"this image is {(H, W)} — starting blank for this file.")
            saved_ann = None

        # A new image of a different size gets brand-new layers rather than a
        # reshape of the existing ones. Reassigning .data across a shape change
        # asks napari to rebuild the layer's textures in place; the dicts below
        # are then updated one key at a time, so anything that raises part-way
        # leaves ECM pointing at the new shape and Cell at the old one -- which
        # is the state the reported ValueError was collected from.
        if self._layer_shape is not None and self._layer_shape != (H, W):
            self._drop_layer_sets()
        # Built into locals and published together, so a failure part-way
        # cannot leave the two dicts describing different image sizes.
        preds, annots = {}, {}

        # Prediction layers (bottom, less opaque)
        for name in ['ecm', 'cell', 'adhesion']:
            preds[name] = _ensure_labels_layer(
                self.viewer, _PREDICT_LAYERS[name],
                np.zeros((H, W), dtype=np.int32),
                color=_PREDICT_COLORS[name], opacity=0.3)

        # Annotation layers (top, more opaque)
        # Label 1 = positive (class color), label 2 = negative (red)
        for ch_idx, key in enumerate(['ecm', 'cell', 'adhesion']):
            if saved_ann is not None:
                data = saved_ann[:, :, ch_idx].astype(np.int32)
            else:
                data = np.zeros((H, W), dtype=np.int32)
            annots[key] = _ensure_labels_layer(
                self.viewer, _ANNOT_LAYERS[key], data,
                color=_ANNOT_COLORS[key], color2=_ANNOT_NEG_COLOR, opacity=0.6)

        self._prediction_layers = preds
        self._annotation_layers = annots
        self._layer_shape = (H, W)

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
        # Prefer the shape the layers were built at. Taking it from an
        # arbitrary layer assumes all three agree, and when one is stale --
        # a layer left over from an image of the other size -- that assumption
        # raised a broadcast error here instead of reporting the real problem.
        shape = self._layer_shape
        if shape is None:
            shape = tuple(next(iter(layers.values())).data.shape)
        H, W = shape
        out = np.zeros((H, W, 3), dtype=np.uint8)
        for ch_idx, key in enumerate(['ecm', 'cell', 'adhesion']):
            layer = layers.get(key)
            if layer is None:
                continue
            data = np.asarray(layer.data)
            if data.shape != (H, W):
                print(f"[segment] annotation layer '{_ANNOT_LAYERS[key]}' is "
                      f"{data.shape}, expected {(H, W)} — skipping it. Reload "
                      f"the image to rebuild the annotation layers.")
                continue
            out[:, :, ch_idx] = data.astype(np.uint8)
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
    # Review-tab handoff: fully remove/recreate our layers (rather than
    # just toggling visibility) so the Layers panel doesn't stay cluttered
    # with hidden Segmentation-tab entries while Review is active.
    # ------------------------------------------------------------------

    def hide_for_review(self):
        self._save_current_annotations()
        for name in ('Collagen', 'Actinin', 'Clover', 'Nuclei', 'Force'):
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)
        for layer in list(self._annotation_layers.values()) + list(self._prediction_layers.values()):
            if layer.name in self.viewer.layers:
                self.viewer.layers.remove(layer.name)
        self._annotation_layers = {}
        self._prediction_layers = {}

    def restore_after_review(self):
        if not self.state.projected:
            return
        for name, data, cmap in [
                ('Collagen', self.state.projected.get('collagen'), 'gray'),
                ('Actinin',  self.state.projected.get('actinin'), 'cyan'),
                ('Clover',   getattr(self.state, 'clover', None), 'green')]:
            if data is not None:
                _ensure_image_layer(
                    self.viewer, name, data.astype(np.float32),
                    colormap=cmap, blending='additive', visible=True)

        nuclei = self.state.projected.get('nuclei')
        if nuclei is not None:
            _ensure_image_layer(
                self.viewer, 'Nuclei', nuclei,
                colormap='blue', blending='additive', visible=True)

        if self.state.force is not None:
            _ensure_image_layer(
                self.viewer, 'Force', self.state.force.astype(np.float32),
                colormap='magma', blending='additive', visible=True)

        H, W = self.state.projected['collagen'].shape
        saved_ann = (self.classifier.get_annotations(self._current_file_key,
                                                     expected_shape=(H, W))
                     if self._current_file_key else None)
        self._create_all_layers(H, W, saved_ann=saved_ann)

        if self.classifier.is_trained:
            pred = self.classifier.predict(
                self.state.projected['collagen'], self.state.projected['actinin'],
                nuclei_2d=self.state.projected.get('nuclei'),
                clover_2d=self.state.clover,
                path_key=self._current_file_key)
            self._show_predictions(pred)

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
        bg_subtract       = self.fret_tab.bg_sub_cb.isChecked()
        force_ceiling     = self.fret_tab.get_force_ceiling_pn()

        @thread_worker
        def _do_load():
            stack = read_stack(filepath, channel_map)
            result = project_channels(stack, fret_params, lut_eff, lut_force,
                                      actin_filter=actin_filter,
                                      filter_params=filter_params,
                                      apply_post_correction=post_correction,
                                      collagen_suppress=collagen_suppress,
                                      channel_map=channel_map,
                                      z_sharpness_trim=z_sharpness_trim,
                                      background_subtract=bg_subtract,
                                      force_ceiling_pn=force_ceiling)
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
                        ('Actinin',  actin, 'cyan'),
                        ('Clover',   self.state.clover.astype(np.float32), 'green')]:
                    _ensure_image_layer(
                        self.viewer, name, data,
                        colormap=cmap, blending='additive', visible=True)

                if nuclei is not None:
                    _ensure_image_layer(
                        self.viewer, 'Nuclei', nuclei,
                        colormap='blue', blending='additive', visible=True)

                # FRET results. Explicit contrast limits: the force map now
                # carries NaN for unmeasurable pixels, which breaks napari's
                # auto-range.
                force_2d = result['force'].astype(np.float32)
                _ensure_image_layer(
                    self.viewer, 'Force', force_2d,
                    colormap='magma', blending='additive', visible=True,
                    contrast_limits=_force_contrast_limits(force_2d))

                # Annotation + prediction layers
                _, _, H, W = stack.shape
                saved_ann = self.classifier.get_annotations(
                    new_key, expected_shape=(H, W))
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
        bg_subtract       = self.fret_tab.bg_sub_cb.isChecked()
        force_ceiling     = self.fret_tab.get_force_ceiling_pn()

        self.review_next_btn.setEnabled(False)
        self.review_prev_btn.setEnabled(False)

        @thread_worker
        def _do_review_load():
            stack  = read_stack(filepath, channel_map)
            result = project_channels(stack, fret_params, lut_eff, lut_force,
                                      actin_filter=actin_filter,
                                      filter_params=filter_params,
                                      apply_post_correction=post_correction,
                                      collagen_suppress=collagen_suppress,
                                      channel_map=channel_map,
                                      z_sharpness_trim=z_sharpness_trim,
                                      background_subtract=bg_subtract,
                                      force_ceiling_pn=force_ceiling)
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
                    ('Clover',   result['clover'],  'green'),
                    ('Force',    result['force'],   'magma')]:
                _ensure_image_layer(
                    viewer, lname, ldata.astype(np.float32),
                    colormap=cmap, blending='additive', visible=True)

            if nuclei_2d is not None:
                _ensure_image_layer(
                    viewer, 'Nuclei', nuclei_2d,
                    colormap='blue', blending='additive', visible=True)

            # Restore or create annotation + prediction layers
            saved_ann = classifier.get_annotations(new_key,
                                                   expected_shape=(H, W))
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
                pixel_size_um=classifier.pixel_size_um,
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

        # The loaded model is the authority on what pixel size it was
        # trained at — sync the FRET tab display (and area/radius defaults)
        # to match, rather than leaving them at whatever was shown before.
        self.fret_tab.pixel_size_spin.setValue(self.classifier.pixel_size_um)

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
