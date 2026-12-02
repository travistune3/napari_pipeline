# -*- coding: utf-8 -*-
"""FRET tab: correction coefficients, channel map, pixel size, force ceiling."""

import json

from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QSpinBox, QDoubleSpinBox, QCheckBox, QGroupBox, QFormLayout,
)

from napari_pipeline.pixel_classifier import DEFAULT_PIXEL_SIZE_UM

from .constants import DEFAULT_FORCE_CEILING_PN, PARAMS_PATH


class FretTab(QWidget):
    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self._params_path = PARAMS_PATH
        self._get_extra_params_fn = None
        self._apply_extra_params_fn = None
        self._on_pixel_size_changed_fn = None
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
        self.bg_sub_cb.setToolTip(
            "Mode-based subtraction of the camera offset, per z-slice, on "
            "every channel: the three FRET channels before correction, and "
            "collagen / actinin / nuclei before projection. Harmless on data "
            "that is already offset-corrected (the mode is then ~0). Changing "
            "it changes the classifier's inputs, so retrain afterwards.")
        fret_layout.addRow("background_subtract:", self.bg_sub_cb)

        self.force_ceiling_spin = QDoubleSpinBox()
        self.force_ceiling_spin.setDecimals(2)
        self.force_ceiling_spin.setRange(0.0, 100.0)
        self.force_ceiling_spin.setSingleStep(0.5)
        self.force_ceiling_spin.setValue(DEFAULT_FORCE_CEILING_PN)
        self.force_ceiling_spin.setToolTip(
            "Maximum force reported per pixel, in pN. Pixels above it are "
            "reported as unmeasurable (NaN), not capped. Without a ceiling "
            "the FRET-force LUT reads efficiencies near zero as tens of pN "
            "(E=0.05 → 12.9 pN, E=0 → 64.1 pN). The default is the top of "
            "the published vinculin load range for this sensor (1–6 pN); it "
            "is a choice, not a limit of the LUT. Censored pixels are the "
            "highest-force ones, so a lower ceiling biases mean force down "
            "— check Adhesion Force Coverage. 0 disables the ceiling.")
        fret_layout.addRow("Max reportable force (pN):", self.force_ceiling_spin)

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

        self.pixel_size_spin = QDoubleSpinBox()
        self.pixel_size_spin.setDecimals(4)
        self.pixel_size_spin.setRange(0.001, 100.0)
        self.pixel_size_spin.setSingleStep(0.01)
        self.pixel_size_spin.setValue(DEFAULT_PIXEL_SIZE_UM)
        self.pixel_size_spin.setToolTip(
            "Isotropic pixel size in um/px. Read this off your TIFF/ND2 "
            "metadata (e.g. XResolution tag, or the ND2 calibration) — "
            "not auto-detected. Drives the physical feature scales the "
            "classifier trains on, and rescales the Min cell/adhesion "
            "area and Cell closing radius defaults in the Pixel Classifier "
            "section below so the same real-world size is used regardless "
            "of camera/magnification.")
        self._last_pixel_size_um = self.pixel_size_spin.value()
        self.pixel_size_spin.valueChanged.connect(self._on_pixel_size_spin_changed)
        ch_layout.addRow("Pixel size (um/px):", self.pixel_size_spin)

        layout.addWidget(ch_group)
        layout.addStretch()

    def _on_pixel_size_spin_changed(self, new_value):
        old_value = self._last_pixel_size_um
        self._last_pixel_size_um = new_value
        if self._on_pixel_size_changed_fn is not None:
            self._on_pixel_size_changed_fn(old_value, new_value)

    def get_pixel_size_um(self):
        return self.pixel_size_spin.value()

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

    def get_force_ceiling_pn(self):
        return self.force_ceiling_spin.value()

    def _save_params(self):
        params = self._get_fret_params()
        params['background_subtract'] = self.bg_sub_cb.isChecked()
        params['force_ceiling_pn'] = self.force_ceiling_spin.value()
        params['channels'] = self.get_channel_map()
        params['z_sharpness_trim'] = self.z_sharpness_trim_cb.isChecked()
        params['pixel_size_um'] = self.pixel_size_spin.value()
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
        self.force_ceiling_spin.setValue(
            params.get('force_ceiling_pn', DEFAULT_FORCE_CEILING_PN))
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
        self.pixel_size_spin.setValue(params.get('pixel_size_um', DEFAULT_PIXEL_SIZE_UM))
        if self._apply_extra_params_fn is not None:
            self._apply_extra_params_fn(params)
        self.viewer.status = "Parameters loaded"

    def set_project_dir(self, path):
        self._params_path = path / 'params.json'
