# -*- coding: utf-8 -*-
"""Batch tab: run the full pipeline over every selected raw file."""

import json
from pathlib import Path

import napari
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox,
    QGroupBox, QFormLayout, QListWidget, QListWidgetItem, QProgressBar,
    QFileDialog, QLineEdit,
)

from napari_pipeline.batch import (
    scan_raw_data, run_batch, default_worker_count,
)

from .constants import DEFAULT_OUTPUT_DIR, LUT_PATH, RAW_DIR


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

    def _mouse_id_regex(self):
        """Project-level override for mouse-ID parsing, from params.json."""
        try:
            with open(self._raw_dir.parent / 'params.json') as f:
                return json.load(f).get('mouse_id_regex')
        except (OSError, ValueError, json.JSONDecodeError):
            return None

    def _refresh_files(self):
        self.file_list.clear()
        self._file_data = (
            scan_raw_data(self._raw_dir, mouse_id_regex=self._mouse_id_regex())
            if self._raw_dir.exists() else [])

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
            'force_ceiling_pn':   st.fret_tab.get_force_ceiling_pn(),
            'channel_map':        st.fret_tab.get_channel_map(),
            'z_sharpness_trim':   st.fret_tab.z_sharpness_trim_cb.isChecked(),
            'pixel_size_um':      st.fret_tab.get_pixel_size_um(),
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
            # `yield from` so run_batch's return value — including its
            # per-file error list — reaches _on_done. A plain `for` loop
            # discards it, and a run where most files failed then reports
            # "complete".
            return (yield from run_batch(
                selected, params, output_dir,
                lut_eff, lut_force,
                max_workers=max_workers, lut_path=LUT_PATH))

        worker = _do_batch()

        def _on_yield(progress):
            completed, _total = progress
            self.progress_bar.setValue(completed)

        def _on_done(result):
            self.run_batch_btn.setEnabled(True)
            self.run_batch_btn.setText("Run Batch")
            errors = (result or {}).get('errors', [])
            n_ok = len(selected) - len(errors)
            if errors:
                msg = (f"Batch finished with {len(errors)} failure(s): "
                       f"{n_ok}/{len(selected)} file(s) processed. "
                       f"First: {errors[0]}")
                self.viewer.status = msg
                napari.utils.notifications.show_warning(msg)
            else:
                self.viewer.status = (
                    f"Batch processing complete — {n_ok} file(s)")
                napari.utils.notifications.show_info(
                    f"Batch processing complete! ({n_ok} files)")
            if self.review_tab is not None:
                self.review_tab._refresh_file_combo(reload=True)

        def _on_error(exc):
            self.run_batch_btn.setEnabled(True)
            self.run_batch_btn.setText("Run Batch")
            print(f"[Pipeline] Batch error: {exc}")
            self.viewer.status = f"Batch error: {exc}"

        worker.yielded.connect(_on_yield)
        worker.returned.connect(_on_done)
        worker.errored.connect(_on_error)
        worker.start()
