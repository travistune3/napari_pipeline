# -*- coding: utf-8 -*-
"""Sarcomere tab: look at z-line detection and myofibril tracing on a batch output.

Exploratory, and deliberately read-only — it writes no file and changes no
pipeline state. It reads a ``*_segmented.tiff`` the way the Review tab does,
so the actinin projection (channel 3) and the cell labels (channel 4) come
straight off disk with no re-projection.

The controls are the parameters that AUDIT §19's sweeps moved, so the findings
can be seen rather than read:

  * **Channel** — actinin against collagen is §19.9's negative control.
  * **Threshold** — §19.5 sweep A: the z-line count moves several-fold and the
    sarcomere length does not.
  * **Chain gate** — §19.5 sweep C: the chain's sarcomere length follows the
    midpoint of this gate, which is why it is not a measurement of length.
  * **Fibril direction** — §20.4/§20.5: 85% of the z-lines here are round, so
    Cao's orientation rules cannot fire and the links land at chance without
    this. Turning it off is what the tracer used to do.
  * **Patch maps** — §19.2/§19.3: where a period is actually detectable, which
    is not where the field looks most organised.
"""

from pathlib import Path

import numpy as np
import tifffile
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QCheckBox, QGroupBox, QFormLayout, QSlider, QDoubleSpinBox, QFileDialog,
)

from napari_pipeline import sarcomere as sarc

from .constants import DEFAULT_OUTPUT_DIR, PROJECT_DIR
from .stats import _read_manifest

_PREFIX = '[Sarcomere]'


def _n(stage, name):
    """A layer name carrying its pipeline stage.

    The ``[Sn]`` prefix is not decoration: napari's layer list sorts by name,
    so it puts the layers in pipeline order there as well as in the stage
    selector. Anything that reads a layer name apart should go through the
    module constants below rather than parsing this back out.
    """
    return f'{_PREFIX} [S{stage}] {name}'


L_RAW = _n(0, 'Raw')
L_RESPONSE = _n(1, 'Response')
L_MASK = _n(2, 'Mask')
L_OPENED = _n(2, 'Opened')
L_LABELS = _n(3, 'Labels (split)')
L_OBJECTS = _n(4, 'Objects')
L_ORIENT = _n(4, 'Orientation')
L_LINKS = _n(5, 'Links')
L_CHAINS = _n(6, 'Chains')
L_LAMBDA = _n(7, 'Patch lambda')
L_PROM = _n(7, 'Patch prominence')

#: `trace`'s refusal reasons, each drawn as its own Shapes layer so that
#: napari's own layer checkboxes become the filter -- tick "Rejected:
#: reciprocal" alone and you are looking at exactly what that test throws
#: away. Ordered by how often they fire on CM actinin, commonest first.
#: 'cycle' and 'contended' are rare there but are kept so the accounting is
#: complete rather than merely mostly complete.
_RULES = ('bend', 'reciprocal', 'degree', 'direction', 'orientation',
          'perpendicular', 'cycle', 'contended')
_RULE_COLORS = {
    'bend': (1.00, 0.55, 0.00, 1.0),
    'reciprocal': (1.00, 0.20, 0.20, 1.0),
    'degree': (0.75, 0.40, 1.00, 1.0),
    'direction': (0.30, 0.60, 1.00, 1.0),
    'orientation': (1.00, 0.30, 0.85, 1.0),
    'perpendicular': (0.95, 0.90, 0.30, 1.0),
    'cycle': (0.60, 0.60, 0.60, 1.0),
    'contended': (0.20, 0.85, 0.70, 1.0),
}
L_REJECT = {r: _n(5, f'Rejected: {r}') for r in _RULES}

#: Every layer this tab owns, in pipeline order. `_drop_layers` walks it, so a
#: new layer that is not in here leaks when the tab is hidden.
_LAYERS = ((L_RAW, L_RESPONSE, L_MASK, L_OPENED, L_LABELS, L_OBJECTS,
            L_ORIENT, L_LINKS)
           + tuple(L_REJECT[r] for r in _RULES)
           + (L_CHAINS, L_LAMBDA, L_PROM))

#: Built only when the patch-map checkbox is on, and removed when it goes off.
_PATCH_LAYERS = (L_LAMBDA, L_PROM)

#: The stage selector: what each step of the pipeline shows *over the raw
#: image*, which stays visible throughout so there is always something to
#: judge the overlay against. Picking a stage hides every layer not listed for
#: it, which is the whole point -- twenty layers in the napari layer list is
#: unusable however the Qt side is arranged, so one control owns visibility
#: and the layer list becomes the escape hatch rather than the interface.
#:
#: Everything here is in image coordinates. The stage-1 filter kernel is a
#: *frequency*-domain picture and would be spatially meaningless overlaid on
#: the sample, so it belongs on the Diagnostics tab as a plot, not here.
_STAGES = (
    ('0 Raw', ()),
    ('1 Response', (L_RESPONSE,)),
    ('2 Mask', (L_MASK, L_OPENED)),
    ('3 Labels', (L_LABELS,)),
    ('4 Objects', (L_OBJECTS, L_ORIENT)),
    ('5 Links', (L_LINKS,) + tuple(L_REJECT[r] for r in _RULES)),
    ('6 Chains', (L_CHAINS,)),
)

#: Patch maps are a diagnostic rather than a pipeline stage, so they are not
#: owned by the stage selector -- they stay on top of whatever stage is
#: showing, and the checkbox that builds them is what turns them off.
_STAGE_FREE = _PATCH_LAYERS

# 7-channel output indices (assemble_output in segmentation.py)
_CH = {'Actinin (positive)': 3, 'Collagen (negative control)': 0}


#: Stage-1 filter choices: label -> (`sarcomere.stage1` kind, its threshold).
#: The threshold belongs to the filter, not to the module: 0.113 is
#: meaningless for a Hessian response and 0.0897 is meaningless for the
#: annulus. Neither is an optimum -- see the constants in `sarcomere.py`.
_FILTERS = {
    'Annulus — Cao FFT band': ('annulus', sarc.DEFAULT_THRESHOLD),
    'Ridge — Hessian (§20.12)': ('ridge', sarc.RIDGE_DEFAULT_THRESHOLD),
    'Hybrid — ridge × annulus': ('hybrid', sarc.RIDGE_DEFAULT_THRESHOLD),
}

#: Collagen bleed-through handling, applied to the channel *before* stage 1.
#: The functions are `projection`'s, already used by the Segmentation tab.
_SUPPRESS = {
    'None': None,
    '2-D alpha subtraction': 'post',
    'Collagen-guided suppression': 'guided',
}

#: Slider resolution for the threshold. The slider is log-spaced because the
#: interesting range spans two decades between the annulus and the ridge, and
#: a linear slider would spend most of its travel where nothing happens.
_THRESH_STEPS = 400
_THRESH_LO, _THRESH_HI = 0.0005, 0.5


def pairs_kept(res):
    """The links the tracer made, as index pairs."""
    return [(a, b) for c in res['chains'] for a, b in zip(c[:-1], c[1:])]


class SarcomereTab(QWidget):
    """Z-line / myofibril viewer over a segmented batch output."""

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self._output_dir = DEFAULT_OUTPUT_DIR
        self._project_dir = PROJECT_DIR
        self._stack = None
        self._records = []
        self._n_images = 0
        self._idx = 0
        self._pixel_size_um = 0.18
        self._busy = False
        # Workers are held so they cannot be garbage-collected mid-flight;
        # a collected worker takes its signals object with it and the
        # completion callback then raises from inside the Qt thread. A set,
        # not a single slot: picking a second file before the first has
        # loaded used to overwrite the slot and drop the running worker.
        self._workers = set()
        # Loads and detections both outlive the click that started them, so
        # each carries the token it was started under and a result from a
        # superseded one is dropped rather than drawn over the current file.
        self._token = 0
        # A detection can outlive the tab being visible; the result is held
        # rather than drawn over whatever tab the user switched to.
        self._visible = False
        self._pending = None
        # Which pipeline stage the viewer is showing. Owns layer visibility --
        # see `_STAGES`. Defaults to the last stage so a first run looks like
        # the tab always did.
        self._stage = len(_STAGES) - 1
        self._stage_btns = []
        # The last payload drawn, so a display-only option can redraw without
        # paying for a detection again.
        self._last = None
        self._build_ui()
        self._refresh_files()

    # ---------------------------------------------------------------- UI ---
    def _build_ui(self):
        layout = QVBoxLayout(self)

        note = QLabel(
            "Exploratory — reads the batch output, writes nothing. "
            "See AUDIT §18–§20.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #b0b0b0; font-style: italic;")
        layout.addWidget(note)

        src = QGroupBox("Segmented file")
        sv = QVBoxLayout(src)
        row = QHBoxLayout()
        self.dir_label = QLabel(str(self._output_dir))
        self.dir_label.setWordWrap(True)
        row.addWidget(self.dir_label, 1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._on_browse)
        row.addWidget(browse)
        sv.addLayout(row)

        frow = QHBoxLayout()
        self.file_combo = QComboBox()
        self.file_combo.currentIndexChanged.connect(self._on_file_changed)
        frow.addWidget(self.file_combo, 1)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self._refresh_files)
        frow.addWidget(refresh)
        sv.addLayout(frow)

        nrow = QHBoxLayout()
        self.prev_btn = QPushButton("< Prev")
        self.prev_btn.clicked.connect(lambda: self._goto(self._idx - 1))
        self.next_btn = QPushButton("Next >")
        self.next_btn.clicked.connect(lambda: self._goto(self._idx + 1))
        self.nav_slider = QSlider(Qt.Horizontal)
        self.nav_slider.valueChanged.connect(self._goto)
        nrow.addWidget(self.prev_btn)
        nrow.addWidget(self.nav_slider, 1)
        nrow.addWidget(self.next_btn)
        sv.addLayout(nrow)

        self.image_label = QLabel("No file loaded")
        self.image_label.setWordWrap(True)
        sv.addWidget(self.image_label)
        layout.addWidget(src)

        # The stage selector. One click per pipeline step, showing that step
        # over the raw image and hiding everything else -- see `_STAGES`.
        stage_box = QGroupBox("Stage")
        sl = QVBoxLayout(stage_box)
        srow = QHBoxLayout()
        srow.setSpacing(2)
        for i, (label, _) in enumerate(_STAGES):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setChecked(i == self._stage)
            b.clicked.connect(lambda _=False, k=i: self._set_stage(k))
            srow.addWidget(b)
            self._stage_btns.append(b)
        sl.addLayout(srow)
        hint = QLabel(
            "The raw image stays under every stage. Patch maps are a "
            "diagnostic and sit outside this selector.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9a9a9a; font-size: 10px;")
        sl.addWidget(hint)
        layout.addWidget(stage_box)

        ctl = QGroupBox("Detection")
        form = QFormLayout(ctl)

        self.channel_combo = QComboBox()
        self.channel_combo.addItems(list(_CH))
        form.addRow("Channel (§19.9)", self.channel_combo)

        self.px_spin = QDoubleSpinBox()
        self.px_spin.setDecimals(4)
        self.px_spin.setRange(0.01, 2.0)
        self.px_spin.setSingleStep(0.005)
        self.px_spin.setValue(self._pixel_size_um)
        form.addRow("Pixel size (µm)", self.px_spin)

        self.filter_combo = QComboBox()
        self.filter_combo.addItems(list(_FILTERS))
        self.filter_combo.currentTextChanged.connect(self._on_filter_changed)
        self.filter_combo.setToolTip(
            "Annulus — Cao's isotropic FFT band. Passes the sarcomere spacing "
            "in every direction, which is why 85% of z-lines come out round "
            "(§20.12).\n"
            "Ridge — Hessian filter tuned to the z-disk thickness. Keeps "
            "elongation and gives every pixel an orientation, but has no "
            "periodicity gate.\n"
            "Hybrid — ridge gated by the annulus: a pixel must be both "
            "ridge-like and carry the sarcomere spatial frequency.")
        form.addRow("Stage 1 filter (§20.12)", self.filter_combo)

        srow = QHBoxLayout()
        self.sigma_lo = self._spin(0.05, 1.00, sarc.RIDGE_SIGMAS_UM[0])
        self.sigma_hi = self._spin(0.05, 1.00, sarc.RIDGE_SIGMAS_UM[-1])
        for s in (self.sigma_lo, self.sigma_hi):
            s.setDecimals(3)
            s.setSingleStep(0.02)
        srow.addWidget(self.sigma_lo); srow.addWidget(QLabel("–"))
        srow.addWidget(self.sigma_hi)
        self.sigma_row = self._wrap(srow)
        self.sigma_row.setToolTip(
            "Ridge scales in µm, set by the z-disk THICKNESS (~3.5 px = "
            "0.63 µm), not its length. Defaults are 1.0 and 2.0 px.")
        form.addRow("Ridge σ µm", self.sigma_row)

        # Threshold: a slider to sweep with and a spin box to read and type
        # into, kept in step. The slider is the one that makes a *plateau*
        # visible -- if the picture changes violently as it moves, the value
        # is not an operating point whatever a single frame looks like.
        trow = QHBoxLayout()
        self.thresh_spin = QDoubleSpinBox()
        self.thresh_spin.setDecimals(4)
        self.thresh_spin.setRange(0.0005, 0.5000)
        self.thresh_spin.setSingleStep(0.005)
        self.thresh_spin.setValue(sarc.DEFAULT_THRESHOLD)
        self.thresh_slider = QSlider(Qt.Horizontal)
        self.thresh_slider.setRange(1, _THRESH_STEPS)
        self.thresh_slider.setValue(self._thresh_to_slider(sarc.DEFAULT_THRESHOLD))
        self.thresh_slider.valueChanged.connect(self._on_thresh_slider)
        self.thresh_spin.valueChanged.connect(self._on_thresh_spin)
        trow.addWidget(self.thresh_slider, 1)
        trow.addWidget(self.thresh_spin)
        form.addRow("Threshold (§19.5 A)", self._wrap(trow))

        self.live_check = QCheckBox("Re-detect as the slider moves")
        self.live_check.setToolTip(
            "A detection is about 2 s, so this is usable but not instant. "
            "Off, move the slider and press Detect.")
        form.addRow(self.live_check)

        self.suppress_combo = QComboBox()
        self.suppress_combo.addItems(list(_SUPPRESS))
        self.suppress_combo.setToolTip(
            "Collagen bleed-through into actinin is real here — ρ = 0.21–0.63 "
            "in-cell, residual alpha 0.16–0.28 after the per-slice correction "
            "in projection.py. But the annulus already discards it as "
            "low-frequency, so expect no change there; it should matter for "
            "the ridge, which is not band-limited.")
        form.addRow("Collagen suppression", self.suppress_combo)

        brow = QHBoxLayout()
        self.band_lo = self._spin(0.8, 1.8, 1.2)
        self.band_hi = self._spin(1.9, 3.5, 2.6)
        brow.addWidget(self.band_lo); brow.addWidget(QLabel("–")); brow.addWidget(self.band_hi)
        form.addRow("Band µm (§19.5 B)", self._wrap(brow))

        grow = QHBoxLayout()
        self.gate_lo = self._spin(0.8, 1.8, 1.2)
        self.gate_hi = self._spin(1.9, 3.5, 2.6)
        grow.addWidget(self.gate_lo); grow.addWidget(QLabel("–")); grow.addWidget(self.gate_hi)
        form.addRow("Chain gate µm (§19.5 C)", self._wrap(grow))

        self.split_check = QCheckBox("Split merged z-disks (§20.9)")
        self.split_check.setChecked(True)
        self.split_check.setToolTip(
            "Watershed blobs that hold more than one z-disk, on the raw "
            "channel. The bandpass has one peak per blob by construction, so "
            "splitting on it does nothing.")
        form.addRow(self.split_check)

        self.recip_check = QCheckBox("Reciprocal support (§20.9)")
        self.recip_check.setChecked(True)
        self.recip_check.setToolTip(
            "Keep a link only if both ends show a fibril axis through them — "
            "their own orientation, the chain they are in, or another z-disk "
            "collinear on the far side. Off, an isolated pair a sarcomere "
            "apart counts as a myofibril.")
        form.addRow(self.recip_check)

        self.dir_check = QCheckBox(
            "Constrain links to the spectral fibril direction")
        self.dir_check.setChecked(True)
        self.dir_check.setToolTip(
            "85% of the z-lines here are round, so Cao's orientation rules "
            "cannot fire. Off, the tracer connects nearest neighbours in "
            "whatever direction they happen to lie.")
        form.addRow(self.dir_check)

        self.reject_check = QCheckBox("Record rejected links (§20.11)")
        self.reject_check.setChecked(True)
        self.reject_check.setToolTip(
            "Draw the candidate links a rule threw away, one layer per rule, "
            "so the layer-list checkboxes filter them. `trace` evaluates only "
            "~2500 candidate pairs on a 1024² image, so this is free.")
        form.addRow(self.reject_check)

        self.ends_only_check = QCheckBox("  … only at chain ends")
        self.ends_only_check.setToolTip(
            "§20.11 asked what lies beyond a chain *end*, which is a narrower "
            "question than what the tracer refused anywhere. Off, every "
            "refused pair is drawn.")
        self.ends_only_check.toggled.connect(self._redraw_pending)
        form.addRow(self.ends_only_check)

        self.patch_check = QCheckBox("Patch period maps (§19.2, slow)")
        form.addRow(self.patch_check)

        self.run_btn = QPushButton("Detect")
        self.run_btn.clicked.connect(self._run)
        form.addRow(self.run_btn)
        layout.addWidget(ctl)

        # `currentTextChanged` does not fire for the selection a combo starts
        # with, so the σ row would sit enabled under the annulus, which has no
        # σ. Apply the handler once for the initial filter.
        self._on_filter_changed(self.filter_combo.currentText())

        self.result_label = QLabel("—")
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.result_label.setStyleSheet("font-family: monospace;")
        layout.addWidget(self.result_label)
        layout.addStretch(1)

    # ---------------------------------------------------- threshold control -
    @staticmethod
    def _thresh_to_slider(v):
        """Threshold -> slider position, log-spaced."""
        v = float(np.clip(v, _THRESH_LO, _THRESH_HI))
        f = (np.log(v) - np.log(_THRESH_LO)) / (np.log(_THRESH_HI) - np.log(_THRESH_LO))
        return int(round(1 + f * (_THRESH_STEPS - 1)))

    @staticmethod
    def _slider_to_thresh(i):
        f = (int(i) - 1) / (_THRESH_STEPS - 1)
        return float(np.exp(np.log(_THRESH_LO)
                            + f * (np.log(_THRESH_HI) - np.log(_THRESH_LO))))

    def _on_thresh_slider(self, i):
        """Slider moved: mirror it into the spin box without echoing back."""
        self.thresh_spin.blockSignals(True)
        self.thresh_spin.setValue(self._slider_to_thresh(i))
        self.thresh_spin.blockSignals(False)
        if self.live_check.isChecked():
            self._run()

    def _on_thresh_spin(self, v):
        self.thresh_slider.blockSignals(True)
        self.thresh_slider.setValue(self._thresh_to_slider(v))
        self.thresh_slider.blockSignals(False)

    def _on_filter_changed(self, label):
        """Move the threshold to the one that belongs to the chosen filter.

        A threshold belongs to a statistic, not to a module -- leaving 0.113 in
        place after switching to a Hessian response would silently produce a
        mask from a number calibrated for something else, which is how
        `fibril_direction` shipped gated at `PROM_MIN` (§20.8).
        """
        kind, thr = _FILTERS[label]
        self.thresh_spin.setValue(thr)          # syncs the slider via signal
        self.sigma_row.setEnabled(kind in ('ridge', 'hybrid'))

    @staticmethod
    def _spin(lo, hi, val):
        s = QDoubleSpinBox()
        s.setDecimals(2); s.setRange(lo, hi); s.setSingleStep(0.05); s.setValue(val)
        return s

    @staticmethod
    def _wrap(inner):
        w = QWidget(); w.setLayout(inner); return w

    # ------------------------------------------------------------ loading ---
    def set_project_dir(self, path):
        self._project_dir = Path(path)
        self._output_dir = Path(path) / 'output'
        self.dir_label.setText(str(self._output_dir))
        self._read_pixel_size()
        self._refresh_files()

    def _read_pixel_size(self):
        """Take the project's pixel size, so the micron constants scale."""
        import json
        p = self._project_dir / 'params.json'
        try:
            v = float(json.loads(p.read_text()).get('pixel_size_um', 0) or 0)
            if v > 0:
                self._pixel_size_um = v
                self.px_spin.setValue(v)
        except Exception:
            pass

    def _on_browse(self):
        d = QFileDialog.getExistingDirectory(
            self, "Select output directory", str(self._output_dir))
        if d:
            self._output_dir = Path(d)
            self.dir_label.setText(str(self._output_dir))
            self._refresh_files()

    def _refresh_files(self):
        self.file_combo.blockSignals(True)
        self.file_combo.clear()
        files = sorted(self._output_dir.glob('*_segmented.tiff')) \
            if self._output_dir.exists() else []
        self.file_combo.addItems([f.name for f in files])
        self._files = files
        self.file_combo.blockSignals(False)
        self._stack = None
        if files:
            self._on_file_changed(0)
        else:
            self.image_label.setText(f"No *_segmented.tiff in {self._output_dir}")

    def _on_file_changed(self, index):
        if not getattr(self, '_files', None) or index < 0 or index >= len(self._files):
            return
        path = self._files[index]
        self._pending = None
        self._token += 1
        token = self._token
        self.image_label.setText(f"Loading {path.name} …")

        @thread_worker
        def _load():
            return tifffile.memmap(str(path), mode='r')

        w = _load()
        self._workers.add(w)
        w.finished.connect(lambda: self._workers.discard(w))

        def _done(stack):
            if token != self._token:            # a later file won the race
                return
            arr = np.asarray(stack[0]) if stack.ndim == 4 else np.asarray(stack)
            if arr.ndim != 3 or arr.shape[-1] != 7:
                self.image_label.setText(
                    f"Unexpected shape {stack.shape} — expected (N, H, W, 7)")
                self._stack = None
                return
            self._stack = stack if stack.ndim == 4 else stack[np.newaxis]
            self._n_images = self._stack.shape[0]
            self._records = _read_manifest(path, self._n_images)
            self.nav_slider.blockSignals(True)
            self.nav_slider.setMaximum(max(0, self._n_images - 1))
            self.nav_slider.setValue(0)
            self.nav_slider.blockSignals(False)
            self.nav_slider.setEnabled(self._n_images > 1)
            self._idx = 0
            self._describe()

        w.returned.connect(_done)
        w.start()

    def _goto(self, idx):
        if self._stack is None:
            return
        self._idx = int(np.clip(idx, 0, self._n_images - 1))
        if self.nav_slider.value() != self._idx:
            self.nav_slider.blockSignals(True)
            self.nav_slider.setValue(self._idx)
            self.nav_slider.blockSignals(False)
        self._describe()

    def _describe(self):
        rec = self._records[self._idx] if self._idx < len(self._records) else {}
        self.image_label.setText(
            f"[{self._idx + 1}/{self._n_images}] {rec.get('filename', '?')}   "
            f"mouse {rec.get('mouse_id', '?')}")

    # ------------------------------------------------------------ compute ---
    def _run(self):
        if self._stack is None or self._busy:
            return
        self._pending = None
        plane = np.asarray(self._stack[self._idx])
        ch = _CH[self.channel_combo.currentText()]
        img = plane[:, :, ch].astype(np.float32)
        mask = plane[:, :, 4] > 0
        img, self._sup_note = self._suppress(
            img, plane[:, :, 0].astype(np.float32), is_collagen=(ch == 0))
        px = float(self.px_spin.value())
        kind = _FILTERS[self.filter_combo.currentText()][0]
        lo, hi = float(self.sigma_lo.value()), float(self.sigma_hi.value())
        params = dict(
            px_um=px, kind=kind,
            sigmas_um=(lo, (lo + hi) / 2.0, hi),
            sl_lo=float(self.band_lo.value()), sl_hi=float(self.band_hi.value()),
            thresh_abs=float(self.thresh_spin.value()),
            d_lo_um=float(self.gate_lo.value()), d_hi_um=float(self.gate_hi.value()),
            sl_um=sarc.DEFAULT_SL_UM,
            use_direction=self.dir_check.isChecked(),
            split=self.split_check.isChecked(),
            record_rejections=self.reject_check.isChecked(),
            reciprocal=self.recip_check.isChecked())
        want_patches = self.patch_check.isChecked()
        token = self._token

        self._busy = True
        self.run_btn.setEnabled(False)
        self.run_btn.setText("Detecting …")

        @thread_worker
        def _work():
            res = sarc.detect(img, mask, **params)
            maps = sarc.patch_maps(img, mask, px) if want_patches else None
            return res, maps

        w = _work()
        self._workers.add(w)
        w.finished.connect(lambda: self._workers.discard(w))

        def _done(payload):
            res, maps = payload
            try:
                if token != self._token:        # the file changed under us
                    return
                if self._visible:
                    self._show(img, mask, res, maps, px, params)
                else:
                    self._pending = (img, mask, res, maps, px, params)
                    self.result_label.setText(
                        self._summary(res, maps, mask, params))
            finally:
                self._busy = False
                self.run_btn.setEnabled(True)
                self.run_btn.setText("Detect")

        def _failed(exc):
            self.result_label.setText(f"Detection failed: {exc}")
            self._busy = False
            self.run_btn.setEnabled(True)
            self.run_btn.setText("Detect")

        w.returned.connect(_done)
        w.errored.connect(_failed)
        w.start()

    # --------------------------------------------------------------- draw ---
    def _drop_layers(self, only=None):
        """Remove this tab's layers -- all of them, or just ``only``.

        Removal is for leaving the tab and for turning the patch maps off.
        Stepping between stages must go through `_apply_stage` instead: that
        sets `visible`, which does not tear a visual down.
        """
        for n in (_LAYERS if only is None else only):
            if n in self.viewer.layers:
                self.viewer.layers.remove(n)

    def _image(self, name, data, contrast_limits, **create_only):
        """Update an image layer in place, creating it only if absent.

        Re-running a detection used to remove every layer and add it back,
        which tears the whole scenegraph down and rebuilds it inside one
        callback. On Windows that surfaced as an access violation in
        glDrawArrays. Reusing the layer also keeps the visibility, opacity
        and camera the user set on the previous run; `contrast_limits` is
        derived from the data, so it is always refreshed.
        """
        if name in self.viewer.layers:
            lyr = self.viewer.layers[name]
            lyr.data = data
            lyr.contrast_limits = contrast_limits
            return lyr
        return self.viewer.add_image(data, name=name,
                                     contrast_limits=contrast_limits,
                                     **create_only)

    def _points(self, name, data, face_color, **create_only):
        """Update a points layer in place, creating it only if absent.

        Same reason as `_image`: removing a layer and adding it back inside
        one callback tears down and rebuilds that visual, which is what the
        glDrawArrays access violation was. `data` is set before `face_color`
        because changing the length resets the colours.
        """
        if name in self.viewer.layers:
            lyr = self.viewer.layers[name]
            lyr.data = data
            lyr.face_color = face_color
            return lyr
        return self.viewer.add_points(data, name=name, face_color=face_color,
                                      **create_only)

    @staticmethod
    def _face_colors(traced):
        """Cyan where a myofibril claimed the object, red where none did.

        RGBA rather than colour names so an empty run has a typed empty array;
        an empty object-dtype array makes napari warn and fall back to white.
        """
        traced = np.asarray(traced, bool)
        if traced.size == 0:
            return np.zeros((0, 4), np.float32)
        cyan = (0.0, 1.0, 1.0, 1.0)
        red = (1.0, 0.25, 0.25, 1.0)
        return np.array([cyan if t else red for t in traced], np.float32)

    @staticmethod
    def _edge_colors(color, n):
        """Normalise an edge colour to something a Shapes layer will take.

        A colour *name* is fine and an (N, 4) array of RGBA is fine, but a bare
        4-tuple is not: napari cannot tell one RGBA from four colour entries
        and raises "Should be the name of a color, an array of colors, or the
        name of a property". One colour for the whole layer is the natural way
        to write these call sites, so the widening happens here rather than at
        each of them.
        """
        if isinstance(color, str):
            return color
        arr = np.asarray(color, np.float32)
        if arr.ndim == 1:
            if not n:
                # An empty (0, 4) array makes napari warn that the colour
                # "contained illegal values" and fall back to black. The layer
                # holds no shapes so the colour is moot, but a rule that did
                # not fire on this image builds an empty layer on every
                # recompute and the GUI would warn every time.
                return 'white'
            return np.tile(arr, (n, 1))
        return arr

    def _paths(self, name, paths, edge_width, edge_color, **create_only):
        """Update a shapes layer of paths in place, creating it if absent.

        `Shapes.data` infers the shape type from the layer's existing shapes
        and falls back to 'polygon' when there are none, so the type is passed
        explicitly, one entry per path, rather than left to be inferred.
        """
        edge_color = self._edge_colors(edge_color, len(paths))
        if name in self.viewer.layers:
            lyr = self.viewer.layers[name]
            # A bare 'path' string breaks the setter when the shape count
            # grows, and the setter pads edge_width with 1 rather than the
            # layer's own width, so both are restated here.
            lyr.data = (paths, ['path'] * len(paths))
            if paths:
                lyr.edge_width = edge_width
                lyr.edge_color = edge_color
            return lyr
        return self.viewer.add_shapes(paths, shape_type='path', name=name,
                                      edge_width=edge_width,
                                      edge_color=edge_color, **create_only)

    def _labels(self, name, data, **create_only):
        """Update a labels layer in place, creating it only if absent.

        Same contract as `_image`; see there for why nothing is removed and
        re-added inside a callback.
        """
        if name in self.viewer.layers:
            self.viewer.layers[name].data = data
            return self.viewer.layers[name]
        return self.viewer.add_labels(data, name=name, **create_only)

    def _vectors(self, name, data, **create_only):
        """Update a vectors layer in place, creating it only if absent."""
        if name in self.viewer.layers:
            self.viewer.layers[name].data = data
            return self.viewer.layers[name]
        return self.viewer.add_vectors(data, name=name, **create_only)

    @staticmethod
    def _orient_vectors(objs, px_um):
        """Centred orientation bars for the objects that have an orientation.

        Only the non-round objects appear, which on this data is 15-25% of
        them (AUDIT §20.1) -- and seeing how few there are, directly, is the
        point of the layer. napari draws a vector *from* its origin, so each
        bar starts half a length back from the centroid to sit centred on it.
        """
        rows = [o for o in objs if not o['round'] and np.isfinite(o['ang'])]
        if not rows:
            return np.empty((0, 2, 2), np.float32)
        out = np.empty((len(rows), 2, 2), np.float32)
        for i, o in enumerate(rows):
            # `ang` is atan2(dy, dx) mod 180, measured from the column axis --
            # the same convention `trace` uses. Do not swap these.
            half = max(o['major'], 4.0) / 2.0
            dy = half * np.sin(np.radians(o['ang']))
            dx = half * np.cos(np.radians(o['ang']))
            out[i, 0] = (o['y'] - dy, o['x'] - dx)
            out[i, 1] = (2 * dy, 2 * dx)
        return out

    @staticmethod
    def _link_colors(pairs, bridges):
        """Amber for a bridged gap, cyan for a measured sarcomere.

        A bridge spans z-disks the detector missed, so it carries the chain's
        topology but is *not* a measured sarcomere and is excluded from
        `res['sarc']`. Colouring them apart keeps that distinction visible
        rather than buried in the summary text.
        """
        if not pairs:
            return np.zeros((0, 4), np.float32)
        bset = {(min(a, b), max(a, b)) for a, b in bridges}
        cyan = (0.0, 1.0, 1.0, 1.0)
        amber = (1.0, 0.7, 0.1, 1.0)
        return np.array([amber if (min(a, b), max(a, b)) in bset else cyan
                         for a, b in pairs], np.float32)

    def _suppress(self, img, collagen, is_collagen=False):
        """Remove collagen bleed-through from the channel before stage 1.

        Reuses `projection`'s own functions -- the same ones the Segmentation
        tab's two checkboxes drive -- rather than a second implementation.

        Measured on CM: bleed-through is real (in-cell rho 0.21-0.63, residual
        2-D alpha 0.16-0.28 after `project_actinin`'s per-slice correction) but
        subtracting it changes the *annulus* result by essentially nothing,
        because the annulus discards everything coarser than 2.6 um and
        bleed-through is a smooth low-frequency background. It should matter
        for the ridge, which is not band-limited. That is a prediction the
        control here exists to test.
        """
        mode = _SUPPRESS[self.suppress_combo.currentText()]
        if mode is None:
            return img, ''
        if is_collagen:
            # Subtracting collagen from collagen is not a control, it is zero.
            return img, '  (suppression skipped: channel IS collagen)'
        from napari_pipeline.projection import (
            estimate_alpha_2d, _collagen_guided_suppress)
        if mode == 'post':
            a = estimate_alpha_2d(collagen, img)
            return (np.clip(img - a * collagen, 0, None).astype(np.float32),
                    f'  (2-D alpha {a:.4f} subtracted)')
        return (_collagen_guided_suppress(collagen, img),
                '  (collagen-guided suppression)')

    @staticmethod
    @staticmethod
    def _chain_ends(chains):
        """The objects with a free end -- §20.11's population.

        "What lies beyond a chain end" is the question that measurement asked,
        and it is a different question from "what did the tracer refuse
        anywhere", so the narrowing is offered rather than assumed.
        """
        return {c[0] for c in chains} | {c[-1] for c in chains}

    def _ends_only(self):
        """Restrict the rejected links to chain ends? False before the UI exists.

        Read out of ``__dict__`` rather than with `getattr`: on a QWidget whose
        ``__init__`` has not run -- which is how the layer tests build the tab,
        to keep Qt and OpenGL out of them -- a missing attribute raises
        RuntimeError from the C++ side instead of returning the default.
        """
        cb = self.__dict__.get('ends_only_check')
        return bool(cb is not None and cb.isChecked())

    def _redraw_pending(self):
        """Redraw the current result after a display-only option changed."""
        if self._visible and self._last is not None:
            self._show(*self._last)

    def _show(self, img, mask, res, maps, px, params):
        self._last = (img, mask, res, maps, px, params)
        finite = img[np.isfinite(img)]
        lims = ([float(np.percentile(finite, 1)), float(np.percentile(finite, 99.5))]
                if finite.size else [0.0, 1.0])
        if lims[1] <= lims[0]:
            lims[1] = lims[0] + 1.0
        self._image(L_RAW, img, lims, colormap='gray')

        bp = res['bp']
        self._image(L_RESPONSE, bp,
                    [0.0, float(max(np.percentile(bp, 99.9), 1e-6))],
                    colormap='magma')

        # Stage 2 is two pictures, and the difference between them is the
        # 3x3-cross opening -- which is Cao's step 2 and quietly removes a
        # good fraction of the mask. Showing only the thresholded mask hid
        # that entirely.
        self._labels(L_MASK, res['zl'].astype(np.uint8), opacity=0.55)
        opened = res.get('opened')
        if opened is None:
            opened = res['zl']
        self._labels(L_OPENED, np.asarray(opened).astype(np.uint8) * 2,
                     opacity=0.55)

        labels = res.get('labels')
        self._labels(L_LABELS,
                     (np.zeros(res['zl'].shape, np.int32) if labels is None
                      else np.asarray(labels).astype(np.int32)), opacity=0.7)

        # Emptied rather than removed when a run finds nothing, so that no
        # visual is torn down and rebuilt inside this callback.
        objs = res['objs']
        P = (np.array([[o['y'], o['x']] for o in objs]) if objs
             else np.empty((0, 2), float))
        # Coloured by whether a myofibril claimed the object, not by `round`:
        # 85% are round, so that told you nothing, while the unclaimed ones are
        # the residue the reciprocal test could find no context for.
        traced = res.get('traced')
        if traced is None:
            traced = np.zeros(len(objs), bool)
        self._points(L_OBJECTS, P, self._face_colors(traced),
                     size=4, border_width=0)
        self._vectors(L_ORIENT, self._orient_vectors(objs, px),
                      edge_color='yellow', edge_width=0.6, length=1.0)

        chains = res['chains']
        pairs = [(a, b) for c in chains for a, b in zip(c[:-1], c[1:])]
        self._paths(L_LINKS, [P[[a, b]] for a, b in pairs], 1.0,
                    self._link_colors(pairs, res.get('bridges') or []))

        # One layer per refusal reason, so the layer-list checkboxes filter
        # them. Empty layers are kept rather than dropped -- a rule that fired
        # on the last image and not on this one should read as "none", and
        # removing a visual inside this callback is what `_paths` exists to
        # avoid.
        rejected = res.get('rejected')
        ends = self._chain_ends(chains) if self._ends_only() else None
        for rule in _RULES:
            rp = []
            if rejected and len(P):
                for (a, b), why in rejected.items():
                    if why != rule or a >= len(P) or b >= len(P):
                        continue
                    if ends is not None and a not in ends and b not in ends:
                        continue
                    rp.append(P[[a, b]])
            self._paths(L_REJECT[rule], rp, 0.7, _RULE_COLORS[rule],
                        opacity=0.75)
        self._paths(L_CHAINS, [P[np.array(c)] for c in chains if len(c) > 1],
                    1.5, 'lime', opacity=0.9)

        if maps is None:
            self._drop_layers(only=_PATCH_LAYERS)
        else:
            lam_map, prom_map = maps
            off = sarc.PATCH_PX / 2.0
            self._image(L_PROM, prom_map, [0, 20], colormap='viridis',
                        scale=(sarc.STRIDE_PX,) * 2, translate=(off, off),
                        opacity=0.6, visible=False)
            self._image(L_LAMBDA, lam_map, [1.2, 2.6], colormap='turbo',
                        scale=(sarc.STRIDE_PX,) * 2, translate=(off, off),
                        opacity=0.75)

        self._apply_stage()
        self.result_label.setText(self._summary(res, maps, mask, params))

    # -------------------------------------------------------------- stage ---
    def _apply_stage(self):
        """Show the selected stage over the raw image and hide the rest.

        Visibility is set rather than layers being added or removed, so
        stepping through the pipeline never touches the scenegraph -- the same
        reason `_image` and friends update in place.
        """
        wanted = set(_STAGES[self._stage][1])
        for name in _LAYERS:
            if name in _STAGE_FREE or name not in self.viewer.layers:
                continue
            self.viewer.layers[name].visible = (
                name == L_RAW or name in wanted)

    def _set_stage(self, idx):
        self._stage = int(np.clip(idx, 0, len(_STAGES) - 1))
        for i, btn in enumerate(self._stage_btns):
            btn.setChecked(i == self._stage)
        self._apply_stage()

    def _summary(self, res, maps, mask, params):
        objs, chains = res['objs'], res['chains']
        L = np.array([s[2] for s in res['sarc']], float)
        rnd = np.mean([o['round'] for o in objs]) if objs else float('nan')
        traced = res.get('traced')
        n_claimed = (int(np.count_nonzero(traced)) if traced is not None
                     else len({k for c in chains for k in c}))
        lens = np.array([len(c) for c in chains], float)
        mid = (params['d_lo_um'] + params['d_hi_um']) / 2.0
        lines = [x for x in [
            f"stage 1        : {res.get('kind', 'annulus')}"
            f"   thr {params.get('thresh_abs', float('nan')):.4f}"
            + self.__dict__.get('_sup_note', ''),
            "  (a threshold belongs to its filter; neither default is an "
            "optimum — compare filters at matched output, not at their own "
            "numbers)" if res.get('kind') else "",
            f"z-line objects : {len(objs)}   ({100 * rnd:.0f}% round)"
            if objs else "z-line objects : 0",
            f"claimed        : {100 * n_claimed / len(objs):.0f}% by a myofibril"
            f"   ({len(objs) - n_claimed} left over)"
            if objs else "claimed        : n/a",
            f"z-line area    : {100 * res['zl'].sum() / max(mask.sum(), 1):.2f}% of cell area",
            f"myofibrils     : {len(chains)}"
            + (f"   median {np.median(lens):.0f}, longest {lens.max():.0f} z-lines"
               if chains else ""),
            f"  of those z-lines, {100 * lens[lens >= 8].sum() / lens.sum():.0f}%"
            f" are in a chain of 8+" if chains else "",
            f"sarcomeres     : {L.size}"
            + (f"   (+{len(res['bridges'])} bridged gaps, not counted)"
               if res.get('bridges') else ""),
            f"chain SL       : {np.median(L):.3f} µm" if L.size else "chain SL       : n/a",
            f"gate midpoint  : {mid:.3f} µm   <- chain SL still follows this",
        ] if x]
        rejected = res.get('rejected')
        if rejected:
            counts = {r: 0 for r in _RULES}
            for why in rejected.values():
                counts[why] = counts.get(why, 0) + 1
            tot = sum(counts.values())
            lines.append("")
            lines.append(f"refused links  : {tot}   vs {len(pairs_kept(res))} kept")
            for r in _RULES:
                if counts.get(r):
                    lines.append(f"  {r:<13}{counts[r]:5d}  "
                                 f"{100 * counts[r] / tot:4.1f}%")
        dm = res.get('dir_map')
        if dm is None:
            lines.append("fibril dir     : off — links are unconstrained in angle")
        else:
            lines.append(
                f"fibril dir     : {100 * np.isfinite(dm).mean():.0f}% of patches"
                f"   (links held within {sarc.DIR_TOL_DEG:.0f}°)")
        if maps is not None:
            lam_map, prom_map = maps
            ok = np.isfinite(lam_map)
            tot = int(np.isfinite(prom_map).sum())
            lines += [
                "",
                f"patches        : {int(ok.sum())} of {tot} above the 1/f null",
                f"spectral SL    : {np.nanmedian(lam_map):.3f} µm   <- no tuning parameter"
                if ok.any() else "spectral SL    : n/a",
                f"(dataset value, §19.2: {sarc.DEFAULT_SL_UM:.2f} µm)",
            ]
        return "\n".join(lines)

    # -------------------------------------------------------- tab switching -
    def on_shown(self):
        self._visible = True
        if self._pending is not None:
            payload, self._pending = self._pending, None
            self._show(*payload)

    def on_hidden(self):
        self._visible = False
        self._drop_layers()
