# -*- coding: utf-8 -*-
"""Myofibrils tab: the iterative tracer, with nothing hidden.

Exploratory and read-only, like the Sarcomere tab — it writes no file and
changes no pipeline state. It reads a ``*_segmented.tiff`` the way the Review
tab does, so the actinin projection (channel 3) and the cell labels (channel
4) come straight off disk with no re-projection.

The design brief was **no black boxes**, and that is what the layout is for:

* every parameter of `myofibril.trace_iterative` is a named slider with a
  caption saying what it does and what moving it costs — nothing is hard-coded
  out of reach;
* every intermediate array is a layer, including the per-pixel ridge angle
  (`resp_ang`) that nothing in the codebase has ever consumed;
* **every search window** is drawn where the tracer looked, in the colour of
  the reason it gave up. Stage S5 is the one that answers "why did this chain
  stop here", which is the question §20.12 and §20.11 both end at;
* the chain table carries every score term separately, so a score is never a
  single unexplained number — you can see which term condemned a chain;
* the iteration timeline scrubs through the recorded history and **recomputes
  nothing**, so what you are looking at is what the tracer actually did rather
  than a re-run that might land somewhere else.

Read AUDIT §21 before believing any of it, and §19.9 / §20.9 before believing
that a longer chain is a better one.
"""

from pathlib import Path

import numpy as np
import tifffile
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QCheckBox, QGroupBox, QFormLayout, QSlider, QDoubleSpinBox, QFileDialog,
    QScrollArea, QTableWidget, QTableWidgetItem, QHeaderView, QSpinBox,
)

from napari_pipeline import dir_hints as dh
from napari_pipeline import myofibril as myo
from napari_pipeline import sarcomere as sarc

from . import layers as L
from .constants import DEFAULT_OUTPUT_DIR, PROJECT_DIR
from .stats import _read_manifest

_PREFIX = '[Myofibril]'


def _n(stage, name):
    """A layer name carrying its pipeline stage.

    The ``[Sn]`` prefix is not decoration: napari's layer list sorts by name,
    so it puts the layers in pipeline order there as well as in the stage
    selector. Same trick as the Sarcomere tab.
    """
    return f'{_PREFIX} [S{stage}] {name}'


L_RAW = _n(0, 'Raw')
L_RESPONSE = _n(1, 'Response')
L_RESPANG = _n(1, 'Ridge angle (resp_ang)')
L_MASK = _n(2, 'Mask')
L_LABELS = _n(2, 'Labels')
L_OBJECTS = _n(3, 'Objects')
#: The one layer here that is an INPUT rather than a result: the hand-drawn
#: fibril axes of `napari_pipeline.dir_hints`. It is built before any run,
#: because being unable to draw until you have run once is backwards.
L_HINTS = _n(4, 'Direction hints')
L_SEEDS = _n(4, 'Seed chains')
L_GROWN = _n(5, 'Growth links')
L_RELEASED = _n(6, 'Released links')
L_DISPUTED = _n(6, 'Disputed disks')
L_PRUNED = _n(7, 'Pruned chains')
L_CHAINS = _n(8, 'Final chains')
L_LAMBDA = _n(9, 'Patch lambda')
L_PROM = _n(9, 'Patch prominence')

#: One Shapes layer per window outcome, so napari's own layer checkboxes are
#: the filter: tick "Window: bend" alone and you are looking at exactly the
#: places the straightness rule stopped a chain. Ordered by how often they
#: fire, commonest first.
_OUTCOMES = ('accepted', 'redetected') + myo.REASONS
_OUTCOME_COLORS = {
    'accepted': (0.20, 1.00, 0.20, 1.0),      # lime
    'redetected': (1.00, 0.20, 1.00, 1.0),    # magenta — a NEW object
    'no_candidate': (0.55, 0.55, 0.55, 1.0),  # grey — nothing was there
    'below_thresh': (0.40, 0.40, 0.80, 1.0),
    'across': (1.00, 0.55, 0.00, 1.0),
    'along': (1.00, 0.80, 0.20, 1.0),
    'bend': (1.00, 0.30, 0.30, 1.0),
    'direction': (0.30, 0.60, 1.00, 1.0),
    'claimed': (0.20, 0.85, 0.70, 1.0),
    'contend_lost': (0.80, 0.40, 1.00, 1.0),
    'score': (0.90, 0.90, 0.40, 1.0),
}
L_WINDOW = {o: _n(5, f'Window: {o}') for o in _OUTCOMES}

#: Every layer this tab owns, in pipeline order. `_drop_layers` walks it, so a
#: new layer that is not in here leaks when the tab is hidden.
_LAYERS = ((L_RAW, L_RESPONSE, L_RESPANG, L_MASK, L_LABELS, L_OBJECTS,
            L_SEEDS, L_GROWN, L_HINTS)
           + tuple(L_WINDOW[o] for o in _OUTCOMES)
           + (L_RELEASED, L_DISPUTED, L_PRUNED, L_CHAINS, L_LAMBDA, L_PROM))

_PATCH_LAYERS = (L_LAMBDA, L_PROM)

#: The stage selector: what each step shows *over the raw image*, which stays
#: visible throughout so there is always something to judge the overlay
#: against. One control owns visibility; the layer list is the escape hatch.
_STAGES = (
    ('0 Raw', ()),
    ('1 Response', (L_RESPONSE,)),
    ('2 Mask', (L_MASK, L_LABELS)),
    ('3 Objects', (L_OBJECTS,)),
    ('4 Seeds', (L_SEEDS, L_OBJECTS)),
    ('5 Growth', (L_GROWN, L_OBJECTS) + tuple(L_WINDOW[o] for o in _OUTCOMES)),
    ('6 Contend', (L_RELEASED, L_DISPUTED, L_CHAINS)),
    ('7 Pruned', (L_PRUNED, L_CHAINS)),
    ('8 Final', (L_CHAINS, L_OBJECTS)),
)
#: Never hidden by the stage selector — you must be able to draw a hint
#: at any stage, and `resp_ang` and the patch maps have their own switches.
_STAGE_FREE = _PATCH_LAYERS + (L_RESPANG, L_HINTS)

# 7-channel output indices (assemble_output in segmentation.py)
_CH = {'Actinin (positive)': 3, 'Collagen (negative control)': 0}

#: Collagen bleed-through handling, applied to the channel **before** stage 1.
#: The functions are `projection`'s, the same ones the Segmentation tab's
#: checkboxes drive, so there is one implementation rather than two.
#:
#: **Measured, and the answer is that it changes nothing** (AUDIT §21.14).
#: `sarcomere_tab` predicted the annulus would be immune, being band-limited,
#: while the ridge would not. Both halves are wrong: at each method's own
#: threshold the annulus moves +4.8% and the ridge +5.3%, and **at matched
#: output both move by less than 1%**. The apparent gain was the contrast
#: stretch — subtracting alpha·collagen lowers the frame's p99.7 by 1.7–3.3%,
#: so the fixed threshold lands lower in raw counts. It is kept here because
#: the bleed-through is real (in-cell rho 0.21–0.63) and a reader will
#: reasonably ask; the control is how they can see for themselves.
_SUPPRESS = {
    'None': None,
    '2-D alpha subtraction': 'post',
    'Collagen-guided suppression': 'guided',
}

#: Stage-1 filter choices: label -> (`sarcomere.stage1` kind, its threshold).
#: **The threshold belongs to the filter**, not to the module: 0.113 is
#: meaningless for a Hessian response and 0.0897 is meaningless for the
#: annulus. Neither is an optimum.
#:
#: **This tab defaults to the hybrid, not the annulus**, which is the one
#: place it departs from the Sarcomere tab. §21.10: the annulus is isotropic,
#: so it strips the z-line elongation that distinguishes a chain running
#: along a z-band from one crossing sarcomeres -- §20.12's open problem -- and
#: leaves 82% of objects round. Measured on 4 CM images, chains running across
#: the fibrils rather than along them:
#:
#:     annulus  82.1% round   28.2% of judgeable chains perpendicular
#:     ridge    61.4% round   20.9%   (but 15% fewer objects)
#:     hybrid   72.1% round   18.9%   at the same object yield
#:
#: The Sarcomere tab keeps the annulus, because §19 and §20 are measured on
#: it and its threshold is the one §19.9 calibrated.
_FILTERS = {
    'Hybrid — ridge × annulus (§21.10)': ('hybrid',
                                          sarc.RIDGE_DEFAULT_THRESHOLD),
    'Annulus — Cao FFT band': ('annulus', sarc.DEFAULT_THRESHOLD),
    'Ridge — Hessian (§20.12)': ('ridge', sarc.RIDGE_DEFAULT_THRESHOLD),
}

#: The chain table's columns. Every score term is its own column, which is the
#: whole point: the score is a weighted mean of these and you can see which
#: one condemned a chain.
_COLUMNS = ('id', 'n', 'bend°', 'spacing µm', 'CV', 'dir', 'resp', 'perp',
            'score', 'born', 'status')


class MyofibrilTab(QWidget):
    """Iterative myofibril tracing over a segmented batch output."""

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
        # Workers are held so they cannot be garbage-collected mid-flight; a
        # collected worker takes its signals object with it and the completion
        # callback then raises from inside the Qt thread.
        self._workers = set()
        # Loads and runs both outlive the click that started them, so each
        # carries the token it was started under and a superseded result is
        # dropped rather than drawn over the current file.
        self._token = 0
        self._visible = False
        self._pending = None
        self._stage = len(_STAGES) - 1
        self._stage_btns = []
        self._params = {}
        self._last = None
        self._history = []
        #: ``dir_hints`` store: ``'<file>#<slice>' -> [{'points', 'width_um'}]``.
        #: Autosaved; never held only in a napari layer, because `on_hidden`
        #: drops every layer this tab owns and the user's work would die with
        #: it on a tab switch.
        self._hints = {}
        self._hint_px_um = None
        self._prev_selection = None
        self._build_ui()
        self._refresh_files()

    # ---------------------------------------------------------------- UI ---
    def _param(self, key, label, lo, hi, val, decimals, caption, tooltip=''):
        """One knob: a slider, a spin box mirroring it, and a caption.

        The user asked for sliders with names and descriptions, so there is
        **one** helper and every parameter goes through it -- a knob that is
        hard-coded out of reach is a black box by another name. Registering
        the widget in ``self._params`` is what lets `_collect` build the
        kwargs dict automatically rather than by hand, so adding a parameter
        cannot silently fail to be passed.

        The slider carries integer steps, so it is scaled by ``10**decimals``;
        the spin box is the one to read and to type into.
        """
        row = QHBoxLayout()
        scale = 10 ** decimals
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(lo, hi)
        spin.setSingleStep(max((hi - lo) / 100.0, 1.0 / scale))
        spin.setValue(val)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(int(round(lo * scale)), int(round(hi * scale)))
        slider.setValue(int(round(val * scale)))

        def _from_slider(i):
            spin.blockSignals(True)
            spin.setValue(i / scale)
            spin.blockSignals(False)
            self._on_live()

        def _from_spin(v):
            slider.blockSignals(True)
            slider.setValue(int(round(v * scale)))
            slider.blockSignals(False)

        slider.valueChanged.connect(_from_slider)
        spin.valueChanged.connect(_from_spin)
        row.addWidget(slider, 1)
        row.addWidget(spin)

        holder = QWidget()
        hv = QVBoxLayout(holder)
        hv.setContentsMargins(0, 0, 0, 4)
        hv.setSpacing(1)
        hv.addWidget(QLabel(f"<b>{label}</b>"))
        hv.addLayout(row)
        cap = QLabel(caption)
        cap.setWordWrap(True)
        cap.setStyleSheet("color: #9a9a9a; font-style: italic; font-size: 10px;")
        hv.addWidget(cap)
        if tooltip:
            holder.setToolTip(tooltip)
        self._params[key] = spin
        return holder

    def _check(self, key, label, val, caption):
        cb = QCheckBox(label)
        cb.setChecked(val)
        cb.setToolTip(caption)
        self._params[key] = cb
        holder = QWidget()
        hv = QVBoxLayout(holder)
        hv.setContentsMargins(0, 0, 0, 4)
        hv.setSpacing(1)
        hv.addWidget(cb)
        cap = QLabel(caption)
        cap.setWordWrap(True)
        cap.setStyleSheet("color: #9a9a9a; font-style: italic; font-size: 10px;")
        hv.addWidget(cap)
        return holder

    def _build_ui(self):
        outer = QVBoxLayout(self)
        note = QLabel(
            "Exploratory — reads the batch output, writes nothing. Not wired "
            "to batch.py or METRIC_REGISTRY. A longer chain is not a better "
            "one until the negative controls say so: AUDIT §19.9, §20.9, §21.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #b0b0b0; font-style: italic;")
        outer.addWidget(note)

        # Captions make the panel tall, so the whole thing scrolls.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)

        # ---- Input ----
        src = QGroupBox("Input")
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
        prev = QPushButton("< Prev")
        prev.clicked.connect(lambda: self._goto(self._idx - 1))
        nxt = QPushButton("Next >")
        nxt.clicked.connect(lambda: self._goto(self._idx + 1))
        self.nav_slider = QSlider(Qt.Horizontal)
        self.nav_slider.valueChanged.connect(self._goto)
        nrow.addWidget(prev)
        nrow.addWidget(self.nav_slider, 1)
        nrow.addWidget(nxt)
        sv.addLayout(nrow)

        self.image_label = QLabel("No file loaded")
        self.image_label.setWordWrap(True)
        sv.addWidget(self.image_label)

        form = QFormLayout()
        self.channel_combo = QComboBox()
        self.channel_combo.addItems(list(_CH))
        self.channel_combo.setToolTip(
            "Actinin against collagen is §19.9's negative control. Collagen "
            "is cleanly rejected; the clover donor channel is NOT, and is the "
            "control that can actually price a loosened gate.")
        form.addRow("Channel (§19.9)", self.channel_combo)
        self.px_spin = QDoubleSpinBox()
        self.px_spin.setDecimals(4)
        self.px_spin.setRange(0.01, 2.0)
        self.px_spin.setSingleStep(0.005)
        self.px_spin.setValue(self._pixel_size_um)
        form.addRow("Pixel size (µm)", self.px_spin)
        self.cellmask_check = QCheckBox("Restrict to the cell mask")
        self.cellmask_check.setChecked(True)
        self.cellmask_check.setToolTip(
            "Threshold inside the segmented cells only. Off, the extracellular "
            "background contributes objects and the controls stop comparing.\n\n"
            "Note the mask is applied at THRESHOLD time, not before the "
            "filter: masking first puts a step edge at the cell boundary "
            "whose spectrum is broadband and lands inside the annulus — the "
            "same reason bandpass mirror-pads rather than zero-pads. Measured "
            "in AUDIT §21.14.")
        form.addRow(self.cellmask_check)

        self.suppress_combo = QComboBox()
        self.suppress_combo.addItems(list(_SUPPRESS))
        self.suppress_combo.setToolTip(
            "Collagen bleed-through into actinin is real on CM: in-cell "
            "ρ = 0.21–0.63, residual 2-D alpha 0.16–0.28 after "
            "projection.py's per-slice correction.\n\n"
            "MEASURED, AND IT CHANGES NOTHING (§21.14). At matched output "
            "— each variant re-thresholded to pass the same fraction of "
            "in-cell pixels — suppression moves the links by under 1% for "
            "the annulus AND the hybrid. At each method's own threshold it "
            "looks like +5%, but that is the contrast stretch: subtracting "
            "α·collagen lowers the frame's p99.7 by 1.7–3.3%, so the fixed "
            "threshold lands lower in raw counts. Compare at matched output, "
            "never at each method's own number.")
        form.addRow("Collagen suppression", self.suppress_combo)
        sv.addLayout(form)
        layout.addWidget(src)

        # ---- Stage 1 ----
        s1 = QGroupBox("Stage 1 — z-line response (reuses sarcomere.stage1)")
        s1v = QVBoxLayout(s1)
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(list(_FILTERS))
        self.filter_combo.currentTextChanged.connect(self._on_filter_changed)
        self.filter_combo.setToolTip(
            "Annulus — Cao's isotropic FFT band. Passes the sarcomere spacing "
            "in every direction, which is why 85% of z-lines come out round "
            "and why §20.12 cannot tell a chain along a z-line from one "
            "crossing sarcomeres.\n"
            "Ridge — Hessian filter tuned to the z-disk thickness. Keeps "
            "elongation and gives every pixel an orientation (resp_ang), but "
            "has no periodicity gate.\n"
            "Hybrid — ridge gated by the annulus: a pixel must be both "
            "ridge-like and carry the sarcomere spatial frequency. THE "
            "DEFAULT HERE (§21.10): it cuts chains running across a bundle of "
            "parallel myofibrils from 28.2% to 18.9% at the same object "
            "yield, because it keeps the z-line elongation the annulus "
            "destroys.")
        f1 = QFormLayout()
        f1.addRow("Filter (§20.12)", self.filter_combo)
        s1v.addLayout(f1)
        s1v.addWidget(self._param(
            'thresh', "Threshold", 0.0005, 0.5,
            sarc.RIDGE_DEFAULT_THRESHOLD, 4,
            "The global stage-1 gate, and §19.9 says it is the whole "
            "ballgame — it must be ABSOLUTE, never a percentile. A percentile "
            "passes a fixed fraction of pixels whatever the input, which made "
            "collagen produce as many z-lines as actinin. A threshold belongs "
            "to its filter: 0.113 is the annulus value, 0.0897 the ridge's, "
            "and neither is an optimum."))
        s1v.addWidget(self._param(
            'sigma_lo', "Ridge σ, low (µm)", 0.05, 1.0,
            sarc.RIDGE_SIGMAS_UM[0], 3,
            "Set by the z-disk THICKNESS (~3.5 px = 0.63 µm), not its length. "
            "Ignored by the annulus."))
        s1v.addWidget(self._param(
            'sigma_hi', "Ridge σ, high (µm)", 0.05, 1.0,
            sarc.RIDGE_SIGMAS_UM[-1], 3,
            "The coarsest ridge scale. Defaults are 1.0 and 2.0 px."))
        s1v.addWidget(self._param(
            'sl_lo', "Band, low (µm)", 0.8, 1.8, 1.2, 2,
            "Inner edge of the sarcomere frequency band (§19.5 B)."))
        s1v.addWidget(self._param(
            'sl_hi', "Band, high (µm)", 1.9, 3.5, 2.6, 2,
            "Outer edge of the band. The measured length is 1.84 µm."))
        s1v.addWidget(self._check(
            'split', "Split merged z-disks (§20.9)", True,
            "Watershed blobs holding more than one z-disk, on the RAW "
            "channel. The bandpass has one peak per blob by construction, so "
            "splitting on it does nothing. Worth ~10% more objects."))
        layout.addWidget(s1)

        # ---- Direction hints ----
        # Between stage 1 and the seed because that is where the data flows:
        # a hint feeds the direction map, and seeding is what consumes it.
        hb = QGroupBox("Direction hints — you draw the fibril axis")
        hbv = QVBoxLayout(hb)
        cap = QLabel(
            "Where several myofibrils run in parallel their lateral spacing "
            "lands in the same band as the striation, so the spectrum can "
            "return the packing angle and the tracer chains across the "
            "bundle. A stroke down a bundle overrules it, and fills in the "
            "two thirds of the image the spectrum says nothing about "
            "(§21.8–§21.12). A painted patch is absolute: it overwrites the "
            "spectrum, it fills NaN, and the chain cannot overrule it.")
        cap.setWordWrap(True)
        cap.setStyleSheet("color: #9a9a9a; font-style: italic; font-size: 10px;")
        hbv.addWidget(cap)

        self.draw_btn = QPushButton("Draw hints")
        self.draw_btn.setCheckable(True)
        self.draw_btn.setToolTip(
            "Select the hint layer and put it in path-drawing mode. This is "
            "the whole affordance — no hunting through napari's layer "
            "controls for the right tool. Click again to go back to "
            "pan/zoom and to whichever layer was selected before.\n\n"
            "Draw one stroke down each visible bundle: 4–8 of them is the "
            "gesture this was built for.")
        self.draw_btn.toggled.connect(self._on_draw_toggled)
        hbv.addWidget(self.draw_btn)

        hbv.addWidget(self._param(
            'hint_width_um', "Hint width (µm)", 0.5, 20.0,
            dh.HINT_WIDTH_UM, 1,
            "The band a stroke governs. The direction map is sampled every "
            "32 px (5.8 µm at 0.18 µm/px) and a stroke only governs a patch "
            "whose CENTRE it passes within half this width of — so watch the "
            "locked count below rather than the stroke on screen: a narrow "
            "hint can govern nothing at all.",
            "Applies to strokes drawn from now on, so a narrow hint and a "
            "wide one can coexist in one image."))
        # The band you are about to govern is drawn at the width it will
        # govern, so the stroke on screen is not a lie about its reach.
        self._params['hint_width_um'].valueChanged.connect(self._on_hint_width)
        hbv.addWidget(self._check(
            'hint_enable', "Apply hints", True,
            "Off is the audited path, bit-identical — dir_lock=None changes "
            "not one link. Present so a hint can be A/B'd without deleting "
            "it, which is the only way to say what it bought."))

        row = QHBoxLayout()
        clear_btn = QPushButton("Clear this image")
        clear_btn.clicked.connect(self._clear_hints)
        row.addWidget(clear_btn)
        copy_btn = QPushButton("Copy from previous")
        copy_btn.setToolTip(
            "Adjacent slices of one field share their bundles, so this is "
            "the commonest real gesture.")
        copy_btn.clicked.connect(self._copy_prev_hints)
        row.addWidget(copy_btn)
        hbv.addLayout(row)

        self.hint_label = QLabel("no hints")
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: #c8c8a0; font-size: 10px;")
        hbv.addWidget(self.hint_label)

        # Drawing a polyline emits `data` on every vertex, so a re-run per
        # event is unusable. Debounced; a re-run only follows if the live
        # checkbox is on.
        self._hint_timer = QTimer(self)
        self._hint_timer.setSingleShot(True)
        self._hint_timer.setInterval(250)
        self._hint_timer.timeout.connect(self._on_hints_settled)
        layout.addWidget(hb)

        # ---- Seed ----
        sd = QGroupBox("Seed — sarcomere.trace, unchanged")
        sdv = QVBoxLayout(sd)
        cap = QLabel(
            "The audited reciprocal-support test is reused as the seeding "
            "rule rather than replaced: §20.9 measured it as the thing that "
            "discriminates (collagen links 31 → 3 while actinin keeps two "
            "thirds). Its four-collinear-disk floor is inherited on purpose.")
        cap.setWordWrap(True)
        cap.setStyleSheet("color: #9a9a9a; font-style: italic; font-size: 10px;")
        sdv.addWidget(cap)
        sdv.addWidget(self._param(
            'd_lo_um', "Chain gate, low (µm)", 0.8, 1.8, 1.2, 2,
            "§19.5 sweep C: the chain-derived sarcomere length follows the "
            "MIDPOINT of this gate, which is why it is not a measurement of "
            "length. Quote sarcomere.patch_maps instead."))
        sdv.addWidget(self._param(
            'd_hi_um', "Chain gate, high (µm)", 1.9, 3.5, 2.6, 2,
            "The far edge of the seeding gate. Growth does NOT use it — it "
            "predicts from each chain's own median spacing."))
        sdv.addWidget(self._check(
            'reciprocal', "Reciprocal support (§20.9)", True,
            "Keep a seed link only if BOTH ends show a fibril axis through "
            "them. Off, an isolated pair a sarcomere apart counts as a "
            "myofibril and the negative control collapses."))
        sdv.addWidget(self._check(
            'seed_dir_yields',
            "  … let a seed chain overrule the direction map (§21.12)", False,
            "sarcomere.trace defaults this ON: where two myofibrils cross, "
            "the patch spectrum names whichever dominates and the other's "
            "links are refused, so overruling the map recovers 9% of chain "
            "ends (§20.14). But it overrules the map PRECISELY WHEN THE CHAIN "
            "DISAGREES WITH IT — which is also the signature of a chain "
            "running the wrong way, so the more wrong a chain is the more "
            "readily the one rule that would stop it disarms itself. A chain "
            "crossing a bundle of parallel myofibrils disagrees by ~70° at "
            "every step and sails through. OFF here: cross-fibril chains "
            "19.2% → 7.1%, and with the tie-break too 4.9%, while the correct "
            "chains rise 84 → 97. Costs 2.6% of links."))
        sdv.addWidget(self._check(
            'dir_tiebreak',
            "  … break tied directions with the ridge angle (§21.8)", True,
            "Where 3–4 myofibrils run in parallel their LATERAL spacing also "
            "lands in the 1.4–2.4 µm band, so the patch spectrum carries two "
            "peaks tens of degrees apart — the striation along the fibrils "
            "and the packing across them — and a bare argmax returns "
            "whichever is larger. On one CM image, 18% of contested patches "
            "had the two within 15% of each other: a few percent of "
            "prominence deciding a 45–90° question, which is what draws a "
            "chain ACROSS a bundle of parallel myofibrils and then makes the "
            "direction rule endorse it. The z-disks run across the fibril, so "
            "the ridge angle + 90° picks the right peak — an independent "
            "measurement, 14.6° from the argmax against 56.8° from its "
            "rival."))
        sdv.addWidget(self._check(
            'use_direction', "Constrain to the spectral fibril direction", True,
            "85% of z-lines here are round, so Cao's orientation rules cannot "
            "fire. Off, the tracer connects nearest neighbours in whatever "
            "direction they happen to lie."))
        sdv.addWidget(self._param(
            'seed_min_len', "Minimum seed length (z-disks)", 2, 12,
            myo.SEED_MIN_LEN, 0,
            "Chains shorter than this are not seeds and their disks return to "
            "the free pool. Below 4 you are below the reciprocal test's own "
            "floor and are seeding on nothing."))
        sdv.addWidget(self._param(
            'seed_score_min', "Minimum seed score", 0.0, 1.0,
            myo.SEED_SCORE_MIN, 2,
            "Seed few and confident. Raising this is the cheapest way to make "
            "the whole run more conservative."))
        layout.addWidget(sd)

        # ---- Grow ----
        gr = QGroupBox("Grow — the chain's own axis and own spacing")
        grv = QVBoxLayout(gr)
        cap = QLabel(
            "Predict P_end + k · step · u and search an ANISOTROPIC window. "
            "This is the departure that matters: a chain that has earned a "
            "direction should not search isotropically, and one that has "
            "earned a spacing should not read its spacing off the gate.")
        cap.setWordWrap(True)
        cap.setStyleSheet("color: #9a9a9a; font-style: italic; font-size: 10px;")
        grv.addWidget(cap)
        grv.addWidget(self._param(
            'grow_along_um', "Window half-length, along (µm)", 0.05, 1.5,
            myo.GROW_ALONG_UM, 2,
            "Tolerance on WHERE along the axis the next z-disk sits. 0.55 µm "
            "is 30% of the 1.84 µm spacing."))
        grv.addWidget(self._param(
            'grow_across_um', "Window half-width, across (µm)", 0.05, 1.5,
            myo.GROW_ACROSS_UM, 2,
            "Tolerance across the axis — about two z-disk thicknesses. Widen "
            "this and the window stops being anisotropic, which is the whole "
            "idea."))
        grv.addWidget(self._param(
            'grow_max_k', "Maximum step multiple k", 1, 6, myo.GROW_MAX_K, 0,
            "k > 1 spans missing z-disks natively. Such a link is a BRIDGE: "
            "it carries the chain's topology but spans a gap of unknown "
            "content, so it is excluded from the reported sarcomeres."))
        grv.addWidget(self._param(
            'grow_bend_min', "Minimum bend at the growing end (°)", 90.0,
            179.0, myo.GROW_BEND_MIN, 1,
            "Tighter than trace's 135° because a PREDICTED link already "
            "claims to continue the chain — if it bends, the prediction was "
            "wrong."))
        grv.addWidget(self._check(
            'grow_redetect', "Re-detect inside the window (§21.3: LEAVE OFF)",
            False,
            "Measured and rejected. On, actinin chains lengthen (median 4 → "
            "11, z-disks in chains ≥8 0.28 → 0.88) and the CLOVER negative "
            "control lengthens exactly as much (4 → 11.2, 0.03 → 0.88); the "
            "link ratio holds at 3.6 → 3.5 only because both sides scale "
            "together. The §20.4 angle test moves the wrong way too, 32.3° → "
            "36.1° towards the 45° chance line. The window being small and "
            "evidence-conditioned did not save it. Here to be seen, not to "
            "be used."))
        grv.addWidget(self._param(
            'grow_thresh_frac', "Local threshold, × global", 0.1, 1.0,
            myo.GROW_THRESH_FRAC, 2,
            "How far the threshold drops INSIDE a predicted window. A global "
            "threshold at 0.6× would be §19.9's failure wearing different "
            "clothes; this is affordable here and nowhere else."))
        grv.addWidget(self._param(
            'grow_min_area_um2', "Smallest re-detected blob (µm²)", 0.01, 0.5,
            myo.GROW_MIN_AREA_UM2, 3,
            "zline_mask's own floor. Below it you are growing on specks."))
        grv.addWidget(self._param(
            'grow_resp_frac', "Response floor, × the chain's own median",
            0.0, 1.0, myo.GROW_RESP_FRAC, 2,
            "Stops a chain trailing off into noise at its ends. Measured on "
            "CM actinin, 23% of chain ends sat below 0.7× their chain's "
            "interior median and 5% below 0.5×. RELATIVE on purpose — an "
            "absolute floor is just the global threshold again, and a dim "
            "myofibril is still a myofibril; a chain end much weaker than the "
            "rest of itself is not. 0 disables."))
        layout.addWidget(gr)

        # ---- Contend ----
        co = QGroupBox("Contend — the backtrack the greedy loop lacks")
        cov = QVBoxLayout(co)
        cap = QLabel(
            "§20.11 measured 28% of chain ends as 'contended': cleared every "
            "rule, lost to a better partner, no undo. One early wrong link "
            "permanently caps a real myofibril while the disk it took sits in "
            "a fake pair.")
        cap.setWordWrap(True)
        cap.setStyleSheet("color: #9a9a9a; font-style: italic; font-size: 10px;")
        cov.addWidget(cap)
        cov.addWidget(self._param(
            'contend_margin', "Score margin to take a disk", 0.0, 1.0,
            myo.CONTEND_MARGIN, 2,
            "The grower must beat the owner by this much. A tie leaves the "
            "owner alone — contention is a margin, not a coin toss."))
        cov.addWidget(self._param(
            'contend_max', "Maximum times a disk changes hands", 0, 6,
            myo.CONTEND_MAX, 0,
            "The cap that guarantees the loop terminates. 0 disables "
            "contention entirely."))
        layout.addWidget(co)

        # ---- Prune and the score ----
        pr = QGroupBox("Prune — and the six score weights")
        prv = QVBoxLayout(pr)
        cap = QLabel(
            "score = Σ wᵢ · termᵢ / Σ wᵢ. A term with no input (no dir_map, "
            "no response image) drops out of BOTH sums rather than scoring "
            "zero — withholding an input must not condemn a chain. Every term "
            "is its own column in the table below.")
        cap.setWordWrap(True)
        cap.setStyleSheet("color: #9a9a9a; font-style: italic; font-size: 10px;")
        prv.addWidget(cap)
        prv.addWidget(self._param(
            'prune_score_min', "Minimum chain score", 0.0, 1.0,
            myo.PRUNE_SCORE_MIN, 2,
            "Chains below this are dropped and their disks return free, so a "
            "later iteration can rebuild them differently."))
        for key, label, cap_text in (
            ('w_length', "weight: length",
             "min(n / 8, 1). Eight is where §20.9's headline statistic sits."),
            ('w_straight', "weight: straightness",
             "(mean interior bend − 90) / 90. 180° is dead straight."),
            ('w_spacing', "weight: spacing regularity",
             "1 − min(CV / 0.30, 1). A bridged link is divided by its span "
             "first, or crossing a gap would condemn the chain that did it."),
            ('w_direction', "weight: spectral direction",
             "Fraction of links within dir_tol of the local dir_map. NaN, and "
             "dropped, where the spectrum has no opinion."),
            ('w_response', "weight: stage-1 response",
             "Mean response at the member centroids / threshold. 0.5 because "
             "the threshold already gated this — corroboration, not "
             "evidence."),
            ('w_perp', "weight: perpendicularity (resp_ang)",
             "OFF by default. resp_ang is computed by stage1 and has NEVER "
             "been consumed; it is the one per-pixel signal that could "
             "separate a chain running ALONG a z-line from one crossing "
             "sarcomeres (§20.12). Unmeasured here, so it enters at zero "
             "until run_controls.py says otherwise. Needs the ridge or "
             "hybrid filter — the annulus has no per-pixel angle."),
        ):
            prv.addWidget(self._param(
                key, label, 0.0, 3.0,
                myo.DEFAULT_WEIGHTS[key[2:]], 2, cap_text))
        prv.addWidget(self._param(
            'n_ref', "Length reference n_ref", 2, 30, myo.N_REF, 0,
            "Chain length at which the length term saturates."))
        prv.addWidget(self._param(
            'cv_ref', "Spacing reference CV", 0.05, 1.0, myo.CV_REF, 2,
            "CV at which the spacing term reaches zero. A stated operating "
            "point, not a fit."))
        prv.addWidget(self._param(
            'fit_k', "Axis fit length (z-disks)", 2, 12, myo.FIT_K, 0,
            "How many centroids at the growing end the axis is fitted over. "
            "Fewer follows a curve; more resists a noisy centroid."))
        layout.addWidget(pr)

        # ---- Loop ----
        lo = QGroupBox("Loop")
        lov = QVBoxLayout(lo)
        lov.addWidget(self._param(
            'max_iters', "Maximum iterations", 1, 40, myo.MAX_ITERS, 0,
            "The loop stops at a fixed point, or when the state repeats — "
            "prune and seed trading the same chain back and forth is not "
            "progress. This is the ceiling either way."))
        self.patch_check = QCheckBox("Patch period maps (§19.2, slow)")
        lov.addWidget(self.patch_check)
        self.live_check = QCheckBox("Re-run as a slider moves")
        self.live_check.setToolTip(
            "A run is several seconds, so this is usable but not instant.")
        lov.addWidget(self.live_check)
        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self._run)
        lov.addWidget(self.run_btn)
        layout.addWidget(lo)

        # ---- Stage selector ----
        stage_box = QGroupBox("Stage")
        slv = QVBoxLayout(stage_box)
        srow = QHBoxLayout()
        srow.setSpacing(2)
        for i, (label, _) in enumerate(_STAGES):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setChecked(i == self._stage)
            b.clicked.connect(lambda _=False, k=i: self._set_stage(k))
            srow.addWidget(b)
            self._stage_btns.append(b)
        slv.addLayout(srow)
        hint = QLabel(
            "Stage 5 is the one that answers 'why did this chain stop here': "
            "every search window is drawn where the tracer looked, in the "
            "colour of the reason it gave up. The layer checkboxes filter by "
            "reason.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9a9a9a; font-size: 10px;")
        slv.addWidget(hint)
        layout.addWidget(stage_box)

        # ---- Iteration timeline ----
        tl = QGroupBox("Iteration timeline")
        tlv = QVBoxLayout(tl)
        trow = QHBoxLayout()
        for text, fn in (("|<", lambda: self._set_step(0)),
                         ("<", lambda: self._set_step(self._step_idx() - 1)),
                         (">", lambda: self._set_step(self._step_idx() + 1)),
                         (">|", lambda: self._set_step(10 ** 9))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            trow.addWidget(b)
        self.step_slider = QSlider(Qt.Horizontal)
        self.step_slider.setRange(0, 0)
        self.step_slider.valueChanged.connect(self._on_step)
        trow.addWidget(self.step_slider, 1)
        tlv.addLayout(trow)
        self.step_label = QLabel("—")
        self.step_label.setWordWrap(True)
        self.step_label.setStyleSheet("font-family: monospace;")
        tlv.addWidget(self.step_label)
        hint = QLabel(
            "Scrubbing is display-only: it redraws from the stored history "
            "and recomputes nothing, so what you see is what the tracer "
            "actually did.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9a9a9a; font-size: 10px;")
        tlv.addWidget(hint)
        layout.addWidget(tl)

        # ---- Chain table ----
        tb = QGroupBox("Chains")
        tbv = QVBoxLayout(tb)
        self.table = QTableWidget(0, len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(_COLUMNS))
        self.table.setSortingEnabled(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            len(_COLUMNS) - 1, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        self.table.setStyleSheet(
            "QTableWidget { color: white; background-color: #1f1f1f; "
            "gridline-color: #3a3a3a; }"
            "QTableWidget::item:selected { background-color: #0078d4; }"
            "QHeaderView::section { background-color: #2d2d2d; color: white; }")
        tbv.addWidget(self.table)
        hint = QLabel(
            "Sortable — worst-first inspection is one click on 'score'. "
            "Selecting a row centres the camera on that chain. This is the "
            "workbench for 'which of these are fake'.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9a9a9a; font-size: 10px;")
        tbv.addWidget(hint)
        layout.addWidget(tb)

        self.result_label = QLabel("—")
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.result_label.setStyleSheet("font-family: monospace;")
        layout.addWidget(self.result_label)
        layout.addStretch(1)

        # `currentTextChanged` does not fire for the selection a combo starts
        # with, so apply the handler once for the initial filter.
        self._on_filter_changed(self.filter_combo.currentText())

    # ------------------------------------------------------------ params ---
    def _on_filter_changed(self, label):
        """Move the threshold to the one that belongs to the chosen filter.

        A threshold belongs to a statistic, not to a module -- leaving 0.113
        in place after switching to a Hessian response would silently produce
        a mask from a number calibrated for something else, which is how
        `fibril_direction` shipped gated at `PROM_MIN` (§20.8).
        """
        _kind, thr = _FILTERS[label]
        self._params['thresh'].setValue(thr)

    def _val(self, key):
        w = self._params[key]
        return w.isChecked() if isinstance(w, QCheckBox) else float(w.value())

    def _collect(self):
        """Every knob, as the two kwargs dicts the compute path needs.

        Built from ``self._params`` rather than by hand, so a parameter that
        has a slider cannot fail to be passed to the tracer.
        """
        px = float(self.px_spin.value())
        lo, hi = self._val('sigma_lo'), self._val('sigma_hi')
        stage1 = dict(
            px_um=px, kind=_FILTERS[self.filter_combo.currentText()][0],
            sigmas_um=(lo, (lo + hi) / 2.0, hi),
            sl_lo=self._val('sl_lo'), sl_hi=self._val('sl_hi'),
            thresh=self._val('thresh'), split=self._val('split'),
            use_direction=self._val('use_direction'),
            dir_tiebreak=self._val('dir_tiebreak'))
        weights = {k: self._val('w_' + k) for k in myo.DEFAULT_WEIGHTS}
        trace = dict(
            px_um=px, thresh=self._val('thresh'),
            seed_min_len=int(self._val('seed_min_len')),
            seed_score_min=self._val('seed_score_min'),
            grow_along_um=self._val('grow_along_um'),
            grow_across_um=self._val('grow_across_um'),
            grow_max_k=int(self._val('grow_max_k')),
            grow_bend_min=self._val('grow_bend_min'),
            grow_redetect=self._val('grow_redetect'),
            grow_thresh_frac=self._val('grow_thresh_frac'),
            grow_min_area_um2=self._val('grow_min_area_um2'),
            grow_resp_frac=self._val('grow_resp_frac'),
            contend_margin=self._val('contend_margin'),
            contend_max=int(self._val('contend_max')),
            prune_score_min=self._val('prune_score_min'),
            max_iters=int(self._val('max_iters')),
            weights=weights, n_ref=int(self._val('n_ref')),
            cv_ref=self._val('cv_ref'), fit_k=int(self._val('fit_k')),
            seed_dir_yields=self._val('seed_dir_yields'),
            seed_kw=dict(d_lo_um=self._val('d_lo_um'),
                         d_hi_um=self._val('d_hi_um'),
                         reciprocal=self._val('reciprocal')))
        return stage1, trace

    def _suppress(self, img, collagen, is_collagen=False):
        """Remove collagen bleed-through from the channel before stage 1.

        Reuses `projection`'s own functions -- the same ones the Segmentation
        tab's two checkboxes drive -- rather than a second implementation.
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

    def _on_live(self):
        if self.__dict__.get('live_check') is not None and \
                self.live_check.isChecked():
            self._run()

    # -------------------------------------------------------------- hints ---
    #: Gold, and the only layer here meant to be drawn ON rather than read.
    _HINT_COLOR = (1.00, 0.84, 0.20, 1.0)

    def _px(self):
        spin = self.__dict__.get('px_spin')
        v = float(spin.value()) if spin is not None else self._pixel_size_um
        return v if v > 0 else 0.18

    def _hint_key(self):
        """``'<file>#<slice>'`` for the plane on screen, or None."""
        path = self.__dict__.get('_file_path')
        return None if path is None else dh.key(path, self._idx)

    def _hint_store_path(self):
        return Path(self._output_dir) / dh.STORE_NAME

    def _load_hints(self):
        """Read the store beside the outputs. Autosaved, so never modal."""
        path = self._hint_store_path()
        self._hints = dh.load(path)
        self._hint_px_um = dh.store_pixel_size(path)
        self._update_hint_status()

    def _save_hints(self):
        """Autosave: on run, on file change, and on the way out of the tab.

        A hint is cheap to redraw and expensive to lose, and a modal save
        would be one more thing between the user and the drawing.
        """
        try:
            dh.save(self._hint_store_path(), self._hints, px_um=self._px())
        except Exception:
            pass

    def _strokes(self):
        k = self._hint_key()
        return list(self._hints.get(k, [])) if k else []

    def _ensure_hint_layer(self):
        """Build or refresh the hint layer.

        Called from `on_shown` **before any run**, because every other layer
        here is a result and this one is an input: being unable to draw until
        you have run once is backwards.
        """
        strokes = self._strokes()
        px = self._px()
        paths = [s['points'] for s in strokes]
        widths = [max(s['width_um'] / px, 0.5) for s in strokes]
        lyr = L.ensure_shapes(self.viewer, L_HINTS, paths, 'path',
                              widths if widths else 1.0, self._HINT_COLOR,
                              'transparent', opacity=0.45)
        try:
            lyr.current_edge_width = max(
                self._val('hint_width_um') / px, 0.5)
        except Exception:
            pass
        if not getattr(lyr, '_hint_hooked', False):
            try:
                lyr.events.data.connect(self._on_hint_data)
                lyr._hint_hooked = True
            except Exception:
                pass                    # no event bus: the layer tests' stand-in
        self._raise_hint_layer()
        return lyr

    def _raise_hint_layer(self):
        """Keep the hint layer on top — the raw image would otherwise cover it.

        `on_shown` builds it before there is anything to draw over, so once a
        run adds the image layers it would sit underneath them.
        """
        lyrs = self.viewer.layers
        move = getattr(lyrs, 'move', None)
        if move is None or L_HINTS not in lyrs:
            return
        try:
            move(list(lyrs).index(lyrs[L_HINTS]), len(lyrs))
        except Exception:
            pass

    def _capture_hints(self):
        """Serialise the layer's strokes back into `self._hints`.

        **`_drop_layers` calls this before removing anything.** `on_hidden`
        drops every layer this tab owns, so without it the user's strokes
        die on a tab switch.

        Each stroke keeps its **own** width, so a narrow hint and a wide one
        coexist in one image. A stroke is matched to what we already stored
        by its first vertex and keeps that width; anything new takes the
        slider's current value. The layer's own ``edge_width`` is deliberately
        **not** the source of truth -- napari fills it with its default for a
        shape added by anything but the draw tool, and a default read back as
        a width would silently reset a hint to a fifth of a micron.
        """
        if L_HINTS not in self.viewer.layers:
            return
        k = self._hint_key()
        if k is None:
            return
        lyr = self.viewer.layers[L_HINTS]
        data = getattr(lyr, 'data', None)
        if isinstance(data, tuple):     # (shapes, shape_types), as stored
            data = data[0]
        default = self._val('hint_width_um') if 'hint_width_um' in \
            self._params else dh.HINT_WIDTH_UM
        known = {}
        for st in self._hints.get(k, []):
            known[self._stroke_id(st['points'])] = st['width_um']
        out = []
        for pts in (data or []):
            pts = np.asarray(pts, float)
            if pts.ndim != 2 or pts.shape[0] < 1:
                continue
            out.append({'points': pts,
                        'width_um': known.get(self._stroke_id(pts),
                                              float(default))})
        strokes = dh.normalise(out, default)
        if strokes:
            self._hints[k] = strokes
        else:
            self._hints.pop(k, None)

    @staticmethod
    def _stroke_id(points):
        """A stroke's identity for width bookkeeping: its first vertex."""
        p = np.asarray(points, float)
        return tuple(np.round(p[0][-2:], 3)) if p.size else ()

    def _on_hint_data(self, _event=None):
        """A vertex moved. Debounced — a re-run per vertex is unusable."""
        t = self.__dict__.get('_hint_timer')
        if t is not None:
            t.start()

    def _on_hints_settled(self):
        self._capture_hints()
        self._update_hint_status()
        self._save_hints()
        self._on_live()

    def _on_hint_width(self, _v=None):
        if L_HINTS in self.viewer.layers:
            try:
                self.viewer.layers[L_HINTS].current_edge_width = max(
                    self._val('hint_width_um') / self._px(), 0.5)
            except Exception:
                pass

    def _on_draw_toggled(self, on):
        """One button: select the hint layer and pick the path tool.

        The whole affordance, rather than hunting through napari's layer
        controls for the right mode on the right layer.
        """
        lyr = self._ensure_hint_layer()
        # The mode and the selection are set independently: a viewer stand-in
        # without a selection model must still get the drawing tool.
        try:
            lyr.mode = 'add_path' if on else 'pan_zoom'
        except Exception:
            pass
        try:
            sel = self.viewer.layers.selection
            if on:
                self._prev_selection = sel.active
                sel.active = lyr
            else:
                if self._prev_selection is not None:
                    sel.active = self._prev_selection
                self._prev_selection = None
        except Exception:
            pass

    def _clear_hints(self):
        k = self._hint_key()
        if k:
            self._hints.pop(k, None)
        self._ensure_hint_layer()
        self._update_hint_status()
        self._save_hints()

    def _copy_prev_hints(self):
        """Adjacent slices of one field share their bundles."""
        path = self.__dict__.get('_file_path')
        k = self._hint_key()
        if path is None or k is None or self._idx <= 0:
            return
        prev = self._hints.get(dh.key(path, self._idx - 1))
        if not prev:
            self._update_hint_status()
            return
        self._hints[k] = [dict(points=np.array(sk['points'], float),
                               width_um=sk['width_um']) for sk in prev]
        self._ensure_hint_layer()
        self._update_hint_status()
        self._save_hints()

    def _hint_raster(self, shape):
        """The current strokes on `fibril_direction`'s grid, or None.

        Computed on the **Qt thread** and handed to the worker as two plain
        arrays: the worker must not read a widget or touch a napari layer.
        None means there is nothing to apply and the run is the audited path,
        bit-identical.
        """
        strokes = self._strokes()
        if not strokes or not self._val('hint_enable'):
            return None
        ang, lock = dh.rasterize(strokes, shape, self._px())
        return (ang, lock) if lock.any() else None

    def _update_hint_status(self):
        """``3 hints · 812 / 4020 patches locked (20%) · 47 were NaN``.

        The locked count is the number that says whether a stroke did
        anything: the map is sampled every 32 px and a narrow hint can miss
        every patch centre. The NaN count is the §21.10 half — patches the
        spectrum had no opinion about at all.
        """
        lbl = self.__dict__.get('hint_label')
        if lbl is None:
            return
        strokes = self._strokes()
        if not strokes:
            lbl.setText("no hints on this image — draw one stroke down each "
                        "visible bundle")
            return
        shape = None
        if self._stack is not None:
            shape = (int(self._stack.shape[1]), int(self._stack.shape[2]))
        if shape is None:
            lbl.setText(f"{len(strokes)} hints · no image loaded")
            return
        ang, lock = dh.rasterize(strokes, shape, self._px())
        n, tot = int(lock.sum()), int(lock.size)
        txt = (f"{len(strokes)} hints · {n} / {tot} patches locked "
               f"({100 * n / max(tot, 1):.0f}%)")
        dir_map = self._last[2].get('dir_map') if self._last else None
        if dir_map is not None and np.shape(dir_map) == lock.shape:
            was_nan = int((lock & ~np.isfinite(np.asarray(dir_map))).sum())
            txt += f" · {was_nan} were NaN"
        if not self._val('hint_enable'):
            txt += "   (not applied — 'Apply hints' is off)"
        if self._hint_px_um and abs(self._hint_px_um - self._px()) > 1e-6:
            txt += (f"   ⚠ store drawn at {self._hint_px_um:g} µm/px, "
                    f"this image is {self._px():g}")
        lbl.setText(txt)

    # ------------------------------------------------------------ loading ---
    def set_project_dir(self, path):
        self._project_dir = Path(path)
        self._output_dir = Path(path) / 'output'
        self.dir_label.setText(str(self._output_dir))
        self._read_pixel_size()
        self._load_hints()
        self._refresh_files()

    def _read_pixel_size(self):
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
            self._load_hints()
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
            self.image_label.setText(
                f"No *_segmented.tiff in {self._output_dir}")

    def _on_file_changed(self, index):
        if not getattr(self, '_files', None) or index < 0 \
                or index >= len(self._files):
            return
        path = self._files[index]
        self._capture_hints()
        self._save_hints()
        self._file_path = path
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
        self._capture_hints()           # before _idx moves off this plane
        self._idx = int(np.clip(idx, 0, self._n_images - 1))
        if self.nav_slider.value() != self._idx:
            self.nav_slider.blockSignals(True)
            self.nav_slider.setValue(self._idx)
            self.nav_slider.blockSignals(False)
        self._describe()

    def _describe(self):
        if self._visible:
            self._ensure_hint_layer()
        self._update_hint_status()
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
        mask = (plane[:, :, 4] > 0) if self.cellmask_check.isChecked() else None
        img, self._sup_note = self._suppress(
            img, plane[:, :, 0].astype(np.float32), is_collagen=(ch == 0))
        s1, tk = self._collect()
        px = s1['px_um']
        want_patches = self.patch_check.isChecked()
        token = self._token
        # Read the strokes off the layer NOW, on the Qt thread -- the worker
        # must not touch a napari layer.
        self._capture_hints()
        self._save_hints()
        hint_raster = self._hint_raster(img.shape)
        n_hints = len(self._strokes()) if self._val('hint_enable') else 0

        self._busy = True
        self.run_btn.setEnabled(False)
        self.run_btn.setText("Running …")

        @thread_worker
        def _work():
            resp, resp_ang, _radii = sarc.stage1(
                img, px, s1['sl_lo'], s1['sl_hi'], s1['kind'], s1['sigmas_um'])
            zl = sarc._threshold(resp, mask, px, s1['thresh'], None, 0.05)
            objs, labels = sarc.zline_objects(
                zl, px, intensity=(img if s1['split'] else None))
            dir_map = None
            if s1['use_direction']:
                if s1['dir_tiebreak']:
                    # `fibril_direction` reads the raw image, not the stage-1
                    # output, so the ridge angle it needs is computed here
                    # whatever filter stage 1 is set to -- the annulus has
                    # none of its own, which is exactly §20.12.
                    rr, ra = ((resp, resp_ang) if resp_ang is not None
                              else sarc.ridge_response(img, px))
                    dir_map, _prom = sarc.fibril_direction(
                        img, px, resp_ang=ra, resp=rr)
                else:
                    dir_map, _prom = sarc.fibril_direction(img, px)
            # Hand-drawn axes overwrite the spectrum where they were painted
            # and fill it where it was silent (§21.8-§21.12). `merge` returns
            # a fresh array, so the spectral map is not mutated.
            spectral = dir_map
            dir_lock = None
            if hint_raster is not None:
                dir_map, dir_lock = dh.merge(dir_map, *hint_raster)
            history = []
            res = myo.trace_iterative(
                objs, resp=resp, resp_ang=resp_ang, shape=img.shape,
                dir_map=dir_map, dir_lock=dir_lock, history=history, **tk)
            res.update(resp=resp, resp_ang=resp_ang, zl=zl, labels=labels,
                       dir_map=dir_map, dir_lock=dir_lock,
                       dir_spectral=spectral, n_hints=n_hints,
                       history=history, kind=s1['kind'],
                       thresh_used=s1['thresh'])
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
                    self._show(img, mask, res, maps, px, tk)
                else:
                    self._pending = (img, mask, res, maps, px, tk)
                    self.result_label.setText(self._summary(res, maps, mask, tk))
            finally:
                self._busy = False
                self.run_btn.setEnabled(True)
                self.run_btn.setText("Run")

        def _failed(exc):
            self.result_label.setText(f"Run failed: {exc}")
            self._busy = False
            self.run_btn.setEnabled(True)
            self.run_btn.setText("Run")

        w.returned.connect(_done)
        w.errored.connect(_failed)
        w.start()

    # --------------------------------------------------------------- draw ---
    def _drop_layers(self, only=None):
        """Remove this tab's layers — all of them, or just ``only``.

        Removal is for leaving the tab and for turning the patch maps off.
        Stepping between stages goes through `_apply_stage`, which sets
        `visible` and does not tear a visual down.

        **The hints are serialised before anything is removed.** They are an
        input the user drew, not a result that can be recomputed, and
        `on_hidden` drops every layer this tab owns -- so without this the
        strokes would die on a tab switch.
        """
        if only is None or L_HINTS in only:
            self._capture_hints()
        for n in (_LAYERS if only is None else only):
            if n in self.viewer.layers:
                self.viewer.layers.remove(n)

    def _step_idx(self):
        """The timeline position. 0 before the widget exists.

        Read out of ``__dict__`` rather than with `getattr`: on a QWidget whose
        ``__init__`` has not run -- which is how the layer tests build the tab,
        to keep Qt and OpenGL out of them -- a missing attribute raises
        RuntimeError from the C++ side instead of returning a default.
        """
        s = self.__dict__.get('step_slider')
        return int(s.value()) if s is not None else max(len(self._history) - 1, 0)

    def _set_step(self, i):
        s = self.__dict__.get('step_slider')
        if s is None or not self._history:
            return
        s.setValue(int(np.clip(i, 0, len(self._history) - 1)))

    def _on_step(self, _i):
        """Scrub: redraw from the stored history, recompute nothing."""
        if self._visible and self._last is not None:
            self._show(*self._last)

    @staticmethod
    def _points_of(objs):
        return (np.array([[o['y'], o['x']] for o in objs], float) if objs
                else np.empty((0, 2), float))

    @staticmethod
    def _origin_colors(objs, claimed):
        """Cyan detected, magenta grown by re-detection, red unclaimed.

        Coloured by ORIGIN as well as by ownership because a re-detected
        object is the one thing on this layer that stage 1 never saw, and it
        must never be mistaken for a detection.
        """
        if not objs:
            return np.zeros((0, 4), np.float32)
        cyan = (0.0, 1.0, 1.0, 1.0)
        magenta = (1.0, 0.2, 1.0, 1.0)
        red = (1.0, 0.25, 0.25, 1.0)
        out = []
        for i, o in enumerate(objs):
            if o.get('origin') == 'grown':
                out.append(magenta)
            else:
                out.append(cyan if i in claimed else red)
        return np.array(out, np.float32)

    @staticmethod
    def _window_rect(w):
        """The search window as a rectangle oriented to the chain axis.

        Drawn where the tracer looked, at the size it looked over -- an
        axis-aligned box would misrepresent both, and the anisotropy is the
        point of the window.
        """
        cy, cx = w['centre']
        t = np.radians(w['axis'])
        u = np.array([np.sin(t), np.cos(t)])
        p = np.array([-u[1], u[0]])
        a, b = w['along'], w['across']
        return np.array([[cy, cx] + s0 * a * u + s1 * b * p
                         for s0, s1 in ((1, 1), (1, -1), (-1, -1), (-1, 1))])

    @staticmethod
    def _score_colors(cids, scores):
        """Final-chain edge colour mapped from the score: a weak chain is dim.

        Green through to dark red, and translucent at the bottom, so the eye
        finds the chains the score does not believe without reading the table.
        One entry per drawn path -- the colour array and the path list are
        built from the same sequence, never zipped from two.
        """
        if not cids:
            return np.zeros((0, 4), np.float32)
        out = []
        for cid in cids:
            s = float(np.clip(scores.get(cid, {}).get('score', 0.0), 0.0, 1.0))
            out.append((1.0 - s, 0.35 + 0.65 * s, 0.25 * s, 0.35 + 0.65 * s))
        return np.array(out, np.float32)

    def _show(self, img, mask, res, maps, px, params):
        self._last = (img, mask, res, maps, px, params)
        history = res.get('history') or []
        if history != self._history:
            self._history = history
            s = self.__dict__.get('step_slider')
            if s is not None:
                s.blockSignals(True)
                s.setRange(0, max(len(history) - 1, 0))
                s.setValue(max(len(history) - 1, 0))
                s.blockSignals(False)
        step_i = min(self._step_idx(), max(len(history) - 1, 0))
        step = history[step_i] if history else None

        finite = img[np.isfinite(img)]
        lims = ([float(np.percentile(finite, 1)),
                 float(np.percentile(finite, 99.5))] if finite.size
                else [0.0, 1.0])
        if lims[1] <= lims[0]:
            lims[1] = lims[0] + 1.0
        L.ensure_image(self.viewer, L_RAW, img, lims, colormap='gray')

        resp = res['resp']
        L.ensure_image(self.viewer, L_RESPONSE, resp,
                       [0.0, float(max(np.percentile(resp, 99.9), 1e-6))],
                       colormap='magma')
        L.ensure_vectors(self.viewer, L_RESPANG,
                         self._angle_vectors(res.get('resp_ang'), resp,
                                             res.get('thresh_used')),
                         edge_color='yellow', edge_width=0.5, length=1.0,
                         visible=False)

        L.ensure_labels(self.viewer, L_MASK, res['zl'].astype(np.uint8),
                        opacity=0.5)
        labels = res.get('labels')
        L.ensure_labels(self.viewer, L_LABELS,
                        (np.zeros(res['zl'].shape, np.int32) if labels is None
                         else np.asarray(labels).astype(np.int32)), opacity=0.6)

        objs = res['objs']
        P = self._points_of(objs)
        chains = step.chains if step is not None else res['chains']
        claimed = {i for c in chains for i in c}
        L.ensure_points(self.viewer, L_OBJECTS, P,
                        self._origin_colors(objs, claimed), size=4,
                        border_width=0)

        # Seeds are the chains as the FIRST seed phase left them, so the
        # timeline shows what growth started from rather than where it got to.
        seeds = next((s.chains for s in history if s.phase == 'seed'), [])
        L.ensure_paths(self.viewer, L_SEEDS,
                       [P[np.array(c)] for c in seeds if len(c) > 1 and
                        max(c) < len(P)], 1.2, 'white', opacity=0.7)

        acc = step.accepted if step is not None else []
        L.ensure_paths(self.viewer, L_GROWN,
                       [P[[a, b]] for _cid, a, b, _k in acc
                        if a < len(P) and b < len(P)],
                       1.4, (0.2, 1.0, 0.2, 1.0), opacity=0.95)

        wins = step.windows if step is not None else []
        for outcome in _OUTCOMES:
            rects = [self._window_rect(w) for w in wins
                     if (w['outcome'] if w['outcome'] != 'refused'
                         else w['reason']) == outcome]
            L.ensure_shapes(self.viewer, L_WINDOW[outcome], rects, 'polygon',
                            0.6, _OUTCOME_COLORS[outcome], 'transparent',
                            opacity=0.8)

        rel = step.released if step is not None else []
        # The links that were cut, as real segments. Drawing `P[[o, o]]` --
        # the disputed disk against itself -- put a zero-length path in a
        # Shapes layer, which is degenerate geometry as well as invisible.
        L.ensure_paths(self.viewer, L_RELEASED,
                       [P[[o, nb]] for _c, o, nb, _t in rel
                        if o < len(P) and nb < len(P)],
                       1.2, (1.0, 0.6, 0.1, 1.0), opacity=0.9)
        disputed = sorted({o for _c, o, _nb, _t in rel if o < len(P)})
        L.ensure_points(self.viewer, L_DISPUTED,
                        (P[disputed] if disputed
                         else np.empty((0, 2), float)),
                        (1.0, 0.6, 0.1, 1.0), size=8, border_width=0)

        dropped = step.dropped if step is not None else []
        L.ensure_paths(self.viewer, L_PRUNED,
                       [P[np.array(c)] for c, _s in dropped
                        if len(c) > 1 and max(c) < len(P)],
                       1.2, (0.6, 0.05, 0.05, 1.0), opacity=0.9)

        scores = step.scores if step is not None else res['scores']
        ids = sorted(scores) if step is not None else res['ids']
        drawn = [(cid, c) for cid, c in zip(ids, chains)
                 if len(c) > 1 and max(c) < len(P)]
        L.ensure_paths(self.viewer, L_CHAINS,
                       [P[np.array(c)] for _cid, c in drawn], 1.6,
                       self._score_colors([cid for cid, _c in drawn], scores),
                       opacity=0.95)

        if maps is None:
            self._drop_layers(only=_PATCH_LAYERS)
        else:
            lam_map, prom_map = maps
            off = sarc.PATCH_PX / 2.0
            L.ensure_image(self.viewer, L_PROM, prom_map, [0, 20],
                           colormap='viridis', scale=(sarc.STRIDE_PX,) * 2,
                           translate=(off, off), opacity=0.6, visible=False)
            L.ensure_image(self.viewer, L_LAMBDA, lam_map, [1.2, 2.6],
                           colormap='turbo', scale=(sarc.STRIDE_PX,) * 2,
                           translate=(off, off), opacity=0.75)

        # An input, not a result -- built here only so it survives a redraw
        # and stays above the image layers `_show` just (re)created.
        self._ensure_hint_layer()

        self._apply_stage()
        self._fill_table(chains, scores, ids)
        self._describe_step(step_i, step)
        self.result_label.setText(self._summary(res, maps, mask, params))

    @staticmethod
    def _angle_vectors(ang, resp, thresh, stride=8):
        """`resp_ang` as subsampled bars, on the pixels that carry a response.

        Off by default: it is a per-pixel field and drawing all of it is
        unreadable. It is here at all because `stage1` has computed it since
        §20.12 and nothing has ever looked at it.
        """
        if ang is None:
            return np.empty((0, 2, 2), np.float32)
        a = np.asarray(ang, float)
        r = np.asarray(resp, float)
        t = float(np.percentile(r, 99.0)) if thresh is None else float(thresh)
        ys, xs = np.mgrid[0:a.shape[0]:stride, 0:a.shape[1]:stride]
        ys, xs = ys.ravel(), xs.ravel()
        keep = r[ys, xs] >= t
        ys, xs = ys[keep], xs[keep]
        if not ys.size:
            return np.empty((0, 2, 2), np.float32)
        th = np.radians(a[ys, xs])
        half = stride / 2.0
        out = np.empty((ys.size, 2, 2), np.float32)
        out[:, 0, 0] = ys - half * np.sin(th)
        out[:, 0, 1] = xs - half * np.cos(th)
        out[:, 1, 0] = 2 * half * np.sin(th)
        out[:, 1, 1] = 2 * half * np.cos(th)
        return out

    # -------------------------------------------------------------- table ---
    def _fill_table(self, chains, scores, ids):
        t = self.__dict__.get('table')
        if t is None:
            return
        t.setSortingEnabled(False)
        t.setRowCount(len(chains))
        self._row_chains = list(chains)
        for r, (c, cid) in enumerate(zip(chains, ids)):
            s = scores.get(cid, {})
            vals = [cid, len(c),
                    s.get('_bend', float('nan')),
                    s.get('_step_um', float('nan')),
                    s.get('_cv', float('nan')),
                    s.get('direction', float('nan')),
                    s.get('response', float('nan')),
                    s.get('perp', float('nan')),
                    s.get('score', float('nan')),
                    s.get('born', 0),
                    'kept']
            for col, v in enumerate(vals):
                item = QTableWidgetItem()
                if isinstance(v, str):
                    item.setText(v)
                elif isinstance(v, (int, np.integer)):
                    item.setData(Qt.DisplayRole, int(v))
                else:
                    item.setData(Qt.DisplayRole, round(float(v), 3))
                t.setItem(r, col, item)
        t.setSortingEnabled(True)

    def _on_row_selected(self):
        """Centre the camera on the selected chain, so a bad row is findable."""
        t = self.__dict__.get('table')
        rows = t.selectionModel().selectedRows() if t is not None else []
        if not rows or self._last is None:
            return
        chains = getattr(self, '_row_chains', [])
        r = rows[0].row()
        if r >= len(chains):
            return
        objs = self._last[2]['objs']
        pts = np.array([[objs[i]['y'], objs[i]['x']] for i in chains[r]
                        if i < len(objs)], float)
        if pts.size:
            self.viewer.camera.center = (0.0, float(pts[:, 0].mean()),
                                         float(pts[:, 1].mean()))

    # -------------------------------------------------------------- stage ---
    def _apply_stage(self):
        """Show the selected stage over the raw image and hide the rest.

        Visibility is set rather than layers being added or removed, so
        stepping through the pipeline never touches the scenegraph.
        """
        wanted = set(_STAGES[self._stage][1])
        for name in _LAYERS:
            if name in _STAGE_FREE or name not in self.viewer.layers:
                continue
            self.viewer.layers[name].visible = (name == L_RAW or name in wanted)

    def _set_stage(self, idx):
        self._stage = int(np.clip(idx, 0, len(_STAGES) - 1))
        for i, btn in enumerate(self._stage_btns):
            btn.setChecked(i == self._stage)
        self._apply_stage()

    # ------------------------------------------------------------ summary ---
    def _describe_step(self, i, step):
        lbl = self.__dict__.get('step_label')
        if lbl is None:
            return
        if step is None:
            lbl.setText("no history")
            return
        lbl.setText(
            f"iter {step.iteration}  step {i + 1}/{len(self._history)} — "
            f"{step.phase}: +{len(step.accepted)} links, "
            f"+{len(step.added)} objects, {len(step.released)} released, "
            f"{len(step.dropped)} dropped, {len(step.chains)} chains")

    def _summary(self, res, maps, mask, params):
        chains = res['chains']
        objs = res['objs']
        lens = np.array([len(c) for c in chains], float)
        grown = sum(1 for o in objs if o.get('origin') == 'grown')
        Lm = np.array([d for _a, _b, d in res['sarc']], float)
        sc = np.array([v['score'] for v in res['scores'].values()], float)
        mid = (params['seed_kw']['d_lo_um'] + params['seed_kw']['d_hi_um']) / 2
        lines = [
            f"stage 1        : {res.get('kind', '?')}   thr "
            f"{params['thresh']:.4f}" + self.__dict__.get('_sup_note', ''),
            f"objects        : {len(objs)}   ({grown} grown by re-detection, "
            f"{100 * grown / max(len(objs), 1):.0f}%)",
            f"iterations     : {res['iterations']}",
            f"myofibrils     : {len(chains)}"
            + (f"   median {np.median(lens):.0f}, p90 "
               f"{np.percentile(lens, 90):.0f}, longest {lens.max():.0f}"
               if chains else ""),
            f"  of those z-lines, {100 * lens[lens >= 8].sum() / lens.sum():.0f}%"
            f" are in a chain of 8+" if chains else "",
            f"sarcomeres     : {Lm.size}   (+{len(res['bridges'])} bridged "
            f"gaps, not counted)",
            f"chain SL       : {np.median(Lm):.3f} µm" if Lm.size
            else "chain SL       : n/a",
            f"gate midpoint  : {mid:.3f} µm   <- §19.5: quote the SPECTRAL "
            f"length, not this",
            f"score          : median {np.median(sc):.3f}, min {sc.min():.3f}"
            if sc.size else "score          : n/a",
        ]
        if res.get('dir_map') is None:
            lines.append("fibril dir     : off — links are unconstrained in angle")
        else:
            lines.append(
                f"fibril dir     : "
                f"{100 * np.isfinite(res['dir_map']).mean():.0f}% of patches")
        # A hinted run is not comparable with an unhinted one, so the text
        # report has to say which it was -- a screenshot of an unlabelled
        # hinted run is a result nobody can reproduce.
        lock = res.get('dir_lock')
        if lock is None:
            lines.append("direction hints: none — the audited path")
        else:
            lock = np.asarray(lock, bool)
            spec = res.get('dir_spectral')
            filled = (int((lock & ~np.isfinite(np.asarray(spec))).sum())
                      if spec is not None else 0)
            lines.append(
                f"direction hints: {res.get('n_hints', 0)} strokes · "
                f"{int(lock.sum())} / {lock.size} patches locked "
                f"({100 * lock.mean():.0f}%), {filled} of them NaN before"
                f"   <- HINTED RUN, not comparable with an unhinted one")
        hist = res.get('history') or []
        if hist:
            lines.append("")
            lines.append(f"windows        : {sum(len(s.windows) for s in hist)}"
                         f" over {len(hist)} steps")
            counts = {}
            for s in hist:
                for w in s.windows:
                    k = w['outcome'] if w['outcome'] != 'refused' else w['reason']
                    counts[k] = counts.get(k, 0) + 1
            tot = max(sum(counts.values()), 1)
            for k in _OUTCOMES:
                if counts.get(k):
                    lines.append(f"  {k:<14}{counts[k]:6d}  "
                                 f"{100 * counts[k] / tot:4.1f}%")
        if maps is not None:
            lam_map, prom_map = maps
            ok = np.isfinite(lam_map)
            lines += ["",
                      f"patches        : {int(ok.sum())} of "
                      f"{int(np.isfinite(prom_map).sum())} above the 1/f null",
                      f"spectral SL    : {np.nanmedian(lam_map):.3f} µm"
                      f"   <- no tuning parameter" if ok.any()
                      else "spectral SL    : n/a"]
        return "\n".join(x for x in lines if x)

    # -------------------------------------------------------- tab switching -
    def on_shown(self):
        self._visible = True
        # Before any run: this layer is an input.
        self._ensure_hint_layer()
        self._update_hint_status()
        if self._pending is not None:
            payload, self._pending = self._pending, None
            self._show(*payload)

    def on_hidden(self):
        self._visible = False
        self._drop_layers()             # serialises the hints on the way out
        self._save_hints()
