# -*- coding: utf-8 -*-
"""The Myofibril tab must not rebuild the scenegraph, and must not recompute.

Mirrors `tests/test_sarcomere_layers.py`, for the same reason: running a
detection, changing a parameter and running again used to remove every layer
and add it back inside one callback, which on Windows came back as

    OSError: exception: access violation reading 0x000000000000001C

from inside vispy's glDrawArrays. The layer helpers this tab uses are now the
shared ones in `ui/layers.py`, so these tests and the Sarcomere tab's are
guarding one implementation between them.

Plus the contract that is specific to this tab: **scrubbing the iteration
timeline recomputes nothing.** The whole claim of the timeline is that you are
looking at what the tracer actually did, so a scrub that re-ran the tracer
would be showing you a second opinion.
"""

import numpy as np
import pytest

pytest.importorskip("qtpy")

from napari_pipeline import myofibril as myo
from napari_pipeline.ui.myofibril_tab import (
    MyofibrilTab, _LAYERS, _PATCH_LAYERS, _STAGES, _OUTCOMES,
    L_RAW, L_RESPONSE, L_RESPANG, L_MASK, L_LABELS, L_OBJECTS, L_SEEDS,
    L_GROWN, L_RELEASED, L_DISPUTED, L_PRUNED, L_CHAINS, L_LAMBDA, L_PROM,
    L_HINTS, L_WINDOW,
)

#: The order `_show` builds them in. Patch maps come last because they are
#: built only when the checkbox is on.
BUILD_ORDER = ([L_RAW, L_RESPONSE, L_RESPANG, L_MASK, L_LABELS, L_OBJECTS,
                L_SEEDS, L_GROWN]
               + [L_WINDOW[o] for o in _OUTCOMES]
               + [L_RELEASED, L_DISPUTED, L_PRUNED, L_CHAINS, L_PROM,
                  L_LAMBDA, L_HINTS])


class _FakeLayer:
    def __init__(self, data, **kw):
        self.data = data
        self.contrast_limits = kw.get('contrast_limits')
        self.face_color = kw.get('face_color')
        self.edge_color = kw.get('edge_color')
        self.edge_width = kw.get('edge_width')
        self.visible = kw.get('visible', True)


class _FakeLayers(dict):
    """Enough of napari's LayerList for `_show`: `in`, [], remove()."""

    def __init__(self):
        super().__init__()
        self.removed = []

    def remove(self, name):
        self.removed.append(name)
        del self[name]


class _FakeCamera:
    center = (0.0, 0.0, 0.0)


class _FakeViewer:
    def __init__(self):
        self.layers = _FakeLayers()
        self.added = []
        self.camera = _FakeCamera()

    def _add(self, kind, data, name, **kw):
        self.added.append((kind, name))
        self.layers[name] = _FakeLayer(data, **kw)
        return self.layers[name]

    def add_image(self, data, name=None, **kw):
        return self._add('image', data, name, **kw)

    def add_labels(self, data, name=None, **kw):
        return self._add('labels', data, name, **kw)

    def add_points(self, data, name=None, **kw):
        return self._add('points', data, name, **kw)

    def add_shapes(self, data, shape_type=None, name=None, **kw):
        return self._add('shapes', data, name, **kw)

    def add_vectors(self, data, name=None, **kw):
        return self._add('vectors', data, name, **kw)


class _FakeLabel:
    text = ''

    def setText(self, s):
        self.text = s


class _FakeSpin:
    def __init__(self, v):
        self._v = v

    def value(self):
        return self._v


def _tab(visible=True):
    tab = MyofibrilTab.__new__(MyofibrilTab)     # no Qt widgets, no GL
    tab.viewer = _FakeViewer()
    tab.result_label = _FakeLabel()
    tab.px_spin = _FakeSpin(0.18)
    tab._visible = visible
    tab._pending = None
    tab._last = None
    tab._history = []
    tab._stage = len(_STAGES) - 1
    tab._stage_btns = []
    tab._params = {}
    # The hint store is an input the tab holds itself, never only in a layer.
    tab._hints = {}
    tab._hint_px_um = None
    tab._prev_selection = None
    return tab


PX = 0.18
S = myo.sarc.DEFAULT_SL_UM / PX


def _objs(points):
    return [dict(y=float(y), x=float(x), area=20, skel=2, ang=float('nan'),
                 major=6.0, round=True) for y, x in points]


def _result(n=8, history=True):
    """A real `trace_iterative` result, so the tab is fed what it will get."""
    pts = [(60.0, 20.0 + k * S) for k in range(n)]
    hist = [] if history else None
    res = myo.trace_iterative(_objs(pts), PX, shape=(160, 160),
                              seed_kw=dict(bridge_k=0), history=hist)
    rng = np.random.default_rng(0)
    zl = rng.random((160, 160)) > 0.9
    res.update(resp=rng.random((160, 160)).astype(np.float32),
               resp_ang=rng.random((160, 160)).astype(np.float32) * 180.0,
               zl=zl, labels=zl.astype(np.int32), dir_map=None,
               history=hist or [], kind='annulus', thresh_used=0.113)
    return res


def _maps():
    return (np.full((4, 4), 1.9, np.float32),
            np.full((4, 4), 12.0, np.float32))


PARAMS = dict(thresh=0.113, seed_kw=dict(d_lo_um=1.2, d_hi_um=2.6))
IMG = np.linspace(0, 1, 160 * 160, dtype=np.float32).reshape(160, 160)
MASK = np.ones((160, 160), bool)

_DEFAULT = object()          # None is a meaningful value for `maps`


def _run(tab, res=None, maps=_DEFAULT):
    tab._show(IMG, MASK, res if res is not None else _result(),
              _maps() if maps is _DEFAULT else maps, PX, PARAMS)


# ------------------------------------------------------------ reuse ---
def test_a_second_run_updates_every_layer_and_removes_nothing():
    tab = _tab()
    _run(tab)
    assert [n for _, n in tab.viewer.added] == BUILD_ORDER

    tab.viewer.added.clear()
    _run(tab)
    assert tab.viewer.added == []
    assert tab.viewer.layers.removed == []


def test_a_reused_layer_gets_the_new_data_and_contrast():
    tab = _tab()
    _run(tab)
    src = tab.viewer.layers[L_RAW]
    other = IMG * 10.0
    tab._show(other, MASK, _result(), _maps(), PX, PARAMS)
    assert tab.viewer.layers[L_RAW] is src           # the same layer object
    assert np.array_equal(src.data, other)
    assert src.contrast_limits[1] > 1.0              # refreshed, not stale


def test_a_run_that_finds_nothing_empties_layers_rather_than_removing_them():
    tab = _tab()
    _run(tab)
    tab.viewer.layers.removed.clear()
    _run(tab, res=_result(n=2))                      # below the seed floor
    assert tab.viewer.layers.removed == []
    paths, shape_types = tab.viewer.layers[L_CHAINS].data
    assert paths == [] and shape_types == []
    assert L_RAW in tab.viewer.layers


def test_turning_the_patch_maps_off_removes_only_the_patch_layers():
    tab = _tab()
    _run(tab)
    _run(tab, maps=None)
    assert L_LAMBDA not in tab.viewer.layers
    assert L_PROM not in tab.viewer.layers
    assert L_RAW in tab.viewer.layers and L_MASK in tab.viewer.layers


# ------------------------------------------------------------ stages ---
def _visible(tab):
    return {n for n in _LAYERS
            if n in tab.viewer.layers and tab.viewer.layers[n].visible}


def test_each_stage_shows_its_own_layers_over_the_raw_image():
    tab = _tab()
    _run(tab, maps=None)
    for i, (_, wanted) in enumerate(_STAGES):
        tab._stage = i
        tab._apply_stage()
        # The hint layer is stage-free: you must be able to draw at any
        # stage, so it is excluded from both sides rather than expected.
        assert _visible(tab) - {L_HINTS} == \
            ({L_RAW} | set(wanted)) - set(_PATCH_LAYERS) - {L_RESPANG}, \
            f"stage {i}"


def test_changing_stage_adds_and_removes_nothing():
    tab = _tab()
    _run(tab)
    tab.viewer.added.clear()
    tab.viewer.layers.removed.clear()
    for i in range(len(_STAGES)):
        tab._stage = i
        tab._apply_stage()
    assert tab.viewer.added == []
    assert tab.viewer.layers.removed == []


def test_the_ridge_angle_layer_is_built_but_starts_hidden():
    """A per-pixel field: drawing all of it is unreadable, so it is opt-in.

    It exists at all because `stage1` has computed `resp_ang` since §20.12 and
    nothing in the codebase has ever looked at it.
    """
    tab = _tab()
    _run(tab)
    assert L_RESPANG in tab.viewer.layers
    assert tab.viewer.layers[L_RESPANG].visible is False


# ---------------------------------------------------------- timeline ---
class _FakeSlider:
    """Enough of QSlider for the timeline: a value, a range, no signals."""

    def __init__(self, v=0):
        self._v = v
        self._lo, self._hi = 0, 0
        self.sets = 0

    def value(self):
        return self._v

    def setValue(self, v):
        self._v = int(np.clip(v, self._lo, self._hi))
        self.sets += 1

    def setRange(self, lo, hi):
        self._lo, self._hi = lo, hi

    def blockSignals(self, _b):
        pass


def test_scrubbing_the_timeline_recomputes_nothing():
    """The claim of the timeline is that it shows what the tracer did.

    A scrub that re-ran the tracer would be showing a second opinion, so this
    pins that `_on_step` only redraws: the object list -- which growth would
    have appended to -- is unchanged, and no layer is added or removed.
    """
    tab = _tab()
    tab.step_slider = _FakeSlider()
    tab.step_label = _FakeLabel()
    res = _result()
    _run(tab, res=res)
    before = len(res['objs'])
    n_hist = len(tab._history)
    assert n_hist > 1

    tab.viewer.added.clear()
    tab.viewer.layers.removed.clear()
    for i in range(n_hist):
        tab.step_slider.setValue(i)
        tab._on_step(i)
    assert len(res['objs']) == before
    assert tab.viewer.added == []
    assert tab.viewer.layers.removed == []
    assert len(tab._history) == n_hist


def test_the_timeline_shows_the_snapshot_it_is_scrolled_to():
    tab = _tab()
    tab.step_slider = _FakeSlider()
    tab.step_label = _FakeLabel()
    res = _result()
    _run(tab, res=res)
    for i, step in enumerate(tab._history):
        tab.step_slider.setValue(i)
        tab._on_step(i)
        paths = tab.viewer.layers[L_CHAINS].data
        drawn = paths[0] if isinstance(paths, tuple) else paths
        assert len(drawn) == len([c for c in step.chains if len(c) > 1])


def test_the_step_label_names_the_phase_and_what_it_did():
    tab = _tab()
    tab.step_slider = _FakeSlider()
    tab.step_label = _FakeLabel()
    _run(tab)
    tab.step_slider.setValue(1)
    tab._on_step(1)
    assert 'grow' in tab.step_label.text
    assert 'links' in tab.step_label.text


def test_the_tab_draws_without_a_timeline_widget_at_all():
    """`_step_idx` reads its widget out of __dict__, not with getattr.

    On a QWidget whose ``__init__`` has not run -- which is how these tests
    build the tab -- a missing attribute raises RuntimeError from the C++ side
    instead of returning a default. Same reason `SarcomereTab._ends_only`
    does it.
    """
    tab = _tab()                                   # no step_slider at all
    _run(tab)
    assert L_CHAINS in tab.viewer.layers


# ----------------------------------------------------------- windows ---
def test_each_window_outcome_gets_its_own_layer():
    """The layer-list checkboxes are the filter, so one layer per reason."""
    tab = _tab()
    _run(tab)
    for o in _OUTCOMES:
        assert L_WINDOW[o] in tab.viewer.layers


def test_a_window_rectangle_is_oriented_to_the_chain_axis():
    """An axis-aligned box would misrepresent where the tracer looked.

    The anisotropy is the whole point of the window, so the rectangle has to
    carry the axis: a 45° window is a diamond in image coordinates, not a
    square.
    """
    w = dict(centre=(50.0, 50.0), axis=45.0, along=6.0, across=2.0)
    r = MyofibrilTab._window_rect(w)
    assert r.shape == (4, 2)
    # Long side along 45°, short side across it.
    long_side = np.linalg.norm(r[0] - r[3])
    short_side = np.linalg.norm(r[0] - r[1])
    assert long_side == pytest.approx(12.0, abs=1e-6)
    assert short_side == pytest.approx(4.0, abs=1e-6)
    assert abs(r[0, 0] - r[3, 0]) == pytest.approx(abs(r[0, 1] - r[3, 1]),
                                                   abs=1e-6)


def test_a_grown_object_is_coloured_apart_from_a_detected_one():
    """A re-detected object is the one thing stage 1 never saw."""
    objs = _objs([(0, 0), (0, 10), (0, 20)])
    objs[1]['origin'] = 'grown'
    for o in (objs[0], objs[2]):
        o['origin'] = 'detected'
    colors = MyofibrilTab._origin_colors(objs, claimed={0, 1, 2})
    assert not np.array_equal(colors[0], colors[1])
    assert np.array_equal(colors[0], colors[2])


def test_a_weak_chain_is_drawn_dimmer_than_a_strong_one():
    scores = {0: {'score': 1.0}, 1: {'score': 0.1}}
    c = MyofibrilTab._score_colors([0, 1], scores)
    assert c[0][3] > c[1][3]           # alpha
    assert c[1][0] > c[0][0]           # redder


# ------------------------------------------------- tab switching ---
def test_a_run_finishing_while_hidden_draws_nothing():
    tab = _tab(visible=False)
    payload = (IMG, MASK, _result(), _maps(), PX, PARAMS)
    tab._pending = payload
    tab.result_label.setText(tab._summary(payload[2], payload[3], MASK,
                                          PARAMS))
    assert tab.viewer.added == []
    assert tab.result_label.text


def test_returning_to_the_tab_draws_the_held_result():
    tab = _tab(visible=False)
    tab._pending = (IMG, MASK, _result(), _maps(), PX, PARAMS)
    tab.on_shown()
    # The hint layer comes first: it is an input and `on_shown` builds it
    # before any result exists to draw it over.
    assert [n for _, n in tab.viewer.added] == [L_HINTS] + BUILD_ORDER[:-1]
    assert tab._pending is None                    # drawn once, not twice


def test_leaving_the_tab_drops_every_layer():
    tab = _tab()
    _run(tab)
    tab.on_hidden()
    assert len(tab.viewer.layers) == 0
    assert tab._visible is False


# ---------------------------------------- against real napari ---
# The fake viewer above stores whatever it is handed, so it cannot catch a
# value napari itself rejects -- a bare RGBA 4-tuple for a Shapes edge colour
# raised "Should be the name of a color, an array of colors, or the name of a
# property" in the GUI while every fake-viewer test passed. These build real
# layer objects -- no viewer, so no OpenGL.

def _real_viewer():
    layers = pytest.importorskip("napari.layers")

    class _Layers(dict):
        def remove(self, name):
            del self[name]

    class _Viewer:
        def __init__(self):
            self.layers = _Layers()
            self.camera = _FakeCamera()

        def _a(self, cls, data, name, **kw):
            self.layers[name] = cls(data, name=name, **kw)
            return self.layers[name]

        def add_image(self, d, name=None, **kw):
            return self._a(layers.Image, d, name, **kw)

        def add_labels(self, d, name=None, **kw):
            return self._a(layers.Labels, d, name, **kw)

        def add_points(self, d, name=None, **kw):
            return self._a(layers.Points, d, name, **kw)

        def add_vectors(self, d, name=None, **kw):
            return self._a(layers.Vectors, d, name, **kw)

        def add_shapes(self, d, shape_type=None, name=None, **kw):
            return self._a(layers.Shapes, d, name, shape_type=shape_type, **kw)

    return _Viewer()


def test_every_layer_survives_real_napari_on_create_and_on_update():
    tab = _tab()
    tab.viewer = _real_viewer()
    res = _result()
    _run(tab, res=res)                    # create
    _run(tab, res=res)                    # update in place
    assert len(tab.viewer.layers) == len(_LAYERS)


def test_an_empty_window_layer_does_not_make_napari_warn():
    """Most reasons do not fire on most images, so most layers are empty.

    An empty (0, 4) colour array makes napari warn that the colour "contained
    illegal values" and fall back to black -- harmless, but once per reason
    per recompute in the GUI, and there are eleven of them.
    """
    import warnings
    tab = _tab()
    tab.viewer = _real_viewer()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(tab)
        _run(tab)
    assert [str(w.message) for w in caught
            if 'color' in str(w.message).lower()] == []


# ------------------------------------------- the no-black-boxes contract ---
def test_every_tracer_parameter_is_reachable_from_the_tab():
    """No parameter is hard-coded out of reach — that is the whole brief.

    A knob without a control is a black box by another name, and the failure
    mode is silent: you add a parameter, the tab keeps passing the old
    default, and the slider you thought you were moving is not the one the
    tracer read. Checked against the signature rather than against a list, so
    it cannot go stale.

    The exemptions are the arguments the compute path supplies from the image
    itself rather than from a widget.
    """
    import inspect
    from pathlib import Path

    supplied = {'objs', 'resp', 'resp_ang', 'shape', 'dir_map', 'dir_lock',
                'history', 'sl_um', 'dir_stride', 'dir_off', 'dir_tol',
                'weights', 'seed_kw'}
    src = Path('napari_pipeline/ui/myofibril_tab.py').read_text(
        encoding='utf-8')
    names = set(inspect.signature(myo.trace_iterative).parameters) - supplied
    missing = [n for n in sorted(names) if f"'{n}'" not in src]
    assert missing == [], f"no control for: {missing}"

    # ...and the six score weights, which reach the tracer through `weights`.
    for term in myo.DEFAULT_WEIGHTS:
        assert f"'w_{term}'" in src, f"no weight slider for: {term}"


def test_a_released_link_is_drawn_as_a_segment_not_a_zero_length_path():
    """A degenerate path is invisible AND is bad geometry for a Shapes layer.

    `released` used to carry only the disputed disk, so the layer drew
    ``P[[o, o]]`` -- a path from a point to itself. It showed nothing and put
    zero-length primitives into vispy.
    """
    long_ = [(60.0, 20.0 + k * S) for k in range(6)]
    short = [(60.0 + k * S, 20.0 + 7 * S) for k in range(4)]
    hist = []
    res = myo.trace_iterative(_objs(long_ + short), PX, shape=(300, 300),
                              seed_kw=dict(bridge_k=0), history=hist)
    rel = [r for s in hist for r in s.released]
    assert rel, "this geometry is meant to force a contention"
    for _cid, obj, neighbour, _to in rel:
        assert obj != neighbour
        a = res['objs'][obj]
        b = res['objs'][neighbour]
        assert (a['y'], a['x']) != (b['y'], b['x'])


# --------------------------------------------------- direction hints ---
# The hint layer is the one INPUT layer this tab owns, so it breaks two of
# the assumptions every other layer here rests on: it must exist before any
# run, and what is drawn on it must survive `on_hidden` dropping every layer.

def _hinted(tmp_path, visible=True):
    tab = _tab(visible=visible)
    tab._output_dir = tmp_path
    tab._file_path = tmp_path / 'x_segmented.tiff'
    tab._idx = 0
    tab._stack = None
    return tab


def test_the_hint_layer_exists_before_any_run(tmp_path):
    """Being unable to draw until you have run once is backwards."""
    tab = _hinted(tmp_path)
    tab.on_shown()
    assert L_HINTS in tab.viewer.layers
    assert [n for _, n in tab.viewer.added] == [L_HINTS]


def test_hints_survive_leaving_and_returning_to_the_tab(tmp_path):
    """`on_hidden` drops every layer — the strokes must not go with them."""
    tab = _hinted(tmp_path)
    tab.on_shown()
    stroke = np.array([[64.0, 0.0], [64.0, 300.0]])
    tab.viewer.layers[L_HINTS].data = [stroke]

    tab.on_hidden()
    assert L_HINTS not in tab.viewer.layers
    assert list(tab._hints) == ['x_segmented.tiff#0']

    tab.on_shown()
    back = tab.viewer.layers[L_HINTS].data
    back = back[0] if isinstance(back, tuple) else back
    assert len(back) == 1 and np.allclose(back[0], stroke)


def test_the_strokes_are_autosaved_beside_the_outputs(tmp_path):
    from napari_pipeline import dir_hints as dh
    tab = _hinted(tmp_path)
    tab.on_shown()
    tab.viewer.layers[L_HINTS].data = [np.array([[64.0, 0.0], [64.0, 300.0]])]
    tab.on_hidden()
    assert (tmp_path / dh.STORE_NAME).exists()
    assert list(dh.load(tmp_path / dh.STORE_NAME)) == ['x_segmented.tiff#0']


def test_a_run_keeps_the_hint_layer_and_adds_it_only_once(tmp_path):
    """The scenegraph contract, extended to the one layer built out of band."""
    tab = _hinted(tmp_path)
    tab.on_shown()
    tab.viewer.added.clear()
    _run(tab)
    assert L_HINTS not in [n for _, n in tab.viewer.added]   # already there
    tab.viewer.added.clear()
    tab.viewer.layers.removed.clear()
    _run(tab)
    assert tab.viewer.added == [] and tab.viewer.layers.removed == []
