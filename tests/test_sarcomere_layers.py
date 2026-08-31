# -*- coding: utf-8 -*-
"""The Sarcomere tab must not rebuild the scenegraph on every re-run.

Running a detection, changing a parameter and running again used to remove
all seven layers and add them back inside one callback. On Windows that came
back as

    OSError: exception: access violation reading 0x000000000000001C

from inside vispy's glDrawArrays. These tests pin the reuse: the second run updates every layer in place and
removes nothing that both runs produce. Points and Shapes were the last two
still being torn down and rebuilt inside one callback; a run that finds
nothing now empties them instead of removing them.
"""

import numpy as np
import pytest

pytest.importorskip("qtpy")

from napari_pipeline.ui.sarcomere_tab import (
    SarcomereTab, _LAYERS, _PATCH_LAYERS, _STAGES,
    L_RAW, L_RESPONSE, L_MASK, L_OPENED, L_LABELS, L_OBJECTS, L_ORIENT,
    L_LINKS, L_CHAINS, L_LAMBDA, L_PROM, L_REJECT, _RULES,
)

#: The order `_show` builds them in. Patch maps come last because they are
#: built only when the checkbox is on.
BUILD_ORDER = ([L_RAW, L_RESPONSE, L_MASK, L_OPENED, L_LABELS, L_OBJECTS,
                L_ORIENT, L_LINKS]
               + [L_REJECT[r] for r in _RULES]
               + [L_CHAINS, L_PROM, L_LAMBDA])


class _FakeLayer:
    def __init__(self, data, **kw):
        self.data = data
        self.contrast_limits = kw.get('contrast_limits')
        self.face_color = kw.get('face_color')
        self.edge_color = kw.get('edge_color')
        self.edge_width = kw.get('edge_width')
        self.visible = kw.get('visible', True)


class _FakeLayers(dict):
    """Enough of napari's LayerList for _show: `in`, [], remove()."""

    def __init__(self):
        super().__init__()
        self.removed = []

    def remove(self, name):
        self.removed.append(name)
        del self[name]


class _FakeViewer:
    def __init__(self):
        self.layers = _FakeLayers()
        self.added = []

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
    def setText(self, s):
        self.text = s


def _tab(visible=True):
    tab = SarcomereTab.__new__(SarcomereTab)      # no Qt widgets, no GL
    tab.viewer = _FakeViewer()
    tab.result_label = _FakeLabel()
    tab._visible = visible
    tab._pending = None
    tab._stage = len(_STAGES) - 1
    tab._stage_btns = []
    return tab


def _result(n_obj=3):
    rng = np.random.default_rng(0)
    zl = rng.random((32, 32)) > 0.9
    return dict(
        bp=rng.random((32, 32)).astype(np.float32),
        zl=zl,
        opened=zl,
        labels=zl.astype(np.int32),
        objs=[{'y': float(i), 'x': float(i), 'round': i % 2 == 0,
               'ang': float(i * 30 % 180), 'major': 6.0}
              for i in range(n_obj)],
        chains=[list(range(n_obj))] if n_obj > 1 else [],
        sarc=[(0, 1, 1.84)] * max(n_obj - 1, 0),
        bridges=[],
    )


def _maps():
    return (np.full((4, 4), 1.9, np.float32), np.full((4, 4), 12.0, np.float32))


PARAMS = dict(d_lo_um=1.2, d_hi_um=2.6)
IMG = np.linspace(0, 1, 32 * 32, dtype=np.float32).reshape(32, 32)
MASK = np.ones((32, 32), bool)


_DEFAULT = object()   # None is a meaningful value for `maps`


def _run(tab, res=None, maps=_DEFAULT):
    tab._show(IMG, MASK, res if res is not None else _result(),
              _maps() if maps is _DEFAULT else maps, 0.18, PARAMS)


def test_second_run_reuses_the_image_and_labels_layers():
    tab = _tab()
    _run(tab)
    first = list(tab.viewer.added)
    assert [n for _, n in first] == BUILD_ORDER

    tab.viewer.added.clear()
    _run(tab)
    # Nothing at all is rebuilt -- no visual is torn down inside the callback.
    assert tab.viewer.added == []
    assert tab.viewer.layers.removed == []


def test_reused_layer_gets_the_new_data_and_contrast():
    tab = _tab()
    _run(tab)
    src = tab.viewer.layers[L_RAW]
    other = IMG * 10.0
    tab._show(other, MASK, _result(), _maps(), 0.18, PARAMS)
    assert tab.viewer.layers[L_RAW] is src          # same layer object
    assert np.array_equal(src.data, other)
    assert src.contrast_limits[1] > 1.0                  # refreshed, not stale


def test_a_run_with_no_objects_empties_the_vector_layers_without_removing_them():
    tab = _tab()
    _run(tab)
    tab.viewer.layers.removed.clear()
    _run(tab, res=_result(n_obj=0))
    assert tab.viewer.layers.removed == []
    assert len(tab.viewer.layers[L_OBJECTS].data) == 0
    paths, shape_types = tab.viewer.layers[L_CHAINS].data
    assert paths == [] and shape_types == []
    assert L_RAW in tab.viewer.layers


def test_turning_patch_maps_off_removes_only_the_patch_layers():
    tab = _tab()
    _run(tab)
    _run(tab, maps=None)
    assert L_LAMBDA not in tab.viewer.layers
    assert L_PROM not in tab.viewer.layers
    assert L_RAW in tab.viewer.layers and L_MASK in tab.viewer.layers


def test_patch_maps_come_back_when_re_enabled():
    tab = _tab()
    _run(tab, maps=None)
    _run(tab)
    assert L_LAMBDA in tab.viewer.layers and L_PROM in tab.viewer.layers


# ------------------------------------------------------- tab switching ---
def _payload(res=None, maps=_DEFAULT):
    return (IMG, MASK, res if res is not None else _result(),
            _maps() if maps is _DEFAULT else maps, 0.18, PARAMS)


def _finish(tab, payload):
    """The body of the detection worker's `returned` callback."""
    img, mask, res, maps, px, params = payload
    if tab._visible:
        tab._show(img, mask, res, maps, px, params)
    else:
        tab._pending = (img, mask, res, maps, px, params)
        tab.result_label.setText(tab._summary(res, maps, mask, params))


def test_a_detection_finishing_while_hidden_draws_nothing():
    tab = _tab(visible=False)
    _finish(tab, _payload())
    assert tab.viewer.added == []
    assert tab._pending is not None
    assert tab.result_label.text                      # the summary still lands


def test_returning_to_the_tab_draws_the_held_result():
    tab = _tab(visible=False)
    _finish(tab, _payload())
    tab.on_shown()
    assert [n for _, n in tab.viewer.added] == BUILD_ORDER
    assert tab._pending is None                       # drawn once, not twice


def test_leaving_the_tab_drops_every_layer():
    tab = _tab()
    _run(tab)
    tab.on_hidden()
    assert len(tab.viewer.layers) == 0
    assert tab._visible is False


def test_hiding_then_showing_with_nothing_held_is_a_no_op():
    tab = _tab()
    tab.on_hidden()
    tab.on_shown()
    assert tab.viewer.added == []


# ------------------------------------------------------- stage selector ---
# The selector owns layer visibility so that stepping through the pipeline
# never adds or removes a layer -- twenty layers in napari's layer list is
# unusable, and a stage change must not touch the scenegraph either.

def _visible(tab):
    return {n for n in _LAYERS
            if n in tab.viewer.layers and tab.viewer.layers[n].visible}


def test_each_stage_shows_its_own_layers_over_the_raw_image():
    tab = _tab()
    _run(tab, maps=None)
    for i, (_, wanted) in enumerate(_STAGES):
        tab._stage = i
        tab._apply_stage()
        assert _visible(tab) == {L_RAW} | set(wanted), f"stage {i}"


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


def test_the_stage_selector_leaves_the_patch_maps_alone():
    """They are a diagnostic laid over whatever stage is showing, not a stage.

    Their own checkbox is what turns them off, so the selector must not take
    the lambda map's visibility away when you step back to stage 0.
    """
    tab = _tab()
    _run(tab)
    lam_visible = tab.viewer.layers[L_LAMBDA].visible
    tab._stage = 0
    tab._apply_stage()
    assert tab.viewer.layers[L_LAMBDA].visible == lam_visible
    assert L_LAMBDA in _PATCH_LAYERS


def test_orientation_vectors_only_cover_objects_that_have_one():
    """15-25% of objects here carry an orientation; the layer shows only those.

    `_result` alternates `round`, so half of them qualify.
    """
    tab = _tab()
    res = _result(n_obj=4)
    _run(tab, res=res)
    assert len(tab.viewer.layers[L_ORIENT].data) == sum(
        1 for o in res['objs'] if not o['round'])


def test_a_bridged_link_is_coloured_apart_from_a_measured_sarcomere():
    """A bridge spans missed z-disks, so it is not a measured sarcomere."""
    tab = _tab()
    res = _result(n_obj=3)
    res['bridges'] = [(1, 2)]
    _run(tab, res=res)
    colors = tab.viewer.layers[L_LINKS].edge_color
    assert len(colors) == 2
    assert not np.array_equal(colors[0], colors[1])


# ------------------------------------------------------- rejected links ---
def _npaths(layer):
    """How many paths a Shapes layer holds.

    `_paths` hands napari a bare list when it creates the layer and a
    ``(paths, shape_types)`` tuple when it updates one in place, because the
    Shapes setter infers the type from the existing shapes and would fall back
    to 'polygon' on an empty layer. Both forms show up here.
    """
    data = layer.data
    return len(data[0] if isinstance(data, tuple) else data)


class _FakeCheck:
    def __init__(self, on):
        self._on = on

    def isChecked(self):
        return self._on


def test_each_refusal_reason_gets_its_own_layer():
    """The layer-list checkboxes are the filter, so one layer per rule."""
    tab = _tab()
    res = _result(n_obj=6)
    res['rejected'] = {(0, 3): 'bend', (1, 4): 'bend', (2, 5): 'reciprocal'}
    _run(tab, res=res)
    assert _npaths(tab.viewer.layers[L_REJECT['bend']]) == 2
    assert _npaths(tab.viewer.layers[L_REJECT['reciprocal']]) == 1
    # A rule that did not fire keeps an empty layer rather than losing it --
    # removing a visual inside the draw callback is the crash this file exists
    # for, and "none this image" should still read as a row.
    assert L_REJECT['direction'] in tab.viewer.layers
    assert _npaths(tab.viewer.layers[L_REJECT['direction']]) == 0


def test_rejected_links_are_absent_when_nothing_was_recorded():
    tab = _tab()
    _run(tab, res=_result(n_obj=4))          # no 'rejected' key at all
    for r in _RULES:
        assert _npaths(tab.viewer.layers[L_REJECT[r]]) == 0


def test_ends_only_narrows_the_rejected_links_to_chain_ends():
    """§20.11 asked what lies beyond a chain *end*, a narrower question."""
    tab = _tab()
    res = _result(n_obj=6)                    # one chain, 0..5, ends 0 and 5
    res['rejected'] = {(0, 3): 'bend',        # touches end 0  -> kept
                       (2, 4): 'bend'}        # interior only  -> dropped
    tab.ends_only_check = _FakeCheck(False)
    _run(tab, res=res)
    assert _npaths(tab.viewer.layers[L_REJECT['bend']]) == 2
    tab.ends_only_check = _FakeCheck(True)
    _run(tab, res=res)
    assert _npaths(tab.viewer.layers[L_REJECT['bend']]) == 1


# ------------------------------------------------- against real napari ---
# The fake viewer above stores whatever it is handed, so it cannot catch a
# value napari itself rejects. It did not: a bare RGBA 4-tuple for a Shapes
# edge colour raised
#
#     ValueError: Should be the name of a color, an array of colors, or the
#     name of a property
#
# in the GUI while every test here passed, because napari cannot tell one
# RGBA from four colour entries. These build real layer objects -- no viewer,
# so no OpenGL -- and are the guard for anything colour- or dtype-shaped.

def _real_viewer():
    layers = pytest.importorskip("napari.layers")

    class _Layers(dict):
        def remove(self, name):
            del self[name]

    class _Viewer:
        def __init__(self):
            self.layers = _Layers()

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


def _real_tab():
    tab = _tab()
    tab.viewer = _real_viewer()
    return tab


def test_every_layer_survives_real_napari_on_create_and_on_update():
    tab = _real_tab()
    res = _result(n_obj=6)
    res['rejected'] = {(0, 3): 'bend', (2, 5): 'reciprocal'}
    _run(tab, res=res)                   # create
    _run(tab, res=res)                   # update in place
    assert len(tab.viewer.layers) == len(_LAYERS)


def test_an_empty_rejection_layer_does_not_make_napari_warn():
    """A rule that did not fire builds an empty layer on every recompute.

    An empty (0, 4) colour array makes napari warn that the colour "contained
    illegal values" and fall back to black -- harmless, but once per rule per
    recompute in the GUI.
    """
    import warnings
    tab = _real_tab()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(tab, res=_result(n_obj=4))
        _run(tab, res=_result(n_obj=4))
    assert [str(w.message) for w in caught
            if 'edge_color' in str(w.message)] == []


def test_a_single_rgba_is_widened_before_it_reaches_a_shapes_layer():
    """The exact shape of the GUI crash: one colour for two paths."""
    assert SarcomereTab._edge_colors('lime', 3) == 'lime'
    widened = SarcomereTab._edge_colors((1.0, 0.55, 0.0, 1.0), 2)
    assert widened.shape == (2, 4)
    already = np.zeros((5, 4), np.float32)
    assert SarcomereTab._edge_colors(already, 5).shape == (5, 4)
