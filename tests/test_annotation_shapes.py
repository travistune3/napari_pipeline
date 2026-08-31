# -*- coding: utf-8 -*-
"""Guards on annotation-array shape.

The two datasets are 1022x1022 (CF) and 1024x1024 (CM), and annotations live
inside the classifier .pkl keyed by absolute path, so a model can carry a key
that matches a differently-sized image. Before these guards that produced

    ValueError: could not broadcast input array from shape (1022,1022)
                into shape (1024,1024)

from inside the annotation-collection path, naming neither annotations nor the
size mismatch.
"""

import numpy as np
import pytest

from napari_pipeline.pixel_classifier import PixelClassifier

CF_SHAPE = (1022, 1022)
CM_SHAPE = (1024, 1024)


def _clf_with(path, shape):
    clf = PixelClassifier()
    clf.add_annotations(path, np.zeros((*shape, 3), np.uint8))
    return clf


def test_matching_shape_is_returned():
    clf = _clf_with('/data/a.tif', CF_SHAPE)
    ann = clf.get_annotations('/data/a.tif', expected_shape=CF_SHAPE)
    assert ann is not None and ann.shape == (*CF_SHAPE, 3)


def test_mismatched_shape_is_refused():
    clf = _clf_with('/data/a.tif', CF_SHAPE)
    assert clf.get_annotations('/data/a.tif', expected_shape=CM_SHAPE) is None


def test_mismatch_does_not_delete_the_stored_array():
    """Refusing must not be destructive: the annotations still belong to
    whichever image really has that shape."""
    clf = _clf_with('/data/a.tif', CF_SHAPE)
    clf.get_annotations('/data/a.tif', expected_shape=CM_SHAPE)
    assert clf.get_annotations('/data/a.tif', expected_shape=CF_SHAPE) is not None
    assert clf.annotation_keys() == ['/data/a.tif']


def test_no_expected_shape_keeps_the_old_behaviour():
    clf = _clf_with('/data/a.tif', CF_SHAPE)
    assert clf.get_annotations('/data/a.tif').shape == (*CF_SHAPE, 3)


def test_missing_key_is_none_either_way():
    clf = _clf_with('/data/a.tif', CF_SHAPE)
    assert clf.get_annotations('/data/other.tif') is None
    assert clf.get_annotations('/data/other.tif', expected_shape=CF_SHAPE) is None


def test_add_annotations_still_rejects_a_wrong_channel_count():
    clf = PixelClassifier()
    with pytest.raises(ValueError):
        clf.add_annotations('/data/a.tif', np.zeros((*CF_SHAPE, 4), np.uint8))


def test_collect_skips_a_stale_layer_instead_of_raising():
    """The reported crash, reproduced against the real method.

    A stand-in for the napari Labels layer is enough: _collect_annotations_2d
    only reads `.data`, and the failure was pure numpy broadcasting.
    """
    pytest.importorskip("qtpy")   # the suite stays runnable without Qt
    from napari_pipeline.ui.segment_tab import SegmentTab

    class _FakeLayer:
        def __init__(self, shape):
            self.data = np.ones(shape, np.int32)

    tab = SegmentTab.__new__(SegmentTab)          # no Qt, no viewer
    tab._layer_shape = CM_SHAPE
    tab._annotation_layers = {
        'ecm': _FakeLayer(CM_SHAPE),
        'cell': _FakeLayer(CF_SHAPE),             # stale, the size that crashed
        'adhesion': _FakeLayer(CM_SHAPE),
    }
    out = SegmentTab._collect_annotations_2d(tab)

    assert out.shape == (*CM_SHAPE, 3)
    assert out[:, :, 0].any(), "ECM channel should be collected"
    assert not out[:, :, 1].any(), "stale Cell layer must be skipped, not merged"
    assert out[:, :, 2].any(), "Adhesion channel should be collected"


def test_collect_without_a_recorded_shape_falls_back():
    pytest.importorskip("qtpy")
    from napari_pipeline.ui.segment_tab import SegmentTab

    class _FakeLayer:
        def __init__(self, shape):
            self.data = np.ones(shape, np.int32)

    tab = SegmentTab.__new__(SegmentTab)
    tab._layer_shape = None
    tab._annotation_layers = {k: _FakeLayer(CF_SHAPE)
                              for k in ('ecm', 'cell', 'adhesion')}
    out = SegmentTab._collect_annotations_2d(tab)
    assert out.shape == (*CF_SHAPE, 3)


# --------------------------------------------------------------------------
# §18b: the reported sequence -- load an image, Browse to the other project,
# load an image of a different size.
# --------------------------------------------------------------------------

class _FakeViewer:
    """Enough napari Viewer for the layer bookkeeping under test."""

    class _Layers(dict):
        def remove(self, name):
            del self[name]

    def __init__(self):
        self.layers = self._Layers()
        self.status = ''


class _FakeLabels:
    def __init__(self, name, data):
        self.name = name
        self.data = data


def _tab_with_fake_layers(monkeypatch, viewer):
    """A SegmentTab with layer creation stubbed, so no Qt or GL is needed."""
    from napari_pipeline.ui import segment_tab as st

    def _fake_ensure(v, name, data, **kw):
        layer = _FakeLabels(name, np.asarray(data))
        v.layers[name] = layer
        return layer

    monkeypatch.setattr(st, '_ensure_labels_layer', _fake_ensure)

    tab = st.SegmentTab.__new__(st.SegmentTab)
    tab.viewer = viewer
    tab._annotation_layers = {}
    tab._prediction_layers = {}
    tab._layer_shape = None
    tab._connect_paint_events = lambda: None
    return tab, st


def test_layers_are_rebuilt_when_the_image_size_changes(monkeypatch):
    pytest.importorskip("qtpy")
    viewer = _FakeViewer()
    tab, st = _tab_with_fake_layers(monkeypatch, viewer)

    st.SegmentTab._create_all_layers(tab, *CF_SHAPE)
    assert tab._layer_shape == CF_SHAPE
    assert all(l.data.shape == CF_SHAPE for l in tab._annotation_layers.values())

    st.SegmentTab._create_all_layers(tab, *CM_SHAPE)
    assert tab._layer_shape == CM_SHAPE
    # Every layer moved together -- no split state for _collect to trip over.
    shapes = {l.data.shape for l in tab._annotation_layers.values()}
    shapes |= {l.data.shape for l in tab._prediction_layers.values()}
    assert shapes == {CM_SHAPE}
    out = st.SegmentTab._collect_annotations_2d(tab)
    assert out.shape == (*CM_SHAPE, 3)


def test_mis_sized_saved_annotations_do_not_reach_the_layers(monkeypatch):
    pytest.importorskip("qtpy")
    viewer = _FakeViewer()
    tab, st = _tab_with_fake_layers(monkeypatch, viewer)
    stale = np.ones((*CF_SHAPE, 3), np.uint8)

    st.SegmentTab._create_all_layers(tab, *CM_SHAPE, saved_ann=stale)

    assert tab._layer_shape == CM_SHAPE
    assert all(l.data.shape == CM_SHAPE for l in tab._annotation_layers.values())
    assert not any(l.data.any() for l in tab._annotation_layers.values()), \
        "a mis-sized annotation array must be dropped, not partially applied"
