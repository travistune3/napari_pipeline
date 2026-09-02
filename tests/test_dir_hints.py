# -*- coding: utf-8 -*-
"""Hand-drawn fibril axes: the grid, the authority, and the guarantee.

`napari_pipeline.dir_hints` exists because both halves of AUDIT §21.8-§21.12
route through one array, `dir_map`: where myofibrils run in parallel their
lateral packing lands in the same spectral band as the striation, so the
argmax can name the packing direction and `trace`'s ``direction`` rule then
*endorses* a chain laid across the bundle; and where the map is NaN -- 67% of
chains, §21.10 -- nothing constrains at all.

What is pinned here, in the order it matters:

* **``dir_lock=None`` changes not one link.** The same guarantee ``history``
  and ``record`` already carry: the audited path stays the audited path.
* **the raster lands on `fibril_direction`'s own grid**, to the cell, or a
  hint governs the wrong patches;
* **a locked patch is absolute**: ``dir_yields`` does not fire against it
  (§21.12), it speaks where the spectrum is NaN, and it speaks where no patch
  is *centred* -- the deliberate departure from §20.15's rescue-only
  contract, which is the half of the fix that reaches the two thirds of the
  image the spectrum has no opinion about.
"""

import numpy as np
import pytest

from napari_pipeline import dir_hints as dh
from napari_pipeline import myofibril as myo
from napari_pipeline import sarcomere as sarc


PX = 0.18
S = sarc.DEFAULT_SL_UM / PX          # ~10.2 px, the measured z-disk spacing


def _objs(points):
    return [dict(y=float(y), x=float(x), area=20, skel=2, ang=float('nan'),
                 major=6.0, round=True) for y, x in points]


def _row(n=8, y=160.0, x0=40.0):
    return [(y, x0 + k * S) for k in range(n)]


def _cell(y, x, stride=sarc.STRIDE_PX, off=sarc.PATCH_PX / 2.0):
    """The cell `trace`'s nearest-centre lookup would consult for a point."""
    return int(round((y - off) / stride)), int(round((x - off) / stride))


# ------------------------------------------------------------- the grid ---
def test_the_raster_grid_is_fibril_directions_grid():
    """Off by one cell and a hint governs the wrong patches."""
    img = np.random.default_rng(0).random((256, 320)).astype(np.float32)
    ang, _prom = sarc.fibril_direction(img, PX)
    h_ang, lock = dh.rasterize([[[10, 10], [200, 300]]], img.shape, PX)
    assert h_ang.shape == ang.shape == lock.shape
    assert h_ang.shape == dh.grid_shape(img.shape)


def test_a_cells_angle_is_its_segments_tangent():
    """One convention: atan2(dy, dx) mod 180, as `myofibril._ang`.

    Mixing this with `regionprops`' row-axis convention silently inverted the
    perpendicularity rule once already (§20.2).
    """
    for (p0, p1), want in ((([64, 0], [64, 300]), 0.0),      # along a row
                           (([0, 96], [300, 96]), 90.0),     # down a column
                           (([0, 0], [300, 300]), 45.0)):
        ang, lock = dh.rasterize([{'points': [p0, p1], 'width_um': 8.0}],
                                 (320, 320), PX)
        assert lock.any(), (p0, p1)
        assert np.allclose(ang[lock], want)


def test_the_nearest_segment_wins_where_two_strokes_overlap():
    """A narrow hint drawn over a wide one is not swallowed by it."""
    # The wide stroke is horizontal and covers both centre rows; the narrow
    # one runs diagonally along row 96 only and is nearer to it.
    wide = {'points': [[64, 0], [64, 320]], 'width_um': 20.0}
    narrow = {'points': [[86, 0], [106, 320]], 'width_um': 6.0}
    ang, lock = dh.rasterize([wide, narrow], (320, 320), PX)
    row64, row96 = _cell(64.0, 64.0)[0], _cell(96.0, 96.0)[0]
    assert lock[row64].all() and lock[row96].all()
    assert np.allclose(ang[row64], 0.0)          # the wide stroke keeps its own
    assert (ang[row96] > 1.0).all()              # the narrow one keeps row 96


def test_a_single_click_names_no_direction():
    """A one-point polyline has no tangent, so it is not a hint."""
    _ang, lock = dh.rasterize([{'points': [[64, 64]], 'width_um': 20.0}],
                              (320, 320), PX)
    assert not lock.any()


def test_a_narrow_hint_that_misses_every_patch_centre_locks_nothing():
    """The grid is coarse — this is what the tab's lock count is for."""
    _ang, lock = dh.rasterize([{'points': [[50, 0], [50, 320]],
                                'width_um': 4.0}], (320, 320), PX)
    assert lock.sum() == 0          # 50 px is 14 from the nearest centre row


# ----------------------------------------------------------------- merge ---
def test_merge_overwrites_only_where_locked_and_never_mutates():
    dir_map = np.full((5, 5), 12.0, np.float32)
    ang = np.full((5, 5), 77.0, np.float32)
    lock = np.zeros((5, 5), bool)
    lock[2, 2] = True
    out, out_lock = dh.merge(dir_map, ang, lock)
    assert out[2, 2] == 77.0
    assert (np.delete(out.ravel(), 12) == 12.0).all()
    assert (dir_map == 12.0).all()          # the caller's array is untouched
    assert out_lock[2, 2] and out_lock.sum() == 1


def test_merge_with_no_map_at_all_makes_the_hints_the_whole_map():
    """§21.10: two thirds of chains sit where the spectrum says nothing."""
    ang = np.full((3, 3), 30.0, np.float32)
    lock = np.zeros((3, 3), bool)
    lock[1, 1] = True
    out, out_lock = dh.merge(None, ang, lock)
    assert out[1, 1] == 30.0
    assert np.isnan(out[0, 0])
    assert out_lock.sum() == 1


def test_a_locked_cell_with_no_angle_does_not_claim_authority():
    ang = np.full((3, 3), np.nan, np.float32)
    lock = np.ones((3, 3), bool)
    _out, out_lock = dh.merge(None, ang, lock)
    assert out_lock.sum() == 0


def test_a_raster_for_the_wrong_image_shape_is_refused():
    ang = np.zeros((3, 3), np.float32)
    lock = np.zeros((3, 3), bool)
    with pytest.raises(ValueError):
        dh.merge(np.zeros((5, 5), np.float32), ang, lock)


# ------------------------------------------------------------- the deal ---
def _locked_map(shape, cells, angle):
    """A dir_map that is NaN everywhere except ``cells``, plus its lock."""
    h, w = dh.grid_shape(shape)
    ang = np.full((h, w), np.nan, np.float32)
    lock = np.zeros((h, w), bool)
    for i, j in cells:
        ang[i, j] = angle
        lock[i, j] = True
    return ang, lock


def test_dir_lock_none_changes_not_one_link():
    """The audited path stays the audited path."""
    objs = _objs(_row(8))
    a = sarc.trace(objs, PX, shape=(320, 320))
    b = sarc.trace(objs, PX, shape=(320, 320), dir_lock=None)
    assert a == b
    c = myo.trace_iterative(objs, PX, shape=(320, 320),
                            seed_kw=dict(bridge_k=0))
    d = myo.trace_iterative(objs, PX, shape=(320, 320), dir_lock=None,
                            seed_kw=dict(bridge_k=0))
    assert c['chains'] == d['chains'] and c['sarc'] == d['sarc']


def test_a_lock_without_the_map_it_was_merged_into_is_refused():
    _ang, lock = _locked_map((320, 320), [(4, 2)], 90.0)
    with pytest.raises(ValueError):
        sarc.trace(_objs(_row(8)), PX, shape=(320, 320), dir_lock=lock)


def test_a_locked_patch_vetoes_even_though_the_chain_disagrees_with_it():
    """§21.12, and the behaviour most likely to regress.

    ``dir_yields`` lets a chain overrule the direction map when the chain
    *disagrees* with it — which is also the signature of a chain running the
    wrong way, so the more wrong a chain is the more readily the one rule
    that would stop it disarms itself. Against a hand-drawn axis it must not
    fire at all.

    The geometry: a row of z-disks with the map silent except at one patch,
    which names the crossing direction. The chain reaches that patch with an
    arm that departs from it by 90°, so ``dir_yields`` rescues the link —
    unless the patch is locked.
    """
    objs = _objs(_row(8))
    ang, lock = _locked_map((320, 320), [_cell(160.0, 40.0 + 5.5 * S)], 90.0)
    kw = dict(px_um=PX, shape=(320, 320), dir_map=ang, dir_yields=True,
              bridge_k=0)
    rescued, _s, _b = sarc.trace(objs, **kw)
    vetoed, _s, _b = sarc.trace(objs, dir_lock=lock, **kw)
    assert max(len(c) for c in rescued) == 8      # dir_yields let it through
    assert max(len(c) for c in vetoed) < 8        # the stroke stopped it


def test_a_locked_patch_speaks_where_the_map_is_nan_and_off_centre():
    """The §20.15 departure, stated as a test.

    ``dir_offset`` normally returns NaN when no patch is *centred* on the
    link, so a covering patch can only overrule a veto and never create one.
    A hand-drawn axis is not the weak evidence an off-centre spectral
    estimate is, so it speaks from a covering patch — and from ground the
    spectrum left NaN.
    """
    objs = _objs(_row(8))
    mid_x = 40.0 + 1.5 * S                       # ~55 px
    nearest = _cell(160.0, mid_x)
    covering = (nearest[0], nearest[1] - 1)      # covers it, is not centred
    assert covering != nearest
    ang, lock = _locked_map((320, 320), [covering], 90.0)
    kw = dict(px_um=PX, shape=(320, 320), dir_map=ang, bridge_k=0)

    ignored, _s, _b = sarc.trace(objs, **kw)     # rescue-only: no opinion
    heard, _s, _b = sarc.trace(objs, dir_lock=lock, **kw)
    assert max(len(c) for c in ignored) == 8
    assert max(len(c) for c in heard) < 8


def test_the_iterative_tracer_hears_a_lock_through_its_seed():
    """`trace_iterative` passes ``dir_lock`` to the seeding `sarcomere.trace`."""
    objs = _objs(_row(8))
    ang, lock = _locked_map((320, 320), [_cell(160.0, 40.0 + 5.5 * S)], 90.0)
    kw = dict(px_um=PX, shape=(320, 320), dir_map=ang,
              seed_kw=dict(bridge_k=0, dir_yields=True))
    free = myo.trace_iterative(objs, **kw)
    held = myo.trace_iterative(objs, dir_lock=lock, **kw)
    assert max(len(c) for c in free['chains']) == 8
    # The stroke cuts the run where it covers it, and what is left is below
    # the seeding floor -- so nothing is seeded at all.
    assert sum(len(c) for c in held['chains']) < 8


def test_the_iterative_tracers_own_lookup_honours_a_lock():
    """`_Ctx.dir_offset_at` is what growth and the score term both read."""
    objs = _objs(_row(8))
    mid = np.array([160.0, 40.0 + 1.5 * S])
    nearest = _cell(mid[0], mid[1])
    covering = (nearest[0], nearest[1] - 1)
    ang, lock = _locked_map((320, 320), [covering], 90.0)

    def ctx(dir_lock):
        return myo._Ctx(objs, PX, None, None, 0.1, ang, sarc.STRIDE_PX,
                        sarc.PATCH_PX / 2.0, sarc.DIR_TOL_DEG,
                        myo.DEFAULT_WEIGHTS, myo.N_REF, myo.CV_REF, myo.FIT_K,
                        S, (320, 320), set(), dir_lock=dir_lock)

    assert ctx(None).dir_offset_at(mid, 0.0) is None        # rescue-only
    assert ctx(lock).dir_offset_at(mid, 0.0) == pytest.approx(90.0)


# --------------------------------------------------------------- storage ---
def test_a_store_round_trips_with_two_widths(tmp_path):
    p = tmp_path / dh.STORE_NAME
    store = {dh.key('/some/where/i61q_nodox_segmented.tiff', 7): [
        {'points': [[10.0, 20.0], [30.0, 40.0]], 'width_um': 4.0},
        {'points': [[1.0, 2.0], [3.0, 4.0], [5.0, 9.0]], 'width_um': 11.5}]}
    dh.save(p, store, px_um=PX)
    back = dh.load(p)
    assert list(back) == ['i61q_nodox_segmented.tiff#7']
    got = back['i61q_nodox_segmented.tiff#7']
    assert [s['width_um'] for s in got] == [4.0, 11.5]
    assert np.allclose(got[1]['points'], [[1, 2], [3, 4], [5, 9]])
    # A hint is drawn in pixels and its width stated in microns, so the store
    # records what it was drawn at rather than rescaling silently.
    assert dh.store_pixel_size(p) == pytest.approx(PX)


def test_a_missing_or_unreadable_store_is_empty_rather_than_an_error(tmp_path):
    assert dh.load(tmp_path / 'nope.json') == {}
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json', encoding='utf-8')
    assert dh.load(bad) == {}
    assert dh.store_pixel_size(bad) is None


def test_an_emptied_key_is_dropped_rather_than_stored_empty(tmp_path):
    p = tmp_path / dh.STORE_NAME
    dh.save(p, {'a#0': [], 'b#1': [{'points': [[0, 0], [5, 5]]}]})
    assert list(dh.load(p)) == ['b#1']
