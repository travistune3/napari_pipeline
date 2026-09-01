# -*- coding: utf-8 -*-
"""The tracing rules, on synthetic z-lines where the right answer is known.

These pin the three things that were wrong against Cao et al. (2023) Fig. 4g:

* orientation and "round" come from the **skeleton**, as the paper says, not
  from the ellipse major axis;
* the connection angle and the z-line angle are in the **same** convention, so
  the crowded-region perpendicularity rule keeps links that run across a
  z-line instead of along it;
* chain endpoints get the closing pass of the paper's Fig. 4f.

and the two deliberate departures from it: `fibril_direction` supplies an
orientation constraint that this data's round z-lines cannot, and
`trace(reciprocal=True)` asks for that constraint from both ends of a link,
answering it from the neighbourhood when the object itself cannot.
"""

import numpy as np
import pytest
from scipy import ndimage as ndi

from napari_pipeline import sarcomere as sarc


PX = 0.18                       # the CM dataset's pixel size
SL_PX = sarc.DEFAULT_SL_UM / PX  # about 10 px, the measured z-disk spacing


def _bar(canvas, cy, cx, length=7, thick=3):
    """A z-disk: `length` px along the z-line, `thick` px across it.

    The measured CM z-disks are 6-8 px by 3.5 px, spaced about 10 px.
    """
    canvas[int(cy) - thick // 2:int(cy) - thick // 2 + thick,
           int(cx) - length // 2:int(cx) - length // 2 + length] = True
    return canvas


# ------------------------------------------------------------- features ---
def test_a_short_z_disk_is_round_and_carries_no_orientation():
    """Cao's test is the skeleton length, and it disagrees with the ellipse.

    A 5 x 3 px disk skeletonises to 3 px, under Cao's 0.71 um = 3.9 px, so it
    is round and has no orientation -- while its ellipse major axis is 4.5 px,
    over the same threshold. Reading "round" off the major axis, as this used
    to, is what let a meaningless angle into the tracing rules.
    """
    a = np.zeros((120, 120), bool)
    for k in range(3):
        _bar(a, 20 + k * SL_PX, 60, length=5, thick=3)
    objs, _ = sarc.zline_objects(a, PX)

    assert len(objs) == 3
    assert all(o['skel'] < 0.71 / PX for o in objs)
    assert all(o['round'] for o in objs)
    assert all(np.isnan(o['ang']) for o in objs)
    assert all(o['major'] > 0.71 / PX for o in objs)


def test_a_long_z_line_keeps_its_orientation_in_the_connection_convention():
    a = np.zeros((60, 60), bool)
    a[29:32, 10:50] = True                    # long, running along x
    objs, _ = sarc.zline_objects(a, PX)
    assert len(objs) == 1 and not objs[0]['round']
    # atan2(dy, dx) from the column axis: a bar along x is 0 deg, and a
    # connection running along x is 0 deg too. These have to agree.
    assert objs[0]['ang'] == pytest.approx(0.0, abs=2.0)

    b = np.zeros((60, 60), bool)
    b[10:50, 29:32] = True                    # the same bar, rotated 90 deg
    objs, _ = sarc.zline_objects(b, PX)
    assert objs[0]['ang'] == pytest.approx(90.0, abs=2.0)


# --------------------------------------------------------------- tracing ---
def _objs(points, ang=np.nan, round_=True, area=20):
    return [dict(y=float(y), x=float(x), area=area, skel=2,
                 ang=ang, major=6.0, round=round_) for y, x in points]


def test_reciprocal_support_rejects_an_isolated_pair():
    """Two blobs a sarcomere apart and nothing else are not a myofibril.

    Neither has an orientation, neither has a z-disk on its far side, so
    neither end can show a fibril axis. Cao's rules alone accept it.
    """
    pair = _objs([(60, 60), (60 + SL_PX, 60)])
    assert len(sarc.trace(pair, PX, reciprocal=False)[1]) == 1
    assert sarc.trace(pair, PX, reciprocal=True)[1] == []

    # A third disk continuing the line supplies the missing support at both
    # ends of the middle link, and the whole run connects.
    run = _objs([(60 + k * SL_PX, 60) for k in range(4)])
    assert len(sarc.trace(run, PX, reciprocal=True)[0][0]) == 4


def test_reciprocal_support_needs_the_neighbour_on_the_far_side():
    """"Collinear" is signed: a neighbour alongside is not support."""
    beside = _objs([(60, 60), (60 + SL_PX, 60), (60, 60 + SL_PX)])
    assert sarc.trace(beside, PX, reciprocal=True)[1] == []


def test_four_collinear_z_disks_are_the_smallest_myofibril():
    """The minimum this rule can seed, stated outright.

    Both ends of a seed link need a z-disk beyond them, so a run of three has
    no link either of whose ends is supported and yields nothing. Four is the
    floor -- three sarcomeres, about 5.5 um. Anything shorter is indistinguish-
    able from two blobs that happen to sit a sarcomere apart, which is the
    whole point of the test.
    """
    three = _objs([(60 + k * SL_PX, 60) for k in range(3)])
    assert sarc.trace(three, PX, reciprocal=True)[1] == []
    assert len(sarc.trace(three, PX, reciprocal=False)[1]) == 2

    four = _objs([(60 + k * SL_PX, 60) for k in range(4)])
    assert len(sarc.trace(four, PX, reciprocal=True)[0][0]) == 4


def test_an_own_orientation_is_support_without_any_neighbour():
    """A z-line that is long enough to point somewhere speaks for itself."""
    across = _objs([(60, 60), (60 + SL_PX, 60)], ang=0.0, round_=False)
    assert len(sarc.trace(across, PX, reciprocal=True)[1]) == 1
    # ... and rejects a link running along its own length.
    along = _objs([(60, 60), (60, 60 + SL_PX)], ang=0.0, round_=False)
    assert sarc.trace(along, PX, reciprocal=True)[1] == []


def test_a_straight_run_of_z_lines_becomes_one_chain():
    objs = _objs([(20 + k * SL_PX, 60) for k in range(8)])
    chains, sarcs, _ = sarc.trace(objs, PX)
    assert len(chains) == 1 and len(chains[0]) == 8
    assert len(sarcs) == 7
    assert np.median([s[2] for s in sarcs]) == pytest.approx(
        sarc.DEFAULT_SL_UM, abs=0.02)


def test_a_link_along_a_z_line_is_rejected_in_a_crowded_region():
    """Cao's step 13. The bug this pins was a 90 deg convention mismatch that
    inverted the test, so the rule kept exactly the links it should reject."""
    # Two elongated z-lines lying side by side along x, one sarcomere apart
    # *along their own length*: the connection runs along the z-line, not
    # across it, so it is not a sarcomere.
    along = _objs([(60, 60), (60, 60 + SL_PX)], ang=0.0, round_=False)
    across = _objs([(60, 60), (60 + SL_PX, 60)], ang=0.0, round_=False)
    crowd = np.zeros((120, 120), bool)          # shape given => crowding runs

    # With crowding forced on (threshold 0 => every object is crowded):
    assert sarc.trace(along, PX, shape=crowd.shape, crowd_thresh=0)[1] == []
    assert len(sarc.trace(across, PX, shape=crowd.shape, crowd_thresh=0)[1]) == 1


def test_endpoint_pass_joins_two_collinear_chains():
    """Cao's Fig. 4f -- absent from this implementation until now.

    The pass has to reach further than the distance gate to do anything the
    rules could not, so the gate is narrowed here. At the module defaults
    Cao's 2.5 um endpoint distance is *inside* the 2.6 um gate, and the pass
    can only recover links the rules dropped on degree or cycle grounds.
    """
    gate = dict(d_lo_um=1.2, d_hi_um=2.0, reciprocal=False)
    gap = 2.4 / PX                          # beyond the gate, within 2.5 um
    left = [(60, 20 + k * SL_PX) for k in range(3)]
    right = [(60, 20 + 2 * SL_PX + gap + k * SL_PX) for k in range(3)]
    objs = _objs(left + right)

    apart = sarc.trace(objs, PX, endpoint_um=0.5, **gate)[0]
    assert sorted(len(c) for c in apart) == [3, 3]

    joined = sarc.trace(objs, PX, **gate)[0]
    assert len(joined) == 1 and len(joined[0]) == 6


def test_the_direction_map_rejects_links_across_the_fibril():
    # A bare pair, so the reciprocal test is off -- it would reject this on its
    # own, which is what test_reciprocal_support_rejects_an_isolated_pair pins.
    objs = _objs([(60, 60), (60 + SL_PX, 60)])  # a link running along y (90 deg)
    kw = dict(reciprocal=False)
    assert len(sarc.trace(objs, PX, **kw)[1]) == 1

    # A direction map that says the fibril runs along x everywhere.
    dir_map = np.zeros((4, 4), np.float32)
    assert sarc.trace(objs, PX, dir_map=dir_map, **kw)[1] == []
    # ... and one that agrees with the link lets it through.
    assert len(sarc.trace(objs, PX, dir_map=dir_map + 90.0, **kw)[1]) == 1
    # NaN means "no period here": the paper's rules apply unchanged.
    assert len(sarc.trace(objs, PX, dir_map=np.full((4, 4), np.nan), **kw)[1]) == 1


@pytest.mark.parametrize('axis, expected', [(0, 90.0), (1, 0.0)])
def test_fibril_direction_reads_the_direction_of_a_striation(axis, expected):
    """A grating's wave vector points along the fibril, in trace's convention.

    Deliberately a full grating and not a single column of z-disks: an
    isolated column has no periodicity across itself, and its band power is
    then dominated by the width of the disks rather than by their spacing.
    """
    a = np.zeros((128, 128), np.float32)
    period = int(round(sarc.DEFAULT_SL_UM / PX))    # 10 px
    if axis == 0:
        a[::period, :] = 1.0
    else:
        a[:, ::period] = 1.0

    ang, prom = sarc.fibril_direction(a, PX)
    ok = np.isfinite(ang)
    assert ok.any()
    assert np.nanmax(prom) > sarc.PROM_MIN
    assert np.nanmedian(ang[ok]) == pytest.approx(expected, abs=10.0)


def test_fibril_direction_is_nan_where_nothing_is_periodic():
    flat = np.zeros((128, 128), np.float32)
    ang, _ = sarc.fibril_direction(flat, PX)
    assert not np.isfinite(ang).any()


def test_the_directional_prominence_gate_sits_above_its_own_null():
    """It is not `PROM_MIN`, and using that gated nothing (AUDIT §20.8)."""
    assert sarc.DIR_PROM_MIN > sarc.DIR_PROM_NULL_MAX > sarc.PROM_MIN


def test_bridging_spans_a_missing_z_disk_but_does_not_count_it():
    """A gap of exactly one missing z-disk rejoins the two halves.

    The bridged link is part of the chain but must not appear among the
    sarcomeres: it spans a gap of unknown content, not a measured sarcomere.
    """
    ys = [0, 1, 2, 3, 5, 6, 7, 8]          # position 4 is missing
    objs = _objs([(20 + k * SL_PX, 60) for k in ys])

    split = sarc.trace(objs, PX, bridge_k=0)[0]
    assert sorted(len(c) for c in split) == [4, 4]

    chains, sarcs, bridges = sarc.trace(objs, PX)
    assert len(chains) == 1 and len(chains[0]) == 8
    assert len(bridges) == 1
    assert len(sarcs) == 6                  # 7 links, the bridge excluded
    assert max(x[2] for x in sarcs) < 1.5 * sarc.DEFAULT_SL_UM


def test_a_bridge_must_be_a_whole_number_of_missing_z_disks():
    """Not "something nearby" — the gap has to match the chain's own spacing."""
    run = [(20 + k * SL_PX, 60) for k in range(4)]
    # a partner off the lattice: 2.5 spacings away, so no integer fits
    off = [(20 + 6.5 * SL_PX, 60), (20 + 7.5 * SL_PX, 60),
           (20 + 8.5 * SL_PX, 60), (20 + 9.5 * SL_PX, 60)]
    assert len(sarc.trace(_objs(run + off), PX)[2]) == 0


def test_a_bridge_needs_a_chain_to_extend():
    """Two lone z-disks a gap apart are not a myofibril with a hole in it."""
    assert sarc.trace(_objs([(60, 60), (60 + 2 * SL_PX, 60)]), PX)[2] == []


# ------------------------------------------------------------ separation ---
def test_two_merged_z_disks_are_split_on_the_raw_channel():
    """The bandpass cannot do this -- it has one peak per blob by design."""
    zl = np.zeros((40, 40), bool)
    zl[18:22, 12:28] = True                 # one blob, two disks' worth

    raw = np.zeros((40, 40), np.float32)
    for cx in (15, 24):                     # two intensity peaks inside it
        raw[18:22, cx - 2:cx + 3] = 1.0
    raw = ndi.gaussian_filter(raw, 1.0)

    whole = sarc.zline_labels(zl, PX).max()
    split = sarc.zline_labels(zl, PX, intensity=raw).max()
    assert whole == 1 and split == 2


def test_shape_gates_are_off_by_default():
    """They were measured and they only cost signal -- see `zline_objects`."""
    a = np.zeros((60, 60), bool)
    a[20:24, 20:36] = True                  # far longer than any single z-disk
    assert len(sarc.zline_objects(a, PX)[0]) == 1
    assert sarc.zline_objects(a, PX, max_len_um=1.5)[0] == []


# ----------------------------------------------------- rejection recorder ---
# `record` exists so the GUI can draw the links a rule threw away next to the
# ones it kept. It must be strictly an observer: passing it may not change a
# single link.

def test_recording_does_not_change_a_single_link():
    run = _objs([(60 + k * SL_PX, 60) for k in range(6)]
                + [(90, 60 + k * SL_PX) for k in range(4)])
    plain = sarc.trace(run, PX)
    rec = {}
    assert sarc.trace(run, PX, record=rec) == plain


def test_the_recorder_never_reports_a_pair_that_was_linked():
    """The sweep repeats, and on every later pass a linked pair trips the
    same-component test. Without a guard the commonest "refusal" would be
    links that were actually made."""
    run = _objs([(60 + k * SL_PX, 60) for k in range(8)])
    rec = {}
    chains, _, _ = sarc.trace(run, PX, record=rec)
    linked = {(min(a, b), max(a, b))
              for c in chains for a, b in zip(c[:-1], c[1:])}
    assert linked
    assert linked.isdisjoint(rec)


def test_the_reciprocal_refusal_is_recorded_as_such():
    """The isolated pair of `test_reciprocal_support_rejects_an_isolated_pair`,
    with the reason named rather than merely absent."""
    pair = _objs([(60, 60), (60 + SL_PX, 60)])
    rec = {}
    assert sarc.trace(pair, PX, reciprocal=True, record=rec)[1] == []
    assert rec == {(0, 1): 'reciprocal'}


def test_an_orientation_refusal_is_recorded_as_such():
    """Two z-lines that both point somewhere, but not the same somewhere."""
    crossed = [dict(y=60.0, x=60.0, area=20, skel=6, ang=0.0, major=6.0,
                    round=False),
               dict(y=60.0 + SL_PX, x=60.0, area=20, skel=6, ang=80.0,
                    major=6.0, round=False)]
    rec = {}
    sarc.trace(crossed, PX, record=rec)
    assert rec.get((0, 1)) == 'orientation'


def test_detect_only_records_when_asked():
    rng = np.random.default_rng(0)
    img = rng.random((96, 96)).astype(np.float32)
    assert sarc.detect(img, px_um=PX)['rejected'] is None
    assert isinstance(
        sarc.detect(img, px_um=PX, record_rejections=True)['rejected'], dict)


# ------------------------------------------------------- stage-1 switch ---

def test_the_annulus_path_is_unchanged_by_the_switch():
    """`stage1='annulus'` must be the filter it was before the parameter
    existed -- everything in §19/§20 was measured through it."""
    rng = np.random.default_rng(3)
    img = rng.random((128, 128)).astype(np.float32)
    bp, radii = sarc.bandpass(img, PX)
    resp, ang, r2 = sarc.stage1(img, PX, kind='annulus')
    assert np.array_equal(bp, resp) and radii == r2
    assert ang is None                      # the annulus has no orientation


def test_the_ridge_reports_the_direction_a_bar_runs():
    """Only a diagonal pins the sign down: a horizontal and a vertical bar
    have Hrc = 0 and agree under either convention, which is how a 90-degree
    convention error hid once already (§20.2)."""
    for want in (0, 30, 45, 60, 90, 135, 150):
        n = 128
        yy, xx = np.mgrid[:n, :n]
        t = np.radians(want)
        across = np.abs(-(xx - n / 2) * np.sin(t) + (yy - n / 2) * np.cos(t))
        along = (xx - n / 2) * np.cos(t) + (yy - n / 2) * np.sin(t)
        im = ((across < 1.5) & (np.abs(along) < 40)).astype(np.float32)
        resp, ang = sarc.ridge_response(im, PX)
        got = float(np.median(ang[resp > 0.6 * resp.max()]))
        assert min(abs(got - want), 180 - abs(got - want)) < 6, (want, got)


def test_the_ridge_response_is_not_renormalised_per_image():
    """This is why `skimage.filters.meijering` is not called.

    That function divides each scale by its own maximum, so the strongest
    ridge in *any* image comes out at 1.0 and a threshold on it is a relative
    threshold wearing an absolute one's clothes -- the §19.9 failure exactly,
    where collagen would be renormalised up to actinin's scale and the
    negative control would stop meaning anything.

    A sharp bar and a blurred one both span 0..1 after the shared contrast
    stretch, so they are indistinguishable to any renormalising filter, but
    the blurred one has far less curvature and must report far less signal.
    """
    from scipy.ndimage import gaussian_filter
    sharp = np.zeros((96, 96), np.float32)
    sharp[46:49, 10:86] = 1.0
    soft = gaussian_filter(sharp, 3.0)
    soft = (soft / soft.max()).astype(np.float32)

    assert sarc.ridge_response(soft, PX)[0].max() < \
        0.6 * sarc.ridge_response(sharp, PX)[0].max()

    # ... and for contrast, what the rejected alternative would have said.
    meijering = pytest.importorskip("skimage.filters").meijering
    both = [meijering(sarc._stretch(im), sigmas=[1.0, 1.5, 2.0],
                      black_ridges=False).max() for im in (sharp, soft)]
    assert both[0] == pytest.approx(both[1], abs=1e-6)   # both 1.0


def test_a_ridge_filter_prefers_a_bar_to_a_blob():
    """The whole point of the swap: opposite selectivity to the annulus."""
    bar = np.zeros((64, 64), np.float32)
    bar[30:33, 16:48] = 1.0
    blob = np.zeros((64, 64), np.float32)
    blob[28:35, 28:35] = 1.0
    assert (sarc.ridge_response(bar, PX)[0].max()
            > sarc.ridge_response(blob, PX)[0].max())


def test_an_unknown_stage_1_filter_is_refused():
    img = np.zeros((32, 32), np.float32)
    with pytest.raises(ValueError, match='unknown stage-1 filter'):
        sarc.stage1(img, PX, kind='wavelet')


def test_a_crossing_fibril_does_not_cut_a_chain_in_two():
    """`dir_map` is single-valued per patch, so a crossing steals the veto.

    Six z-disks in a straight run along y. The patch the run *starts* in has
    no measurable period; the one it continues into is dominated by another
    myofibril running along x. Without ``dir_yields`` that second patch vetoes
    every remaining link and the myofibril ends at the crossing, which on real
    CM images was 9% of all chain ends (see `trace`).
    """
    objs = _objs([(60 + k * SL_PX, 60) for k in range(6)])
    # Grid of `fibril_direction`: index = round((coord - PATCH_PX/2) / STRIDE).
    dir_map = np.full((5, 5), np.nan, np.float32)
    dir_map[2:, 1] = 0.0            # the crossing fibril, running along x

    whole = sarc.trace(objs, PX, dir_map=dir_map)[0]
    assert len(whole) == 1 and len(whole[0]) == 6

    cut = sarc.trace(objs, PX, dir_map=dir_map, dir_yields=False)[0]
    assert max(len(c) for c in cut) < 6

    # It yields only to a chain the map disagrees with. A map that *does*
    # describe the run still governs, so a link off its axis is still refused.
    along = np.zeros((5, 5), np.float32)
    along[:] = 0.0                  # says "along x" everywhere, chain included
    assert sarc.trace(_objs([(60, 60), (60 + SL_PX, 60)]), PX,
                      dir_map=along, reciprocal=False)[1] == []


def test_the_direction_map_is_read_over_the_window_it_measured():
    """A patch's angle describes its whole window, not its centre pixel.

    `fibril_direction` strides by half a patch, so a point sits inside up to
    four windows. Reading only the nearest *centre* consults a patch a median
    2.3 um from the link and refused 16% of its vetoes on the word of a patch
    that does not cover it at all (AUDIT §20.15).
    """
    objs = _objs([(60, 60), (60 + SL_PX, 60)])      # link along y, 90 deg
    kw = dict(reciprocal=False)
    dir_map = np.full((5, 5), np.nan, np.float32)
    # Nearest centre to the midpoint is row 1; row 2 also covers it, and it is
    # row 2 that agrees with the link.
    dir_map[1, 1] = 0.0                             # says "along x" -- vetoes
    dir_map[2, 1] = 90.0                            # says "along y" -- agrees
    assert len(sarc.trace(objs, PX, dir_map=dir_map, **kw)[1]) == 1
    assert sarc.trace(objs, PX, dir_map=dir_map, dir_cover=False, **kw)[1] == []

    # It is not blanket permission: when no covering patch agrees, the veto
    # still stands.
    dir_map[2, 1] = 0.0
    assert sarc.trace(objs, PX, dir_map=dir_map, **kw)[1] == []


# ------------------------------------- the direction tie-break (§21.8) ---
def _striped(shape, angle_deg, period_px, amp=1.0):
    """A sinusoidal striation whose wave vector points along `angle_deg`."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    t = np.radians(angle_deg)
    proj = yy * np.sin(t) + xx * np.cos(t)
    return amp * (1.0 + np.cos(2 * np.pi * proj / period_px))


def test_the_direction_tie_break_is_off_unless_asked():
    """The audited path must be bit-identical without `resp_ang` (§21.8)."""
    img = _striped((256, 256), 90.0, SL_PX) + 0.9 * _striped((256, 256), 0.0,
                                                             SL_PX)
    a, pa = sarc.fibril_direction(img, PX)
    resp, ang = sarc.ridge_response(img, PX)
    b, pb = sarc.fibril_direction(img, PX, resp_ang=None, resp=resp)
    assert np.array_equal(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1))
    assert np.array_equal(np.nan_to_num(pa, nan=-1), np.nan_to_num(pb, nan=-1))


def test_a_clear_winner_is_never_overruled_by_the_ridge_angle():
    """The tie-break may only act where the spectrum was close to a coin flip.

    One striation and nothing competing with it: whatever the ridge angle
    says, the argmax stands.
    """
    img = _striped((256, 256), 90.0, SL_PX)
    resp, ang = sarc.ridge_response(img, PX)
    a, _ = sarc.fibril_direction(img, PX)
    b, _ = sarc.fibril_direction(img, PX, resp_ang=ang, resp=resp)
    ok = np.isfinite(a) & np.isfinite(b)
    assert ok.any()
    assert np.allclose(a[ok], b[ok])


def test_a_rival_peak_must_be_far_away_to_count_as_one():
    """Two peaks in the same lobe are one structure, not a contest."""
    ratio = np.array([10.0, 9.5, 2.0])
    th = np.array([20.0, 25.0, 100.0])          # the 25 deg peak is the same lobe
    m = sarc._break_tie(ratio, th, 0, None, None, 0, 0, 8,
                        sarc.TIE_FAR_DEG, sarc.TIE_RATIO)
    assert m == 0                                # nothing near-tied and far


def test_the_ridge_angle_picks_the_peak_that_runs_across_the_z_disks():
    """The fibril axis is the z-disk long axis plus 90 deg (§21.8).

    Two in-band peaks 70 deg apart and near-tied, so the spectrum alone is a
    coin flip. A ridge angle of 0 deg -- z-disks lying along x -- means the
    fibril runs at 90, so the 85 deg peak must win even though it is the
    smaller of the two.
    """
    ratio = np.array([10.0, 9.0])
    th = np.array([15.0, 85.0])
    ang = np.zeros((8, 8))                       # z-disks along x
    resp = np.ones((8, 8))
    m = sarc._break_tie(ratio, th, 0, ang, resp, 0, 0, 8,
                        sarc.TIE_FAR_DEG, sarc.TIE_RATIO)
    assert th[m] == 85.0

    # ...and with the z-disks along y the other peak wins, on the same numbers.
    ang90 = np.full((8, 8), 90.0)
    m2 = sarc._break_tie(ratio, th, 0, ang90, resp, 0, 0, 8,
                         sarc.TIE_FAR_DEG, sarc.TIE_RATIO)
    assert th[m2] == 15.0


def test_the_ridge_axis_averages_axially_not_linearly():
    """179 deg and 1 deg average to 0, not to 90.

    These are mod-180 quantities and the naive mean gives the one answer that
    is certainly wrong -- the same class of mistake as §20.2's convention mix.
    """
    ang = np.zeros((8, 8))
    ang[:4] = 179.0
    ang[4:] = 1.0
    axis = sarc._ridge_axis(ang, np.ones((8, 8)), 0, 0, 8, keep_pct=0.0)
    assert min(axis, 180.0 - axis) < 5.0
