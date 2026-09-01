# -*- coding: utf-8 -*-
"""The iterative tracer, on synthetic geometry where the answer is known.

Same idiom as `tests/test_sarcomere_tracing.py`: hand-built objects at the
measured CM geometry (z-disks ~1.84 µm apart at 0.18 µm/px, so about 10 px),
so that every assertion is about the algorithm rather than about a detector.

What these pin, in the order the four phases run:

* **seed** reuses `sarcomere.trace(reciprocal=True)` unchanged, so its
  four-collinear-disk floor is inherited -- an isolated pair is still not a
  myofibril;
* **grow** predicts from the chain's *own* axis and *own* median spacing,
  spans a missing z-disk with a ``k > 1`` bridge that is excluded from the
  sarcomeres, re-detects inside its window at a lower threshold, and stops at
  the image edge;
* **contend** is the backtrack the greedy loop lacks: the better-scoring chain
  takes a disputed disk and the loser's fragments survive rather than being
  destroyed;
* **prune** drops a chain the score condemns and returns its disks free.

and the two contracts the GUI rests on: ``history=None`` changes not one link,
and the same input twice gives byte-identical output.
"""

import numpy as np
import pytest

from napari_pipeline import myofibril as myo


PX = 0.18                          # the CM dataset's pixel size
S = myo.sarc.DEFAULT_SL_UM / PX    # ~10.2 px, the measured z-disk spacing


def _objs(points, area=20):
    """Round z-disks at the given centroids -- 85% of the real ones are round."""
    return [dict(y=float(y), x=float(x), area=area, skel=2,
                 ang=float('nan'), major=6.0, round=True) for y, x in points]


def _line(n, y=60.0, x0=20.0, step=S):
    return [(y, x0 + k * step) for k in range(n)]


# `trace`'s own gap-bridging pass would join runs this module is meant to
# grow across, which would test `sarcomere.trace` rather than this one.
NO_BRIDGE = dict(bridge_k=0)


# ----------------------------------------------------------------- seed ---
def test_a_straight_run_of_eight_is_one_chain():
    res = myo.trace_iterative(_objs(_line(8)), PX, seed_kw=NO_BRIDGE)
    assert len(res['chains']) == 1
    assert len(res['chains'][0]) == 8


def test_an_isolated_pair_is_never_seeded():
    """The four-disk floor is inherited from the audited seeding rule.

    Two blobs a sarcomere apart are not a myofibril (§20.9), and nothing in
    the growth phases can conjure a chain that seeding never made -- growth
    extends chains, it does not create them.
    """
    res = myo.trace_iterative(_objs(_line(2)), PX, seed_kw=NO_BRIDGE)
    assert res['chains'] == []


def test_a_run_of_three_is_below_the_seed_length():
    res = myo.trace_iterative(_objs(_line(3)), PX, seed_min_len=4,
                              seed_kw=NO_BRIDGE)
    assert res['chains'] == []


# ----------------------------------------------------------------- grow ---
def _resp_from(points, shape=(160, 160), radius=2.0, value=1.0):
    """A stage-1 response image with a blob at each point."""
    a = np.zeros(shape, np.float32)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for y, x in points:
        a[(yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2] = value
    return a


def test_a_gap_with_a_faint_blob_is_found_by_local_re_detection():
    """The whole "use the real ones to keep building" idea, in one case.

    Four disks, a gap where the detector missed one, four more. The blob at
    the gap is at 0.7x the global threshold, so stage 1 never saw it; inside a
    window the chain has *earned*, at 0.6x, it is found. The new object is
    flagged ``origin='grown'`` so nothing downstream can mistake it for a
    detection.
    """
    # Five disks, then a gap, then two. Only the run of five can seed -- the
    # pair beyond the gap is below the four-disk floor -- so what reaches
    # across is growth and nothing else.
    pts = _line(8)
    gap = pts.pop(5)                       # the missing z-disk
    thresh = 0.113
    resp = _resp_from(pts, value=1.0)
    resp += _resp_from([gap], value=0.7 * thresh)

    res = myo.trace_iterative(
        _objs(pts), PX, resp=resp, shape=resp.shape, thresh=thresh,
        seed_kw=NO_BRIDGE, grow_redetect=True, grow_thresh_frac=0.6)

    grown = [o for o in res['objs'] if o.get('origin') == 'grown']
    assert len(grown) == 1
    assert grown[0]['y'] == pytest.approx(gap[0], abs=1.5)
    assert grown[0]['x'] == pytest.approx(gap[1], abs=1.5)
    # ...and it is in a chain, not merely on the object list.
    assert any(len(res['objs']) - 1 in c for c in res['chains'])


def test_local_re_detection_is_off_by_default():
    """AUDIT §21.3 measured it and rejected it; the default records that.

    With it on, the clover negative control's chains lengthen exactly as much
    as actinin's (median 4 -> 11.2 against 4 -> 11, z-disks in chains >= 8
    0.03 -> 0.88 against 0.28 -> 0.88). The capability is kept so the
    measurement can be reproduced, not because it is recommended.
    """
    pts = _line(8)
    gap = pts.pop(5)
    resp = _resp_from(pts) + _resp_from([gap], value=0.7 * 0.113)
    res = myo.trace_iterative(_objs(pts), PX, resp=resp, shape=resp.shape,
                              thresh=0.113, seed_kw=NO_BRIDGE)
    assert [o for o in res['objs'] if o.get('origin') == 'grown'] == []


def test_re_detection_is_off_when_asked_and_the_gap_stays_a_gap():
    pts = _line(8)
    pts.pop(5)
    resp = _resp_from(pts)
    res = myo.trace_iterative(_objs(pts), PX, resp=resp, shape=resp.shape,
                              seed_kw=NO_BRIDGE, grow_redetect=False)
    assert [o for o in res['objs'] if o.get('origin') == 'grown'] == []


def test_a_missing_z_disk_is_spanned_by_a_bridge_that_is_not_a_sarcomere():
    """``k > 1`` spans whole missing z-disks, and a bridge is not a measurement.

    Same contract as `sarcomere.trace`'s bridges: the link carries the chain's
    topology but spans a gap of unknown content, so it is excluded from the
    returned sarcomeres.
    """
    pts = _line(8)
    pts.pop(5)                              # no blob at all this time
    res = myo.trace_iterative(_objs(pts), PX, seed_kw=NO_BRIDGE,
                              grow_redetect=False, grow_max_k=3)
    assert len(res['chains']) == 1 and len(res['chains'][0]) == 7
    assert len(res['bridges']) == 1
    a, b = res['bridges'][0]
    assert (a, b) not in [(i, j) for i, j, _ in res['sarc']]
    assert len(res['sarc']) == 5            # six links, one of them bridged


def test_growth_stops_at_the_image_edge():
    """A prediction off the edge is refused, not clipped and not invented."""
    shape = (60, 60)
    pts = [(30.0, 20.0 + k * S) for k in range(4)]      # tail at x = 50.6
    resp = np.ones(shape, np.float32)                   # re-detection would
    hist = []                                           # fire anywhere
    res = myo.trace_iterative(_objs(pts), PX, resp=resp, shape=shape,
                              seed_kw=NO_BRIDGE, grow_redetect=True,
                              history=hist)
    assert all(0 <= o['y'] < shape[0] and 0 <= o['x'] < shape[1]
               for o in res['objs'])
    off = [w for s in hist for w in s.windows
           if w['reason'] == 'no_candidate' and not
           (0 <= w['centre'][1] < shape[1])]
    assert off, "the window that ran off the edge should be recorded as such"


# -------------------------------------------------------------- contend ---
def _crossing():
    """A long horizontal chain and a short vertical one, sharing a claim.

    The vertical chain's head sits exactly two spacings beyond the horizontal
    chain's tail -- outside `trace`'s distance gate, so seeding cannot join
    them, and inside the k=2 growth window, so `contend` has to decide.
    """
    x_j = 20.0 + 7 * S
    long_ = [(60.0, 20.0 + k * S) for k in range(6)]
    short = [(60.0 + k * S, x_j) for k in range(4)]
    return long_, short, x_j


def test_the_stronger_chain_takes_the_disputed_disk():
    long_, short, _ = _crossing()
    res = myo.trace_iterative(_objs(long_ + short), PX, seed_kw=NO_BRIDGE)
    lens = sorted(len(c) for c in res['chains'])
    # 6 + 1 taken from the vertical chain, which is left with its other 3.
    assert lens == [3, 7]
    winner = max(res['chains'], key=len)
    assert len(res['bridges']) == 1        # it arrived as a k=2 link


def test_the_losing_chains_fragment_survives_rather_than_being_destroyed():
    long_, short, x_j = _crossing()
    res = myo.trace_iterative(_objs(long_ + short), PX, seed_kw=NO_BRIDGE)
    frag = min(res['chains'], key=len)
    xs = [res['objs'][i]['x'] for i in frag]
    assert all(abs(x - x_j) < 1e-6 for x in xs)     # it is the vertical run
    assert len(frag) == 3


def test_a_disk_changes_hands_at_most_contend_max_times():
    """The cap is what guarantees the loop terminates rather than oscillating."""
    long_, short, _ = _crossing()
    hist = []
    myo.trace_iterative(_objs(long_ + short), PX, seed_kw=NO_BRIDGE,
                        contend_max=1, history=hist)
    moves = [r for s in hist for r in s.released]
    counts = {}
    for _owner, obj, _nb, _to in moves:
        counts.setdefault(obj, set()).add(_owner)
    assert counts and max(len(v) for v in counts.values()) <= 1


def test_a_disputed_disk_stays_put_when_the_grower_is_not_better():
    """Contention is a margin, not a coin toss: a tie leaves the owner alone."""
    long_, short, _ = _crossing()
    res = myo.trace_iterative(_objs(long_ + short), PX, seed_kw=NO_BRIDGE,
                              contend_margin=10.0)
    assert sorted(len(c) for c in res['chains']) == [4, 6]


# ---------------------------------------------------------------- prune ---
def _irregular(n=6, y=60.0, x0=20.0):
    """Alternating 7 and 14 px spacings: CV 0.33, over `CV_REF`."""
    xs, x = [], x0
    for k in range(n):
        xs.append((y, x))
        x += 7.0 if k % 2 == 0 else 14.0
    return xs


def test_a_high_cv_chain_is_dropped_at_a_cutoff_and_its_disks_return_free():
    pts = _irregular()
    loose = myo.trace_iterative(_objs(pts), PX, seed_kw=NO_BRIDGE)
    assert len(loose['chains']) == 1              # it exists at the default

    strict = myo.trace_iterative(_objs(pts), PX, seed_kw=NO_BRIDGE,
                                 prune_score_min=0.7)
    assert strict['chains'] == []
    claimed = {i for c in strict['chains'] for i in c}
    assert claimed == set()                       # every disk is free again


def test_a_regular_chain_survives_the_same_cutoff():
    """The cutoff has to separate the two, not simply reject everything."""
    res = myo.trace_iterative(_objs(_line(6)), PX, seed_kw=NO_BRIDGE,
                              prune_score_min=0.7)
    assert len(res['chains']) == 1


def test_the_spacing_term_is_what_condemns_it():
    """The score is never a black box: the terms say which one it was."""
    res = myo.trace_iterative(_objs(_irregular()), PX, seed_kw=NO_BRIDGE)
    terms = next(iter(res['scores'].values()))
    assert terms['spacing'] < 0.2
    assert terms['straight'] > 0.9
    assert terms['score'] < 0.7


def test_a_term_with_no_input_drops_out_of_the_score_rather_than_scoring_zero():
    """No `dir_map` and no response image is not evidence against a chain."""
    res = myo.trace_iterative(_objs(_line(8)), PX, seed_kw=NO_BRIDGE)
    terms = next(iter(res['scores'].values()))
    assert np.isnan(terms['direction']) and np.isnan(terms['response'])
    assert terms['score'] == pytest.approx(1.0)


# -------------------------------------------------------------- history ---
def test_recording_does_not_change_a_single_link():
    """The same guarantee `sarcomere.trace`'s ``record`` carries."""
    pts = _objs(_line(8)[:5] + _line(8)[6:])
    quiet = myo.trace_iterative(pts, PX, seed_kw=NO_BRIDGE)
    hist = []
    loud = myo.trace_iterative(pts, PX, seed_kw=NO_BRIDGE, history=hist)
    assert quiet['chains'] == loud['chains']
    assert quiet['sarc'] == loud['sarc']
    assert quiet['bridges'] == loud['bridges']
    assert hist                                   # and it did record something


def test_the_last_history_snapshot_is_the_returned_chains():
    hist = []
    res = myo.trace_iterative(_objs(_line(8)), PX, seed_kw=NO_BRIDGE,
                              history=hist)
    assert hist[-1].chains == res['chains']
    assert [s.phase for s in hist[:4]] == list(myo.PHASES)


def test_every_window_carries_a_reason_from_the_documented_set():
    long_, short, _ = _crossing()
    hist = []
    myo.trace_iterative(_objs(long_ + short), PX, seed_kw=NO_BRIDGE,
                        history=hist)
    for s in hist:
        for w in s.windows:
            assert w['outcome'] in ('accepted', 'refused', 'redetected')
            if w['outcome'] == 'refused':
                assert w['reason'] in myo.REASONS


def test_a_contended_loss_is_recorded_as_such():
    long_, short, _ = _crossing()
    hist = []
    myo.trace_iterative(_objs(long_ + short), PX, seed_kw=NO_BRIDGE,
                        contend_margin=10.0, history=hist)
    assert any(w['reason'] == 'contend_lost'
               for s in hist for w in s.windows)


# ---------------------------------------------------------- determinism ---
def _same(x, y):
    """Dict equality that treats NaN as equal to NaN.

    A term with no input reports NaN by design (see the score), and
    ``nan != nan`` would make every determinism check fail for the wrong
    reason.
    """
    if set(x) != set(y):
        return False
    for k in x:
        a, b = x[k], y[k]
        if isinstance(a, dict):
            if not _same(a, b):
                return False
        elif isinstance(a, float) and np.isnan(a):
            if not (isinstance(b, float) and np.isnan(b)):
                return False
        elif a != b:
            return False
    return True


def test_the_same_input_twice_gives_identical_output():
    """Iterate over sorted indices, never over a set. This is what says so."""
    long_, short, _ = _crossing()
    pts = _objs(long_ + short + _line(5, y=120.0))
    a = myo.trace_iterative(pts, PX, seed_kw=NO_BRIDGE)
    b = myo.trace_iterative(pts, PX, seed_kw=NO_BRIDGE)
    assert a['chains'] == b['chains']
    assert a['sarc'] == b['sarc']
    assert a['bridges'] == b['bridges']
    assert _same(a['scores'], b['scores'])
    assert [o['origin'] for o in a['objs']] == [o['origin'] for o in b['objs']]


def test_the_input_object_list_is_not_mutated():
    pts = _objs(_line(8))
    before = [dict(o) for o in pts]
    myo.trace_iterative(pts, PX, seed_kw=NO_BRIDGE)
    assert pts == before


def test_the_seed_does_not_let_a_chain_overrule_the_direction_map():
    """§21.12: `dir_yields` disarms itself exactly where a chain is wrong.

    `sarcomere.trace` defaults it on, to stop a crossing myofibril being cut
    in two (§20.14). But it overrules the map *when the chain disagrees with
    the map*, which is also what a chain running across a bundle of parallel
    myofibrils does at every step. This module seeds with it off; the default
    of `sarcomere.trace` itself is untouched.
    """
    import inspect
    assert myo.SEED_DIR_YIELDS is False
    assert inspect.signature(
        myo.trace_iterative).parameters['seed_dir_yields'].default is False
    # the audited tracer keeps its own default
    assert inspect.signature(
        myo.sarc.trace).parameters['dir_yields'].default is True


def test_seed_kw_still_wins_over_the_module_default():
    """`seed_kw` is the escape hatch, so it has to override, not be overridden."""
    pts = _objs(_line(8))
    a = myo.trace_iterative(pts, PX, seed_kw=dict(bridge_k=0,
                                                  dir_yields=True))
    b = myo.trace_iterative(pts, PX, seed_kw=NO_BRIDGE, seed_dir_yields=True)
    # With no dir_map at all the two are the same run; what is pinned here is
    # that neither call raises on the duplicate keyword, i.e. `seed_kw` is
    # merged rather than passed twice.
    assert a['chains'] == b['chains']
