# -*- coding: utf-8 -*-
"""Two overlay tabs must not rebuild each other's scenegraph in one callback.

The Sarcomere and Myofibril tabs each own about twenty diagnostic layers and
each drops them on the way out, so switching between the two is a teardown and
a build at the same moment. Doing both inside one Qt callback reproduced, on
Windows,

    OSError: exception: access violation reading 0x000000000000001C

from inside vispy's glDrawArrays — the same crash `ui/layers.py` exists to
avoid for a single tab re-running, one level up.

The first version got this wrong in the least obvious way: a loop over
``((sarc_idx, tab_sarc), (myo_idx, tab_myo))`` visits the Sarcomere entry
first, so leaving *Myofibrils for Sarcomere* built twenty layers and then
destroyed twenty-five, in that order, in one callback. These tests pin both
halves of the fix — the order, and that the two land in different turns.
"""

from napari_pipeline.ui.overlay_tabs import OverlayTabs


class _Tab:
    def __init__(self, name, log):
        self.name = name
        self._log = log

    def on_shown(self):
        self._log.append(('shown', self.name))

    def on_hidden(self):
        self._log.append(('hidden', self.name))


class _Loop:
    """A stand-in event loop: `schedule` queues, `run` empties one turn each.

    Recording the turn a callback ran in is the point — "not in the same
    callback" is the property under test, and a scheduler that ran things
    immediately could not tell the difference.
    """

    def __init__(self):
        self.queue = []
        self.turns = []

    def schedule(self, fn):
        self.queue.append(fn)

    def run(self):
        while self.queue:
            fn = self.queue.pop(0)
            self.turns.append(fn)
            fn()


def _setup(start=1):
    log = []
    tabs = {1: _Tab('sarcomere', log), 2: _Tab('myofibril', log)}
    loop = _Loop()
    current = {'i': start}
    ov = OverlayTabs(tabs, lambda: current['i'], loop.schedule)
    return ov, log, loop, current


def _switch(ov, loop, current, index):
    current['i'] = index          # QTabWidget updates before it emits
    ov.changed(index)
    loop.run()


def test_the_leaving_tab_tears_down_before_the_arriving_tab_builds():
    """The exact failure: Myofibrils -> Sarcomere used to build then destroy."""
    ov, log, loop, current = _setup(start=2)
    _switch(ov, loop, current, 1)
    assert log == [('hidden', 'myofibril'), ('shown', 'sarcomere')]


def test_it_holds_in_the_other_direction_too():
    ov, log, loop, current = _setup(start=1)
    _switch(ov, loop, current, 2)
    assert log == [('hidden', 'sarcomere'), ('shown', 'myofibril')]


def test_the_teardown_and_the_build_are_in_different_turns():
    """Ordering alone is not enough.

    What crashes is a paint landing on visuals freed earlier in the same
    callback, so each half is deferred to a turn of its own and Qt gets to
    paint a consistent scene between them.
    """
    ov, log, loop, current = _setup(start=2)
    current['i'] = 1
    ov.changed(1)
    assert log == []                     # nothing ran inside `changed` itself
    assert len(loop.queue) == 2          # ...and the two halves are separate
    loop.run()
    assert len(loop.turns) == 2
    assert log == [('hidden', 'myofibril'), ('shown', 'sarcomere')]


def test_leaving_for_a_tab_that_owns_no_overlays_only_tears_down():
    ov, log, loop, current = _setup(start=1)
    _switch(ov, loop, current, 7)        # the Analysis tab, say
    assert log == [('hidden', 'sarcomere')]


def test_arriving_from_a_tab_that_owns_no_overlays_only_builds():
    ov, log, loop, current = _setup(start=7)
    _switch(ov, loop, current, 2)
    assert log == [('shown', 'myofibril')]


def test_re_selecting_the_current_tab_does_nothing():
    """`currentChanged` can fire for the tab already showing.

    Tearing its layers down and building them straight back would rebuild the
    scenegraph for nothing, which is the cost the whole design avoids.
    """
    ov, log, loop, current = _setup(start=1)
    _switch(ov, loop, current, 1)
    assert log == [('shown', 'sarcomere')]
    log.clear()
    _switch(ov, loop, current, 1)
    assert [e for e in log if e[0] == 'hidden'] == []


def test_a_build_queued_for_a_tab_the_user_has_already_left_is_dropped():
    """Flicking through the tabs must not leak layers into someone else's panel.

    The build is deferred, so by the time it runs the selection may have moved
    on. It re-checks rather than trusting the index it was queued with.
    """
    ov, log, loop, current = _setup(start=1)
    current['i'] = 2
    ov.changed(2)                        # queue: hide sarcomere, show myo
    current['i'] = 7                     # ...user moves on before it runs
    ov.changed(7)
    loop.run()
    assert ('shown', 'myofibril') not in log
    assert ('hidden', 'sarcomere') in log
    assert ('hidden', 'myofibril') in log


def test_no_tab_is_ever_shown_and_hidden_in_the_same_turn():
    """The invariant, stated directly, over every transition."""
    for start in (1, 2, 7):
        for dest in (1, 2, 7):
            ov, log, loop, current = _setup(start=start)
            current['i'] = dest
            ov.changed(dest)
            for fn in list(loop.queue):
                before = len(log)
                loop.queue.remove(fn)
                fn()
                assert len(log) - before <= 1, (
                    f"{start} -> {dest} did two things in one turn")
