# -*- coding: utf-8 -*-
"""The hand-off between tabs that put diagnostic layers in the viewer.

The Sarcomere and Myofibril tabs both own a stack of overlay layers — about
twenty each — and both drop them on the way out so they do not clutter every
other tab's Layers panel. Switching *between* those two is therefore a
teardown and a build at the same moment, and doing both inside one Qt callback
is what produces, on Windows,

    OSError: exception: access violation reading 0x000000000000001C

from inside vispy's ``glDrawArrays``. It is the same crash
`ui/layers.py`'s update-in-place helpers exist to avoid, one level up: they
stopped a *single* tab rebuilding its own scenegraph on re-run, and this stops
*two* tabs rebuilding each other's on a tab change.

Two rules, and this class exists so they are stated in one place and can be
tested without Qt:

1. **The tab being left tears down before the arriving tab builds.** The
   ordering alone was the bug — a loop that happened to visit the arriving tab
   first built twenty layers and then destroyed twenty-five.
2. **The two never happen in the same event-loop turn.** Ordering is not
   enough on its own: what crashes is a paint that lands on visuals freed
   earlier in the same callback, so the teardown and the build are each
   deferred to a turn of their own and Qt gets to paint a consistent scene
   between them.

A deferred build re-checks that its tab is still the current one, so flicking
through the tabs cannot leave a build queued for a tab the user has already
left.
"""


class OverlayTabs:
    """Sequences ``on_hidden`` / ``on_shown`` across the overlay-owning tabs.

    Parameters
    ----------
    tabs : dict
        ``{tab index: tab}``. Each tab needs ``on_shown`` and ``on_hidden``.
    current : callable
        Returns the index of the currently selected tab, consulted again at
        the moment a deferred build would run.
    schedule : callable
        ``schedule(fn)`` runs ``fn`` on a later turn of the event loop --
        ``QTimer.singleShot(0, fn)`` in the application. Tests pass a
        recorder, so that "different turn" is something they can assert on
        rather than something they have to take on trust.
    """

    def __init__(self, tabs, current, schedule):
        self._tabs = dict(tabs)
        self._current = current
        self._schedule = schedule
        self._prev = current()

    def changed(self, index):
        """Handle a tab change. Called from ``QTabWidget.currentChanged``."""
        prev, self._prev = self._prev, index
        leaving = self._tabs.get(prev) if prev != index else None
        arriving = self._tabs.get(index)

        if leaving is not None:
            self._schedule(leaving.on_hidden)
        if arriving is not None:
            self._schedule(lambda: self._show(index, arriving))

    def _show(self, index, tab):
        # The user may have moved on while this was queued; building layers
        # for a tab that is no longer showing would put them in someone
        # else's Layers panel and leak them there.
        if self._current() == index:
            tab.on_shown()
