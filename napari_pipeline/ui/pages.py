# -*- coding: utf-8 -*-
"""Tab pages: the scroll wrapper between a tab widget and the tab bar.

The dock is only as tall as the napari window, and several tabs build more
controls than fit in it. Without a scroll area their lower half is simply
unreachable -- nothing to drag, nothing to scroll, no indication anything
is missing.

Lives in its own module rather than in `app` because `review_tab` needs
`page_of` and `app` imports `review_tab`.
"""

from qtpy.QtWidgets import QScrollArea, QFrame


def page(widget, scroll=True):
    """Return the page to put in the tab bar for `widget`.

    The wrapper is stashed on the widget as `_page` so `QTabWidget.indexOf`
    and `setCurrentWidget` can still be driven from the tab object itself --
    see `page_of`.

    Pass scroll=False for a tab that already scrolls itself, which would
    otherwise end up with two nested scrollbars. Don't detect that by
    searching for a child QScrollArea: a tab that grows one for a sub-panel
    would then silently lose its outer scrolling.
    """
    if not scroll:
        return widget
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setWidget(widget)
    widget._page = sa
    return sa


def page_of(widget):
    """The tab-bar page for `widget` -- itself when it was not wrapped."""
    return getattr(widget, '_page', widget)
