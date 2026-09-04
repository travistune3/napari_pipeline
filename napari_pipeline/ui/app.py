# -*- coding: utf-8 -*-
"""Assemble the napari viewer, the tab stack, and the project-folder picker."""

import os
from pathlib import Path

import napari
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTabWidget,
    QFileDialog,
)

from napari_pipeline.fret import load_force_lut

from .analysis_tab import AnalysisTab
from .batch_tab import BatchTab
from .constants import LUT_PATH, PROJECT_DIR
from .fret_tab import FretTab
from .myofibril_tab import MyofibrilTab
from .overlay_tabs import OverlayTabs
from .pages import page as _page, page_of
from .review_tab import SegReviewTab
from .sarcomere_tab import SarcomereTab
from .segment_tab import SegmentTab
from .state import PipelineState


def main():
    lut_eff, lut_force = load_force_lut(LUT_PATH)
    print(f"Loaded force LUT: {len(lut_eff)} entries")

    viewer = napari.Viewer(title='Pipeline')
    state = PipelineState()

    tabs = QTabWidget()

    fret_tab = FretTab(viewer)
    tab1 = SegmentTab(viewer, state, lut_eff, lut_force, fret_tab)
    fret_tab._get_extra_params_fn = tab1._get_actin_filter_as_params
    fret_tab._apply_extra_params_fn = tab1._set_actin_filter_from_params
    fret_tab._on_pixel_size_changed_fn = tab1._on_pixel_size_changed
    tabs.addTab(_page(fret_tab), "FRET")
    tabs.addTab(_page(tab1), "Segmentation")

    tab2 = BatchTab(viewer, state, lut_eff, lut_force, tab1)
    tabs.addTab(_page(tab2), "Batch")

    tab_review = SegReviewTab(viewer)
    tabs.addTab(_page(tab_review), "Review")
    tab2.review_tab = tab_review
    tab_review.segment_tab = tab1
    tab_review.tabs = tabs

    tab3 = AnalysisTab(viewer, state)
    tabs.addTab(_page(tab3), "Analysis")

    tab_sarc = SarcomereTab(viewer)
    tabs.addTab(_page(tab_sarc), "Sarcomere")

    tab_myo = MyofibrilTab(viewer)
    tabs.addTab(_page(tab_myo, scroll=False), "Myofibrils")

    review_idx = tabs.indexOf(page_of(tab_review))
    sarc_idx = tabs.indexOf(page_of(tab_sarc))
    myo_idx = tabs.indexOf(page_of(tab_myo))

    # The Sarcomere and Myofibril tabs both own a stack of diagnostic overlay
    # layers and both drop them on the way out. Switching between the two is
    # therefore a teardown and a build at once, and doing both in one callback
    # is a Windows access violation inside glDrawArrays -- see
    # `ui/overlay_tabs.py`, which owns the ordering and the deferral.
    overlays = OverlayTabs(
        {sarc_idx: tab_sarc, myo_idx: tab_myo},
        tabs.currentIndex,
        lambda fn: QTimer.singleShot(0, fn))

    def _on_tab_changed(index):
        overlays.changed(index)
        if index == review_idx:
            # Remove (not just hide) Segmentation-tab layers so the Layers
            # panel only shows [Review] layers while this tab is active.
            tab1.hide_for_review()
            if tab_review._stack is not None:
                tab_review._show_image(tab_review._current_idx)
        else:
            tab_review._remove_review_layers()
            tab1.restore_after_review()

    tabs.currentChanged.connect(_on_tab_changed)

    # Wrap tabs in a container with a project-folder picker header
    container = QWidget()
    cl = QVBoxLayout(container)
    cl.setContentsMargins(4, 4, 4, 0)
    cl.setSpacing(2)

    folder_row = QHBoxLayout()
    folder_label = QLabel(str(PROJECT_DIR))
    folder_label.setWordWrap(True)
    browse_proj_btn = QPushButton("Browse")

    def _on_browse_project():
        d = QFileDialog.getExistingDirectory(None, "Select project folder", str(PROJECT_DIR))
        if d:
            p = Path(d)
            folder_label.setText(str(p))
            for t in [fret_tab, tab1, tab2, tab_review, tab3, tab_sarc,
                      tab_myo]:
                t.set_project_dir(p)
            if fret_tab._params_path.exists():
                fret_tab._load_params()

    browse_proj_btn.clicked.connect(_on_browse_project)
    folder_row.addWidget(QLabel("Project:"))
    folder_row.addWidget(folder_label, 1)
    folder_row.addWidget(browse_proj_btn)
    cl.addLayout(folder_row)
    cl.addWidget(tabs)

    viewer.window.add_dock_widget(container, name='Pipeline', area='right')

    if fret_tab._params_path.exists():
        fret_tab._load_params()

    napari.run()

    # Force exit — background thread_workers (training, batch) don't
    # terminate on their own when the Qt event loop stops.
    os._exit(0)


if __name__ == '__main__':
    main()
