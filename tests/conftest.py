"""Shared fixtures.

Every test in this suite runs on synthetic arrays built in-process. None of
them need a project folder, an image file, a trained classifier, or Qt — so
the suite runs anywhere in a few seconds and stays runnable long after any
particular dataset has moved.
"""
import numpy as np
import pytest

from napari_pipeline.fret import load_force_lut
from napari_pipeline.ui.constants import LUT_PATH


@pytest.fixture(scope='session')
def lut():
    """The real force LUT, as (eff, force) arrays."""
    return load_force_lut(LUT_PATH)


@pytest.fixture
def blank_7ch():
    """An empty (H, W, 7) output array in the documented channel order."""
    return np.zeros((64, 64, 7), dtype=np.float32)
