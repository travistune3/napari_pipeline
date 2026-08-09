# -*- coding: utf-8 -*-
"""napari-based UI for the image analysis pipeline.

Import order matters: _platform sets the Qt/OpenGL environment variables
that must be in place before napari or qtpy is imported anywhere.
"""

from . import _platform  # noqa: F401  (imported for its side effect, must be first)

from .app import main

__all__ = ['main']
