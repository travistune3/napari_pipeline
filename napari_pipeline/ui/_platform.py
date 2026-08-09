# -*- coding: utf-8 -*-
"""Platform setup that must run before napari/Qt are imported.

WSL2/Linux needs these OpenGL and scaling variables set before the Qt
platform plugin loads. QT_ENABLE_HIGHDPI_SCALING=0 / QT_SCALE_FACTOR=1
disable Qt's auto scale — under WSLg+XWayland the UI scales but mouse
coordinates don't, which offsets the visible cursor from the click target.

Imported for its side effect by napari_pipeline.ui.__init__, so any use of
the UI package applies it before Qt is touched. Not needed on macOS or
native Windows.
"""

import os
import sys

if sys.platform.startswith('linux'):
    os.environ['QT_XCB_GL_INTEGRATION'] = 'xcb_egl'
    os.environ['MESA_GL_VERSION_OVERRIDE'] = '3.3'
    os.environ['QT_ENABLE_HIGHDPI_SCALING'] = '0'
    os.environ['QT_AUTO_SCREEN_SCALE_FACTOR'] = '0'
    os.environ['QT_SCALE_FACTOR'] = '1'
