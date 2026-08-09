# -*- coding: utf-8 -*-
"""
Launcher for the napari image-analysis pipeline.

Run this from inside a project folder — the working directory is what the
pipeline treats as the project:

    conda activate napari_pipeline
    cd /path/to/my_experiment
    python /path/to/napari_pipeline/pipeline.py

Equivalent to the installed console script:

    napari-pipeline

The application itself lives in napari_pipeline/ui/. This file only exists so
the documented `python pipeline.py` workflow keeps working from a checkout.
"""

from napari_pipeline.ui import main

if __name__ == '__main__':
    main()
