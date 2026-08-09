# -*- coding: utf-8 -*-
"""Mutable state shared between the Segmentation tab and its helpers."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class PipelineState:
    filepath: Path = None
    mouse_id: str = ''
    genotype: str = ''
    raw_stack: np.ndarray = None       # (Z, 5, H, W)
    projected: dict = None              # channel_name -> 2D array
    fret_params: dict = field(default_factory=lambda: {
        'abt': 0.05338, 'dbt': 0.3769, 'G': 1.725, 'venus_thres': 100, 'leave_neg': False
    })
    fc: np.ndarray = None
    eff: np.ndarray = None
    force: np.ndarray = None
    ecm_mask: np.ndarray = None
    ecm_skeleton: np.ndarray = None
    cell_labels: np.ndarray = None
    segmented_7ch: np.ndarray = None
