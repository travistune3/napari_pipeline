# -*- coding: utf-8 -*-
"""
fastfilters compatibility shim using fastfilters2.

ilastik-napari imports `fastfilters` for its feature computation, but fastfilters
has no Python 3.13 build. fastfilters2 (conda-forge) computes the same features
via a single compute_filters(image, scale) call that returns 7 feature maps:
  [0] Gaussian smoothing
  [1] Gaussian gradient magnitude
  [2] Laplacian of Gaussian
  [3] Hessian eigenvalue 1 (larger)
  [4] Hessian eigenvalue 2 (smaller)
  [5] Structure tensor eigenvalue 1 (larger)
  [6] Structure tensor eigenvalue 2 (smaller)

This module is injected into sys.modules['fastfilters'] in pipeline.py before
ilastik.napari is imported, so no installed packages are modified.
"""

import numpy as np
import fastfilters2 as _ff2


def _compute(X, scale):
    return _ff2.compute_filters(np.asarray(X, dtype=np.float32), float(scale))


def gaussianSmoothing(X, sigma):
    return _compute(X, sigma)[0]


def gaussianGradientMagnitude(X, sigma):
    return _compute(X, sigma)[1]


def laplacianOfGaussian(X, scale):
    return _compute(X, scale)[2]


def hessianOfGaussianEigenvalues(X, scale):
    r = _compute(X, scale)
    # fastfilters returns (H, W, 2) — stack eigenvalues on last axis
    return np.stack([r[3], r[4]], axis=-1)


def structureTensorEigenvalues(X, innerScale, outerScale):
    # fastfilters2 uses outerScale as the smoothing scale for the tensor
    r = _compute(X, outerScale)
    return np.stack([r[5], r[6]], axis=-1)
