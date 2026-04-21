# -*- coding: utf-8 -*-
"""
fastfilters compatibility shim using scipy / skimage.

ilastik-napari imports `fastfilters` for its feature computation. This module
implements the same API using scipy.ndimage (already a dependency), so no
compiled C extension is required.

Injected into sys.modules['fastfilters'] in pipeline.py before ilastik.napari
is imported.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude, gaussian_laplace


def _eig2d(Mxx, Mxy, Myy):
    """Eigenvalues of a symmetric 2x2 matrix field, larger eigenvalue first."""
    trace = Mxx + Myy
    disc = np.sqrt(np.maximum((Mxx - Myy) ** 2 + 4 * Mxy ** 2, 0))
    return (trace + disc) / 2, (trace - disc) / 2


def gaussianSmoothing(X, sigma):
    return gaussian_filter(np.asarray(X, dtype=np.float32), sigma)


def gaussianGradientMagnitude(X, sigma):
    return gaussian_gradient_magnitude(np.asarray(X, dtype=np.float32), sigma)


def laplacianOfGaussian(X, scale):
    return gaussian_laplace(np.asarray(X, dtype=np.float32), scale)


def hessianOfGaussianEigenvalues(X, scale):
    X = np.asarray(X, dtype=np.float32)
    Hxx = gaussian_filter(X, scale, order=[0, 2])
    Hxy = gaussian_filter(X, scale, order=[1, 1])
    Hyy = gaussian_filter(X, scale, order=[2, 0])
    lam1, lam2 = _eig2d(Hxx, Hxy, Hyy)
    return np.stack([lam1, lam2], axis=-1)


def structureTensorEigenvalues(X, innerScale, outerScale):
    X = np.asarray(X, dtype=np.float32)
    Gx = gaussian_filter(X, innerScale, order=[0, 1])
    Gy = gaussian_filter(X, innerScale, order=[1, 0])
    Sxx = gaussian_filter(Gx * Gx, outerScale)
    Sxy = gaussian_filter(Gx * Gy, outerScale)
    Syy = gaussian_filter(Gy * Gy, outerScale)
    lam1, lam2 = _eig2d(Sxx, Sxy, Syy)
    return np.stack([lam1, lam2], axis=-1)
