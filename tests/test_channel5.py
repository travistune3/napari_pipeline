"""The channel-5 three-state contract, and the NaN-aware force statistics.

Contracts guarded here:
  * mean and median force are both over measured pixels, never over the
    structural zeros outside adhesions
  * regionprops(...).intensity_mean returns NaN if *any* pixel is NaN, which
    would poison every force metric, so force statistics never use it

This is the highest-value file in the suite: these failures are silent. Nothing
raises, nothing warns; the force numbers are just quietly wrong.
"""
import numpy as np
import pytest

from napari_pipeline.analysis import _adhesion_force_stats
from napari_pipeline.segmentation import compute_force_intensity


def _one_adhesion(force_values, shape=(16, 16)):
    """Put `force_values` in a row of pixels inside a single labelled adhesion."""
    labels = np.zeros(shape, dtype=np.int32)
    force_raw = np.zeros(shape, dtype=np.float32)
    n = len(force_values)
    labels[4, 2:2 + n] = 1
    force_raw[4, 2:2 + n] = force_values
    return compute_force_intensity(force_raw, labels), labels


# -- the three states ------------------------------------------------------

def test_outside_adhesion_is_exactly_zero():
    force_int, _ = _one_adhesion([1.0, 2.0, 3.0])
    outside = force_int[0, 0]
    assert outside == 0.0 and not np.isnan(outside)


def test_nan_inside_adhesion_survives_masking():
    """NaN must propagate through compute_force_intensity, not become 0."""
    force_int, _ = _one_adhesion([1.0, np.nan, 3.0])
    assert np.isnan(force_int[4, 3])


def test_the_three_states_are_distinguishable():
    force_int, labels = _one_adhesion([1.0, np.nan, 3.0])
    inside = labels > 0
    assert (force_int[~inside] == 0.0).all()          # not in an adhesion
    assert np.isnan(force_int[inside]).sum() == 1     # unmeasurable
    assert np.isfinite(force_int[inside]).sum() == 2  # measured


# -- NaN-aware statistics --------------------------------------------------

def test_stats_ignore_unmeasurable_pixels():
    """The mean is over measured pixels, not over NaN or zeros."""
    force_int, labels = _one_adhesion([2.0, 4.0, np.nan, 6.0])
    stats = _adhesion_force_stats(force_int, labels)
    mean, mx, med, valid_frac = stats[1]
    assert mean == pytest.approx(4.0)      # (2+4+6)/3, NOT /4 and NOT 3.0
    assert mx == pytest.approx(6.0)
    assert med == pytest.approx(4.0)
    assert valid_frac == pytest.approx(0.75)


def test_mean_and_median_use_the_same_population():
    """Mean and median must not disagree because one counts zeros."""
    force_int, labels = _one_adhesion([5.0, 5.0, 5.0, np.nan])
    mean, _, med, _ = _adhesion_force_stats(force_int, labels)[1]
    assert mean == pytest.approx(med) == pytest.approx(5.0)


def test_stats_are_nan_below_the_coverage_threshold():
    """Under half measurable, the force is reported as unknown, not guessed."""
    force_int, labels = _one_adhesion([1.0, np.nan, np.nan, np.nan])
    mean, mx, med, valid_frac = _adhesion_force_stats(force_int, labels)[1]
    assert valid_frac == pytest.approx(0.25)
    assert np.isnan(mean) and np.isnan(mx) and np.isnan(med)


def test_fully_unmeasurable_adhesion_reports_zero_coverage():
    force_int, labels = _one_adhesion([np.nan, np.nan])
    mean, _, _, valid_frac = _adhesion_force_stats(force_int, labels)[1]
    assert valid_frac == 0.0 and np.isnan(mean)


def test_fully_measured_adhesion_reports_full_coverage():
    force_int, labels = _one_adhesion([1.0, 2.0, 3.0])
    mean, _, _, valid_frac = _adhesion_force_stats(force_int, labels)[1]
    assert valid_frac == pytest.approx(1.0)
    assert mean == pytest.approx(2.0)


def test_naive_regionprops_mean_would_fail_here():
    """Why _adhesion_force_stats exists at all.

    If this ever starts passing, skimage changed its NaN handling and the
    helper's justification needs rechecking — it is not a licence to go back
    to intensity_mean, which would still average structural zeros.
    """
    from skimage.measure import regionprops
    force_int, labels = _one_adhesion([2.0, 4.0, np.nan, 6.0])
    naive = regionprops(labels, intensity_image=force_int)[0].intensity_mean
    assert np.isnan(naive), 'one NaN pixel still poisons the whole region mean'
