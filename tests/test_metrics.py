"""Metric registry, physical units, and the alignment-angle gate.

Findings guarded here — see docs/AUDIT.md:
  P15 alignment_angle ran a principal-axis fit on near-circular adhesions,
      where the major axis is noise
  P16 every reported distance and area was in pixels, so the two datasets
      (0.18 vs 0.2167 um/px) were silently incomparable
"""
import numpy as np
import pytest

from napari_pipeline.analysis import (
    CH, DEFAULT_MIN_ASPECT_FOR_ALIGNMENT, METRIC_META, METRIC_REGISTRY,
    _add_physical_units, measure_adhesions, measure_cells, measure_ecm,
)
import pandas as pd

PIXEL_SIZE = 0.2167


def _image_with_one_cell_and_adhesions(blank, adhesions):
    """Populate a (H, W, 7) array: one cell, ECM under it, given adhesions.

    `adhesions` is a list of (row_slice, col_slice) defining each region.
    """
    img = blank.copy()
    img[..., CH['ecm_raw']] = 100.0
    img[8:56, 8:56, CH['ecm_mask']] = 1.0
    img[30, 8:56, CH['ecm_skeleton']] = 1.0
    img[..., CH['cell_raw']] = 50.0
    img[12:52, 12:52, CH['cell_labels']] = 1.0
    for label, (rs, cs) in enumerate(adhesions, start=1):
        img[rs, cs, CH['adhesion_labels']] = label
        img[rs, cs, CH['force_intensity']] = 2.5
    return img


# -- P16: physical units ---------------------------------------------------

def test_add_physical_units_conversions():
    df = pd.DataFrame({'d': [10.0], 'a': [100.0], 'k': [2.0], 'rho': [4.0]})
    _add_physical_units(df, 0.5, linear=('d',), area=('a',),
                        inv_linear=('k',), inv_area=('rho',))
    assert df['d_um'][0] == pytest.approx(5.0)        # 10 px * 0.5
    assert df['a_um2'][0] == pytest.approx(25.0)      # 100 px2 * 0.25
    assert df['k_per_um'][0] == pytest.approx(4.0)    # 2 /px / 0.5
    assert df['rho_per_um2'][0] == pytest.approx(16.0)


def test_add_physical_units_skips_absent_columns():
    df = pd.DataFrame({'a': [1.0]})
    _add_physical_units(df, 0.5, linear=('nope',))
    assert 'nope_um' not in df


def test_no_registry_metric_is_still_in_pixels():
    leftovers = [k for k, v in METRIC_META.items() if 'px' in v['unit']]
    assert leftovers == [], f'still reported in pixels: {leftovers}'


def test_every_registry_entry_has_metadata():
    assert set(METRIC_REGISTRY) == set(METRIC_META)


def test_registry_columns_exist_on_the_measured_frames(blank_7ch):
    """The registry names columns; this asserts the frames actually have them.

    Renaming a column to its um twin without updating the registry would
    otherwise leave a metric silently missing from the ranking table.
    """
    img = _image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(20, 30), slice(20, 23)),
                    (slice(35, 38), slice(35, 38))])
    adh = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)
    cells = measure_cells(img, pixel_size_um=PIXEL_SIZE)
    ecm = measure_ecm(img, pixel_size_um=PIXEL_SIZE)

    available = {'adhesions': set(adh.columns),
                 'cells': set(cells.columns),
                 'ecm': set(ecm)}
    missing = [(name, table, col) for name, (table, col) in METRIC_REGISTRY.items()
               if col not in available[table]]
    assert missing == [], f'registry points at nonexistent columns: {missing}'


def test_pixel_columns_are_retained_alongside_the_um_twins(blank_7ch):
    """Old outputs stay readable and nothing changes meaning under one name."""
    img = _image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(20, 30), slice(20, 23))])
    adh = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)
    assert {'area', 'area_um2'} <= set(adh.columns)
    assert adh['area_um2'][0] == pytest.approx(adh['area'][0] * PIXEL_SIZE ** 2)


def test_area_conversion_matches_pixel_size(blank_7ch):
    img = _image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(20, 30), slice(20, 23))])   # 10 x 3 = 30 px
    adh = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)
    assert adh['area'][0] == 30
    assert adh['area_um2'][0] == pytest.approx(30 * PIXEL_SIZE ** 2)


def test_two_pixel_sizes_give_different_physical_areas(blank_7ch):
    """The whole point of P16: 0.18 and 0.2167 um/px are not interchangeable."""
    img = _image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(20, 30), slice(20, 23))])
    a = measure_adhesions(img, pixel_size_um=0.18)['area_um2'][0]
    b = measure_adhesions(img, pixel_size_um=0.2167)['area_um2'][0]
    assert b / a == pytest.approx((0.2167 / 0.18) ** 2, rel=1e-6)


# -- P15: the alignment-angle gate -----------------------------------------

def test_round_adhesions_report_no_alignment_angle(blank_7ch):
    """A near-circular region has no reliable major axis."""
    img = _image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(28, 34), slice(28, 34))])   # 6x6 square, ar ~ 1
    adh = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)
    assert adh['aspect_ratio'][0] < DEFAULT_MIN_ASPECT_FOR_ALIGNMENT
    assert np.isnan(adh['alignment_angle'][0])


def test_the_gate_can_be_disabled(blank_7ch):
    """Setting the threshold to 0 recovers the pre-P15 behaviour."""
    img = _image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(28, 34), slice(28, 34))])
    gated = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)
    ungated = measure_adhesions(img, pixel_size_um=PIXEL_SIZE,
                                min_aspect_for_alignment=0)
    assert np.isnan(gated['alignment_angle'][0])
    assert not np.isnan(ungated['alignment_angle'][0])


def test_elongated_adhesions_keep_their_angle(blank_7ch):
    img = _image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(29, 32), slice(20, 40))])   # 3 x 20, clearly oblong
    adh = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)
    assert adh['aspect_ratio'][0] >= DEFAULT_MIN_ASPECT_FOR_ALIGNMENT
    assert np.isfinite(adh['alignment_angle'][0])


# -- P14: measure_cells no longer filters ----------------------------------

def test_measure_cells_measures_every_label(blank_7ch):
    """Segmentation owns the area threshold; a second one here could only
    make cells.csv disagree with the segmented stack."""
    img = blank_7ch.copy()
    img[10:14, 10:14, CH['cell_labels']] = 1.0     # 16 px, far below any filter
    img[40:44, 40:44, CH['cell_labels']] = 2.0
    cells = measure_cells(img, pixel_size_um=PIXEL_SIZE)
    assert len(cells) == 2


def test_measure_cells_signature_has_no_area_filter():
    import inspect
    assert 'min_cell_area' not in inspect.signature(measure_cells).parameters


# -- the 7-channel contract ------------------------------------------------

def test_channel_map_matches_the_documented_order():
    assert CH == {'ecm_raw': 0, 'ecm_mask': 1, 'ecm_skeleton': 2,
                  'cell_raw': 3, 'cell_labels': 4, 'force_intensity': 5,
                  'adhesion_labels': 6}


# -- O1: ECM-mask dependency is declared, not hidden -----------------------

ECM_DEPENDENT_COUNT = 20


def test_ecm_dependent_metrics_are_flagged():
    """20 of 38 metrics come from a mask covering ~70% of the field.

    They are kept — they are still measurements — but the dependency must be
    declared so the UI can mark them and drop them from the BH family on
    request.
    """
    flagged = {k for k, v in METRIC_META.items()
               if v.get('depends_on') == 'ecm_mask'}
    assert len(flagged) == ECM_DEPENDENT_COUNT


def test_every_ecm_table_metric_is_flagged():
    """Nothing in the per-image ECM table can be independent of the ECM mask."""
    for name, (table, _) in METRIC_REGISTRY.items():
        if table == 'ecm':
            assert METRIC_META[name].get('depends_on') == 'ecm_mask', name


def test_force_metrics_are_not_flagged():
    """The force columns do not touch the ECM mask and must stay unflagged."""
    for name in ('Adhesion Mean Force', 'Adhesion Max Force',
                 'Adhesion Force Coverage', 'Cell Mean Force'):
        assert METRIC_META[name].get('depends_on') is None, name


def test_flag_value_is_the_one_the_ui_checks():
    """The UI compares against the literal 'ecm_mask'; typos must fail here."""
    values = {v['depends_on'] for v in METRIC_META.values() if 'depends_on' in v}
    assert values == {'ecm_mask'}
