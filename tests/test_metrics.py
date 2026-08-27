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
    """The registry, the plot types and the metadata name the same metrics.

    They are three hand-maintained dicts keyed by the same strings, so the
    failure mode is a metric that ranks but has no unit, or documentation left
    behind by a metric that no longer exists.
    """
    from napari_pipeline.analysis import METRIC_PLOT_TYPE
    assert set(METRIC_REGISTRY) == set(METRIC_META)
    assert set(METRIC_REGISTRY) == set(METRIC_PLOT_TYPE)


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


# -- P15: the aspect-ratio gate --------------------------------------------
# The gate outlived the metric it was written for. It guarded the retired
# alignment_angle and now guards ecm_angle_deviation, for the same reason: a
# near-circular region's two principal eigenvalues are nearly equal, so which
# eigenvector is "major" is decided by noise and the angle is uniform on
# [0, 90). Reporting that as a measurement puts noise into the ranked table and
# inflates the BH correction for every other metric.


def _textured_ecm(img):
    """Give ecm_raw a real orientation.

    ecm_angle_deviation takes its reference direction from the intensity
    field's structure tensor, so a uniform ecm_raw — which is what the shared
    fixture builds — has no defined orientation anywhere and the metric is
    correctly NaN for every adhesion. These tests are about the *aspect* gate,
    so the field has to be able to answer.
    """
    out = img.copy()
    field = np.zeros(img.shape[:2], dtype=np.float32)
    field[::6, :] = 400.0          # horizontal fibres
    out[..., CH['ecm_raw']] = field
    return out


def test_round_adhesions_report_no_angle(blank_7ch):
    """A near-circular region has no reliable major axis."""
    img = _textured_ecm(_image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(28, 34), slice(28, 34))]))   # 6x6 square, ar ~ 1
    adh = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)
    assert adh['aspect_ratio'][0] < DEFAULT_MIN_ASPECT_FOR_ALIGNMENT
    assert np.isnan(adh['ecm_angle_deviation'][0])


def test_the_gate_can_be_disabled(blank_7ch):
    """Setting the threshold to 0 recovers the pre-P15 behaviour."""
    img = _textured_ecm(_image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(28, 34), slice(28, 34))]))
    gated = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)
    ungated = measure_adhesions(img, pixel_size_um=PIXEL_SIZE,
                                min_aspect_for_alignment=0)
    assert np.isnan(gated['ecm_angle_deviation'][0])
    assert not np.isnan(ungated['ecm_angle_deviation'][0])


def test_elongated_adhesions_keep_their_angle(blank_7ch):
    img = _textured_ecm(_image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(29, 32), slice(20, 40))]))   # 3 x 20, clearly oblong
    adh = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)
    assert adh['aspect_ratio'][0] >= DEFAULT_MIN_ASPECT_FOR_ALIGNMENT
    assert np.isfinite(adh['ecm_angle_deviation'][0])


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

# Was 21 while the retired metrics were still carried as computed columns;
# 14 of those went in the 2026-08-27 deletion, all of them mask-derived.
# Hard-coded rather than derived so that adding a mask-dependent metric has to
# be a deliberate act — the number is the tripwire, not the assertion.
ECM_DEPENDENT_COUNT = 7

# The two dependency kinds are not interchangeable:
#   'ecm_mask'    — derived from the binary mask, so limited by mask quality.
#                   Gated by the UI's "Include ECM-mask-derived metrics" box.
#   'ecm_channel' — derived from the ECM intensity image, so mask quality is
#                   irrelevant. Still subject to whether that channel is really
#                   matrix (O1 root cause #1), which is an acquisition question.
# Only 'ecm_mask' is gated; widening the UI check to both would silently drop
# the coverage-robust metrics that exist precisely to survive a bad mask.
ECM_DEPENDS_VALUES = {'ecm_mask', 'ecm_channel'}


def test_ecm_dependent_metrics_are_flagged():
    """21 metrics come from a mask covering ~70% of the field.

    They are kept — they are still measurements — but the dependency must be
    declared so the UI can mark them and drop them from the BH family on
    request.
    """
    flagged = {k for k, v in METRIC_META.items()
               if v.get('depends_on') == 'ecm_mask'}
    assert len(flagged) == ECM_DEPENDENT_COUNT


def test_every_ecm_table_metric_declares_a_dependency():
    """Nothing in the per-image ECM table can be silently independent of ECM.

    It may depend on the mask or on the channel, but it must say which — the
    two carry different caveats and the UI gates only one of them.
    """
    for name, (table, _) in METRIC_REGISTRY.items():
        if table == 'ecm':
            assert METRIC_META[name].get('depends_on') in ECM_DEPENDS_VALUES, name


def test_coverage_robust_metrics_are_not_mask_gated():
    """The replacements for the skeleton metrics must survive the mask gate.

    They were added because the skeleton metrics track ECM coverage at |rho| up
    to 0.87 (docs/AUDIT.md O1). Flagging them 'ecm_mask' would drop them
    alongside the very metrics they replace whenever a user unchecks the box.
    """
    for name in ('ECM Coherence', 'ECM Orientation Dispersion',
                 'ECM Texture Contrast'):
        assert METRIC_META[name].get('depends_on') == 'ecm_channel', name


def test_force_metrics_are_not_flagged():
    """The force columns do not touch the ECM mask and must stay unflagged."""
    for name in ('Adhesion Mean Force', 'Adhesion Max Force',
                 'Adhesion Force Coverage', 'Cell Mean Force'):
        assert METRIC_META[name].get('depends_on') is None, name


def test_flag_value_is_the_one_the_ui_checks():
    """The UI compares against the literal 'ecm_mask'; typos must fail here."""
    values = {v['depends_on'] for v in METRIC_META.values() if 'depends_on' in v}
    assert values == ECM_DEPENDS_VALUES


# -- O1: the coverage-robust ECM metrics actually are coverage-robust -------
#
# The skeleton metrics are near-deterministic functions of ECM coverage on the
# real data (|rho| up to 0.87). The audit sized that by dilating a real mask:
# an 11-point coverage change destroyed 96% of branches and inflated fibre
# width 2.6x with the underlying structure unchanged. These tests reproduce
# that mechanism synthetically and assert the replacements do not inherit it.

from napari_pipeline.analysis import _ecm_texture_metrics


def _striped_field(size=192, period=12, width=3, amplitude=200.0):
    """Parallel horizontal fibres: an ideal oriented texture."""
    img = np.zeros((size, size), dtype=np.float64)
    mask = np.zeros((size, size), dtype=bool)
    for r in range(0, size, period):
        img[r:r + width, :] = amplitude
        mask[r:r + width, :] = True
    return img, mask


def test_coherence_separates_oriented_from_isotropic():
    """Coherence must be high for aligned fibres and low for isotropic noise."""
    striped, mask = _striped_field()
    rng = np.random.default_rng(0)
    noise = rng.normal(100.0, 30.0, striped.shape)

    aligned = _ecm_texture_metrics(striped, mask)
    isotropic = _ecm_texture_metrics(noise, mask)

    assert aligned['ecm_coherence'] > 0.8
    assert isotropic['ecm_coherence'] < aligned['ecm_coherence'] / 2
    # Orientation dispersion runs the other way: parallel fibres agree.
    assert aligned['ecm_orient_dispersion'] < isotropic['ecm_orient_dispersion']


def test_texture_metrics_are_invariant_to_brightness():
    """A ratio of eigenvalues cannot depend on how bright the acquisition was.

    Brightness varies between acquisitions, so any metric that moves with a
    global scale factor is measuring exposure, not matrix.
    """
    striped, mask = _striped_field()
    dim = _ecm_texture_metrics(striped, mask)
    bright = _ecm_texture_metrics(striped * 7.5, mask)

    assert bright['ecm_coherence'] == pytest.approx(dim['ecm_coherence'], rel=1e-6)
    assert bright['ecm_orient_dispersion'] == pytest.approx(
        dim['ecm_orient_dispersion'], rel=1e-6)
    # GLCM is quantised to each image's own percentile range, so it too must
    # be scale-free.
    assert bright['ecm_glcm_contrast'] == pytest.approx(
        dim['ecm_glcm_contrast'], rel=1e-6)


def test_coverage_change_breaks_skeleton_metrics_but_not_coherence():
    """The O1 mechanism, reproduced: dilation destroys medial-axis topology.

    Dilating the mask leaves the intensity field — the actual structure —
    untouched, so an architecture metric should barely move. Skeleton width is
    measured off the mask and inflates. This is the whole reason the intensity
    metrics exist.
    """
    from skimage.morphology import disk, skeletonize
    from scipy import ndimage

    striped, mask = _striped_field()
    # scipy's binary_dilation, not skimage's — the skimage spelling is
    # deprecated and the footprint semantics are changing under it.
    fat = ndimage.binary_dilation(mask, disk(3))

    assert fat.mean() > mask.mean() + 0.1, 'dilation must move coverage'

    def _skeleton_fiber_width(m):
        skel = skeletonize(m)
        dist = ndimage.distance_transform_edt(m)
        return float(dist[skel].mean()) if skel.any() else 0.0

    thin_w = _skeleton_fiber_width(mask)
    fat_w = _skeleton_fiber_width(fat)
    assert fat_w > thin_w * 1.5, 'fibre width should inflate with dilation'

    # Coherence reads the intensity field, which dilation did not touch.
    thin = _ecm_texture_metrics(striped, mask)
    fatm = _ecm_texture_metrics(striped, fat)
    assert fatm['ecm_coherence'] == pytest.approx(thin['ecm_coherence'], rel=1e-9)


def test_texture_metrics_survive_degenerate_input():
    """A flat or empty field must yield NaN, never a fabricated number."""
    flat = np.full((64, 64), 500.0)
    full_mask = np.ones((64, 64), dtype=bool)

    out = _ecm_texture_metrics(flat, full_mask)
    assert np.isnan(out['ecm_glcm_contrast'])      # no dynamic range to quantise
    assert np.isnan(out['ecm_orient_dispersion'])  # no gradient, no orientation
    # A mask with no background has no gaps — that is 0, not NaN.
    assert out['ecm_gap_count_norm'] == 0.0


def test_gap_density_counts_holes_not_coverage():
    """Gap density must respond to how the background is broken up."""
    one_hole = np.ones((64, 64), dtype=bool)
    one_hole[10:30, 10:30] = False

    many_holes = np.ones((64, 64), dtype=bool)
    for r in range(10, 50, 8):
        for c in range(10, 50, 8):
            many_holes[r:r + 3, c:c + 3] = False

    img = np.zeros((64, 64))
    a = _ecm_texture_metrics(img, one_hole)['ecm_gap_count_norm']
    b = _ecm_texture_metrics(img, many_holes)['ecm_gap_count_norm']
    assert b > a


# -- Deletion contract: the skeleton metrics are gone ----------------------
# Fifteen metrics were removed on 2026-08-27 (AUDIT.md §12). They spent a while
# as computed-but-unranked columns, which only meant the CSVs carried numbers
# nobody should read. These tests assert they are actually gone rather than
# quietly reappearing — the failure mode is someone reintroducing a branch count
# because "the ECM tab looks empty".

DELETED_COLUMNS = {
    'adhesions': ['dist_to_skeleton', 'dist_to_skeleton_um', 'alignment_angle',
                  'fiber_width', 'fiber_width_um', 'branch_overlap_count',
                  'local_ecm_curvature', 'local_ecm_curvature_per_um',
                  'ecm_overlap_frac', 'on_ecm'],
    'cells':     ['adhesions_on_ecm_frac', 'mean_force_off_ecm'],
    'ecm':       ['skeleton_length', 'skeleton_length_um', 'mean_fiber_width',
                  'mean_fiber_width_um', 'branch_points', 'n_branches',
                  'branch_density', 'branch_density_per_um2',
                  'mean_branch_length', 'mean_branch_length_um',
                  'dead_end_ratio', 'sholl_auc', 'sholl_peak'],
}


def test_deleted_metrics_are_not_computed(blank_7ch):
    img = _image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(20, 30), slice(20, 23)),
                    (slice(35, 38), slice(35, 38))])
    frames = {'adhesions': set(measure_adhesions(img, pixel_size_um=PIXEL_SIZE).columns),
              'cells': set(measure_cells(img, pixel_size_um=PIXEL_SIZE).columns),
              'ecm': set(measure_ecm(img, pixel_size_um=PIXEL_SIZE))}
    back = [(table, col) for table, cols in DELETED_COLUMNS.items()
            for col in cols if col in frames[table]]
    assert back == [], f'deleted metric is being computed again: {back}'


def test_no_registry_entry_points_at_a_deleted_column():
    """The registry drives the ranking, so a stale entry there is a KeyError in
    front of a user rather than a quiet gap."""
    stale = [(name, table, col) for name, (table, col) in METRIC_REGISTRY.items()
             if col in DELETED_COLUMNS.get(table, ())]
    assert stale == [], stale


def test_skan_is_no_longer_imported():
    """The whole skan dependency went with the skeleton metrics. If it comes
    back, the dependency has returned without the discussion."""
    import inspect
    import napari_pipeline.analysis as analysis
    assert 'skan' not in inspect.getsource(analysis)


# -- The coverage-robust replacements --------------------------------------

def test_angle_deviation_is_relative_not_absolute(blank_7ch):
    """Rotating the whole field must not change an adhesion-vs-matrix angle.

    This is what Adhesion Alignment Angle could not offer: its reference came
    from the skeleton, which moves with coverage. A relative angle against the
    intensity field is invariant to how the sample was oriented on the stage.
    """
    img = blank_7ch.copy()
    h, w = img.shape[:2]
    # Horizontal matrix stripes + a horizontal (elongated) adhesion on them.
    rows_ = np.arange(h)
    img[..., CH['ecm_raw']] = (100.0 + 150.0 * (rows_[:, None] % 12 < 3)).astype(float)
    img[..., CH['ecm_mask']] = 1.0
    img[30:33, 15:45, CH['adhesion_labels']] = 1
    img[30:33, 15:45, CH['force_intensity']] = 2.0
    img[10:54, 10:54, CH['cell_labels']] = 1

    straight = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)
    rot = measure_adhesions(np.rot90(img, k=1, axes=(0, 1)).copy(),
                            pixel_size_um=PIXEL_SIZE)

    a = straight['ecm_angle_deviation'].dropna()
    b = rot['ecm_angle_deviation'].dropna()
    assert len(a) and len(b)
    assert a.iloc[0] == pytest.approx(b.iloc[0], abs=5.0)


def test_angle_deviation_separates_along_from_across(blank_7ch):
    """An adhesion lying along the fibres must read lower than one across them."""
    def _one(adh_slice):
        img = blank_7ch.copy()
        h = img.shape[0]
        rows_ = np.arange(h)
        img[..., CH['ecm_raw']] = (100.0 + 150.0 * (rows_[:, None] % 12 < 3)).astype(float)
        img[..., CH['ecm_mask']] = 1.0
        img[adh_slice[0], adh_slice[1], CH['adhesion_labels']] = 1
        img[adh_slice[0], adh_slice[1], CH['force_intensity']] = 2.0
        img[5:59, 5:59, CH['cell_labels']] = 1
        d = measure_adhesions(img, pixel_size_um=PIXEL_SIZE)['ecm_angle_deviation']
        return d.dropna().iloc[0]

    along = _one((slice(30, 33), slice(15, 45)))    # long axis horizontal
    across = _one((slice(15, 45), slice(30, 33)))   # long axis vertical
    assert along < across
    assert across - along > 45.0


def test_area_weighted_size_tracks_the_tail_not_the_median(blank_7ch):
    """Adding one large adhesion must move it, where a median would not."""
    small = [(slice(20 + 4 * i, 22 + 4 * i), slice(20, 22)) for i in range(6)]
    img_a = _image_with_one_cell_and_adhesions(blank_7ch, small)
    img_b = _image_with_one_cell_and_adhesions(
        blank_7ch, small + [(slice(44, 50), slice(30, 40))])

    a = measure_cells(img_a, pixel_size_um=PIXEL_SIZE)['adhesion_area_weighted_size'][0]
    b = measure_cells(img_b, pixel_size_um=PIXEL_SIZE)['adhesion_area_weighted_size'][0]
    assert b > a * 1.5


def test_force_size_slope_needs_enough_adhesions(blank_7ch):
    """Fewer than 5 measurable adhesions cannot support a fitted slope."""
    few = _image_with_one_cell_and_adhesions(
        blank_7ch, [(slice(20, 24), slice(20, 24)),
                    (slice(30, 34), slice(30, 34))])
    cells = measure_cells(few, pixel_size_um=PIXEL_SIZE)
    assert np.isnan(cells['force_area_slope'][0])
