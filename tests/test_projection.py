"""Projection: depth invariance, and the no-valid-signal NaN path.

Contracts guarded here:
  * projection weights are masked by the FRET exclusion mask
  * projections are a mean over Z, so classifier features do not scale with
    slice count
  * the camera offset is removed from every channel
  * a (C, H, W) plane is a one-slice stack; any other shape is refused
  * a file's own axis labels decide its layout when it has them
"""
import numpy as np
import pytest
import tifffile

from napari_pipeline.projection import (
    _fret_weighted_mean, as_zcyx, project_actinin, project_channels,
    read_stack,
)

CF_CHANNELS = {'clover': 0, 'fret': 4, 'ruby': 3, 'ecm': 4,
               'ecm_is_real': False, 'actinin': 2, 'nuclei': 1}
FRET_PARAMS = {'abt': 0.1978, 'dbt': 0.0617, 'G': 0.19,
               'venus_thres': 100, 'leave_neg': False}


def _synthetic_stack(n_z, seed=0):
    """(Z, 5, H, W) uint16 stack with structure, a camera offset, and noise."""
    rng = np.random.default_rng(seed)
    h = w = 32
    base = np.zeros((5, h, w), dtype=np.float64)
    for c in range(5):
        base[c, 8:24, 8:24] = 400.0 + 120.0 * c      # a bright square
    base += 500.0                                     # camera offset
    stack = np.empty((n_z, 5, h, w), dtype=np.uint16)
    for z in range(n_z):
        stack[z] = np.clip(base + rng.normal(0, 5, base.shape),
                           0, 65535).astype(np.uint16)
    return stack


# -- depth invariance --------------------------------------------------

@pytest.mark.parametrize('channel', ['collagen', 'actinin', 'clover', 'nuclei'])
def test_projection_does_not_scale_with_stack_depth(channel, lut):
    """The bug this suite exists to prevent recurring.

    Duplicating every slice doubles the stack depth without changing the
    imaged content. A mean projection is unmoved; a sum projection doubles,
    which is what made the classifier call deep stacks 96% matrix.
    """
    lut_eff, lut_force = lut
    shallow = _synthetic_stack(12)
    deep = np.repeat(shallow, 2, axis=0)            # 24 slices, same content

    kwargs = dict(fret_params=FRET_PARAMS, lut_eff=lut_eff, lut_force=lut_force,
                  channel_map=CF_CHANNELS, background_subtract=True)
    a = project_channels(shallow, **kwargs)[channel]
    b = project_channels(deep, **kwargs)[channel]

    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-4)


def test_uneven_depths_give_comparable_magnitudes(lut):
    """Not just exact duplication: two independent depths must agree closely."""
    lut_eff, lut_force = lut
    kwargs = dict(fret_params=FRET_PARAMS, lut_eff=lut_eff, lut_force=lut_force,
                  channel_map=CF_CHANNELS, background_subtract=True)
    a = project_channels(_synthetic_stack(10, seed=1), **kwargs)['collagen']
    b = project_channels(_synthetic_stack(40, seed=2), **kwargs)['collagen']
    ratio = float(b.mean() / a.mean())
    assert 0.95 < ratio < 1.05, f'4x depth changed mean brightness by {ratio:.2f}x'


def test_project_actinin_is_a_mean_over_z():
    col = np.full((7, 8, 8), 100.0, dtype=np.float32)
    actin = np.full((7, 8, 8), 250.0, dtype=np.float32)
    proj = project_actinin(col, actin, ecm_is_real=False)
    assert proj == pytest.approx(np.full((8, 8), 250.0))   # mean, not 7x250


# -- the NaN path -----------------------------------------------------

def test_weighted_mean_returns_nan_where_all_weight_is_zero():
    """Zero total weight means 'no valid slice anywhere', which is not E=0.

    Returning 0.0 here is what fed the LUT its 64 pN asymptote.
    """
    vol = np.ones((4, 3, 3), dtype=np.float64)
    weights = np.zeros((4, 3, 3), dtype=np.float64)
    weights[:, 0, 0] = 1.0
    out = _fret_weighted_mean(vol, weights)
    assert out[0, 0] == pytest.approx(1.0)
    assert np.isnan(out[1, 1])


def test_weighted_mean_respects_the_weights():
    vol = np.array([[[1.0]], [[3.0]]])
    weights = np.array([[[1.0]], [[3.0]]])
    assert _fret_weighted_mean(vol, weights)[0, 0] == pytest.approx(2.5)


def test_excluded_voxels_cannot_vote(lut):
    """Weighting must be masked by the FRET validity mask.

    With venus_thres above every acceptor value, nothing is measurable, so the
    projected force must be entirely NaN rather than a confident zero.
    """
    lut_eff, lut_force = lut
    stack = _synthetic_stack(8)
    result = project_channels(
        stack, {**FRET_PARAMS, 'venus_thres': 65535}, lut_eff, lut_force,
        channel_map=CF_CHANNELS, background_subtract=True)
    assert np.isnan(result['force']).all()


def test_force_never_exceeds_the_ceiling(lut):
    lut_eff, lut_force = lut
    result = project_channels(
        _synthetic_stack(16), FRET_PARAMS, lut_eff, lut_force,
        channel_map=CF_CHANNELS, background_subtract=True,
        force_ceiling_pn=7.0)
    finite = result['force'][np.isfinite(result['force'])]
    if finite.size:
        assert finite.max() <= 7.0 + 1e-6


def test_projection_returns_every_documented_key(lut):
    lut_eff, lut_force = lut
    result = project_channels(
        _synthetic_stack(6), FRET_PARAMS, lut_eff, lut_force,
        channel_map=CF_CHANNELS, background_subtract=True)
    assert {'collagen', 'actinin', 'fc', 'eff', 'force', 'clover',
            'nuclei'} <= set(result)


# -- the camera offset is removed from every channel -------------------

@pytest.mark.parametrize('channel', ['collagen', 'actinin', 'clover', 'nuclei'])
def test_background_subtraction_removes_the_camera_offset(channel, lut):
    """The synthetic stack carries a 500-count offset on every channel.

    With subtraction on, the projected background must sit near zero; with it
    off, near the offset. The offset is a per-acquisition constant that the
    classifier would otherwise read as signal.
    """
    lut_eff, lut_force = lut
    stack = _synthetic_stack(10)
    common = dict(fret_params=FRET_PARAMS, lut_eff=lut_eff, lut_force=lut_force,
                  channel_map=CF_CHANNELS)
    on = project_channels(stack, background_subtract=True, **common)[channel]
    off = project_channels(stack, background_subtract=False, **common)[channel]

    corner_on = float(np.median(on[:4, :4]))     # background, away from the square
    corner_off = float(np.median(off[:4, :4]))
    assert corner_on < 60, f'offset not removed: background is {corner_on:.0f}'
    assert corner_off > 400, f'expected the raw offset, got {corner_off:.0f}'


def test_subtraction_is_a_noop_on_already_corrected_data(lut):
    """The CM set arrives offset-corrected (mode ~0); subtracting must not harm it."""
    lut_eff, lut_force = lut
    stack = _synthetic_stack(8).astype(np.int32) - 500     # remove the offset
    stack = np.clip(stack, 0, None).astype(np.uint16)
    common = dict(fret_params=FRET_PARAMS, lut_eff=lut_eff, lut_force=lut_force,
                  channel_map=CF_CHANNELS)
    on = project_channels(stack, background_subtract=True, **common)['collagen']
    off = project_channels(stack, background_subtract=False, **common)['collagen']
    np.testing.assert_allclose(on, off, rtol=1e-5, atol=1.0)


# -- input shape --------------------------------------------------------

def test_a_plane_projects_like_a_one_slice_stack(lut):
    lut_eff, lut_force = lut
    stack = _synthetic_stack(1)
    kwargs = dict(fret_params=FRET_PARAMS, lut_eff=lut_eff, lut_force=lut_force,
                  channel_map=CF_CHANNELS)
    plane = project_channels(stack[0], **kwargs)
    one = project_channels(stack, **kwargs)
    assert plane.keys() == one.keys()
    for k in one:
        np.testing.assert_array_equal(plane[k], one[k])


def test_as_zcyx_leaves_a_stack_alone():
    stack = _synthetic_stack(3)
    assert as_zcyx(stack, CF_CHANNELS) is stack


@pytest.mark.parametrize('shape', [
    (32, 32),             # a bare 2-D image
    (2, 3, 5, 32, 32),    # 5-D
    (3, 32, 32),          # a single-channel z-stack: too few channels
])
def test_as_zcyx_refuses_shapes_it_cannot_read(shape):
    with pytest.raises(ValueError):
        as_zcyx(np.zeros(shape, dtype=np.uint16), CF_CHANNELS)


def test_as_zcyx_refuses_channels_last():
    with pytest.raises(ValueError, match='channel'):
        as_zcyx(np.zeros((32, 32, 5), dtype=np.uint16), CF_CHANNELS)


def test_as_zcyx_refuses_a_stack_with_too_few_channels():
    with pytest.raises(ValueError, match='index 4'):
        as_zcyx(np.zeros((6, 3, 32, 32), dtype=np.uint16), CF_CHANNELS)


def _write(tmp_path, arr, axes=None):
    p = tmp_path / 'img.tif'
    if axes is None:
        tifffile.imwrite(p, arr)
    else:
        tifffile.imwrite(p, arr, imagej=True, metadata={'axes': axes})
    return p


def test_read_stack_takes_a_labelled_stack_as_is(tmp_path):
    stack = _synthetic_stack(4)
    np.testing.assert_array_equal(
        read_stack(_write(tmp_path, stack, 'ZCYX'), CF_CHANNELS), stack)


def test_read_stack_gives_a_labelled_plane_one_slice(tmp_path):
    plane = _synthetic_stack(1)[0]
    out = read_stack(_write(tmp_path, plane, 'CYX'), CF_CHANNELS)
    assert out.shape == (1,) + plane.shape
    np.testing.assert_array_equal(out[0], plane)


def test_read_stack_refuses_a_labelled_single_channel_stack(tmp_path):
    """Shape alone would read these 8 slices as 8 channels."""
    zyx = np.zeros((8, 32, 32), dtype=np.uint16)
    with pytest.raises(ValueError, match='no channel axis'):
        read_stack(_write(tmp_path, zyx, 'ZYX'), CF_CHANNELS)


def test_read_stack_falls_back_to_shape_when_unlabelled(tmp_path):
    stack = _synthetic_stack(2)
    np.testing.assert_array_equal(
        read_stack(_write(tmp_path, stack), CF_CHANNELS), stack)
    with pytest.raises(ValueError, match='channels-last'):
        read_stack(_write(tmp_path, np.zeros((32, 32, 5), np.uint16)),
                   CF_CHANNELS)
