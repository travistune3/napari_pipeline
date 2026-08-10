"""Mouse identity and pixel size — the metadata that makes results meaningful.

Findings guarded here — see docs/AUDIT.md:
  F5  the statistical unit is the mouse; losing mouse_id silently
      pseudoreplicates by ~700x and turns p = 0.86 into p = 2e-9
  F7  the single mouse-ID pattern matched no filename in the CF project, and
      mouse_id was 'unknown' for the entire dataset without any warning
  P16 pixel size, now read from the image's own metadata
"""
import numpy as np
import pytest
import tifffile

from napari_pipeline.batch import (
    DEFAULT_MOUSE_ID_PATTERNS, parse_mouse_id, read_pixel_size_um,
    resolve_pixel_size_um,
)
from napari_pipeline.segmentation import REFERENCE_PIXEL_SIZE_UM


# -- F7: both real filename layouts ----------------------------------------

@pytest.mark.parametrize('name,expected', [
    ('20240403_1819_1819_2_CM_CS1.tif', '1819'),    # cardiomyocyte
    ('20240403_1820_1820_3_CM_L4.tif', '1820'),
    ('251014_CF_decm_3387_018.tif', '3387'),        # fibroblast
    ('251014_CF_decm_2929_036.tif', '2929'),
    ('251014_CF_decm_3386_.tif', '3386'),           # no field number
])
def test_both_shipped_filename_layouts_parse(name, expected):
    assert parse_mouse_id(name) == expected


def test_unparseable_name_is_flagged_not_silently_dropped():
    """'unknown' must be visible: it is what F5 looks like when it recurs."""
    assert parse_mouse_id('some_random_file.tif') == 'unknown'


def test_custom_regex_overrides_the_defaults():
    assert parse_mouse_id('exp_M42_003.tif', r'_M(\d+)_') == '42'


def test_custom_regex_accepts_a_list():
    assert parse_mouse_id('exp_M42_003.tif', [r'_nope_(\d+)_', r'_M(\d+)_']) == '42'


def test_default_patterns_do_not_cross_match():
    """Each pattern must claim its own layout, not the other's."""
    cm, cf = DEFAULT_MOUSE_ID_PATTERNS
    import re
    assert re.search(cm, '251014_CF_decm_3387_018.tif') is None
    assert re.search(cf, '20240403_1819_1819_2_CM_CS1.tif') is None


# -- P16: pixel size from image metadata -----------------------------------

def _write_tif(path, pixel_size_um=None, unit='micron'):
    data = np.zeros((4, 4), dtype=np.uint16)
    kwargs = {}
    if pixel_size_um is not None:
        kwargs['resolution'] = (1.0 / pixel_size_um, 1.0 / pixel_size_um)
        kwargs['metadata'] = {'unit': unit}
    tifffile.imwrite(str(path), data, imagej=True, **kwargs)
    return path


def test_reads_micron_pixel_size(tmp_path):
    f = _write_tif(tmp_path / 'a.tif', 0.2167)
    assert read_pixel_size_um(f) == pytest.approx(0.2167, rel=1e-4)


def test_converts_nanometres(tmp_path):
    f = _write_tif(tmp_path / 'b.tif', 216.7, unit='nm')
    assert read_pixel_size_um(f) == pytest.approx(0.2167, rel=1e-3)


def test_returns_none_without_resolution_metadata(tmp_path):
    f = _write_tif(tmp_path / 'c.tif', None)
    assert read_pixel_size_um(f) is None


def test_missing_file_returns_none_rather_than_raising(tmp_path):
    assert read_pixel_size_um(tmp_path / 'does_not_exist.tif') is None


def test_metadata_used_when_params_is_silent(tmp_path):
    f = _write_tif(tmp_path / 'd.tif', 0.2167)
    assert resolve_pixel_size_um(f, {}) == pytest.approx(0.2167, rel=1e-4)


def test_explicit_params_override_metadata(tmp_path):
    """An explicit setting wins — silently ignoring it would be worse."""
    f = _write_tif(tmp_path / 'e.tif', 0.2167)
    assert resolve_pixel_size_um(f, {'pixel_size_um': 0.18}) == pytest.approx(0.18)


def test_disagreement_is_reported(tmp_path, capsys):
    f = _write_tif(tmp_path / 'f.tif', 0.2167)
    resolve_pixel_size_um(f, {'pixel_size_um': 0.18})
    assert 'WARNING' in capsys.readouterr().out


def test_close_agreement_is_quiet(tmp_path, capsys):
    """0.18 vs 0.180375 is not worth shouting about."""
    f = _write_tif(tmp_path / 'g.tif', 0.180375)
    resolve_pixel_size_um(f, {'pixel_size_um': 0.18})
    assert 'WARNING' not in capsys.readouterr().out


def test_no_metadata_and_no_params_warns_and_falls_back(tmp_path, capsys):
    f = _write_tif(tmp_path / 'h.tif', None)
    assert resolve_pixel_size_um(f, {}) == REFERENCE_PIXEL_SIZE_UM
    assert 'WARNING' in capsys.readouterr().out
