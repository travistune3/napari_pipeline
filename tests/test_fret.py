"""LUT inversion: the force ceiling, the NaN floor, and continuity at E=0.

Contracts guarded here:
  * below the force ceiling's efficiency floor a pixel is NaN, so the LUT's
    low-efficiency asymptote is never read as data
  * E=0 and E=1e-6 give the same answer — physically identical pixels never at
    opposite ends of the scale
"""
import numpy as np
import pytest

from napari_pipeline.fret import (
    eff_floor_from_force_ceiling, eff_to_force, warn_channel_collisions,
    channel_map_from_params, default_channel_map,
)

DEFAULT_CEILING_PN = 7.0


def test_lut_is_monotone_decreasing(lut):
    """Higher FRET efficiency means lower force, over the whole table."""
    lut_eff, lut_force = lut
    assert np.all(np.diff(lut_eff) > 0), 'efficiency axis must be increasing'
    assert np.all(np.diff(lut_force) <= 0), 'force must not increase with efficiency'


def test_lut_bottoms_out_just_above_zero(lut):
    """The whole channel-5 convention rests on a real force never being 0.0."""
    _, lut_force = lut
    assert lut_force.min() > 0.0
    assert lut_force.min() == pytest.approx(0.0986, abs=1e-3)


def test_default_ceiling_gives_expected_floor(lut):
    lut_eff, lut_force = lut
    floor = eff_floor_from_force_ceiling(DEFAULT_CEILING_PN, lut_eff, lut_force)
    assert floor == pytest.approx(0.1507, abs=1e-3)


def test_zero_ceiling_disables_the_floor(lut):
    lut_eff, lut_force = lut
    assert eff_floor_from_force_ceiling(0, lut_eff, lut_force) == 0.0


def test_ceiling_caps_reported_force(lut):
    """No efficiency anywhere in [0, 1] may report above the ceiling."""
    lut_eff, lut_force = lut
    floor = eff_floor_from_force_ceiling(DEFAULT_CEILING_PN, lut_eff, lut_force)
    eff = np.linspace(0.0, 1.0, 2001)
    force = eff_to_force(eff, lut_eff, lut_force, eff_floor=floor)
    finite = force[np.isfinite(force)]
    assert finite.size > 0
    assert finite.max() <= DEFAULT_CEILING_PN + 1e-6


def test_below_floor_is_nan_not_zero(lut):
    """Sub-floor efficiencies are unmeasurable, not 'zero force'."""
    lut_eff, lut_force = lut
    floor = eff_floor_from_force_ceiling(DEFAULT_CEILING_PN, lut_eff, lut_force)
    force = eff_to_force(np.array([0.0, 0.05, 0.14, floor]),
                         lut_eff, lut_force, eff_floor=floor)
    assert np.isnan(force).all()


def test_no_discontinuity_at_zero(lut):
    """E=0 and E=1e-6 are physically the same pixel and must agree."""
    lut_eff, lut_force = lut
    floor = eff_floor_from_force_ceiling(DEFAULT_CEILING_PN, lut_eff, lut_force)
    a, b = eff_to_force(np.array([0.0, 1e-6]), lut_eff, lut_force, eff_floor=floor)
    assert np.isnan(a) and np.isnan(b)

    # Without a ceiling the old cliff is still visible — this documents exactly
    # what the ceiling exists to exclude, so the guard cannot be removed by
    # accident and called a cleanup.
    a0, b0 = eff_to_force(np.array([0.0, 1e-6]), lut_eff, lut_force, eff_floor=0.0)
    assert np.isnan(a0), 'exact zero must never map onto the asymptote'
    assert b0 > 60.0, 'unguarded, a near-zero efficiency really does read ~64 pN'


def test_non_finite_input_is_nan(lut):
    lut_eff, lut_force = lut
    force = eff_to_force(np.array([np.nan, np.inf, -np.inf]), lut_eff, lut_force,
                         eff_floor=0.15)
    assert np.isnan(force).all()


def test_known_efficiencies_round_trip(lut):
    """Two points well inside the trusted band map to a stable force."""
    lut_eff, lut_force = lut
    floor = eff_floor_from_force_ceiling(DEFAULT_CEILING_PN, lut_eff, lut_force)
    force = eff_to_force(np.array([0.30, 0.55]), lut_eff, lut_force, eff_floor=floor)
    assert np.all(np.isfinite(force))
    assert force[0] > force[1], 'higher efficiency must mean lower force'
    assert 0.0986 <= force.min() <= DEFAULT_CEILING_PN


# -- channel collisions ------------------------------------------------

def test_shipped_channel_maps_do_not_collide(capsys):
    """Neither shipped layout trips the guard."""
    channel_map_from_params({})                       # CM defaults
    channel_map_from_params({'channels': {            # CF layout
        'clover': 0, 'fret': 4, 'ruby': 3, 'ecm': 4,
        'ecm_is_real': False, 'actinin': 2, 'nuclei': 1}})
    assert 'WARNING' not in capsys.readouterr().out


def test_ecm_equals_clover_warns():
    msgs = warn_channel_collisions({'ecm': 0, 'clover': 0, 'actinin': 2})
    assert len(msgs) == 1 and 'ecm' in msgs[0] and 'clover' in msgs[0]


def test_ecm_equals_fret_does_not_warn():
    """The CF ECM-proxy setup is deliberate, not a channel-map mistake."""
    assert warn_channel_collisions(
        {'ecm': 4, 'fret': 4, 'clover': 0, 'actinin': 2}) == []


def test_default_map_has_every_documented_key():
    assert set(default_channel_map()) == {
        'clover', 'fret', 'ruby', 'ecm', 'ecm_is_real', 'actinin', 'nuclei'}
