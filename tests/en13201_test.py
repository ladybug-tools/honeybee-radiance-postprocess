"""Test the EN 13201 functions."""
import math

import numpy as np
import pytest

from honeybee_radiance_postprocess.en13201 import grid_point_count, grid_points, \
    semicylinder_directions, semicylindrical_illuminance, lighting_class_compliance


def test_grid_point_count():
    assert grid_point_count(30, 7) == (10, 5)
    assert grid_point_count(36, 4.5) == (12, 3)
    assert grid_point_count(31, 2) == (11, 3)


def test_grid_points():
    points = grid_points(30, 6, origin=(10, 5, 0), direction=(0, 2), height=1.5)
    assert len(points) == 40
    assert points[0] == pytest.approx((9.25, 6.5, 1.5))
    assert points[1] == pytest.approx((7.75, 6.5, 1.5))
    assert points[-1] == pytest.approx((4.75, 33.5, 1.5))


def test_semicylindrical_illuminance_point_source():
    """Compare with the point source formula of EN 13201-3."""
    directions = np.array(semicylinder_directions((1, 0)))
    assert directions[0] == pytest.approx((0, -1, 0), abs=1e-12)
    for x, y, h in ((5, 2, 6.5), (-3, 8, 4.5), (20, -4, 8.5), (0, 10, 5)):
        # vector from the point to a luminaire with an intensity of 1 cd
        to_luminaire = np.array([x, y, h], dtype=float)
        dist = np.linalg.norm(to_luminaire)
        e_v = np.clip(directions @ to_luminaire / dist, 0, None) / dist ** 2
        cos_alpha = x / math.hypot(x, y)
        sin_eps, cos_eps = math.hypot(x, y) / dist, h / dist
        expected = (1 + cos_alpha) * cos_eps ** 2 * sin_eps / (math.pi * h ** 2)
        assert semicylindrical_illuminance([e_v])[0] == pytest.approx(expected, rel=0.01)


def test_lighting_class_compliance_p_class():
    e_h = np.array([6.0, 8.0, 10.0, 12.0])
    result = lighting_class_compliance('P3', e_h)
    assert result['metrics'] == {'e_av': 9.0, 'e_min': 6.0}
    assert result['compliant']
    assert not lighting_class_compliance('P3', e_h * 2)['criteria']['e_av_max']
    result = lighting_class_compliance('P3', e_h, semicylindrical=[1.0, 2.0])
    assert result['metrics']['e_sc_min'] == 1.0
    assert not result['compliant']
    result = lighting_class_compliance('P3', e_h / 0.8, maintenance_factor=0.8)
    assert result['metrics']['e_av'] == pytest.approx(9.0)


def test_lighting_class_compliance_other_classes():
    result = lighting_class_compliance('C4', [5.0, 10.0, 15.0])
    assert result['metrics']['u_o'] == pytest.approx(0.5)
    assert result['compliant']
    assert lighting_class_compliance('SC9', semicylindrical=[0.6])['compliant']
    assert not lighting_class_compliance('EV5', vertical=[4.9, 6.0])['compliant']
    with pytest.raises(ValueError):
        lighting_class_compliance('EV1', horizontal=[60.0])
    with pytest.raises(ValueError):
        lighting_class_compliance('P7', [1.0])
