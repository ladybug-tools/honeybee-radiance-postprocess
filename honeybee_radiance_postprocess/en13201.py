"""Functions for EN 13201 road lighting post-processing.

The functions cover the lighting classes of EN 13201-2:2015 that use illuminance:
P classes (pedestrian and low speed areas), C classes (conflict areas), SC classes
(semi-cylindrical illuminance) and EV classes (vertical illuminance). The
calculation grids follow EN 13201-3:2015. EN 13201-3 disregards inter-reflections,
so simulations that follow it use no ambient bounces (-ab 0).
"""
import math

from . import np


# EN 13201-2:2015, Table 3. Maintained illuminance in lux. The values for vertical
# (e_v_min) and semi-cylindrical (e_sc_min) illuminance apply if facial
# recognition is necessary.
P_CLASSES = {
    'P1': {'e_av': 15.0, 'e_min': 3.0, 'e_v_min': 5.0, 'e_sc_min': 5.0},
    'P2': {'e_av': 10.0, 'e_min': 2.0, 'e_v_min': 3.0, 'e_sc_min': 2.0},
    'P3': {'e_av': 7.5, 'e_min': 1.5, 'e_v_min': 2.5, 'e_sc_min': 1.5},
    'P4': {'e_av': 5.0, 'e_min': 1.0, 'e_v_min': 1.5, 'e_sc_min': 1.0},
    'P5': {'e_av': 3.0, 'e_min': 0.6, 'e_v_min': 1.0, 'e_sc_min': 0.6},
    'P6': {'e_av': 2.0, 'e_min': 0.4, 'e_v_min': 0.6, 'e_sc_min': 0.2},
}
# EN 13201-2:2015, Table 2. Maintained average illuminance and overall uniformity.
C_CLASSES = {
    name: {'e_av': e_av, 'u_o': 0.4} for name, e_av in
    (('C0', 50.0), ('C1', 30.0), ('C2', 20.0), ('C3', 15.0), ('C4', 10.0),
     ('C5', 7.5))
}
# EN 13201-2:2015, Tables 5 and 6. Maintained minimum illuminance at 1.5 m height.
SC_CLASSES = {
    'SC{}'.format(i + 1): {'e_sc_min': e} for i, e in
    enumerate((10.0, 7.5, 5.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5))
}
EV_CLASSES = {
    'EV{}'.format(i + 1): {'e_v_min': e} for i, e in
    enumerate((50.0, 30.0, 10.0, 7.5, 5.0, 0.5))
}
LIGHTING_CLASSES = {**P_CLASSES, **C_CLASSES, **SC_CLASSES, **EV_CLASSES}


def grid_point_count(length, width):
    """Get the number of points of an EN 13201-3 illuminance grid.

    Args:
        length: Length of the field of calculation in meters. For a road, this is
            the spacing of two consecutive luminaires in the same row.
        width: Width of the relevant area in meters.

    Returns:
        A tuple with the number of points along the length (N) and across the
        width (n). N is 10 for a length up to 30 m. Otherwise, N is the smallest
        integer that gives a spacing of 3 m or less. n is the smallest integer
        that gives a spacing of 1.5 m or less, and at least 3.
    """
    count_l = 10 if length <= 30 else int(math.ceil(length / 3.0 - 1e-9))
    count_w = max(3, int(math.ceil(width / 1.5 - 1e-9)))
    return count_l, count_w


def grid_points(length, width, origin=(0, 0, 0), direction=(1, 0), height=0):
    """Get the points of an EN 13201-3 illuminance grid.

    The points have a spacing of D = length / N along the area and d = width / n
    across it. The first point is at D / 2 and d / 2 from the origin.

    Args:
        length: Length of the field of calculation in meters. For a road, this is
            the spacing of two consecutive luminaires in the same row.
        width: Width of the relevant area in meters.
        origin: Corner of the field of calculation. For a road, this is the
            position of the first luminaire projected on one edge of the area.
        direction: Horizontal vector along the length of the area. The width
            extends 90 degrees counterclockwise from it.
        height: Height of the points above the origin in meters. EN 13201-3
            uses 0 for horizontal illuminance and 1.5 for semi-cylindrical and
            vertical illuminance.

    Returns:
        A list of (x, y, z) tuples. The points across the width of the first row
        come first.
    """
    count_l, count_w = grid_point_count(length, width)
    dx, dy = direction[0], direction[1]
    norm = math.hypot(dx, dy)
    dx, dy = dx / norm, dy / norm
    points = []
    for i in range(count_l):
        along = (i + 0.5) * length / count_l
        for j in range(count_w):
            across = (j + 0.5) * width / count_w
            points.append((
                origin[0] + along * dx - across * dy,
                origin[1] + along * dy + across * dx,
                origin[2] + height
            ))
    return points


def semicylinder_directions(facing, count=13):
    """Get sensor directions to compute semi-cylindrical illuminance.

    Semi-cylindrical illuminance is the mean illuminance on the curved surface of
    a small vertical semi-cylinder. It is the mean of the vertical illuminance
    over the horizontal directions within 90 degrees of the facing direction.
    The directions have equal angular steps between -90 and 90 degrees.

    Args:
        facing: Horizontal vector that the curved surface faces. EN 13201-3
            orients it along the main direction of pedestrian movement. For a
            road, this is usually along the road.
        count: Number of directions, at least 3. For one point source, the
            default of 13 directions gives an error below 1% if the light
            arrives within 120 degrees of the facing direction.

    Returns:
        A list of (x, y, z) unit vectors.
    """
    assert count >= 3, 'count must be at least 3. Got {}.'.format(count)
    angle = math.atan2(facing[1], facing[0])
    step = math.pi / (count - 1)
    return [
        (math.cos(angle - math.pi / 2 + i * step),
         math.sin(angle - math.pi / 2 + i * step), 0.0)
        for i in range(count)
    ]


def semicylindrical_illuminance(values):
    """Compute semi-cylindrical illuminance with the trapezoidal rule.

    Args:
        values: Array of vertical illuminance with one row per point and one
            column per direction of semicylinder_directions().

    Returns:
        An array with the semi-cylindrical illuminance of each point.
    """
    values = np.asarray(values, dtype=float)
    weights = np.full(values.shape[-1], 1.0 / (values.shape[-1] - 1))
    weights[0] = weights[-1] = 0.5 / (values.shape[-1] - 1)
    return values @ weights


def lighting_class_compliance(
        lighting_class, horizontal=None, vertical=None, semicylindrical=None,
        maintenance_factor=1):
    """Check illuminance values against a lighting class of EN 13201-2:2015.

    Args:
        lighting_class: Name of a P, C, SC or EV class. For example, 'P3'.
        horizontal: Horizontal illuminance at the points of grid_points() at
            height 0. Required for P and C classes.
        vertical: Vertical illuminance at the points of grid_points() at height
            1.5, facing the direction of interest. Required for EV classes. For
            P classes, it adds the requirement for facial recognition.
        semicylindrical: Semi-cylindrical illuminance at the points of
            grid_points() at height 1.5. Required for SC classes. For P classes,
            it adds the requirement for facial recognition.
        maintenance_factor: Factor that converts the input values to maintained
            values. Use 1 if the simulated luminaires include it already.

    Returns:
        A dictionary with the keys 'metrics', 'criteria' and 'compliant'.
        'metrics' has the average ('e_av') and minimum ('e_min') horizontal
        illuminance, the overall uniformity ('u_o'), and the minimum vertical
        ('e_v_min') and semi-cylindrical ('e_sc_min') illuminance that the class
        uses. 'criteria' has one boolean per requirement. 'e_av_max' checks
        that the average illuminance of a P class does not exceed 1.5 times the
        class value. 'compliant' is True if all criteria are met.
    """
    if lighting_class not in LIGHTING_CLASSES:
        raise ValueError('Unknown lighting class "{}". Choose from: {}.'.format(
            lighting_class, ', '.join(LIGHTING_CLASSES)))
    target = LIGHTING_CLASSES[lighting_class]

    def maintained(values, name):
        if values is None:
            raise ValueError('Class {} needs {} illuminance.'.format(
                lighting_class, name))
        return np.asarray(values, dtype=float) * maintenance_factor

    metrics, criteria = {}, {}
    if 'e_av' in target:
        e_h = maintained(horizontal, 'horizontal')
        metrics['e_av'], metrics['e_min'] = float(e_h.mean()), float(e_h.min())
        criteria['e_av'] = metrics['e_av'] >= target['e_av']
        if 'u_o' in target:
            metrics['u_o'] = metrics['e_min'] / metrics['e_av'] \
                if metrics['e_av'] > 0 else 0.0
            criteria['u_o'] = metrics['u_o'] >= target['u_o']
        else:
            criteria['e_min'] = metrics['e_min'] >= target['e_min']
            criteria['e_av_max'] = metrics['e_av'] <= 1.5 * target['e_av']
    is_p_class = lighting_class in P_CLASSES
    for key, name, values in (('e_v_min', 'vertical', vertical),
                              ('e_sc_min', 'semi-cylindrical', semicylindrical)):
        if key in target and (values is not None or not is_p_class):
            metrics[key] = float(maintained(values, name).min())
            criteria[key] = metrics[key] >= target[key]
    return {'metrics': metrics, 'criteria': criteria,
            'compliant': all(criteria.values())}
