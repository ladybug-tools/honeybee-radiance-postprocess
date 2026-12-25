"""Test WELL functions."""
import json

import numpy as np
from honeybee.model import Model
from honeybee_radiance.sensorgrid import SensorGrid
from ladybug_geometry.geometry3d.mesh import Mesh3D
from ladybug_geometry.geometry3d.pointvector import Point3D

from honeybee_radiance_postprocess.well.well import well_annual_daylight


def test_well_l01_en17037_counts_all_daylight_hours(tmp_path):
    # daylight hours are 6 am to 6 pm and the sensors are lit until noon
    daylight_hours = [1 if 6 <= hoy % 24 < 18 else 0 for hoy in range(8760)]
    sun_up_hours = [hoy for hoy in range(8760) if daylight_hours[hoy]]
    total = np.array([[1000 if hoy % 24 < 12 else 0 for hoy in sun_up_hours]] * 2)
    results = tmp_path / 'results'
    for res_type, array in (('total', total), ('direct', total * 0)):
        folder = results / '__static_apertures__' / 'default' / res_type
        folder.mkdir(parents=True)
        np.save(folder / 'grid.npy', array.astype(np.float32))
    (results / 'sun-up-hours.txt').write_text('\n'.join(map(str, sun_up_hours)))
    (results / 'grids_info.json').write_text(json.dumps([{
        'full_id': 'grid', 'name': 'grid', 'count': 2,
        'light_path': [['__static_apertures__']]}]))
    mesh = Mesh3D(
        [Point3D(0, 0), Point3D(1, 0), Point3D(1, 1), Point3D(0, 1)],
        [(0, 1, 2), (0, 2, 3)])
    model = Model('model')
    model.properties.radiance.add_sensor_grids([SensorGrid.from_mesh3d('grid', mesh)])
    model.to_hbjson('model', str(tmp_path))

    well_annual_daylight(str(results), daylight_hours, str(tmp_path / 'well'))

    summary = json.loads((tmp_path / 'well' / 'l01_well_summary.json').read_text())
    assert [i['comply'] for i in summary if i['method'] == 'EN 17037'] == [True]
