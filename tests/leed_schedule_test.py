"""Test the shading schedules for more than 6 aperture groups."""
import json

import numpy as np
import pytest

from honeybee_radiance_postprocess.ies.lm import dynamic_schedule_direct_illuminance
from honeybee_radiance_postprocess.leed.leed import leed_states_schedule


@pytest.mark.parametrize('use_states', [True, False])
@pytest.mark.parametrize(
    'function', [leed_states_schedule, dynamic_schedule_direct_illuminance])
def test_two_percent_rule_fails_in_first_hour(function, use_states, tmp_path):
    groups = [f'group_{i}' for i in range(7)]
    (tmp_path / 'sun-up-hours.txt').write_text('8.5\n9.5')
    (tmp_path / 'grids_info.json').write_text(json.dumps([{
        'full_id': 'g', 'name': 'g', 'count': 1,
        'light_path': [[group] for group in groups]}]))
    (tmp_path / 'grid_states.json').write_text(json.dumps(
        {'g': {group: [f'0_{group}', f'1_{group}'] for group in groups}}))
    # at 8 am the direct illuminance stays above 1000 lux with all groups shaded
    for group in groups:
        for state in (0, 1):
            folder = tmp_path / group / f'{state}_{group}' / 'direct'
            folder.mkdir(parents=True)
            np.save(folder / 'g.npy', np.array([[50000, 0]], np.float32))
    assert function(str(tmp_path), use_states=use_states)[1] == {'g': [8]}
