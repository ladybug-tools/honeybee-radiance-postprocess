"""Test Results class."""
from pathlib import Path
import json

from ladybug.futil import nukedir
from honeybee_radiance_postprocess.results.annual_daylight import AnnualDaylight
from honeybee_radiance_postprocess.ies.lm import dynamic_schedule_direct_illuminance
from honeybee_radiance_postprocess.leed.leed import leed_option_one, leed_states_schedule


def test_two_percent_rule_fails_only_in_occupied_hours():
    folder = './tests/assets/leed/with_shade_transmittance/results'
    for function in (leed_states_schedule, dynamic_schedule_direct_illuminance):
        fail_to_comply = function(
            AnnualDaylight(folder), shade_transmittance=0.05)[1]
        # the occupancy schedule is 8 am to 6 pm
        assert [len(hoys) for hoys in fail_to_comply.values()] == [912, 840]
        assert all(8 <= hoy % 24 < 18
                   for hoys in fail_to_comply.values() for hoy in hoys)


def test_results_leed_option_one_with_shade_transmittance():
    folder = './tests/assets/leed/with_shade_transmittance/results'
    results = AnnualDaylight(folder)
    target_folder = Path('./tests/assets/temp/leed_summary')
    leed_option_one(results, shade_transmittance=0.02, sub_folder=target_folder)
    assert target_folder.is_dir()
    nukedir(target_folder, True)


def test_results_leed_option_one_with_shade_transmittance_file():
    folder = './tests/assets/leed/with_shade_transmittance/results'
    results = AnnualDaylight(folder)
    shd_file = './tests/assets/leed/with_shade_transmittance/shd.json'
    with open(shd_file) as json_file:
        shade_transmittance = json.load(json_file)
    target_folder = Path('./tests/assets/temp/leed_summary')
    leed_option_one(results, shade_transmittance=shade_transmittance, sub_folder=target_folder)
    assert target_folder.is_dir()
    nukedir(target_folder, True)


def test_results_leed_option_one_with_states():
    folder = './tests/assets/leed/with_states/results'
    results = AnnualDaylight(folder)
    target_folder = Path('./tests/assets/temp/leed_summary')
    leed_option_one(results, use_states=True, sub_folder=target_folder)
    assert target_folder.is_dir()
    nukedir(target_folder, True)


def test_leed_option_one_sda_blinds_down():
    folder = './tests/assets/leed/with_states/results'
    summary_grid = leed_option_one(AnnualDaylight(folder), use_states=True)[1]
    # with all blinds down, no sensor gets 300 lux for 50% of the hours
    assert summary_grid['TestRoom_1']['sda_blinds_down'] == 0
