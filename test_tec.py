import numpy as np
import torch

import tec


def fake(days=10):
    maps = np.random.default_rng(0).uniform(5, 50, (days, tec.STEPS, tec.LATS, tec.LONS)).astype(np.float32)
    return maps, np.ones((days, 3), np.float32)


def test_inputs_stop_before_the_forecast_day():
    maps, sun = fake()
    past, known = tec.inputs(maps, sun, 5)
    changed, other = maps.copy(), sun.copy()
    changed[5:], other[5:] = -1, -1
    again, known_again = tec.inputs(changed, other, 5)
    assert np.array_equal(past, again) and np.array_equal(known, known_again)


def test_days_next_to_a_gap_are_not_used():
    maps, sun = fake()
    maps[4] = np.nan
    assert tec.usable(maps, sun).tolist() == [3, 8, 9]


def test_yesterday_forecast():
    maps, _ = fake()
    assert np.array_equal(tec.simple_forecasts(maps, np.array([5, 6]))["same as yesterday"], maps[[4, 5]])


def test_untrained_network_changes_nothing():
    net = tec.TecNet(14, width=8)
    out = net(torch.ones(2, 36, tec.LATS, tec.LONS), torch.zeros(2, 14))
    assert out.shape == (2, 12, tec.LATS, tec.LONS) and out.abs().max() == 0


def test_error_of_one_unit_everywhere_is_one():
    assert np.isclose(tec.rms(np.ones((3, 12, tec.LATS, tec.LONS)), tec.SOUTH_ASIA), 1)
