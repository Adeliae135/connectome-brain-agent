import copy
import json
import numpy as np
import pytest

from data.empirical.human_activity.spectral_summary import spectral_summary
from data.empirical.human_activity import ajile_spectral_compare as c


def test_known_sine_energy_and_parseval():
    t = np.arange(500) / 500
    x = np.column_stack([2e-6*np.sin(2*np.pi*10*t), 2e-6*np.sin(2*np.pi*10*t)])
    r = spectral_summary(x, 500.)
    assert r["finite_channels"] == 2
    assert np.isclose(r["mean_demeaned_variance_v2"], 2e-12, rtol=1e-12, atol=0)
    assert np.isclose(r["band_fractions"]["8_13Hz_exclusive_upper"], 1., atol=1e-12)
    assert r["max_parseval_error_v2"] < 1e-24


def test_nan_and_zero_channels_explicit():
    x = np.zeros((500, 2))
    x[0, 1] = np.nan
    r = spectral_summary(x, 500.)
    assert r["finite_channels"] == r["excluded_nonfinite_channels"] == r["zero_power_channels"] == 1
    assert all(v is None for v in r["band_fractions"].values())
    x[:] = np.nan
    assert spectral_summary(x, 500.)["mean_band_power_1_to_200Hz_v2"] is None


def test_frozen_first_basic_statistics_exact():
    expected = json.loads(c.FIRST.read_text())
    actual = copy.deepcopy(expected)
    for w in actual["neural"]["sampled_windows"]:
        w["spectral"] = {"mock": True}
    c.check_reproduction(expected, actual)
    actual["neural"]["sampled_windows"][0]["finite_positions"] -= 1
    with pytest.raises(ValueError, match="statistics differ"):
        c.check_reproduction(expected, actual)
