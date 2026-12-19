import numpy as np
import pandas as pd
import pytest

from electricity_forecasting.features import build_origin_features, build_supervised_samples


def test_origin_features_use_past_load_and_known_future_calendar_only():
    n, horizon = 900, 48
    index = pd.date_range("2024-01-01", periods=n + horizon, freq="30min", tz="UTC")
    observed = np.sin(np.arange(n) / 20) + 10
    x1, names1 = build_origin_features(observed, index, n - 1, horizon)
    altered_future = np.concatenate([observed, np.full(horizon, 1e9)])
    x2, names2 = build_origin_features(altered_future[:n], index, n - 1, horizon)
    np.testing.assert_array_equal(x1, x2)
    assert names1 == names2
    assert len(x1) == len(names1)
    assert any(name.startswith("lead_48_") for name in names1)


def test_supervised_samples_preserve_chronological_origin_and_horizon():
    n = 2400
    index = pd.date_range("2023-01-01", periods=n, freq="30min", tz="UTC")
    series = pd.Series(100 + np.sin(np.arange(n) * 2 * np.pi / 48), index=index)
    samples = build_supervised_samples(series, 48, stride=24, minimum_history=672)
    assert samples.X.shape[0] == samples.y.shape[0] == len(samples.origins)
    assert samples.y.shape[1] == 48
    assert np.all(np.diff(samples.origins) > 0)
    assert samples.origins[-1] + 48 < n
    assert all(len(target_index) == 48 for target_index in samples.target_timestamps)


def test_supervised_samples_reject_gaps_and_invalid_horizon():
    index = pd.date_range("2024-01-01", periods=1000, freq="30min", tz="UTC")
    series = pd.Series(np.arange(1000, dtype=float), index=index)
    broken = series.drop(index[500])
    with pytest.raises(ValueError, match="cadence"):
        build_supervised_samples(broken, 48)
    with pytest.raises(ValueError, match="Only 48"):
        build_supervised_samples(series, 24)
