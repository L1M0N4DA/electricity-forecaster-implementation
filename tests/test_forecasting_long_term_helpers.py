import numpy as np
import pandas as pd
import pytest

from electricity_forecasting.long_term import (
    build_lil_profile, complete_weather_years, map_profile_to_target_year,
    poe_summary, scale_trace_to_annual_energy,
)


def test_calendar_mapping_adds_leap_day_without_losing_energy_shape():
    index = pd.date_range("2023-01-01", "2024-01-01", freq="30min", inclusive="left", tz="UTC")
    source = pd.Series(50 + np.sin(np.arange(len(index)) / 100), index=index)
    target = map_profile_to_target_year(source, 2024)
    assert len(target) == 366 * 48
    assert target.index[0].year == 2024
    assert np.isfinite(target).all()


def test_annual_energy_scaling_uses_interval_hours():
    index = pd.date_range("2025-01-01", "2026-01-01", freq="30min", inclusive="left", tz="UTC")
    source = pd.Series(100 + np.sin(np.arange(len(index)) / 100), index=index)
    scaled = scale_trace_to_annual_energy(source, 100.0, 0.5)
    assert np.isclose((scaled * 0.5).sum(), 100_000.0)


def test_lil_zero_target_can_be_explicit_zero_but_missing_positive_site_is_unsupported():
    index = pd.date_range("2025-01-01", "2026-01-01", freq="30min", inclusive="left", tz="UTC")
    sites = pd.DataFrame({
        "interval_start_utc": index, "industrial_site_id": "SITE_A", "underlying_demand_mw": 10.0,
    })
    projections = pd.DataFrame({"industrial_site_id": ["SITE_A", "SITE_MISSING"],
                                "annual_energy_mwh": [0.0, 1000.0]})
    profile, unsupported = build_lil_profile(sites, projections, 2026)
    assert "SITE_MISSING" in unsupported
    assert set(profile.industrial_site_id) == {"SITE_A"}
    assert profile.underlying_demand_mw.eq(0.0).all()


def test_poe_direction_uses_exceedance_not_same_percentile_name():
    index = pd.date_range("2025-01-01", periods=100, freq="30min", tz="UTC")
    simulations = []
    for i, peak in enumerate([10, 20, 30, 40, 50]):
        trace = pd.Series(np.linspace(1, peak, 100), index=index)
        simulations.append(({"simulation_id": str(i)}, trace))
    summary = poe_summary(simulations, summer_months=tuple(range(1, 13)), winter_months=tuple(range(1, 13)))
    maximum = summary[summary.metric == "summer_max_mw"].set_index("poe_percent").value_mw
    assert maximum.loc[10] > maximum.loc[50] > maximum.loc[90]


def test_residual_block_bootstrap_is_deterministic_and_preserves_requested_length():
    from electricity_forecasting.long_term import bootstrap_residual_trace

    residuals = np.sin(np.arange(2_000, dtype=float) / 13.0)
    first = bootstrap_residual_trace(residuals, 1_000, np.random.default_rng(42), block_length=336)
    second = bootstrap_residual_trace(residuals, 1_000, np.random.default_rng(42), block_length=336)
    assert len(first) == 1_000
    np.testing.assert_array_equal(first, second)


def test_complete_weather_years_rejects_incomplete_year_and_keeps_leap_year():
    from electricity_forecasting.long_term import complete_weather_years

    index = pd.date_range("2024-01-01", "2025-01-01", freq="30min", inclusive="left", tz="UTC")
    weather = pd.DataFrame({"interval_start_utc": index, "zone_id": "ZONE_01",
                            "temperature_c": 20.0})
    complete = complete_weather_years(weather)
    assert sorted(complete) == [2024]
    assert len(complete[2024]) == 17_568
    with pytest.raises(ValueError, match="No complete historical UTC weather year"):
        complete_weather_years(weather.iloc[:-1])


def test_base_year_operational_poe_simulation_returns_all_requested_paths():
    from electricity_forecasting.long_term import (
        HalfHourlyModel, half_hour_features, simulate_base_year_operational_poe,
    )
    from electricity_forecasting.types import DatasetBundle, DatasetManifest

    index = pd.date_range("2025-01-01", "2026-01-01", freq="30min", inclusive="left", tz="UTC")
    site_history = pd.DataFrame({
        "interval_start_utc": index,
        "industrial_site_id": "SITE_A",
        "underlying_demand_mw": 10.0,
    })
    ledger = pd.DataFrame({
        "interval_start_utc": index,
        "grid_meter_import_mwh": 20.0,
        "network_losses_mwh": 2.0,
        "auxiliary_load_mwh": 1.0,
    })
    capacities_pv = pd.DataFrame({"local_year": [2025], "installed_pv_capacity_mw": [1.0]})
    capacities_battery = pd.DataFrame({"local_year": [2025], "installed_battery_capacity_mwh": [1.0]})
    manifest = DatasetManifest(root="fixture", created_utc="fixture", tables={},
                                missing_expected_tables=[], extra_files=[])
    bundle = DatasetBundle(manifest, {
        "industrial_site_interval_demand": site_history,
        "demand_accounting_ledger_half_hourly": ledger,
        "pv_capacity_annual": capacities_pv,
        "battery_assets_annual": capacities_battery,
    })

    class ConstantEstimator:
        def predict(self, features):
            return np.full(len(features), 100.0)

    weather = pd.DataFrame({"temperature_c": 20.0}, index=index)
    feature_frame, _ = half_hour_features(weather, {"data": {"timezone": "UTC"}})
    model = HalfHourlyModel(
        estimator=ConstantEstimator(), feature_names=list(feature_frame.columns),
        residuals_mw=np.zeros(400), training_cutoff_utc=index[-1].isoformat(),
        selected_model="fixture_constant", validation_metrics={}, reference_temperature_c=20.0,
    )
    constant = lambda value: pd.Series(np.full(len(index), value, dtype=float), index=index)
    der_cache = {2025: {
        "pv_self_consumption_mwh": constant(0.1),
        "battery_grid_charge_mwh": constant(0.0),
        "battery_discharge_mwh": constant(0.05),
        "small_embedded_generation_mw": constant(0.1),
        "base_pv_capacity_mw": 1.0,
        "base_battery_capacity_mwh": 1.0,
    }}
    config = {
        "data": {"expected_interval_minutes": 30, "timezone": "UTC"},
        "short_term": {"random_seed": 20261219},
        "long_term": {
            "reference_day_shifts": [0], "residual_traces_per_weather_year": 25,
            "residual_block_length_intervals": 336,
            "summer_months": [11, 12, 1, 2, 3], "winter_months": [6, 7, 8],
        },
    }
    metrics, summary, metadata = simulate_base_year_operational_poe(
        bundle, model, {2025: weather}, der_cache, config,
    )
    assert len(metrics) == 25
    assert metadata["expected_simulation_count"] == 25
    assert set(summary.poe_percent.dropna()) == {10, 50, 90}
    summer = summary[summary.metric == "summer_max_mw"].set_index("poe_percent").value_mw
    assert summer.loc[10] >= summer.loc[50] >= summer.loc[90]
