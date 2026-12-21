import numpy as np
import pandas as pd
import pytest

from electricity_forecasting.accounting import (
    audit_operational_accounting, average_mw_to_mwh, build_non_lil_underlying,
    get_target_definition, mwh_to_average_mw,
)
from electricity_forecasting.long_term import derive_operational_components, allocate_electrification


def test_power_energy_conversion_is_duration_aware():
    assert mwh_to_average_mw(5.0, 0.5) == 10.0
    assert average_mw_to_mwh(10.0, 0.5) == 5.0
    with pytest.raises(ValueError):
        mwh_to_average_mw(1.0, 0.0)


def test_non_lil_aggregation_excludes_industrial():
    frame = pd.DataFrame({
        "interval_start_utc": ["2025-01-01T00:00:00Z"] * 4,
        "zone_id": ["ZONE_01"] * 4,
        "customer_segment": ["RESIDENTIAL", "COMMERCIAL", "OTHER", "INDUSTRIAL"],
        "underlying_demand_mw": [1.0, 2.0, 3.0, 100.0],
    })
    result = build_non_lil_underlying(frame)
    assert result.non_lil_underlying_mw.iloc[0] == 6.0


def test_operational_accounting_identity_and_target_boundary():
    ledger = pd.DataFrame({
        "interval_start_utc": ["2025-01-01T00:00:00Z", "2025-01-01T00:30:00Z"],
        "grid_meter_import_mwh": [10.0, 11.0], "network_losses_mwh": [1.0, 1.1],
        "auxiliary_load_mwh": [0.2, 0.22], "small_embedded_generation_mwh": [0.5, 0.4],
        "operational_demand_sent_out_mwh": [10.7, 11.92], "interval_hours": [0.5, 0.5],
        "operational_demand_as_generated_mwh": [10.7 / 0.98, 11.92 / 0.98],
        "transmission_loss_factor": [0.02, 0.02],
    })
    operational = pd.DataFrame({
        "interval_start_utc": ledger.interval_start_utc,
        "operational_demand_sent_out_mw": ledger.operational_demand_sent_out_mwh / 0.5,
        "operational_demand_sent_out_mwh": ledger.operational_demand_sent_out_mwh,
    })
    audit = audit_operational_accounting(ledger, operational)
    assert audit["passed"]
    operational_with_as_generated = operational.assign(
        operational_demand_as_generated_mwh=ledger.operational_demand_as_generated_mwh,
    )
    duplicate_column_audit = audit_operational_accounting(ledger, operational_with_as_generated)
    assert duplicate_column_audit["passed"]
    assert duplicate_column_audit["checks"]["as_generated_transmission_gross_up"]["passed"]
    assert get_target_definition("operational_demand_sent_out_mw").name == "dataset_sent_out_proxy"
    assert "auxiliary load" in audit["boundary_warning"]


def test_track_a_component_signs_and_energy_allocation():
    index = pd.date_range("2026-01-01", periods=48, freq="30min", tz="UTC")
    base = pd.Series(100.0, index=index)
    components = derive_operational_components(
        base, lil_mw=pd.Series(10.0, index=index), pv_self_consumption_mw=pd.Series(5.0, index=index),
        battery_grid_charge_mw=pd.Series(1.0, index=index), battery_discharge_mw=pd.Series(2.0, index=index),
        embedded_generation_mw=pd.Series(3.0, index=index), distribution_loss_fraction=0.05,
        auxiliary_load_fraction=0.01,
    )
    assert components.large_industrial_load_mw.eq(10.0).all()
    assert components.pv_self_consumption_mw.eq(-5.0).all()
    assert components.battery_discharge_mw.eq(-2.0).all()
    assert (components.operational_demand_sent_out_proxy_mw < 110.0).all()

    business = allocate_electrification(1.2, index, "business")
    assert np.isclose((business * 0.5).sum(), 1200.0)
    shape = pd.Series(np.arange(1, 49), index=index, dtype=float)
    residential = allocate_electrification(1.2, index, "residential", residential_shape_proxy=shape)
    assert np.isclose((residential * 0.5).sum(), 1200.0)
