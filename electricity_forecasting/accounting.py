from __future__ import annotations

import numpy as np
import pandas as pd

from .types import TargetDefinition

TARGETS = {
    "operational_demand_sent_out_mw": TargetDefinition(
        name="dataset_sent_out_proxy", table="operational_demand_half_hourly",
        field="operational_demand_sent_out_mw", unit="MW", boundary="synthetic regional sent-out proxy",
        grain="one regional observation per interval_start_utc", provenance="[DATA]",
        note="Dataset formula includes auxiliary load; do not label AEMO OPSO until boundary is reconciled.",
    ),
    "operational_demand_as_generated_mw": TargetDefinition(
        name="dataset_as_generated", table="operational_demand_half_hourly",
        field="operational_demand_as_generated_mw", unit="MW", boundary="synthetic as-generated proxy",
        grain="one regional observation per interval_start_utc", provenance="[DATA]",
        note="Keep separate from sent-out models; dataset grosses sent-out up for transmission loss factor.",
    ),
}


def mwh_to_average_mw(energy_mwh: pd.Series | np.ndarray | float,
                      interval_hours: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    if np.any(np.asarray(interval_hours) <= 0):
        raise ValueError("interval_hours must be positive")
    return np.asarray(energy_mwh) / np.asarray(interval_hours) if not np.isscalar(energy_mwh) else energy_mwh / interval_hours


def average_mw_to_mwh(power_mw: pd.Series | np.ndarray | float,
                      interval_hours: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    if np.any(np.asarray(interval_hours) <= 0):
        raise ValueError("interval_hours must be positive")
    return np.asarray(power_mw) * np.asarray(interval_hours) if not np.isscalar(power_mw) else power_mw * interval_hours


def kwh_to_mwh(energy_kwh: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    return np.asarray(energy_kwh) / 1000.0 if not np.isscalar(energy_kwh) else energy_kwh / 1000.0


def get_target_definition(field: str) -> TargetDefinition:
    try:
        return TARGETS[field]
    except KeyError as exc:
        raise ValueError(f"Unsupported short-term target field: {field}. Choose {sorted(TARGETS)}") from exc


def audit_operational_accounting(ledger: pd.DataFrame, operational: pd.DataFrame,
                                tolerance_mwh: float = 1e-5,
                                tolerance_mw: float = 1e-5) -> dict[str, Any]:
    """Check ledger arithmetic and the linked operational table on UTC interval keys."""
    required_ledger = {"interval_start_utc", "grid_meter_import_mwh", "network_losses_mwh",
                       "auxiliary_load_mwh", "small_embedded_generation_mwh",
                       "operational_demand_sent_out_mwh", "interval_hours"}
    required_op = {"interval_start_utc", "operational_demand_sent_out_mw"}
    missing = required_ledger - set(ledger.columns)
    if missing:
        raise ValueError(f"Ledger missing fields required for accounting audit: {sorted(missing)}")
    missing = required_op - set(operational.columns)
    if missing:
        raise ValueError(f"Operational table missing fields: {sorted(missing)}")

    left = ledger.copy()
    right = operational.copy()
    left["interval_start_utc"] = pd.to_datetime(left.interval_start_utc, utc=True, errors="coerce")
    right["interval_start_utc"] = pd.to_datetime(right.interval_start_utc, utc=True, errors="coerce")
    if left.interval_start_utc.isna().any() or right.interval_start_utc.isna().any():
        raise ValueError("Accounting audit cannot join invalid UTC interval timestamps")
    if left.interval_start_utc.duplicated().any() or right.interval_start_utc.duplicated().any():
        raise ValueError("Accounting audit requires unique regional interval keys")
    merged = left.merge(right, on="interval_start_utc", how="outer", suffixes=("_ledger", "_operational"),
                        indicator=True, validate="one_to_one")
    unmatched = int((merged._merge != "both").sum())
    matched = merged[merged._merge == "both"].copy()
    raw_expected = (matched.grid_meter_import_mwh + matched.network_losses_mwh +
                    matched.auxiliary_load_mwh - matched.small_embedded_generation_mwh)
    expected_sent_out = np.maximum(raw_expected.to_numpy(dtype=float), 0.0)
    ledger_residual = matched.operational_demand_sent_out_mwh_ledger.to_numpy(dtype=float) - expected_sent_out
    ledger_residual_max = float(np.max(np.abs(ledger_residual))) if len(ledger_residual) else float("nan")

    duration = pd.to_numeric(matched.interval_hours, errors="coerce").to_numpy(dtype=float)
    sentout_mw_expected = matched.operational_demand_sent_out_mwh_ledger.to_numpy(dtype=float) / duration
    sentout_mw_residual = matched.operational_demand_sent_out_mw.to_numpy(dtype=float) - sentout_mw_expected
    mw_residual_max = float(np.max(np.abs(sentout_mw_residual))) if len(sentout_mw_residual) else float("nan")
    checks: dict[str, dict[str, float | bool | int]] = {
        "ledger_sent_out_identity": {
            "max_abs_residual_mwh": ledger_residual_max,
            "tolerance_mwh": tolerance_mwh,
            "passed": bool(np.isfinite(ledger_residual_max) and ledger_residual_max <= tolerance_mwh),
        },
        "operational_mw_mwh_conversion": {
            "max_abs_residual_mw": mw_residual_max,
            "tolerance_mw": tolerance_mw,
            "passed": bool(np.isfinite(mw_residual_max) and mw_residual_max <= tolerance_mw),
        },
        "matching_interval_keys": {"unmatched_intervals": unmatched, "passed": unmatched == 0},
    }
    if "operational_demand_sent_out_mwh" in right.columns:
        right_mwh = right[["interval_start_utc", "operational_demand_sent_out_mwh"]]
        merged_mwh = left[["interval_start_utc", "operational_demand_sent_out_mwh"]].merge(
            right_mwh, on="interval_start_utc", how="inner", suffixes=("_ledger", "_operational"),
            validate="one_to_one")
        residual = (merged_mwh.operational_demand_sent_out_mwh_ledger -
                    merged_mwh.operational_demand_sent_out_mwh_operational).abs()
        maximum = float(residual.max()) if len(residual) else float("nan")
        checks["operational_sent_out_mwh_match"] = {
            "max_abs_residual_mwh": maximum, "tolerance_mwh": tolerance_mwh,
            "passed": bool(np.isfinite(maximum) and maximum <= tolerance_mwh),
        }

    if {"operational_demand_as_generated_mwh", "transmission_loss_factor"}.issubset(left.columns):
        expected_as_generated = (matched.operational_demand_sent_out_mwh_ledger /
                                 (1.0 - matched.transmission_loss_factor))
        actual_column = (
            "operational_demand_as_generated_mwh_ledger"
            if "operational_demand_as_generated_mwh" in right.columns
            else "operational_demand_as_generated_mwh"
        )
        actual_as_generated = matched[actual_column]
        residual = (actual_as_generated - expected_as_generated).abs()
        maximum = float(residual.max()) if len(residual) else float("nan")
        checks["as_generated_transmission_gross_up"] = {
            "max_abs_residual_mwh": maximum, "tolerance_mwh": tolerance_mwh,
            "passed": bool(np.isfinite(maximum) and maximum <= tolerance_mwh),
        }
    passed = all(bool(item["passed"]) for item in checks.values())
    return {
        "identity": "sent_out_mwh = max(meter_import + distribution_losses + auxiliary_load - small_embedded_generation, 0)",
        "checks": checks,
        "passed": passed,
        "matched_intervals": int(len(matched)),
        "unmatched_intervals": unmatched,
        "boundary_warning": "Synthetic ledger includes auxiliary load in sent-out; AEMO Section 1.6 defines sent-out excluding generator auxiliary load and adds auxiliary for as-generated.",
    }


def audit_customer_accounting(zone_segment: pd.DataFrame,
                               tolerance_mwh: float = 1e-4) -> dict[str, Any]:
    """Audit the customer-side energy identities when their source columns exist."""
    identities = {
        "underlying_components": ("underlying_consumption_mwh", "base_end_use_mwh", "electrification_increment_mwh", "ev_charging_mwh"),
        "underlying_dispatch_balance": ("underlying_consumption_mwh", "pv_self_consumption_mwh", "battery_discharge_mwh", "grid_to_load_pre_outage_mwh"),
        "grid_delivered_after_outage": ("grid_delivered_customer_consumption_mwh", "grid_to_load_pre_outage_mwh", "outage_unserved_energy_mwh"),
        "pv_generation_allocation": ("pv_generation_mwh", "pv_self_consumption_mwh", "pv_to_battery_charge_mwh", "pv_export_mwh"),
        "grid_meter_import_balance": ("grid_meter_import_mwh", "grid_delivered_customer_consumption_mwh", "battery_grid_charge_mwh"),
    }
    formulas = {
        "underlying_components": lambda f: f.underlying_consumption_mwh - (f.base_end_use_mwh + f.electrification_increment_mwh + f.ev_charging_mwh),
        "underlying_dispatch_balance": lambda f: f.underlying_consumption_mwh - (f.pv_self_consumption_mwh + f.battery_discharge_mwh + f.grid_to_load_pre_outage_mwh),
        "grid_delivered_after_outage": lambda f: f.grid_delivered_customer_consumption_mwh - (f.grid_to_load_pre_outage_mwh - f.outage_unserved_energy_mwh),
        "pv_generation_allocation": lambda f: f.pv_generation_mwh - (f.pv_self_consumption_mwh + f.pv_to_battery_charge_mwh + f.pv_export_mwh),
        "grid_meter_import_balance": lambda f: f.grid_meter_import_mwh - (f.grid_delivered_customer_consumption_mwh + f.battery_grid_charge_mwh),
    }
    checks: dict[str, dict[str, Any]] = {}
    unsupported: list[str] = []
    for name, fields in identities.items():
        if not set(fields).issubset(zone_segment.columns):
            unsupported.append(f"{name}: unavailable fields {sorted(set(fields) - set(zone_segment.columns))}")
            continue
        numeric = zone_segment[list(fields)].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            checks[name] = {"passed": False, "max_abs_residual_mwh": float("inf"),
                            "tolerance_mwh": tolerance_mwh, "invalid_rows": int((~np.isfinite(numeric.to_numpy(dtype=float))).any(axis=1).sum())}
            continue
        residual = formulas[name](numeric).to_numpy(dtype=float)
        maximum = float(np.max(np.abs(residual))) if len(residual) else float("nan")
        checks[name] = {"passed": bool(np.isfinite(maximum) and maximum <= tolerance_mwh),
                        "max_abs_residual_mwh": maximum, "tolerance_mwh": tolerance_mwh,
                        "invalid_rows": 0}
    return {"checks": checks, "unsupported_identities": unsupported,
            "passed": bool(checks) and all(bool(v["passed"]) for v in checks.values()) and not unsupported,
            "rows_checked": int(len(zone_segment)),
            "tolerance_mwh": tolerance_mwh}


def build_non_lil_underlying(zone_segment: pd.DataFrame) -> pd.DataFrame:
    required = {"interval_start_utc", "customer_segment", "underlying_demand_mw"}
    missing = required - set(zone_segment.columns)
    if missing:
        raise ValueError(f"Non-LIL source missing fields: {sorted(missing)}")
    allowed = {"RESIDENTIAL", "COMMERCIAL", "OTHER"}
    if "zone_id" not in zone_segment.columns:
        raise ValueError("Non-LIL source must include zone_id to verify full regional coverage")
    selected = zone_segment[zone_segment.customer_segment.astype(str).str.upper().isin(allowed)].copy()
    selected["interval_start_utc"] = pd.to_datetime(selected.interval_start_utc, utc=True, errors="coerce")
    if selected.interval_start_utc.isna().any():
        raise ValueError("Non-LIL source contains invalid UTC timestamps")
    if selected.duplicated(["interval_start_utc", "zone_id", "customer_segment"]).any():
        raise ValueError("Non-LIL source has duplicate interval/zone/segment records")
    zones = sorted(selected.zone_id.dropna().astype(str).unique())
    if not zones:
        raise ValueError("Non-LIL source contains no zones")
    expected_rows_per_interval = len(zones) * len(allowed)
    observed_rows = selected.groupby("interval_start_utc").size()
    incomplete = observed_rows[observed_rows != expected_rows_per_interval]
    if not incomplete.empty:
        raise ValueError(f"Non-LIL source has incomplete zone/segment coverage for {len(incomplete)} intervals")
    # All three mass-market segments must occur at each zone and interval.
    coverage = selected.groupby(["interval_start_utc", "zone_id"]).customer_segment.nunique()
    if (coverage != len(allowed)).any():
        raise ValueError("Non-LIL source is missing a RESIDENTIAL/COMMERCIAL/OTHER zone segment")
    selected["underlying_demand_mw"] = pd.to_numeric(selected.underlying_demand_mw, errors="coerce")
    if not np.isfinite(selected.underlying_demand_mw.to_numpy(dtype=float)).all():
        raise ValueError("Non-LIL source contains missing or non-finite underlying_demand_mw")
    result = (selected.groupby("interval_start_utc", as_index=False).underlying_demand_mw.sum()
              .sort_values("interval_start_utc"))
    result = result.rename(columns={"underlying_demand_mw": "non_lil_underlying_mw"})
    return result
