from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "root": "data/generated",
        "expected_interval_minutes": 30,
        "timezone": "UTC",
        "target": "operational_demand_sent_out_mw",
        "allow_missing_tables": True,
        "expected_zone_count": 6,
        "expected_customer_segments": ["RESIDENTIAL", "COMMERCIAL", "OTHER", "INDUSTRIAL"],
        "expected_history_start_utc": "2021-01-01T00:00:00Z",
        "expected_history_end_utc_exclusive": "2026-01-01T00:00:00Z",
        "expected_history_intervals": 87648,
    },
    "short_term": {
        "horizons": [48, 96],
        "forecast_origin_utc": None,
        "training_start_utc": None,
        "validation_start_utc": None,
        "final_holdout_start_utc": None,
        "sample_stride": 24,
        "max_train_samples": 5000,
        "validation_strategy": "expanding_window",
        "validation_folds": 4,
        "final_holdout_fraction": 0.20,
        "minimum_history_steps": 672,
        "feature_set": "calendar_plus_load_history_v1",
        "model_candidates": ["ridge_direct_multioutput", "random_forest_direct_multioutput"],
        "ridge_alpha": 10.0,
        "random_seed": 20261219,
        "random_forest_estimators": 120,
        "random_forest_min_samples_leaf": 3,
    },
    "long_term": {
        "forecast_years": list(range(2026, 2046)),
        "scenarios": ["LOW", "CENTRAL", "HIGH"],
        "reference_day_shifts": list(range(-3, 4)),
        "residual_bootstrap_method": "moving_block_bootstrap",
        "residual_block_length_intervals": 336,
        "residual_traces_per_weather_year": 25,
        "minimum_simulations_per_scenario_year": 25,
        "financial_year_start_month": None,
        "calendar_basis": "dataset_calendar_year",
        "season_definition": "generic_climate_calendar",
        "summer_months": [11, 12, 1, 2, 3],
        "winter_months": [6, 7, 8],
        "a7_high_days_n": 7,
        "a7_low_intervals_p": 120,
        "reconciliation_tolerance_mw": 1e-3,
        "reconciliation_tolerance_mwh": 1e-2,
        "optimizer_lower_multiplier": 0.05,
        "optimizer_upper_multiplier": 5.0,
        "optimizer_max_iterations": 500,
        "optimizer_objective": "minimise_squared_log_distance_from_unity",
        "electrification_residential_allocation": "historical_residential_shape_proxy",
    },
    "calendar": {"fixed_holidays_mm_dd": []},
    "outputs": {"root": "reports", "artifacts": "artifacts"},
}


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if path is not None:
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Configuration file does not exist: {source}")
        if source.suffix.lower() == ".json":
            loaded = json.loads(source.read_text(encoding="utf-8"))
        else:
            loaded = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError("Configuration root must be a mapping")
        _deep_update(config, loaded)
    if overrides:
        _deep_update(config, overrides)
    validate_config(config)
    return config


def _deep_update(target: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


def validate_config(config: dict[str, Any]) -> None:
    for section in ("data", "short_term", "long_term", "outputs"):
        if section not in config or not isinstance(config[section], dict):
            raise ValueError(f"Missing or invalid configuration section: {section}")
    horizons = config["short_term"].get("horizons", [48, 96])
    if not horizons or any(int(h) not in (48, 96) for h in horizons):
        raise ValueError("Only independently configured 48- and 96-step horizons are supported")
    if int(config["data"].get("expected_interval_minutes", 30)) <= 0:
        raise ValueError("expected_interval_minutes must be positive")
    if not 0 < float(config["short_term"].get("final_holdout_fraction", 0.2)) < 0.5:
        raise ValueError("final_holdout_fraction must be between 0 and 0.5")
    if int(config["long_term"].get("a7_high_days_n", 7)) < 1:
        raise ValueError("a7_high_days_n must be at least one")
    if int(config["long_term"].get("a7_low_intervals_p", 120)) < 1:
        raise ValueError("a7_low_intervals_p must be at least one")
    if int(config["long_term"].get("residual_block_length_intervals", 336)) < 1:
        raise ValueError("residual_block_length_intervals must be positive")
    if int(config["long_term"].get("residual_traces_per_weather_year", 25)) < 25:
        raise ValueError("At least 25 residual traces per reference weather year are required")
    if not 0 < float(config["long_term"].get("optimizer_lower_multiplier", 0.05)) < float(config["long_term"].get("optimizer_upper_multiplier", 5.0)):
        raise ValueError("Optimizer multiplier bounds must satisfy 0 < lower < upper")
    if int(config["long_term"].get("optimizer_max_iterations", 500)) < 1:
        raise ValueError("optimizer_max_iterations must be positive")
    if config["short_term"].get("validation_strategy", "expanding_window") != "expanding_window":
        raise ValueError("Only leakage-safe expanding-window validation is currently implemented")
    for scenario in config["long_term"].get("scenarios", []):
        if scenario not in {"LOW", "CENTRAL", "HIGH"}:
            raise ValueError(f"Unsupported structural scenario: {scenario}")


def config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
