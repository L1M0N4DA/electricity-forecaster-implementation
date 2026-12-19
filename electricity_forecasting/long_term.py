from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .accounting import build_non_lil_underlying
from .reconciliation import reconcile_trace_a7, reconcile_trace_optimised
from .types import DatasetBundle, LongTermResult, ReconciliationTargets


@dataclass
class HalfHourlyModel:
    estimator: Any
    feature_names: list[str]
    residuals_mw: np.ndarray
    training_cutoff_utc: str
    selected_model: str
    validation_metrics: dict[str, Any]
    reference_temperature_c: float


def _weather_region(weather: pd.DataFrame) -> pd.DataFrame:
    required = {"interval_start_utc", "temperature_c"}
    if required - set(weather.columns):
        raise ValueError(f"weather_half_hourly missing required fields: {sorted(required - set(weather.columns))}")
    fields = [c for c in ["temperature_c", "relative_humidity_pct", "solar_irradiance_w_m2", "wind_speed_m_s"] if c in weather.columns]
    source = weather.copy()
    source["interval_start_utc"] = pd.to_datetime(source.interval_start_utc, utc=True, errors="coerce")
    if source.interval_start_utc.isna().any():
        raise ValueError("weather_half_hourly contains invalid UTC timestamps")
    if "zone_id" not in source.columns:
        raise ValueError("weather_half_hourly must retain its documented zone_id grain")
    if source.duplicated(["interval_start_utc", "zone_id"]).any():
        raise ValueError("weather_half_hourly contains duplicate interval/zone keys")
    zone_ids = source.zone_id.dropna().astype(str).unique()
    zone_coverage = source.groupby("interval_start_utc").zone_id.nunique()
    if len(zone_ids) and (zone_coverage != len(zone_ids)).any():
        raise ValueError("weather_half_hourly is missing a zone observation in one or more intervals")
    region = source.groupby("interval_start_utc", as_index=False)[fields].mean().sort_values("interval_start_utc")
    if region.interval_start_utc.duplicated().any():
        raise ValueError("Aggregated regional weather has duplicate timestamps")
    if not np.isfinite(region[fields].to_numpy(dtype=float)).all():
        raise ValueError("weather_half_hourly contains missing or non-finite regional weather features")
    return region.set_index("interval_start_utc")


def build_non_lil_training_frame(bundle: DatasetBundle, config: dict) -> pd.DataFrame:
    tables = bundle.require("consumption_zone_segment_half_hourly", "weather_half_hourly")
    non_lil = build_non_lil_underlying(tables["consumption_zone_segment_half_hourly"])
    weather = _weather_region(tables["weather_half_hourly"])
    demand = non_lil.copy()
    demand["interval_start_utc"] = pd.to_datetime(demand.interval_start_utc, utc=True)
    demand = demand.set_index("interval_start_utc").sort_index()
    if not demand.index.equals(weather.index):
        missing_weather = int(len(demand.index.difference(weather.index)))
        missing_demand = int(len(weather.index.difference(demand.index)))
        raise ValueError(f"Non-LIL demand/weather timestamps do not align exactly (demand without weather={missing_weather}; weather without demand={missing_demand})")
    result = demand.join(weather, how="left", validate="one_to_one").reset_index()
    if "interval_hours" in tables["consumption_zone_segment_half_hourly"].columns:
        duration = tables["consumption_zone_segment_half_hourly"].groupby("interval_start_utc").interval_hours.first()
        result["interval_hours"] = result.interval_start_utc.map(duration)
    else:
        result["interval_hours"] = float(config["data"]["expected_interval_minutes"]) / 60.0
    result = result.dropna(subset=["non_lil_underlying_mw", "temperature_c"]).sort_values("interval_start_utc")
    return result


def half_hour_features(frame: pd.DataFrame, config: dict,
                       reference_temperature_c: float | None = None) -> tuple[pd.DataFrame, float]:
    if "interval_start_utc" in frame.columns:
        index = pd.DatetimeIndex(pd.to_datetime(frame.interval_start_utc, utc=True))
    else:
        index = pd.DatetimeIndex(frame.index)
    temp = pd.to_numeric(frame.temperature_c, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(temp).any():
        raise ValueError("weather temperature has no finite observations")
    ref = float(reference_temperature_c if reference_temperature_c is not None else np.nanmedian(temp))
    # The first six lags use the first observed value as a documented boundary
    # condition; no backward-fill from future weather is permitted.
    lag1 = pd.Series(temp).shift(1).fillna(temp[0]).to_numpy()
    lag6 = pd.Series(temp).shift(6).fillna(temp[0]).to_numpy()
    local_index = index.tz_convert(str(config["data"].get("timezone", "UTC"))) if index.tz is not None else index
    holidays = config.get("calendar", {}).get("fixed_holidays_mm_dd", [])
    is_holiday = np.isin(local_index.strftime("%m-%d").to_numpy(), np.asarray(holidays, dtype=str)).astype(float)
    features: dict[str, np.ndarray] = {
        "temperature_c": temp,
        "temperature_squared": temp ** 2,
        "temperature_lag_1": lag1,
        "temperature_lag_6": lag6,
        "temperature_roll_6": pd.Series(temp).rolling(6, min_periods=1).mean().to_numpy(),
        "heating_degrees": np.maximum(ref - temp, 0.0),
        "cooling_degrees": np.maximum(temp - ref, 0.0),
        "is_fixed_holiday": is_holiday,
    }
    optional = ["relative_humidity_pct", "solar_irradiance_w_m2", "wind_speed_m_s"]
    for col in optional:
        if col in frame.columns:
            features[col] = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
    half_hour = local_index.hour.to_numpy() * 2 + (local_index.minute.to_numpy() >= 30).astype(int)
    dow = local_index.dayofweek.to_numpy()
    month = local_index.month.to_numpy()
    doy = local_index.dayofyear.to_numpy()
    days = np.where(local_index.is_leap_year, 366.0, 365.0)
    features.update({
        "half_hour_sin": np.sin(2 * np.pi * half_hour / 48.0),
        "half_hour_cos": np.cos(2 * np.pi * half_hour / 48.0),
        "dow_sin": np.sin(2 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2 * np.pi * dow / 7.0),
        "is_weekend": (dow >= 5).astype(float),
        "month_sin": np.sin(2 * np.pi * month / 12.0),
        "month_cos": np.cos(2 * np.pi * month / 12.0),
        "doy_sin": np.sin(2 * np.pi * doy / days),
        "doy_cos": np.cos(2 * np.pi * doy / days),
    })
    output = pd.DataFrame(features, index=index)
    return output.replace([np.inf, -np.inf], np.nan), ref


def fit_half_hourly_model(training_frame: pd.DataFrame, config: dict) -> HalfHourlyModel:
    """Select a planning model using expanding-window folds plus a final holdout.

    Weather-derived reference statistics are estimated from each fold's training
    prefix only. The final contiguous holdout is not used for preprocessing,
    candidate selection, or residual bootstrap construction.
    """
    if len(training_frame) < 2000:
        raise ValueError("Insufficient history for a half-hourly planning model")
    frame = training_frame.copy().sort_values("interval_start_utc")
    index = pd.DatetimeIndex(pd.to_datetime(frame.interval_start_utc, utc=True, errors="coerce"))
    if index.isna().any() or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Planning training timestamps must be valid, unique and ordered UTC intervals")
    if len(index) > 1 and np.any(np.diff(index.asi8) / 60_000_000_000 != int(config["data"]["expected_interval_minutes"])):
        raise ValueError("Planning training history contains missing or irregular UTC intervals")
    target = pd.to_numeric(frame.non_lil_underlying_mw, errors="coerce").to_numpy(dtype=float)
    temperature = pd.to_numeric(frame.temperature_c, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(target) & np.isfinite(temperature)
    if not valid.all():
        raise ValueError("Planning training frame contains missing/non-finite target or temperature observations")
    if len(target) < 2000:
        raise ValueError("Too few complete non-LIL demand/weather observations")

    seed = int(config["short_term"]["random_seed"])
    candidates: dict[str, Any] = {
        "ridge_regularised": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=25.0))]),
        "lasso": Pipeline([("scale", StandardScaler()), ("model", Lasso(alpha=0.01, max_iter=5000))]),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=120, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed),
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=18, min_samples_leaf=4, max_features=0.8,
            n_jobs=-1, random_state=seed),
    }
    holdout_start = int(len(target) * 0.80)
    if holdout_start < 1000 or len(target) - holdout_start < 100:
        raise ValueError("Not enough observations for a rolling development set and final 20% holdout")
    development_size = holdout_start
    fold_count = max(2, int(config["long_term"].get("validation_folds", 3)))
    initial_size = int(development_size * 0.50)
    validation_blocks = [block for block in np.array_split(
        np.arange(initial_size, development_size), fold_count) if len(block)]
    if len(validation_blocks) < 2 or any(len(block) < 50 for block in validation_blocks):
        raise ValueError("Insufficient rows for the configured rolling-origin folds")

    cv_errors: dict[str, list[float]] = {name: [] for name in candidates}
    cv_residuals: dict[str, list[np.ndarray]] = {name: [] for name in candidates}
    fold_details: list[dict[str, Any]] = []
    from sklearn.base import clone
    for fold_id, validation_rows in enumerate(validation_blocks, start=1):
        train_end = int(validation_rows[0])
        if train_end <= 0:
            raise ValueError("A planning validation fold has no training prefix")
        # Fit preprocessing on the training prefix. Build all rows using this
        # fold-specific temperature reference so lag features remain continuous.
        _, fold_reference_temp = half_hour_features(frame.iloc[:train_end], config)
        fold_features, _ = half_hour_features(frame, config, fold_reference_temp)
        X = fold_features.to_numpy(dtype=float)
        train_rows = np.arange(0, train_end)
        valid_rows = validation_rows
        for name, template in candidates.items():
            estimator = clone(template)
            estimator.fit(X[train_rows], target[train_rows])
            prediction = np.asarray(estimator.predict(X[valid_rows]), dtype=float)
            residual = target[valid_rows] - prediction
            mae = float(np.mean(np.abs(residual)))
            rmse = float(np.sqrt(np.mean(residual ** 2)))
            cv_errors[name].append(mae)
            cv_residuals[name].append(residual)
            fold_details.append({"fold_id": fold_id, "model": name,
                                 "train_rows": len(train_rows), "validation_rows": len(valid_rows),
                                 "training_reference_temperature_c": float(fold_reference_temp),
                                 "validation_start_utc": index[int(valid_rows[0])].isoformat(),
                                 "validation_end_utc": index[int(valid_rows[-1])].isoformat(),
                                 "mae_mw": mae, "rmse_mw": rmse})

    selection = pd.DataFrame([{
        "model": name, "mean_rolling_mae_mw": float(np.mean(values)),
        "std_rolling_mae_mw": float(np.std(values)), "fold_count": len(values),
    } for name, values in cv_errors.items()]).sort_values(
        ["mean_rolling_mae_mw", "std_rolling_mae_mw"]).reset_index(drop=True)
    winner = str(selection.iloc[0].model)

    # The final 20% is not used for model selection. Preprocessing is fitted on
    # the first 80%; that fixed transform is then applied to the holdout.
    _, final_reference_temp = half_hour_features(frame.iloc[:holdout_start], config)
    final_features, _ = half_hour_features(frame, config, final_reference_temp)
    final_X = final_features.to_numpy(dtype=float)
    final_model = clone(candidates[winner])
    final_model.fit(final_X[:holdout_start], target[:holdout_start])
    final_prediction = np.asarray(final_model.predict(final_X[holdout_start:]), dtype=float)
    final_residual = target[holdout_start:] - final_prediction
    final_holdout_metrics = {
        "mae_mw": float(np.mean(np.abs(final_residual))),
        "rmse_mw": float(np.sqrt(np.mean(final_residual ** 2))),
        "bias_mw": float(np.mean(final_prediction - target[holdout_start:])),
        "holdout_start_utc": index[holdout_start].isoformat(),
        "holdout_end_utc": index[-1].isoformat(),
        "holdout_rows": int(len(final_residual)),
        "preprocessing_reference_temperature_c": float(final_reference_temp),
    }

    residuals = np.concatenate(cv_residuals[winner]).astype(float)
    if len(residuals) < 336:
        raise ValueError("Too few out-of-fold residuals for a seven-day block bootstrap")
    # Production transform is fit on all eligible historical rows only after
    # candidate selection and final-holdout scoring have completed.
    production_features, production_reference_temp = half_hour_features(frame, config)
    production_estimator = clone(candidates[winner])
    production_estimator.fit(production_features.to_numpy(dtype=float), target)
    validation_metrics = {
        "selection_metric": "mean expanding-window rolling-origin MAE (MW)",
        "rolling_folds": fold_details,
        "rolling_selection": selection.to_dict(orient="records"),
        "final_holdout": final_holdout_metrics,
        "final_holdout_fraction": 0.20,
        "residual_source": "out-of-fold rolling-validation residuals; final holdout excluded",
        "oof_residual_count": int(len(residuals)),
        "preprocessing_policy": "reference temperature fitted on each fold training prefix; final holdout preprocessing fitted on first 80%; production transform refit on all observed history after selection",
    }
    return HalfHourlyModel(production_estimator, list(production_features.columns), residuals,
                           index[-1].isoformat(), winner, validation_metrics, production_reference_temp)


def predict_half_hourly(model: HalfHourlyModel, weather_frame: pd.DataFrame,
                         config: dict, reference_temperature_c: float | None = None) -> pd.Series:
    features, _ = half_hour_features(weather_frame, config,
                                     reference_temperature_c if reference_temperature_c is not None else model.reference_temperature_c)
    missing = set(model.feature_names) - set(features.columns)
    if missing:
        raise ValueError(f"Forecast weather is missing model feature(s): {sorted(missing)}")
    values = np.asarray(model.estimator.predict(features[model.feature_names]), dtype=float)
    if not np.isfinite(values).all():
        raise RuntimeError("Half-hourly model produced non-finite predictions")
    return pd.Series(values, index=features.index, name="non_lil_underlying_mw")


def bootstrap_residual_trace(residuals_mw: np.ndarray, length: int, rng: np.random.Generator,
                             block_length: int = 336) -> np.ndarray:
    residuals = np.asarray(residuals_mw, dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if block_length < 1 or len(residuals) < block_length or length < 1:
        raise ValueError("Not enough residual history for requested contiguous block bootstrap")
    blocks = []
    remaining = length
    max_start = len(residuals) - block_length
    while remaining > 0:
        start = int(rng.integers(0, max_start + 1))
        block = residuals[start:start + min(block_length, remaining)]
        blocks.append(block)
        remaining -= len(block)
    result = np.concatenate(blocks)
    return result[:length]


def complete_weather_years(weather: pd.DataFrame, interval_minutes: int = 30) -> dict[int, pd.DataFrame]:
    region = _weather_region(weather).reset_index()
    region["year"] = region.interval_start_utc.dt.year
    complete: dict[int, pd.DataFrame] = {}
    for year, frame in region.groupby("year"):
        expected = 366 * 48 if pd.Timestamp(year=int(year), month=12, day=31).is_leap_year else 365 * 48
        expected_index = pd.date_range(f"{int(year)}-01-01", f"{int(year) + 1}-01-01",
                                       freq=f"{interval_minutes}min", inclusive="left", tz="UTC")
        observed_index = pd.DatetimeIndex(frame.interval_start_utc)
        if len(frame) == expected and observed_index.equals(expected_index):
            complete[int(year)] = frame.drop(columns="year").set_index("interval_start_utc")
    if not complete:
        raise ValueError("No complete historical UTC weather year found")
    return complete


def iter_base_year_simulations(model: HalfHourlyModel, weather_years: dict[int, pd.DataFrame],
                               config: dict, residual_traces_per_weather_year: int = 25,
                               day_shifts: tuple[int, ...] = tuple(range(-3, 4)),
                               seed: int | None = None) -> Iterator[tuple[dict[str, Any], pd.Series]]:
    """Yield the supported weather-year x day-shift x residual-trace combinations."""
    if residual_traces_per_weather_year < 25:
        raise ValueError("At least 25 residual traces are required by the long-term simulation specification")
    seed_value = int(seed if seed is not None else config["short_term"]["random_seed"])
    for weather_year in sorted(weather_years):
        reference = weather_years[weather_year]
        if len(reference) not in (365 * 48, 366 * 48):
            continue
        for shift in day_shifts:
            rolled = reference.copy()
            cols = [c for c in rolled.columns if c != "interval_start_utc"]
            rolled[cols] = np.roll(rolled[cols].to_numpy(dtype=float), int(shift) * 48, axis=0)
            baseline = predict_half_hourly(model, rolled, config)
            for residual_id in range(residual_traces_per_weather_year):
                rng = np.random.default_rng(seed_value + weather_year * 100_003 + (shift + 3) * 1009 + residual_id)
                residual = bootstrap_residual_trace(model.residuals_mw, len(baseline), rng)
                simulation = pd.Series(baseline.to_numpy() + residual, index=baseline.index, name="underlying_mw")
                metadata = {"reference_weather_year": weather_year, "day_shift": int(shift),
                            "residual_trace_id": residual_id, "simulation_id": f"{weather_year}_d{shift:+d}_r{residual_id:02d}"}
                yield metadata, simulation


def poe_summary(simulations: list[tuple[dict[str, Any], pd.Series]],
                summer_months: tuple[int, ...] = (11, 12, 1, 2, 3),
                winter_months: tuple[int, ...] = (6, 7, 8)) -> pd.DataFrame:
    rows = []
    for metadata, trace in simulations:
        summer = trace.index.month.isin(summer_months)
        winter = trace.index.month.isin(winter_months)
        rows.append({**metadata, "summer_max_mw": float(trace[summer].max()),
                     "winter_max_mw": float(trace[winter].max()), "minimum_mw": float(trace.min())})
    if not rows:
        raise ValueError("No simulations available for POE estimation")
    distribution = pd.DataFrame(rows)
    output = []
    for metric in ("summer_max_mw", "winter_max_mw", "minimum_mw"):
        values = distribution[metric].to_numpy(dtype=float)
        for poe, percentile in ((10, 90), (50, 50), (90, 10)):
            output.append({"metric": metric, "poe_percent": poe, "simulation_percentile": percentile,
                           "value_mw": float(np.percentile(values, percentile)),
                           "simulation_count": len(values),
                           "mapping": "AEMO exceedance convention: P90 -> 10% POE; P50 -> 50%; P10 -> 90%"})
    return pd.DataFrame(output)


def simulate_base_year_operational_poe(bundle: DatasetBundle, model: HalfHourlyModel,
                                         weather_years: dict[int, pd.DataFrame],
                                         der_cache: dict[int, dict[str, Any]],
                                         config: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Simulate a base-year operational-demand distribution from supported inputs.

    This is an explicit adaptation of AEMO Sections 5.4-5.5: complete observed
    weather years are calendar-mapped and shifted, OOF residual blocks are added,
    historical site-level LIL is shuffled separately, and the supported DER/loss
    components are added before extracting seasonal extrema. No future covariates
    or synthetic replacement observations are introduced.
    """
    if not weather_years:
        raise ValueError("Base-year POE simulation requires at least one complete weather reference year")
    lt_cfg = config["long_term"]
    interval_minutes = int(config["data"].get("expected_interval_minutes", 30))
    if interval_minutes != 30:
        raise ValueError("Base-year demand simulation currently supports 30-minute intervals only")
    interval_hours = interval_minutes / 60.0
    base_year = max(weather_years)
    target_index = pd.date_range(f"{base_year}-01-01", f"{base_year + 1}-01-01",
                                 freq="30min", inclusive="left", tz="UTC")

    # Build a shuffled, site-specific LIL trace using the actual base-year energy
    # and the stable full-day reference procedure. A missing site profile blocks
    # this distribution; it is not quietly dropped.
    site_history = bundle.tables["industrial_site_interval_demand"].copy()
    site_history["interval_start_utc"] = pd.to_datetime(site_history.interval_start_utc, utc=True, errors="coerce")
    if site_history.interval_start_utc.isna().any():
        raise ValueError("Base-year industrial site history contains invalid UTC timestamps")
    base_site = site_history[site_history.interval_start_utc.dt.year == base_year].copy()
    if base_site.empty:
        raise ValueError(f"No base-year site-level LIL records were found for {base_year}")
    if "underlying_demand_mw" not in base_site:
        raise ValueError("Base-year LIL records require underlying_demand_mw")
    expected_base_index = target_index
    site_energy = []
    for site_id, group in base_site.groupby("industrial_site_id", sort=True):
        group = group.sort_values("interval_start_utc")
        idx = pd.DatetimeIndex(group.interval_start_utc)
        if not idx.equals(expected_base_index):
            raise ValueError(f"Base-year LIL site {site_id} does not have a complete, unique UTC interval profile")
        values = pd.to_numeric(group.underlying_demand_mw, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Base-year LIL site {site_id} contains invalid underlying_demand_mw")
        site_energy.append({"industrial_site_id": str(site_id),
                            "annual_energy_mwh": float(values.sum() * interval_hours)})
    lil_frame, unsupported_sites = build_lil_profile(
        site_history, pd.DataFrame(site_energy), base_year, interval_hours,
        seed=int(config["short_term"]["random_seed"]))
    if unsupported_sites:
        raise ValueError(f"Base-year LIL profiles are unsupported for site(s): {sorted(set(unsupported_sites))}")
    lil = (lil_frame.groupby("interval_start_utc").underlying_demand_mw.sum()
           .reindex(target_index).astype(float))
    if lil.isna().any() or not np.isfinite(lil.to_numpy(dtype=float)).all():
        raise ValueError("Base-year shuffled LIL profile does not cover the target interval grid")

    # Use observed base-year loss and auxiliary shares from the regional ledger.
    ledger = bundle.tables["demand_accounting_ledger_half_hourly"].copy()
    ledger["interval_start_utc"] = pd.to_datetime(ledger.interval_start_utc, utc=True, errors="coerce")
    ledger = ledger[ledger.interval_start_utc.dt.year == base_year].sort_values("interval_start_utc")
    if ledger.interval_start_utc.isna().any() or not pd.DatetimeIndex(ledger.interval_start_utc).equals(target_index):
        raise ValueError(f"Base-year regional ledger {base_year} is not a complete, unique UTC half-hour series")
    for field in ("grid_meter_import_mwh", "network_losses_mwh", "auxiliary_load_mwh"):
        ledger[field] = pd.to_numeric(ledger[field], errors="coerce")
    if not np.isfinite(ledger[["grid_meter_import_mwh", "network_losses_mwh", "auxiliary_load_mwh"]].to_numpy(dtype=float)).all():
        raise ValueError("Base-year ledger has missing/non-finite loss or auxiliary values")
    denominator = float((ledger.grid_meter_import_mwh + ledger.network_losses_mwh).sum())
    if denominator <= 0:
        raise ValueError("Base-year ledger cannot establish positive loss/auxiliary denominators")
    distribution_loss_fraction = float(ledger.network_losses_mwh.sum() / denominator)
    auxiliary_load_fraction = float(ledger.auxiliary_load_mwh.sum() / denominator)
    if not (0 <= distribution_loss_fraction < 1 and 0 <= auxiliary_load_fraction < 1):
        raise ValueError("Base-year ledger-derived loss/auxiliary fractions are outside supported bounds")

    pv_capacity = _annual_capacity(bundle.tables.get("pv_capacity_annual"), "installed_pv_capacity_mw", base_year)
    battery_capacity = _annual_capacity(bundle.tables.get("battery_assets_annual"),
                                        "installed_battery_capacity_mwh", base_year)
    if pv_capacity is None or battery_capacity is None:
        raise ValueError(f"Base-year DER capacities are unavailable for {base_year}")
    base_scenario_row = pd.Series({"installed_pv_capacity_mw": pv_capacity,
                                   "installed_battery_capacity_mwh": battery_capacity})

    shifts = tuple(int(v) for v in lt_cfg.get("reference_day_shifts", list(range(-3, 4))))
    residual_count = max(25, int(lt_cfg.get("residual_traces_per_weather_year", 25)))
    block_length = int(lt_cfg.get("residual_block_length_intervals", 336))
    seed = int(config["short_term"]["random_seed"])
    summer_months = tuple(int(v) for v in lt_cfg.get("summer_months", [11, 12, 1, 2, 3]))
    winter_months = tuple(int(v) for v in lt_cfg.get("winter_months", [6, 7, 8]))
    timezone = str(config["data"].get("timezone", "UTC"))
    rows: list[dict[str, Any]] = []
    for source_year, source_weather in sorted(weather_years.items()):
        der = der_cache[source_year]
        der_profiles = _profiles_for_reference_year(der, base_year, base_scenario_row, 0)
        missing_der = [key for key, value in der_profiles.items() if value is None]
        if missing_der:
            raise ValueError(f"Base-year POE reference year {source_year} lacks DER component(s): {missing_der}")
        for day_shift in shifts:
            future_weather = pd.DataFrame(index=target_index)
            for field in ("temperature_c", "relative_humidity_pct", "solar_irradiance_w_m2", "wind_speed_m_s"):
                if field in source_weather.columns:
                    future_weather[field] = map_profile_to_target_year(source_weather[field], base_year, day_shift).to_numpy()
            if "temperature_c" not in future_weather:
                raise ValueError(f"Base-year reference weather {source_year} lacks temperature_c")
            predicted_non_lil = predict_half_hourly(model, future_weather, config)
            # Keep the weather and DER clock shift aligned for each simulation.
            shifted_der = _profiles_for_reference_year(der, base_year, base_scenario_row, day_shift)
            for residual_id in range(residual_count):
                rng = np.random.default_rng(seed + source_year * 100_003 + (day_shift + 3) * 1009 +
                                            residual_id + base_year * 17)
                residual = bootstrap_residual_trace(model.residuals_mw, len(target_index), rng, block_length)
                non_lil = pd.Series(predicted_non_lil.to_numpy(dtype=float) + residual,
                                    index=target_index, name="non_lil_underlying_mw")
                components = derive_operational_components(
                    non_lil, lil_mw=lil,
                    pv_self_consumption_mw=shifted_der["pv_self_consumption_mw"],
                    battery_grid_charge_mw=shifted_der["battery_grid_charge_mw"],
                    battery_discharge_mw=shifted_der["battery_discharge_mw"],
                    embedded_generation_mw=shifted_der["small_embedded_generation_mw"],
                    distribution_loss_fraction=distribution_loss_fraction,
                    auxiliary_load_fraction=auxiliary_load_fraction)
                trace = components.operational_demand_sent_out_proxy_mw
                local_index = trace.index.tz_convert(timezone)
                summer = local_index.month.isin(summer_months)
                winter = local_index.month.isin(winter_months)
                rows.append({
                    "base_year": base_year, "reference_weather_year": int(source_year),
                    "day_shift": int(day_shift), "residual_trace_id": int(residual_id),
                    "simulation_id": f"base{base_year}_{source_year}_d{day_shift:+d}_r{residual_id:02d}",
                    "summer_max_mw": float(trace[summer].max()),
                    "summer_max_utc": trace[summer].idxmax().isoformat(),
                    "winter_max_mw": float(trace[winter].max()),
                    "winter_max_utc": trace[winter].idxmax().isoformat(),
                    "minimum_mw": float(trace.min()), "minimum_utc": trace.idxmin().isoformat(),
                    "annual_energy_mwh": float(trace.sum() * interval_hours),
                    "target_boundary": "dataset sent-out proxy",
                })
    metrics = pd.DataFrame(rows)
    if metrics.empty:
        raise ValueError("Base-year simulation produced no weather/residual outcomes")
    output_rows = []
    for metric in ("summer_max_mw", "winter_max_mw", "minimum_mw"):
        values = metrics[metric].to_numpy(dtype=float)
        for poe, percentile in ((10, 90), (50, 50), (90, 10)):
            output_rows.append({"base_year": base_year, "metric": metric, "poe_percent": poe,
                                "simulation_percentile": percentile,
                                "value_mw": float(np.percentile(values, percentile)),
                                "simulation_count": len(metrics),
                                "target_boundary": "dataset sent-out proxy",
                                "mapping": "P90 -> 10% POE; P50 -> 50%; P10 -> 90%"})
    output_rows.append({"base_year": base_year, "metric": "annual_energy_median", "poe_percent": 50,
                        "simulation_percentile": 50,
                        "value_mw": np.nan, "value_mwh": float(metrics.annual_energy_mwh.median()),
                        "simulation_count": len(metrics),
                        "target_boundary": "dataset sent-out proxy",
                        "mapping": "Median annual energy; not a POE maximum/minimum target"})
    summary = pd.DataFrame(output_rows)
    details = {"base_year": base_year, "simulation_count": int(len(metrics)),
               "reference_weather_years": sorted(map(int, weather_years)),
               "day_shifts": list(shifts), "residual_traces_per_weather_year_shift": residual_count,
               "expected_simulation_count": int(len(weather_years) * len(shifts) * residual_count),
               "residual_block_length_intervals": block_length,
               "poe_mapping": {"10%": "90th percentile", "50%": "50th percentile", "90%": "10th percentile"},
               "target_boundary": "dataset sent-out proxy",
               "lil_method": "site-specific shuffled full-day historical profiles scaled to actual base-year site energy",
               "status": "SIMULATED"}
    return metrics, summary, details


def map_profile_to_target_year(source: pd.Series, target_year: int, day_shift: int = 0) -> pd.Series:
    """Map a complete UTC year by month/day/half-hour; interpolate Feb 29 if absent."""
    source = source.sort_index()
    if source.index.tz is None:
        raise ValueError("Source profile index must be timezone-aware")
    if source.index.has_duplicates or not source.index.is_monotonic_increasing:
        raise ValueError("Source profile timestamps must be unique and strictly ordered")
    if len(source) not in (365 * 48, 366 * 48):
        raise ValueError("Source profile must be one complete 30-minute UTC calendar year")
    source_years = source.index.year.unique()
    if len(source_years) != 1:
        raise ValueError("Source profile must contain exactly one calendar year")
    expected_source_index = pd.date_range(f"{int(source_years[0])}-01-01",
                                          f"{int(source_years[0]) + 1}-01-01",
                                          freq="30min", inclusive="left", tz="UTC")
    if not source.index.tz_convert("UTC").equals(expected_source_index):
        raise ValueError("Source profile does not cover every UTC half-hour of its calendar year")
    if not np.isfinite(source.to_numpy(dtype=float)).all():
        raise ValueError("Source profile contains missing or non-finite values")
    shifted = np.roll(source.to_numpy(dtype=float), int(day_shift) * 48)
    source_index = source.index
    lookup = {(t.month, t.day, t.hour, t.minute): i for i, t in enumerate(source_index)}
    target_index = pd.date_range(f"{target_year}-01-01", f"{target_year + 1}-01-01", freq="30min", inclusive="left", tz="UTC")
    result = np.empty(len(target_index), dtype=float)
    for i, stamp in enumerate(target_index):
        key = (stamp.month, stamp.day, stamp.hour, stamp.minute)
        pos = lookup.get(key)
        if pos is None and stamp.month == 2 and stamp.day == 29:
            before = lookup.get((2, 28, stamp.hour, stamp.minute))
            after = lookup.get((3, 1, stamp.hour, stamp.minute))
            if before is None or after is None:
                raise ValueError("Cannot map leap-day interval from a non-leap source year")
            result[i] = (shifted[before] + shifted[after]) / 2.0
        elif pos is None:
            raise ValueError(f"No month/day/interval mapping for {stamp.isoformat()}")
        else:
            result[i] = shifted[pos]
    return pd.Series(result, index=target_index, name=source.name)


def scale_trace_to_annual_energy(trace_mw: pd.Series, annual_energy_gwh: float,
                                 interval_hours: float = 0.5) -> pd.Series:
    if annual_energy_gwh < 0 or not np.isfinite(annual_energy_gwh):
        raise ValueError("Annual energy target must be finite and nonnegative")
    energy = float(np.sum(trace_mw.to_numpy(dtype=float) * interval_hours))
    if energy <= 0:
        raise ValueError("Cannot energy-scale a nonpositive reference trace")
    scaled = trace_mw * (annual_energy_gwh * 1000.0 / energy)
    return scaled.rename(trace_mw.name)


def build_lil_profile(site_intervals: pd.DataFrame, site_projection: pd.DataFrame,
                      forecast_year: int, interval_hours: float = 0.5,
                      seed: int = 20261219) -> tuple[pd.DataFrame, list[str]]:
    """Create site LIL profiles only where historical site-level profiles exist."""
    required = {"interval_start_utc", "industrial_site_id", "underlying_demand_mw"}
    if required - set(site_intervals.columns):
        raise ValueError(f"LIL source missing: {sorted(required - set(site_intervals.columns))}")
    if not {"industrial_site_id", "annual_energy_mwh"}.issubset(site_projection.columns):
        raise ValueError("Industrial scenario projections lack site annual_energy_mwh targets")
    frame = site_intervals.copy()
    if site_projection.industrial_site_id.astype(str).duplicated().any():
        raise ValueError("Site-level scenario projection has duplicate industrial_site_id values")
    frame["interval_start_utc"] = pd.to_datetime(frame.interval_start_utc, utc=True, errors="coerce")
    if frame.interval_start_utc.isna().any():
        raise ValueError("Site-level historical profiles contain invalid UTC timestamps")
    if frame.duplicated(["interval_start_utc", "industrial_site_id"]).any():
        raise ValueError("Site-level historical profiles contain duplicate interval/site keys")
    frame["underlying_demand_mw"] = pd.to_numeric(frame.underlying_demand_mw, errors="coerce")
    if not np.isfinite(frame.underlying_demand_mw.to_numpy(dtype=float)).all():
        raise ValueError("Site-level historical profiles contain missing or non-finite demand")
    frame["year"] = frame.interval_start_utc.dt.year
    rng = np.random.default_rng(seed + int(forecast_year))
    target_index = pd.date_range(f"{forecast_year}-01-01", f"{forecast_year + 1}-01-01", freq="30min", inclusive="left", tz="UTC")
    outputs, unsupported = [], []
    for row in site_projection.itertuples(index=False):
        site_id = str(row.industrial_site_id)
        target_energy = float(row.annual_energy_mwh)
        if not np.isfinite(target_energy) or target_energy < 0:
            unsupported.append(site_id)
            continue
        if target_energy == 0.0:
            outputs.append(pd.DataFrame({"interval_start_utc": target_index, "industrial_site_id": site_id,
                                         "underlying_demand_mw": np.zeros(len(target_index)), "component": "LIL"}))
            continue
        site_history = frame[frame.industrial_site_id.astype(str) == site_id]
        if site_history.empty:
            unsupported.append(site_id)
            continue
        available_years = sorted(site_history.year.unique())[-5:]
        candidates = []
        for year in available_years:
            history = site_history[site_history.year == year].sort_values("interval_start_utc")
            expected = 366 * 48 if pd.Timestamp(year=int(year), month=12, day=31).is_leap_year else 365 * 48
            expected_index = pd.date_range(f"{int(year)}-01-01", f"{int(year) + 1}-01-01",
                                           freq="30min", inclusive="left", tz="UTC")
            if len(history) == expected and pd.DatetimeIndex(history.interval_start_utc).equals(expected_index):
                candidates.append((int(year), history))
        if not candidates:
            unsupported.append(site_id)
            continue
        # Stable reference year: minimum number of >3 SD deviations from that year's site mean.
        scored = []
        for year, history in candidates:
            vals = history.underlying_demand_mw.to_numpy(dtype=float)
            sd = float(np.std(vals))
            extreme = int(np.sum(np.abs(vals - np.mean(vals)) > 3 * sd)) if sd > 0 else 0
            scored.append((extreme, -year, history))
        source = min(scored, key=lambda x: (x[0], x[1]))[2]
        daily = source.assign(day=source.interval_start_utc.dt.strftime("%Y-%m-%d"))
        day_groups = [g.underlying_demand_mw.to_numpy(dtype=float) for _, g in daily.groupby("day", sort=True)]
        required_days = len(target_index) // 48
        order = rng.permutation(len(day_groups))
        sampled = [day_groups[int(order[i % len(order)])] for i in range(required_days)]
        values = np.concatenate(sampled)
        values = values[:len(target_index)]
        base_energy = float(np.sum(values * interval_hours))
        if base_energy <= 0 or target_energy < 0:
            unsupported.append(site_id)
            continue
        values *= target_energy / base_energy
        outputs.append(pd.DataFrame({"interval_start_utc": target_index, "industrial_site_id": site_id,
                                     "underlying_demand_mw": values, "component": "LIL"}))
    result = pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(
        columns=["interval_start_utc", "industrial_site_id", "underlying_demand_mw", "component"])
    return result, unsupported


def derive_operational_components(non_lil_underlying_mw: pd.Series, lil_mw: pd.Series | None = None,
                                  pv_self_consumption_mw: pd.Series | None = None,
                                  battery_grid_charge_mw: pd.Series | None = None,
                                  battery_discharge_mw: pd.Series | None = None,
                                  embedded_generation_mw: pd.Series | None = None,
                                  distribution_loss_fraction: float = 0.0,
                                  auxiliary_load_fraction: float = 0.0) -> pd.DataFrame:
    """Pass 1 candidate; component sign conventions and dataset boundary remain explicit."""
    idx = non_lil_underlying_mw.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or not idx.is_monotonic_increasing or idx.has_duplicates:
        raise ValueError("Pass 1 requires a unique, ordered, timezone-aware interval index")
    def aligned(series: pd.Series | None, name: str) -> np.ndarray:
        if series is None:
            return np.zeros(len(idx), dtype=float)
        if not series.index.equals(idx):
            raise ValueError(f"Pass 1 component {name} is not exactly aligned to the underlying-demand index")
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Pass 1 component {name} contains missing or non-finite values")
        if np.any(values < 0):
            raise ValueError(f"Pass 1 component {name} contains negative physical quantities")
        return values
    non_lil = pd.to_numeric(non_lil_underlying_mw, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(non_lil).all() or np.any(non_lil < 0):
        raise ValueError("Non-LIL underlying demand must be finite and nonnegative")
    lil = aligned(lil_mw, "LIL")
    underlying = non_lil + lil
    pv = aligned(pv_self_consumption_mw, "PV self-consumption")
    charge = aligned(battery_grid_charge_mw, "battery grid charge")
    discharge = aligned(battery_discharge_mw, "battery discharge")
    embedded = aligned(embedded_generation_mw, "embedded generation")
    if not np.isfinite([distribution_loss_fraction, auxiliary_load_fraction]).all():
        raise ValueError("Loss and auxiliary fractions must be finite")
    if not 0 <= distribution_loss_fraction < 1:
        raise ValueError("distribution_loss_fraction must be in [0,1)")
    if not 0 <= auxiliary_load_fraction < 1:
        raise ValueError("auxiliary_load_fraction must be in [0,1)")
    customer_grid_flow = underlying - pv + charge - discharge
    # Losses remain positive for import or export and are derived from the verified loss fraction.
    losses = np.abs(customer_grid_flow) * distribution_loss_fraction / max(1.0 - distribution_loss_fraction, 1e-12)
    auxiliary = (np.abs(customer_grid_flow) + losses) * auxiliary_load_fraction
    raw_sent_out = customer_grid_flow + losses + auxiliary - embedded
    # [DATA] The synthetic generator applies an explicit nonnegative regional sent-out floor.
    floor_adjustment = np.maximum(-raw_sent_out, 0.0)
    sent_out = np.maximum(raw_sent_out, 0.0)
    return pd.DataFrame({
        "underlying_non_lil_mw": non_lil,
        "large_industrial_load_mw": lil,
        "underlying_total_mw": underlying,
        "pv_self_consumption_mw": -pv,
        "battery_grid_charge_mw": charge,
        "battery_discharge_mw": -discharge,
        "distribution_losses_mw": losses,
        "auxiliary_load_mw": auxiliary,
        "small_embedded_generation_mw": -embedded,
        "operational_floor_adjustment_mw": floor_adjustment,
        "operational_demand_sent_out_raw_mw": raw_sent_out,
        "operational_demand_sent_out_proxy_mw": sent_out,
    }, index=idx)


def allocate_electrification(annual_energy_gwh: float, index: pd.DatetimeIndex,
                             sector: str, interval_hours: float = 0.5,
                             residential_shape_proxy: pd.Series | None = None) -> pd.Series:
    """Pass 3 allocation. Residential gas-profile replacement is an explicit proxy."""
    if annual_energy_gwh < 0 or not np.isfinite(annual_energy_gwh):
        raise ValueError("Electrification annual energy must be finite and nonnegative")
    total_mwh = annual_energy_gwh * 1000.0
    if sector.lower() == "business":
        energy_mwh = np.full(len(index), total_mwh / len(index))
    elif sector.lower() == "residential":
        if residential_shape_proxy is None:
            raise ValueError("Residential electrification requires an evidenced or explicitly selected shape proxy")
        weights = residential_shape_proxy.reindex(index).to_numpy(dtype=float)
        if not np.isfinite(weights).all() or np.any(weights < 0) or float(weights.sum()) <= 0:
            raise ValueError("Residential profile proxy must be finite, nonnegative and have positive total weight")
        energy_mwh = weights / weights.sum() * total_mwh
    else:
        raise ValueError("sector must be 'business' or 'residential'")
    values = energy_mwh / interval_hours
    return pd.Series(values, index=index, name=f"electrification_{sector.lower()}_mw")


def run_three_pass(pass1_components: pd.DataFrame, targets: ReconciliationTargets | dict[str, float] | None,
                   method: str = "a7", interval_hours: float = 0.5,
                   residential_electrification_gwh: float | None = None,
                   business_electrification_gwh: float | None = None,
                   residential_shape_proxy: pd.Series | None = None) -> dict[str, Any]:
    """Execute Pass 1, Pass 2 (when targets exist), and Pass 3 (when annual targets exist)."""
    pass1 = pass1_components.operational_demand_sent_out_proxy_mw.astype(float)
    pass2 = None
    if targets is not None:
        if method == "a7":
            pass2 = reconcile_trace_a7(pass1, targets, interval_hours=interval_hours)
        elif method == "optimised":
            pass2 = reconcile_trace_optimised(pass1, targets, interval_hours=interval_hours)
        else:
            raise ValueError("method must be 'a7' or 'optimised'")
    else:
        pass2 = ReconciliationResult(pass1.copy(), "BLOCKED_MISSING_TARGETS", "NOT_RUN", False,
                                     {"reason": "A future annual-energy / summer-max / winter-max / minimum target set was not supplied."})
    pre_electrification = pass2.trace_mw
    electrification = pd.DataFrame(index=pass1.index)
    unsupported: list[str] = []
    if residential_electrification_gwh is None:
        unsupported.append("residential electrification: no annual energy target / gas profile; not fabricated")
    else:
        electrification["electrification_residential_mw"] = allocate_electrification(
            residential_electrification_gwh, pass1.index, "residential", interval_hours, residential_shape_proxy)
    if business_electrification_gwh is None:
        unsupported.append("business electrification: no separate annual energy target; not fabricated")
    else:
        electrification["electrification_business_mw"] = allocate_electrification(
            business_electrification_gwh, pass1.index, "business", interval_hours)
    if len(electrification.columns):
        electrification["electrification_total_mw"] = electrification.sum(axis=1)
        post = pre_electrification + electrification.electrification_total_mw
    else:
        post = pre_electrification.copy()
    return {"pass1_components": pass1_components, "pass2": pass2,
            "pass3_components": electrification, "post_electrification_trace_mw": post,
            "unsupported_components": unsupported}


def _projected_climate_adjustment(climate: pd.DataFrame | None, scenario: str, year: int,
                                  target_index: pd.DatetimeIndex,
                                  expected_zones: list[str] | None = None) -> np.ndarray:
    required = {"scenario", "forecast_year", "month", "zone_id", "temperature_anomaly_c"}
    if climate is None or required - set(climate.columns):
        raise ValueError(f"Climate projection requires fields {sorted(required)}")
    subset = climate[(climate.scenario.astype(str).str.upper() == scenario.upper()) &
                     (pd.to_numeric(climate.forecast_year, errors="coerce") == int(year))].copy()
    if subset.empty:
        raise ValueError("No scenario-year monthly climate rows are available")
    subset["month"] = pd.to_numeric(subset.month, errors="coerce")
    subset["temperature_anomaly_c"] = pd.to_numeric(subset.temperature_anomaly_c, errors="coerce")
    if not np.isfinite(subset[["month", "temperature_anomaly_c"]].to_numpy(dtype=float)).all():
        raise ValueError("Climate projection includes non-numeric or non-finite months/anomalies")
    if not subset.month.isin(range(1, 13)).all():
        raise ValueError("Climate projection month must be in 1..12")
    if subset.duplicated(["month", "zone_id"]).any():
        raise ValueError("Climate scenario-year has duplicate month/zone rows")
    zones = sorted(subset.zone_id.astype(str).unique())
    if expected_zones is not None and zones != sorted(map(str, expected_zones)):
        raise ValueError(f"Climate projection zones {zones} do not match historical zones {sorted(map(str, expected_zones))}")
    zone_count = len(zones)
    coverage = subset.groupby("month").zone_id.nunique()
    if set(coverage.index.astype(int)) != set(range(1, 13)) or not (coverage == zone_count).all():
        raise ValueError("Climate projection must contain all 12 months for every expected zone")
    # Equal-zone aggregation is an explicitly documented [ADAPT], not a hidden
    # substitution for the unavailable AEMO regional climate weighting.
    monthly = subset.groupby("month").temperature_anomaly_c.mean().to_dict()
    return np.asarray([float(monthly[int(month)]) for month in target_index.month], dtype=float)


def _annual_capacity(table: pd.DataFrame | None, field: str, year: int) -> float | None:
    if table is None or field not in table.columns:
        return None
    year_col = "local_year" if "local_year" in table.columns else "year" if "year" in table.columns else None
    if year_col is None:
        return None
    selected = table[table[year_col] == year]
    if selected.empty:
        return None
    return float(selected[field].sum())


def _historical_der_profiles(bundle: DatasetBundle, source_year: int) -> dict[str, Any]:
    """Aggregate a complete source-year DER profile without repairing missing rows."""
    expected_index = pd.date_range(f"{source_year}-01-01", f"{source_year + 1}-01-01",
                                   freq="30min", inclusive="left", tz="UTC")
    zone_segment = bundle.tables["consumption_zone_segment_half_hourly"]
    frame = zone_segment.copy()
    frame["interval_start_utc"] = pd.to_datetime(frame.interval_start_utc, utc=True, errors="coerce")
    if frame.interval_start_utc.isna().any():
        raise ValueError("Zone/segment DER table contains invalid UTC timestamps")
    if frame.duplicated(["interval_start_utc", "zone_id", "customer_segment"]).any():
        raise ValueError("Zone/segment DER table contains duplicate interval/zone/segment keys")
    frame = frame[frame.interval_start_utc.dt.year == source_year]
    expected_segments = {"RESIDENTIAL", "COMMERCIAL", "OTHER", "INDUSTRIAL"}
    expected_zones = sorted(bundle.tables["weather_half_hourly"].zone_id.dropna().astype(str).unique())
    if not expected_zones:
        raise ValueError("Historical weather does not define any zones for DER component validation")
    frame["customer_segment"] = frame.customer_segment.astype(str).str.upper()
    if frame.duplicated(["interval_start_utc", "zone_id", "customer_segment"]).any():
        raise ValueError("Zone/segment DER table has duplicate keys after customer-segment normalization")
    observed_segments = set(frame.customer_segment.unique())
    observed_zones = sorted(frame.zone_id.dropna().astype(str).unique())
    if observed_segments != expected_segments or observed_zones != expected_zones:
        raise ValueError(f"Zone/segment DER domain mismatch in {source_year}: zones={observed_zones}, segments={sorted(observed_segments)}")
    expected_rows_per_interval = len(expected_zones) * len(expected_segments)
    observed_rows = frame.groupby("interval_start_utc").size()
    if not observed_rows.eq(expected_rows_per_interval).all():
        raise ValueError(f"Zone/segment DER table has incomplete interval/zone/segment coverage in {source_year}")
    result: dict[str, Any] = {
        "pv_self_consumption_mwh": None, "battery_grid_charge_mwh": None,
        "battery_discharge_mwh": None, "small_embedded_generation_mw": None,
        "base_pv_capacity_mw": _annual_capacity(bundle.tables.get("pv_capacity_annual"),
                                                  "installed_pv_capacity_mw", source_year),
        "base_battery_capacity_mwh": _annual_capacity(bundle.tables.get("battery_assets_annual"),
                                                        "installed_battery_capacity_mwh", source_year),
    }
    for capacity_field in ("base_pv_capacity_mw", "base_battery_capacity_mwh"):
        value = result[capacity_field]
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f"Historical DER capacity {capacity_field} is invalid in {source_year}")

    def aggregate(fields: list[str]) -> pd.DataFrame | None:
        if not set(fields).issubset(frame.columns):
            return None
        numeric = frame[fields].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f"Historical DER fields {fields} contain missing/non-finite values in {source_year}")
        part = frame[["interval_start_utc"]].copy()
        for field in fields:
            part[field] = numeric[field].to_numpy(dtype=float)
        grouped = part.groupby("interval_start_utc", sort=True)[fields].sum()
        if not pd.DatetimeIndex(grouped.index).equals(expected_index):
            return None
        return grouped

    pv_frame = aggregate(["pv_self_consumption_mwh"])
    if pv_frame is not None:
        result["pv_self_consumption_mwh"] = pv_frame.pv_self_consumption_mwh
    battery_frame = aggregate(["battery_grid_charge_mwh", "battery_discharge_mwh"])
    if battery_frame is not None:
        result["battery_grid_charge_mwh"] = battery_frame.battery_grid_charge_mwh
        result["battery_discharge_mwh"] = battery_frame.battery_discharge_mwh

    embedded_table = bundle.tables.get("small_embedded_generation_half_hourly")
    if embedded_table is not None and {"interval_start_utc", "generation_mw"}.issubset(embedded_table.columns):
        embedded = embedded_table.copy()
        embedded["interval_start_utc"] = pd.to_datetime(embedded.interval_start_utc, utc=True, errors="coerce")
        if embedded.interval_start_utc.isna().any():
            raise ValueError("Small embedded-generation table contains invalid UTC timestamps")
        embedded = embedded[embedded.interval_start_utc.dt.year == source_year]
        if embedded.interval_start_utc.duplicated().any():
            raise ValueError(f"Small embedded-generation table has duplicate regional timestamps in {source_year}")
        generation = pd.to_numeric(embedded.generation_mw, errors="coerce")
        if not np.isfinite(generation.to_numpy(dtype=float)).all():
            raise ValueError(f"Small embedded-generation table contains invalid generation_mw in {source_year}")
        embedded = pd.Series(generation.to_numpy(dtype=float),
                             index=pd.DatetimeIndex(embedded.interval_start_utc), name="generation_mw").sort_index()
        if embedded.index.equals(expected_index):
            result["small_embedded_generation_mw"] = embedded
    return result


def _profiles_for_reference_year(historical: dict[str, Any], target_year: int,
                                  scenario_row: pd.Series, day_shift: int) -> dict[str, pd.Series | None]:
    """Map/capacity-scale historic DER profiles with the same day shift as weather."""
    pv = battery_charge = battery_discharge = embedded = None
    pv_hist = historical.get("pv_self_consumption_mwh")
    if pv_hist is not None:
        source_capacity = historical.get("base_pv_capacity_mw")
        future_capacity = float(scenario_row.get("installed_pv_capacity_mw", 0.0))
        if future_capacity > 0 and (source_capacity is None or source_capacity <= 0):
            raise ValueError(f"Cannot scale PV self-consumption without positive historical capacity for {target_year}")
        ratio = future_capacity / source_capacity if source_capacity and source_capacity > 0 else 0.0
        pv = map_profile_to_target_year(pv_hist / 0.5, target_year, day_shift) * ratio
    charge_hist = historical.get("battery_grid_charge_mwh")
    discharge_hist = historical.get("battery_discharge_mwh")
    if charge_hist is not None and discharge_hist is not None:
        base_capacity = historical.get("base_battery_capacity_mwh")
        future_capacity = float(scenario_row.get("installed_battery_capacity_mwh", base_capacity or 0.0))
        if future_capacity > 0 and (base_capacity is None or base_capacity <= 0):
            raise ValueError(f"Cannot scale battery operation without positive historical capacity for {target_year}")
        ratio = future_capacity / base_capacity if base_capacity and base_capacity > 0 else 0.0
        battery_charge = map_profile_to_target_year(charge_hist / 0.5, target_year, day_shift) * ratio
        battery_discharge = map_profile_to_target_year(discharge_hist / 0.5, target_year, day_shift) * ratio
    embedded_hist = historical.get("small_embedded_generation_mw")
    if embedded_hist is not None:
        # No future capacity path is supplied for this generic embedded generation series.
        embedded = map_profile_to_target_year(embedded_hist, target_year, day_shift)
    return {"pv_self_consumption_mw": pv, "battery_grid_charge_mw": battery_charge,
            "battery_discharge_mw": battery_discharge, "small_embedded_generation_mw": embedded}


def run_long_term(bundle: DatasetBundle, config: dict, scenario: str = "all",
                  output_dir: str | Path | None = None) -> LongTermResult:
    """Run scenario-shaped half-hourly traces where the available rows support them.

    This is deliberately labelled an AEMO-inspired adaptation. POE inputs are
    derived from simulated weather/residual outcomes; unavailable components
    (including separate electrification targets) are reported rather than imputed.
    """
    required = {"consumption_zone_segment_half_hourly", "weather_half_hourly",
                "scenario_annual_projections", "industrial_site_interval_demand",
                "industrial_site_scenario_projections", "pv_capacity_annual",
                "battery_assets_annual", "small_embedded_generation_half_hourly",
                "demand_accounting_ledger_half_hourly", "climate_projections_monthly"}
    missing = sorted(required - set(bundle.tables))
    if missing:
        raise KeyError(f"Long-term Track A requires tables not found in the supplied archive: {missing}")
    if int(config["data"].get("expected_interval_minutes", 30)) != 30:
        raise ValueError("Track A is defined for 30-minute UTC intervals; a different duration is not supported")
    component_fields = {
        "consumption_zone_segment_half_hourly": {"interval_start_utc", "customer_segment", "underlying_demand_mw",
                                                   "pv_self_consumption_mwh", "battery_grid_charge_mwh", "battery_discharge_mwh"},
        "small_embedded_generation_half_hourly": {"interval_start_utc", "generation_mw"},
        "demand_accounting_ledger_half_hourly": {"grid_meter_import_mwh", "network_losses_mwh", "auxiliary_load_mwh"},
        "pv_capacity_annual": {"installed_pv_capacity_mw"},
        "battery_assets_annual": {"installed_battery_capacity_mwh"},
        "scenario_annual_projections": {"scenario", "forecast_year", "underlying_customer_energy_gwh_estimate",
                                         "industrial_annual_energy_gwh", "installed_pv_capacity_mw",
                                         "installed_battery_capacity_mwh"},
        "industrial_site_scenario_projections": {"scenario", "forecast_year", "industrial_site_id", "annual_energy_mwh"},
        "climate_projections_monthly": {"scenario", "forecast_year", "month", "zone_id", "temperature_anomaly_c"},
    }
    missing_fields = {table: sorted(fields - set(bundle.tables[table].columns))
                      for table, fields in component_fields.items()
                      if fields - set(bundle.tables[table].columns)}
    if missing_fields:
        raise ValueError(f"Track A component/accounting fields are missing; no zero-filled substitution is allowed: {missing_fields}")
    selected_scenarios = config["long_term"]["scenarios"] if scenario.lower() == "all" else [scenario.upper()]
    if any(s not in {"LOW", "CENTRAL", "HIGH"} for s in selected_scenarios):
        raise ValueError("scenario must be LOW, CENTRAL, HIGH or all")
    training = build_non_lil_training_frame(bundle, config)
    model = fit_half_hourly_model(training, config)
    unsupported_global: list[str] = []
    weather_years = complete_weather_years(bundle.tables["weather_half_hourly"], int(config["data"]["expected_interval_minutes"]))
    der_cache = {year: _historical_der_profiles(bundle, year) for year in weather_years}
    supported_weather_years: dict[int, pd.DataFrame] = {}
    required_der_profiles = ("pv_self_consumption_mwh", "battery_grid_charge_mwh",
                             "battery_discharge_mwh", "small_embedded_generation_mw")
    for year, profile_set in der_cache.items():
        absent = [field for field in required_der_profiles if profile_set.get(field) is None]
        if absent:
            unsupported_global.append(f"Reference weather year {year} excluded: incomplete DER profile(s) {absent}")
        else:
            supported_weather_years[year] = weather_years[year]
    weather_years = supported_weather_years
    der_cache = {year: der_cache[year] for year in weather_years}
    if not weather_years:
        raise ValueError("No complete reference year contains all required PV, battery and embedded-generation profiles")
    base_year_metrics, base_year_poe, base_year_simulation_metadata = simulate_base_year_operational_poe(
        bundle, model, weather_years, der_cache, config)
    scenario_table = bundle.tables["scenario_annual_projections"].copy()
    industrial_projection = bundle.tables["industrial_site_scenario_projections"].copy()
    site_history = bundle.tables["industrial_site_interval_demand"]
    climate = bundle.tables["climate_projections_monthly"]
    if scenario_table.duplicated(["scenario", "forecast_year"]).any():
        raise ValueError("scenario_annual_projections contains duplicate scenario/year keys")
    if industrial_projection.duplicated(["scenario", "forecast_year", "industrial_site_id"]).any():
        raise ValueError("industrial_site_scenario_projections contains duplicate scenario/year/site keys")
    climate_key = ["scenario", "forecast_year", "month", "zone_id"]
    if climate.duplicated(climate_key).any():
        raise ValueError("climate_projections_monthly contains duplicate scenario/year/month/zone keys")
    unsupported_global.extend([
        "hydrogen dispatch: no dedicated hydrogen load / dispatch data in the documented inventory",
        "PVNSG/ONSG technology split: not inferred from generic small embedded generation",
        "residential electrification: no gas-consumption profile; no AEMO gas allocation reproduced",
        "separate business/residential electrification annual targets: not present in the generator's scenario output; Pass 3 remains unsupported unless supplied",
        "market dispatch, coordinated VPP/V2G and external interconnector loss: not represented in available generator tables",
    ])
    traces: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    simulation_rows: list[dict[str, Any]] = []
    simulation_counts: dict[str, int] = {}
    blocked_scenario_years: list[dict[str, Any]] = []
    reconciliation_failures: list[dict[str, Any]] = []
    lt_cfg = config["long_term"]
    calendar_timezone = str(config["data"].get("timezone", "UTC"))
    interval_hours = float(config["data"].get("expected_interval_minutes", 30)) / 60.0
    rng_seed = int(config["short_term"]["random_seed"])
    # All available complete weather years, day shifts and residual paths are used for each scenario-year.
    years = [int(y) for y in lt_cfg["forecast_years"] if int(y) in set(scenario_table.forecast_year.unique())]
    for scenario_name in selected_scenarios:
        for year in years:
            scenario_rows = scenario_table[(scenario_table.scenario == scenario_name) &
                                           (scenario_table.forecast_year == year)]
            if scenario_rows.empty:
                message = f"{scenario_name} {year}: scenario annual energy path missing"
                unsupported_global.append(message)
                blocked_scenario_years.append({"scenario": scenario_name, "forecast_year": year, "reason": message})
                continue
            sc = scenario_rows.iloc[0]
            for field in ("underlying_customer_energy_gwh_estimate", "industrial_annual_energy_gwh"):
                if field not in scenario_rows.columns or pd.isna(sc.get(field)):
                    raise ValueError(f"Cannot build {scenario_name} {year}: missing documented energy target field {field}")
            total_energy = float(pd.to_numeric(pd.Series([sc.underlying_customer_energy_gwh_estimate]), errors="coerce").iloc[0])
            industrial_energy = float(pd.to_numeric(pd.Series([sc.industrial_annual_energy_gwh]), errors="coerce").iloc[0])
            if not np.isfinite([total_energy, industrial_energy]).all() or total_energy < 0 or industrial_energy < 0:
                raise ValueError(f"{scenario_name} {year}: annual customer / industrial energy target is non-finite or negative")
            non_lil_gwh = total_energy - industrial_energy
            if non_lil_gwh < 0:
                raise ValueError(f"{scenario_name} {year}: non-LIL annual energy target is negative")
            if non_lil_gwh <= 0:
                message = f"{scenario_name} {year}: non-LIL annual energy target is not positive"
                unsupported_global.append(message)
                blocked_scenario_years.append({"scenario": scenario_name, "forecast_year": year, "reason": message})
                continue
            target_index = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="30min", inclusive="left", tz="UTC")
            projections = industrial_projection[(industrial_projection.scenario == scenario_name) &
                                                (industrial_projection.forecast_year == year)]
            projected_values = pd.to_numeric(projections.annual_energy_mwh, errors="coerce") if not projections.empty else pd.Series(dtype=float)
            if not np.isfinite(projected_values.to_numpy(dtype=float)).all() or (projected_values < 0).any():
                raise ValueError(f"{scenario_name} {year}: site-level LIL projection contains invalid/negative annual_energy_mwh")
            projected_lil_mwh = float(projected_values.sum())
            target_lil_mwh = industrial_energy * 1000.0
            if projections.empty and target_lil_mwh > 0:
                message = f"{scenario_name} {year}: LIL annual target is positive but no site-level projection rows exist"
                unsupported_global.append(message)
                blocked_scenario_years.append({"scenario": scenario_name, "forecast_year": year, "reason": message})
                continue
            if abs(projected_lil_mwh - target_lil_mwh) > 1.0:
                message = (f"{scenario_name} {year}: site-level LIL projection energy {projected_lil_mwh:.3f} MWh "
                           f"does not reconcile to annual target {target_lil_mwh:.3f} MWh")
                unsupported_global.append(message)
                blocked_scenario_years.append({"scenario": scenario_name, "forecast_year": year, "reason": message})
                continue
            lil_frame, unsupported_sites = build_lil_profile(site_history, projections, year,
                                                              interval_hours, rng_seed)
            if unsupported_sites:
                message = (f"{scenario_name} {year}: positive annual-energy LIL projection(s) have no full historical "
                           f"site-level half-hour profile: {sorted(set(unsupported_sites))}; this scenario-year is blocked")
                unsupported_global.append(message)
                blocked_scenario_years.append({"scenario": scenario_name, "forecast_year": year,
                                               "reason": message, "unsupported_site_ids": sorted(set(unsupported_sites))})
                continue
            if not lil_frame.empty:
                lil = lil_frame.groupby("interval_start_utc").underlying_demand_mw.sum().reindex(target_index)
                if lil.isna().any() or not np.isfinite(lil.to_numpy(dtype=float)).all():
                    raise ValueError(f"{scenario_name} {year}: generated site-level LIL profile does not cover the target UTC year")
            else:
                lil = pd.Series(0.0, index=target_index)
            # All twelve months and all historical zones must have scenario climate anomalies.
            try:
                climate_adjustment = _projected_climate_adjustment(
                    climate, scenario_name, year, target_index,
                    expected_zones=sorted(bundle.tables["weather_half_hourly"].zone_id.astype(str).unique()))
            except ValueError as exc:
                message = f"{scenario_name} {year}: {exc}"
                unsupported_global.append(message)
                blocked_scenario_years.append({"scenario": scenario_name, "forecast_year": year, "reason": message})
                continue
            # The most recent complete observed weather year is the base-year proxy.
            ledger = bundle.tables["demand_accounting_ledger_half_hourly"].copy()
            ledger["interval_start_utc"] = pd.to_datetime(ledger.interval_start_utc, utc=True, errors="coerce")
            base_year = max(weather_years)
            ledger = ledger[ledger.interval_start_utc.dt.year == base_year].sort_values("interval_start_utc")
            base_index = pd.date_range(f"{base_year}-01-01", f"{base_year + 1}-01-01",
                                       freq="30min", inclusive="left", tz="UTC")
            if ledger.interval_start_utc.duplicated().any() or not pd.DatetimeIndex(ledger.interval_start_utc).equals(base_index):
                raise ValueError(f"Accounting ledger year {base_year} is not a complete, unique UTC half-hour series")
            for field in ("grid_meter_import_mwh", "network_losses_mwh", "auxiliary_load_mwh"):
                ledger[field] = pd.to_numeric(ledger[field], errors="coerce")
            if not np.isfinite(ledger[["grid_meter_import_mwh", "network_losses_mwh", "auxiliary_load_mwh"]].to_numpy(dtype=float)).all():
                raise ValueError(f"Accounting ledger year {base_year} contains invalid loss/auxiliary values")
            denominator = float((ledger.grid_meter_import_mwh + ledger.network_losses_mwh).sum())
            if denominator <= 0 or ledger.empty:
                raise ValueError(f"Cannot derive positive base-year loss/auxiliary ratios from ledger year {base_year}")
            # Generator loss factor is a fraction of upstream sent energy, L/(meter+L).
            loss_fraction = float(ledger.network_losses_mwh.sum() / denominator)
            aux_fraction = float(ledger.auxiliary_load_mwh.sum() / denominator)
            # Cross every complete observed weather year, configured day shift and residual trace.
            # This preserves the documented structural-scenario x random-uncertainty distinction.
            shifts = tuple(int(v) for v in lt_cfg.get("reference_day_shifts", list(range(-3, 4))))
            residual_count = max(25, int(lt_cfg.get("residual_traces_per_weather_year", 25)))
            simulation_metrics = []
            # Keep compact non-LIL source arrays only. Reconstruct components for the
            # three selected quantile representatives after the simulation distribution
            # is known, avoiding hundreds of full component DataFrames in memory.
            simulation_non_lil: list[np.ndarray] = []
            simulation_metadata: list[dict[str, Any]] = []
            for source_year, source_weather in sorted(weather_years.items()):
                for day_shift in shifts:
                    der = _profiles_for_reference_year(der_cache[source_year], year, sc, day_shift)
                    future_weather = pd.DataFrame(index=target_index)
                    for field in ["temperature_c", "relative_humidity_pct", "solar_irradiance_w_m2", "wind_speed_m_s"]:
                        if field in source_weather.columns:
                            future_weather[field] = map_profile_to_target_year(source_weather[field], year, day_shift).to_numpy()
                    future_weather["temperature_c"] += climate_adjustment
                    weather_prediction = predict_half_hourly(model, future_weather, config)
                    for residual_id in range(residual_count):
                        rng = np.random.default_rng(rng_seed + source_year * 100_003 + (day_shift + 3) * 1009 +
                                                    residual_id + (0 if scenario_name == "LOW" else 100_000 if scenario_name == "CENTRAL" else 200_000) + year * 17)
                        residual = bootstrap_residual_trace(
                            model.residuals_mw, len(target_index), rng,
                            block_length=int(lt_cfg.get("residual_block_length_intervals", 336)))
                        sim_non_lil = scale_trace_to_annual_energy(
                            pd.Series(weather_prediction.to_numpy() + residual, index=target_index),
                            non_lil_gwh, interval_hours)
                        sim_comp = derive_operational_components(
                            sim_non_lil, lil_mw=lil,
                            pv_self_consumption_mw=der["pv_self_consumption_mw"],
                            battery_grid_charge_mw=der["battery_grid_charge_mw"],
                            battery_discharge_mw=der["battery_discharge_mw"],
                            embedded_generation_mw=der["small_embedded_generation_mw"],
                            distribution_loss_fraction=loss_fraction,
                            auxiliary_load_fraction=aux_fraction)
                        sim_trace = sim_comp.operational_demand_sent_out_proxy_mw
                        local_sim_index = sim_trace.index.tz_convert(calendar_timezone)
                        summer = local_sim_index.month.isin(tuple(lt_cfg["summer_months"]))
                        winter = local_sim_index.month.isin(tuple(lt_cfg["winter_months"]))
                        sim_id = f"{source_year}_d{day_shift:+d}_r{residual_id:02d}"
                        meta = {"simulation_id": sim_id, "reference_weather_year": source_year,
                                "day_shift": int(day_shift), "residual_trace_id": residual_id}
                        simulation_metrics.append({**meta,
                            "summer_max_mw": float(sim_trace[summer].max()),
                            "winter_max_mw": float(sim_trace[winter].max()),
                            "minimum_mw": float(sim_trace.min()),
                            "annual_energy_mwh": float((sim_trace * interval_hours).sum())})
                        simulation_non_lil.append(sim_non_lil.to_numpy(dtype=np.float64))
                        simulation_metadata.append(meta)
            sim_df = pd.DataFrame(simulation_metrics)
            simulation_count = len(sim_df)
            minimum_simulations = int(lt_cfg.get("minimum_simulations_per_scenario_year", 25))
            if simulation_count < minimum_simulations:
                raise ValueError(f"Only {simulation_count} simulations were created; at least {minimum_simulations} are required")
            simulation_counts[f"{scenario_name}:{year}"] = int(simulation_count)
            # AEMO exceedance convention: simulation P90 -> 10% POE, P50 -> 50%, P10 -> 90%.
            quantile_targets: dict[tuple[str, int], float] = {}
            for metric in ("summer_max_mw", "winter_max_mw", "minimum_mw"):
                for poe, percentile in ((10, 90), (50, 50), (90, 10)):
                    quantile_targets[(metric, poe)] = float(np.percentile(sim_df[metric], percentile))
            annual_energy_target = float(np.median(sim_df.annual_energy_mwh))
            for poe, percentile in ((10, 90), (50, 50), (90, 10)):
                sorted_indices = np.argsort(sim_df.summer_max_mw.to_numpy())
                selected_trace_idx = int(sorted_indices[np.argmin(np.abs(
                    sim_df.summer_max_mw.to_numpy()[sorted_indices] - quantile_targets[("summer_max_mw", poe)]))])
                selected_meta = simulation_metadata[selected_trace_idx]
                pass1_non_lil = pd.Series(simulation_non_lil[selected_trace_idx].astype(float), index=target_index,
                                          name="non_lil_underlying_mw")
                selected_der = _profiles_for_reference_year(
                    der_cache[int(selected_meta["reference_weather_year"])], year, sc,
                    int(selected_meta["day_shift"]))
                pass1_components = derive_operational_components(
                    pass1_non_lil, lil_mw=lil,
                    pv_self_consumption_mw=selected_der["pv_self_consumption_mw"],
                    battery_grid_charge_mw=selected_der["battery_grid_charge_mw"],
                    battery_discharge_mw=selected_der["battery_discharge_mw"],
                    embedded_generation_mw=selected_der["small_embedded_generation_mw"],
                    distribution_loss_fraction=loss_fraction,
                    auxiliary_load_fraction=aux_fraction)
                pass1_trace = pass1_components.operational_demand_sent_out_proxy_mw
                selected_simulation_id = selected_meta["simulation_id"]
                targets = ReconciliationTargets(
                    summer_max_mw=quantile_targets[("summer_max_mw", poe)],
                    winter_max_mw=quantile_targets[("winter_max_mw", poe)],
                    minimum_mw=quantile_targets[("minimum_mw", poe)],
                    energy_mwh=annual_energy_target,
                )
                a7 = reconcile_trace_a7(pass1_trace, targets, interval_hours=interval_hours,
                                        n_high_days=int(lt_cfg["a7_high_days_n"]),
                                        p_low_intervals=int(lt_cfg["a7_low_intervals_p"]),
                                        summer_months=tuple(lt_cfg["summer_months"]),
                                        winter_months=tuple(lt_cfg["winter_months"]),
                                        tolerance_mw=float(lt_cfg["reconciliation_tolerance_mw"]),
                                        tolerance_mwh=float(lt_cfg["reconciliation_tolerance_mwh"]),
                                        calendar_timezone=calendar_timezone)
                opt = reconcile_trace_optimised(
                    pass1_trace, targets, interval_hours=interval_hours,
                    n_high_days=int(lt_cfg["a7_high_days_n"]),
                    p_low_intervals=int(lt_cfg["a7_low_intervals_p"]),
                    summer_months=tuple(lt_cfg["summer_months"]),
                    winter_months=tuple(lt_cfg["winter_months"]),
                    lower_multiplier=float(lt_cfg.get("optimizer_lower_multiplier", 0.05)),
                    upper_multiplier=float(lt_cfg.get("optimizer_upper_multiplier", 5.0)),
                    max_iterations=int(lt_cfg.get("optimizer_max_iterations", 500)),
                    tolerance_mw=float(lt_cfg["reconciliation_tolerance_mw"]),
                    tolerance_mwh=float(lt_cfg["reconciliation_tolerance_mwh"]),
                    calendar_timezone=calendar_timezone)
                # Pass 3 is explicitly not run: no annual sector electrification targets exist.
                for component, values in pass1_components.items():
                    family = component.replace("_mw", "")
                    traces.append(pd.DataFrame({"interval_start_utc": target_index,
                                                "scenario": scenario_name, "forecast_year": year,
                                                "poe_level": poe, "simulation_id": selected_simulation_id,
                                                "pass": "PASS1", "component": family,
                                                "value_mw": values.to_numpy()}))
                traces.append(pd.DataFrame({"interval_start_utc": target_index, "scenario": scenario_name,
                                            "forecast_year": year, "poe_level": poe,
                                            "simulation_id": selected_simulation_id,
                                            "pass": "PASS2_A7", "component": "operational_demand_sent_out_proxy",
                                            "value_mw": a7.trace_mw.to_numpy()}))
                traces.append(pd.DataFrame({"interval_start_utc": target_index, "scenario": scenario_name,
                                            "forecast_year": year, "poe_level": poe,
                                            "simulation_id": selected_simulation_id,
                                            "pass": "PASS2_OPTIMISED", "component": "operational_demand_sent_out_proxy",
                                            "value_mw": opt.trace_mw.to_numpy()}))
                for metric in ("summer_max_mw", "winter_max_mw", "minimum_mw"):
                    summaries.append({"scenario": scenario_name, "forecast_year": year,
                                      "metric": metric, "poe_percent": poe,
                                      "simulation_percentile": percentile,
                                      "value": quantile_targets[(metric, poe)], "unit": "MW",
                                      "simulation_count": simulation_count,
                                      "target_boundary": "dataset sent-out proxy"})
                if poe == 50:
                    summaries.append({"scenario": scenario_name, "forecast_year": year,
                                      "metric": "annual_energy", "poe_percent": 50,
                                      "simulation_percentile": 50,
                                      "value": annual_energy_target, "unit": "MWh",
                                      "simulation_count": simulation_count,
                                      "target_boundary": "dataset sent-out proxy"})
                for method_result in (a7, opt):
                    audits.append({"scenario": scenario_name, "forecast_year": year,
                                   "poe_level": poe, "method": method_result.method,
                                   "status": method_result.status, "converged": method_result.converged,
                                   **method_result.audit})
                    if not method_result.converged:
                        reconciliation_failures.append({
                            "scenario": scenario_name, "forecast_year": year, "poe_level": poe,
                            "method": method_result.method, "status": method_result.status,
                            "residuals": method_result.audit.get("residuals"),
                            "reason": method_result.audit.get("reason", method_result.audit.get("solver_message")),
                        })
            for row in simulation_metrics:
                simulation_rows.append({"scenario": scenario_name, "forecast_year": year, **row})
    trace_frame = (pd.concat(traces, ignore_index=True) if traces else
                   pd.DataFrame(columns=["interval_start_utc", "scenario", "forecast_year", "poe_level",
                                         "simulation_id", "pass", "component", "value_mw"]))
    summary_frame = pd.DataFrame(summaries, columns=["scenario", "forecast_year", "metric", "poe_percent",
                                                    "simulation_percentile", "value", "unit", "simulation_count",
                                                    "target_boundary"])
    audit_frame = pd.DataFrame(audits)
    metadata = {
        "track": "AEMO-inspired long-term adaptation",
        "selected_model": model.selected_model,
        "model_validation": model.validation_metrics,
        "training_cutoff_utc": model.training_cutoff_utc,
        "reference_weather_years_available": sorted(weather_years),
        "base_year_simulation": base_year_simulation_metadata,
        "reference_day_shifts": list(lt_cfg.get("reference_day_shifts", list(range(-3, 4)))),
        "residual_traces_per_weather_year": max(25, int(lt_cfg.get("residual_traces_per_weather_year", 25))),
        "simulation_count_per_scenario_year": simulation_counts,
        "blocked_scenario_years": blocked_scenario_years,
        "reconciliation_failures": reconciliation_failures,
        "calendar_timezone": calendar_timezone,
        "scenario_semantics": "LOW/CENTRAL/HIGH are structural scenarios and are crossed with POE levels.",
        "poe_mapping": {"10%": "90th percentile", "50%": "50th percentile", "90%": "10th percentile"},
        "climate_adaptation": "equal-zone mean monthly temperature anomaly applied to remapped historical half-hourly weather; requires all 12 months and all six documented zones; not AEMO quantile matching",
        "lil_method": "site-level historical daily profiles shuffled and rescaled to annual site scenario energy where available",
        "pass2_targets": "median energy and median simulated seasonal extremes derived from scenario simulation distribution; no external future POE target table exists",
        "pass3_status": "not executed: separate residential/business electrification energy targets are absent; AEMO gas-profile allocation unsupported",
        "pv_profile_method": "historical PV self-consumption intervals scaled by aggregate installed-capacity ratio; does not treat PV exports as customer self-consumption",
        "embedded_generation_method": "generic regional embedded-generation MW profile repeated from the historical reference year because no future capacity path or technology split is supplied [ADAPT]",
        "residual_bootstrap": {"method": lt_cfg.get("residual_bootstrap_method", "moving_block_bootstrap"),
                               "block_length_intervals": int(lt_cfg.get("residual_block_length_intervals", 336))},
        "unsupported_components": sorted(set(unsupported_global)),
        "status_labels": (["BLOCKED_BY_MISSING_DATA"] if trace_frame.empty else
                          ["RECONCILIATION_FAILED", "FORECASTS_GENERATED"] if reconciliation_failures else
                          ["FORECASTS_GENERATED"] if not blocked_scenario_years else
                          ["PARTIAL_FORECASTS_GENERATED", "BLOCKED_BY_MISSING_DATA"]),
        "provenance": "[AEMO] Sections 5/6/A7 concepts; [DATA] verified generator tables/fields; [ADAPT] climate, residual, annual-energy and solver operationalisations.",
    }
    if output_dir is not None:
        dest = Path(output_dir)
        dest.mkdir(parents=True, exist_ok=True)
        trace_frame.to_csv(dest / "long_term_half_hourly_traces.csv.gz", index=False, compression="gzip")
        summary_frame.to_csv(dest / "long_term_poe_summaries.csv", index=False)
        audit_frame.to_json(dest / "long_term_reconciliation_audit.json", orient="records", indent=2)
        pd.DataFrame(simulation_rows).to_csv(dest / "long_term_simulation_metrics.csv", index=False)
        base_year_metrics.to_csv(dest / "long_term_base_year_simulation_metrics.csv", index=False)
        base_year_poe.to_csv(dest / "long_term_base_year_poe_summary.csv", index=False)
        if blocked_scenario_years:
            (dest / "long_term_blocked_scenario_years.json").write_text(
                __import__("json").dumps(blocked_scenario_years, indent=2, default=str), encoding="utf-8")
        if reconciliation_failures:
            (dest / "long_term_reconciliation_failures.json").write_text(
                __import__("json").dumps(reconciliation_failures, indent=2, default=str), encoding="utf-8")
        joblib.dump(model, dest / "long_term_half_hourly_model.joblib")
        (dest / "long_term_half_hourly_model_metadata.json").write_text(
            __import__("json").dumps({"selected_model": model.selected_model,
                                    "feature_names": model.feature_names,
                                    "training_cutoff_utc": model.training_cutoff_utc,
                                    "validation_metrics": model.validation_metrics,
                                    "reference_temperature_c": model.reference_temperature_c,
                                    "random_seed": rng_seed}, indent=2, default=str), encoding="utf-8")
        (dest / "long_term_run_metadata.json").write_text(__import__("json").dumps(metadata, indent=2, default=str), encoding="utf-8")
    return LongTermResult(trace_frame, summary_frame, audit_frame, sorted(set(unsupported_global)), metadata)
