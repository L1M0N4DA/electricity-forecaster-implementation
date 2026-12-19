from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

PAST_LAGS = (1, 2, 3, 6, 12, 24, 48, 49, 96, 144, 336, 672)
ROLLING_WINDOWS = (6, 12, 48, 336)


@dataclass
class SupervisedDataset:
    X: np.ndarray
    y: np.ndarray
    origins: np.ndarray
    feature_names: list[str]
    horizon: int
    target_timestamps: list[pd.DatetimeIndex]


def _calendar_features(index: pd.DatetimeIndex,
                       fixed_holidays_mm_dd: tuple[str, ...] | list[str] = ()) -> tuple[np.ndarray, list[str]]:
    """Calendar is known at forecast issue time; no realized future covariates are used."""
    half_hour = index.hour.to_numpy() * 2 + (index.minute.to_numpy() >= 30).astype(int)
    dow = index.dayofweek.to_numpy()
    month = index.month.to_numpy()
    doy = index.dayofyear.to_numpy()
    values = np.column_stack([
        np.sin(2 * np.pi * half_hour / 48.0), np.cos(2 * np.pi * half_hour / 48.0),
        np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0),
        (dow >= 5).astype(float),
        np.isin(index.strftime("%m-%d").to_numpy(), np.asarray(fixed_holidays_mm_dd, dtype=str)).astype(float),
        np.sin(2 * np.pi * month / 12.0), np.cos(2 * np.pi * month / 12.0),
        np.sin(2 * np.pi * doy / np.where(index.is_leap_year, 366.0, 365.0)),
        np.cos(2 * np.pi * doy / np.where(index.is_leap_year, 366.0, 365.0)),
    ])
    names = ["hh_sin", "hh_cos", "dow_sin", "dow_cos", "is_weekend", "is_fixed_holiday",
             "month_sin", "month_cos", "doy_sin", "doy_cos"]
    return values.astype(np.float32), names


def build_origin_features(values: np.ndarray, timestamps: pd.DatetimeIndex,
                          origin_index: int, horizon: int,
                          lags: tuple[int, ...] = PAST_LAGS,
                          rolling_windows: tuple[int, ...] = ROLLING_WINDOWS,
                          local_timezone: str = "UTC",
                          fixed_holidays_mm_dd: tuple[str, ...] | list[str] = ()) -> tuple[np.ndarray, list[str]]:
    """Create a direct multi-horizon input using data <= origin and future calendar only."""
    y = np.asarray(values, dtype=float)
    if origin_index < 0 or origin_index >= len(y):
        raise IndexError("origin_index is outside the observed series")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if len(timestamps) < len(y):
        raise ValueError("timestamps must include every observed value")
    if origin_index + horizon >= len(timestamps):
        raise ValueError("timestamps do not contain the complete future calendar horizon")
    if timestamps.tz is None or not timestamps.is_monotonic_increasing or timestamps.has_duplicates:
        raise ValueError("timestamps must be timezone-aware, unique and strictly ordered")
    if len(timestamps) > 1 and np.any(np.diff(timestamps.asi8) <= 0):
        raise ValueError("timestamps must be strictly increasing")
    if any(origin_index - lag + 1 < 0 for lag in lags):
        raise ValueError("Insufficient history for requested lag features")
    features: list[float] = []
    names: list[str] = []
    for lag in lags:
        features.append(float(y[origin_index - lag + 1]))
        names.append(f"load_lag_{lag}")
    for window in rolling_windows:
        start = origin_index - window + 1
        if start < 0:
            raise ValueError(f"Insufficient history for {window}-step rolling feature")
        chunk = y[start:origin_index + 1]
        features.extend([float(np.mean(chunk)), float(np.std(chunk)), float(np.min(chunk)), float(np.max(chunk))])
        names.extend([f"load_roll_{window}_mean", f"load_roll_{window}_std",
                      f"load_roll_{window}_min", f"load_roll_{window}_max"])
    future_index = pd.DatetimeIndex(timestamps[origin_index + 1:origin_index + horizon + 1])
    if future_index.tz is None:
        raise ValueError("Future timestamps must be timezone-aware")
    local_index = future_index.tz_convert(local_timezone)
    calendar, calendar_names = _calendar_features(local_index, fixed_holidays_mm_dd)
    # Flatten in lead-major order so every lead has its own known calendar descriptor.
    features.extend(calendar.reshape(-1).astype(float).tolist())
    for lead in range(1, horizon + 1):
        names.extend([f"lead_{lead}_{name}" for name in calendar_names])
    return np.asarray(features, dtype=np.float32), names


def build_supervised_samples(series: pd.Series, horizon: int, stride: int = 24,
                             max_samples: int | None = 5000,
                             minimum_history: int = 672,
                             local_timezone: str = "UTC",
                             fixed_holidays_mm_dd: tuple[str, ...] | list[str] = ()) -> SupervisedDataset:
    if horizon not in (48, 96):
        raise ValueError("Only 48- and 96-step direct models are supported")
    if stride < 1:
        raise ValueError("stride must be positive")
    s = series.copy()
    if not isinstance(s.index, pd.DatetimeIndex):
        raise TypeError("series index must be a DatetimeIndex")
    if s.index.tz is None:
        raise ValueError("series index must be timezone-aware UTC")
    s = s.sort_index()
    if s.index.has_duplicates:
        raise ValueError("series index contains duplicate timestamps")
    if not s.index.is_monotonic_increasing:
        raise ValueError("series index must be ordered")
    if len(s) > 1:
        minutes = np.diff(s.index.asi8) / 60_000_000_000
        if np.any(minutes != 30):
            raise ValueError("series must have a complete 30-minute UTC cadence")
    if s.index.tz_convert("UTC").equals(s.index) is False:
        s.index = s.index.tz_convert("UTC")
    values = s.to_numpy(dtype=float)
    timestamps = pd.DatetimeIndex(s.index)
    candidate_origins = np.arange(minimum_history - 1, len(values) - horizon, stride, dtype=int)
    candidate_origins = candidate_origins[np.isfinite(values[candidate_origins])]
    valid = []
    for idx in candidate_origins:
        if np.all(np.isfinite(values[idx - minimum_history + 1:idx + 1])) and np.all(np.isfinite(values[idx + 1:idx + horizon + 1])):
            valid.append(int(idx))
    if max_samples and len(valid) > max_samples:
        # Preserve the latest information and spread samples evenly through the history.
        positions = np.linspace(0, len(valid) - 1, max_samples, dtype=int)
        valid = [valid[i] for i in np.unique(positions)]
    if not valid:
        raise ValueError("Not enough contiguous observations to build supervised samples")
    X_rows, y_rows, target_times = [], [], []
    feature_names: list[str] | None = None
    for idx in valid:
        row, names = build_origin_features(values, timestamps, idx, horizon,
                                           local_timezone=local_timezone,
                                           fixed_holidays_mm_dd=fixed_holidays_mm_dd)
        if feature_names is None:
            feature_names = names
        X_rows.append(row)
        y_rows.append(values[idx + 1:idx + horizon + 1])
        target_times.append(timestamps[idx + 1:idx + horizon + 1])
    return SupervisedDataset(np.vstack(X_rows), np.vstack(y_rows), np.asarray(valid, dtype=int),
                             feature_names or [], horizon, target_times)


def feature_availability_registry(target_field: str = "operational_demand_sent_out_mw") -> pd.DataFrame:
    """Machine-readable point-in-time contract for both forecasting tracks."""
    rows: list[dict[str, Any]] = []
    for lag in PAST_LAGS:
        rows.append({"feature": f"load_lag_{lag}", "source_table": "operational_demand_half_hourly",
                     "source_field": target_field, "logical_type": "float", "unit": "MW",
                     "role": "predictor", "availability": "PAST", "point_in_time_rule": f"interval <= origin; lag={lag}",
                     "transformation": "lag", "target_boundary_relation": "same target series, historical only", "enabled_by_default": True})
    for window in ROLLING_WINDOWS:
        for stat in ("mean", "std", "min", "max"):
            rows.append({"feature": f"load_roll_{window}_{stat}", "source_table": "operational_demand_half_hourly",
                         "source_field": target_field, "logical_type": "float", "unit": "MW",
                         "role": "predictor", "availability": "PAST", "point_in_time_rule": f"trailing {window} intervals ending at origin",
                         "transformation": "shifted rolling statistic", "target_boundary_relation": "same target series, historical only", "enabled_by_default": True})
    for name in ["hh_sin", "hh_cos", "dow_sin", "dow_cos", "is_weekend", "is_fixed_holiday",
                 "month_sin", "month_cos", "doy_sin", "doy_cos"]:
        rows.append({"feature": name, "source_table": "forecast_timestamp", "source_field": name,
                     "logical_type": "float", "unit": "dimensionless", "role": "predictor", "availability": "KNOWN",
                     "point_in_time_rule": "calendar timestamp is known at issue time", "transformation": "cyclic calendar encoding",
                     "target_boundary_relation": "independent of target", "enabled_by_default": True})
    weather_fields = {
        "temperature_c": "°C", "temperature_squared": "°C²",
        "temperature_lag_1": "°C", "temperature_lag_6": "°C",
        "temperature_roll_6": "°C", "heating_degrees": "°C", "cooling_degrees": "°C",
        "relative_humidity_pct": "%", "solar_irradiance_w_m2": "W/m²", "wind_speed_m_s": "m/s",
    }
    for name, unit in weather_fields.items():
        source_field = "temperature_c" if name in {"temperature_squared", "temperature_lag_1", "temperature_lag_6", "temperature_roll_6"} else name
        rows.append({"feature": name, "source_table": "weather_half_hourly",
                     "source_field": source_field, "logical_type": "float", "unit": unit,
                     "role": "predictor", "availability": "SCENARIO",
                     "point_in_time_rule": "historical weather for Track A fitting; calendar-mapped reference weather plus monthly climate anomaly for Track A simulation; never a Track B realised-future feature",
                     "transformation": "temperature/calendar/weather transformation",
                     "target_boundary_relation": "external weather covariate; not target-derived",
                     "enabled_by_default": False, "track": "A_LONG_TERM"})
    frame = pd.DataFrame(rows)
    if "track" not in frame.columns:
        frame["track"] = "B_SHORT_TERM"
    else:
        frame["track"] = frame["track"].fillna("B_SHORT_TERM")
    return frame
