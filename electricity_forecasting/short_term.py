from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .accounting import get_target_definition
from .features import build_origin_features, build_supervised_samples
from .types import ForecastArtifact, ForecastFrame


def _utc_series(frame: pd.DataFrame, target: str) -> pd.Series:
    required = {"interval_start_utc", target}
    if required - set(frame.columns):
        raise ValueError(f"Operational table missing columns: {sorted(required - set(frame.columns))}")
    stamps = pd.to_datetime(frame.interval_start_utc, utc=True, errors="coerce")
    if stamps.isna().any():
        raise ValueError("Operational target has invalid UTC timestamps")
    if frame[target].isna().any():
        raise ValueError(f"Operational target {target} contains missing observations; no silent interpolation is applied")
    series = pd.Series(pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float), index=pd.DatetimeIndex(stamps), name=target).sort_index()
    if series.index.has_duplicates:
        raise ValueError("Operational target has duplicate interval_start_utc values")
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("Operational target contains non-finite / non-numeric observations")
    if len(series) > 1:
        gap = np.diff(series.index.asi8) / 60_000_000_000
        if np.any(gap != 30):
            raise ValueError("Operational target must have a complete 30-minute UTC cadence")
    return series


def _candidate_models(seed: int, n_estimators: int, min_samples_leaf: int,
                      ridge_alpha: float = 10.0,
                      requested: list[str] | None = None) -> dict[str, Any]:
    candidates = {
        "ridge_direct_multioutput": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=ridge_alpha))]),
        "random_forest_direct_multioutput": RandomForestRegressor(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
            max_features=0.8, n_jobs=-1, random_state=seed,
        ),
    }
    selected = requested or list(candidates)
    unknown = sorted(set(selected) - set(candidates))
    if unknown:
        raise ValueError(f"Unsupported short-term model candidate(s): {unknown}")
    if not selected:
        raise ValueError("At least one short-term model candidate must be configured")
    return {name: candidates[name] for name in selected}


def _calendar_profile(history: pd.Series, target_times: pd.DatetimeIndex, timezone: str = "UTC") -> np.ndarray:
    local_history = history.index.tz_convert(timezone)
    local_targets = target_times.tz_convert(timezone)
    slots = local_history.dayofweek.to_numpy() * 48 + local_history.hour.to_numpy() * 2 + (local_history.minute.to_numpy() >= 30).astype(int)
    profile = pd.Series(history.to_numpy(), index=slots).groupby(level=0).median()
    target_slots = local_targets.dayofweek.to_numpy() * 48 + local_targets.hour.to_numpy() * 2 + (local_targets.minute.to_numpy() >= 30).astype(int)
    global_median = float(history.median())
    return np.asarray([float(profile.get(int(slot), global_median)) for slot in target_slots], dtype=float)


def baseline_predictions(history: pd.Series, origin_utc: str | pd.Timestamp, horizon: int,
                         timezone: str = "UTC") -> dict[str, np.ndarray]:
    if horizon not in (48, 96):
        raise ValueError("Only 48 or 96 are supported")
    origin = pd.Timestamp(origin_utc)
    if origin.tzinfo is None:
        raise ValueError("origin_utc must be timezone-aware")
    origin = origin.tz_convert("UTC")
    if origin not in history.index:
        raise ValueError("Forecast origin must exactly match an observed interval")
    pos = int(history.index.get_loc(origin))
    values = history.to_numpy(dtype=float)
    if pos < 336:
        raise ValueError("At least seven days of observed history are required for seasonal baselines")
    target_times = pd.date_range(origin + pd.Timedelta(minutes=30), periods=horizon, freq="30min", tz="UTC")
    previous_day = np.asarray([values[pos - 47 + (j % 48)] for j in range(horizon)], dtype=float)
    previous_week = np.asarray([values[pos - 335 + (j % 336)] for j in range(horizon)], dtype=float)
    return {
        "persistence": np.full(horizon, values[pos], dtype=float),
        "seasonal_naive_day": previous_day,
        "seasonal_naive_week": previous_week,
        "calendar_profile_median": _calendar_profile(history.iloc[:pos + 1], target_times, timezone),
    }


def forecast_short_term(model: ForecastArtifact, history_frame: pd.DataFrame | pd.Series,
                         origin_utc: str | pd.Timestamp, horizon: int) -> ForecastFrame:
    if horizon not in (48, 96) or horizon != model.horizon:
        raise ValueError(f"Model is configured for H={model.horizon}; requested H={horizon}")
    if isinstance(history_frame, pd.Series):
        history = history_frame.copy()
        history.index = pd.DatetimeIndex(pd.to_datetime(history.index, utc=True, errors="coerce"))
        if history.index.isna().any():
            raise ValueError("Series history contains invalid timestamps")
        history = pd.to_numeric(history, errors="coerce").astype(float).sort_index()
        if history.index.has_duplicates or not np.isfinite(history.to_numpy(dtype=float)).all():
            raise ValueError("Series history must have unique timestamps and finite numeric values")
        if len(history) > 1 and np.any(np.diff(history.index.asi8) / 60_000_000_000 != 30):
            raise ValueError("Series history must use a complete 30-minute UTC cadence")
    else:
        history = _utc_series(history_frame, model.target.field)
    history = history.sort_index()
    origin = pd.Timestamp(origin_utc)
    if origin.tzinfo is None:
        raise ValueError("origin_utc must be timezone-aware")
    origin = origin.tz_convert("UTC")
    if origin not in history.index:
        raise ValueError("Forecast origin is not present in the observed series")
    training_cutoff = pd.Timestamp(model.training_cutoff_utc)
    if training_cutoff.tzinfo is None:
        raise ValueError("Stored model training cutoff must be timezone-aware UTC")
    if origin < training_cutoff.tz_convert("UTC"):
        raise ValueError("Origin predates model training cutoff; retrain a point-in-time model for historical replay")
    history = history.loc[:origin]
    if len(history) < 672:
        raise ValueError("At least 672 observations are required for the configured lag set")
    # Forecast timestamps are known at issue time; actual future weather / target is never joined.
    future = pd.date_range(origin + pd.Timedelta(minutes=30), periods=horizon, freq="30min", tz="UTC")
    extended_index = history.index.append(future)
    features, names = build_origin_features(history.to_numpy(), extended_index[:len(history) + horizon],
                                             len(history) - 1, horizon,
                                             local_timezone=str(model.config["data"].get("timezone", "UTC")),
                                             fixed_holidays_mm_dd=model.config.get("calendar", {}).get("fixed_holidays_mm_dd", []))
    if names != model.feature_names:
        raise ValueError("Inference feature schema differs from the persisted training schema")
    prediction = np.asarray(model.estimator.predict(features.reshape(1, -1))).reshape(-1)
    if prediction.size != horizon or not np.isfinite(prediction).all():
        raise RuntimeError(f"Model returned {prediction.size} predictions; expected {horizon} finite values")
    out = pd.DataFrame({
        "forecast_origin_utc": origin.isoformat(),
        "interval_start_utc": future,
        "horizon_step": np.arange(1, horizon + 1),
        "horizon_steps": horizon,
        "target_name": model.target.name,
        "target_unit": model.target.unit,
        "yhat_mw": prediction,
        "model_name": model.model_name,
        "model_version": "0.1.0",
    })
    if len(out) != horizon or out.interval_start_utc.duplicated().any():
        raise AssertionError("Forecast output contract violated")
    return ForecastFrame(out, origin.isoformat(), horizon, model.target.name, model.target.unit, model.model_name)


def _score(actual: np.ndarray, predicted: np.ndarray, training: np.ndarray, seasonal_period: int = 48) -> dict[str, float]:
    err = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denominator = float(np.sum(np.abs(actual)))
    wape = float(np.sum(np.abs(err)) / denominator) if denominator > 0 else float("nan")
    scale = float(np.mean(np.abs(training[seasonal_period:] - training[:-seasonal_period]))) if len(training) > seasonal_period else float("nan")
    mase = float(mae / scale) if scale > 0 else float("nan")
    return {"mae_mw": mae, "rmse_mw": rmse, "bias_mw": float(np.mean(err)), "wape": wape, "mase": mase}


def _lead_metrics(actual: np.ndarray, predicted: np.ndarray, horizon: int) -> list[dict[str, float | int | str]]:
    rows = []
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    for lead in range(horizon):
        err = predicted[:, lead] - actual[:, lead]
        rows.append({"lead_step": lead + 1, "mae_mw": float(np.mean(np.abs(err))),
                     "rmse_mw": float(np.sqrt(np.mean(err ** 2))), "bias_mw": float(np.mean(err))})
    return rows


def _fold_origins(origins: np.ndarray, horizon: int, fold_count: int,
                  holdout_fraction: float) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    if len(origins) < 20:
        raise ValueError("Too few forecast origins for leakage-safe rolling validation")
    holdout_start_pos = max(1, int(len(origins) * (1.0 - holdout_fraction)))
    development = origins[:holdout_start_pos]
    holdout = origins[holdout_start_pos:]
    if len(holdout) == 0:
        raise ValueError("Final holdout is empty")
    # Each fold validates on the next contiguous block; all training label windows end before it.
    initial = max(5, int(len(development) * 0.35))
    remaining = development[initial:]
    blocks = [b for b in np.array_split(remaining, min(fold_count, max(1, len(remaining) // 3))) if len(b)]
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for block in blocks:
        start = int(block[0])
        train = development[development + horizon < start]
        if len(train) >= 5:
            folds.append((train, block))
    if not folds:
        raise ValueError("Unable to create purged rolling-origin folds; provide more observations")
    return folds, holdout


def _select_model_name(samples, series, models, config) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    cfg = config["short_term"]
    folds, holdout = _fold_origins(samples.origins, samples.horizon,
                                   int(cfg["validation_folds"]), float(cfg["final_holdout_fraction"]))
    origin_to_row = {int(origin): i for i, origin in enumerate(samples.origins)}
    fold_rows: list[dict[str, Any]] = []
    candidate_errors: dict[str, list[float]] = {name: [] for name in models}
    for fold_id, (train_origins, valid_origins) in enumerate(folds, start=1):
        train_idx = np.asarray([origin_to_row[int(o)] for o in train_origins])
        valid_idx = np.asarray([origin_to_row[int(o)] for o in valid_origins])
        for model_name, estimator in models.items():
            fitted = estimator
            fitted.fit(samples.X[train_idx], samples.y[train_idx])
            pred = np.asarray(fitted.predict(samples.X[valid_idx]))
            metrics = _score(samples.y[valid_idx].ravel(), pred.ravel(),
                             series.iloc[:int(valid_origins[0]) + 1].to_numpy(dtype=float))
            candidate_errors[model_name].append(metrics["mae_mw"])
            fold_rows.append({"fold_id": fold_id, "model": model_name, "train_samples": len(train_idx),
                              "validation_samples": len(valid_idx), **metrics})
        # Baselines are scored at each validation origin with only observations available at that origin.
        baseline_actual, baseline_pred = {name: [] for name in (
            "persistence", "seasonal_naive_day", "seasonal_naive_week", "calendar_profile_median")}, {}
        for origin in valid_origins:
            row_idx = origin_to_row[int(origin)]
            origin_time = series.index[int(origin)]
            preds = baseline_predictions(series.iloc[:int(origin) + 1], origin_time, samples.horizon,
                                         str(config["data"].get("timezone", "UTC")))
            actual = samples.y[row_idx]
            for name, value in preds.items():
                baseline_actual[name].append(actual)
                baseline_pred.setdefault(name, []).append(value)
        for name in baseline_actual:
            b_metrics = _score(np.asarray(baseline_actual[name]).ravel(),
                               np.asarray(baseline_pred[name]).ravel(),
                               series.iloc[:int(valid_origins[0]) + 1].to_numpy(dtype=float))
            fold_rows.append({"fold_id": fold_id, "model": name, "train_samples": 0,
                              "validation_samples": len(valid_origins), **b_metrics})
    fold_metrics = pd.DataFrame(fold_rows)
    selection = pd.DataFrame([{"model": name, "mean_validation_mae_mw": float(np.mean(vals)),
                               "std_validation_mae_mw": float(np.std(vals))}
                              for name, vals in candidate_errors.items()])
    winner = str(selection.sort_values(["mean_validation_mae_mw", "std_validation_mae_mw"]).iloc[0].model)
    return winner, fold_metrics, selection


def train_short_term(operational_frame: pd.DataFrame, horizon: int, config: dict,
                     artifact_dir: str | Path | None = None) -> tuple[ForecastArtifact, dict[str, Any]]:
    target_field = config["data"].get("target", "operational_demand_sent_out_mw")
    target = get_target_definition(target_field)
    series = _utc_series(operational_frame, target_field)
    cfg = config["short_term"]
    samples = build_supervised_samples(series, horizon, stride=int(cfg["sample_stride"]),
                                       max_samples=int(cfg["max_train_samples"]),
                                       minimum_history=max(672, int(cfg["minimum_history_steps"])),
                                       local_timezone=str(config["data"].get("timezone", "UTC")),
                                       fixed_holidays_mm_dd=config.get("calendar", {}).get("fixed_holidays_mm_dd", []))
    models = _candidate_models(int(cfg["random_seed"]), int(cfg["random_forest_estimators"]),
                               int(cfg["random_forest_min_samples_leaf"]),
                               float(cfg.get("ridge_alpha", 10.0)),
                               list(cfg.get("model_candidates", ["ridge_direct_multioutput", "random_forest_direct_multioutput"])))
    winner, fold_metrics, selection = _select_model_name(samples, series, models, config)
    folds, holdout = _fold_origins(samples.origins, samples.horizon,
                                   int(cfg["validation_folds"]), float(cfg["final_holdout_fraction"]))
    origin_to_row = {int(origin): i for i, origin in enumerate(samples.origins)}
    holdout_idx = np.asarray([origin_to_row[int(o)] for o in holdout])
    final_model = models[winner]
    final_training_origins = samples.origins[samples.origins + horizon < int(holdout[0])]
    final_training_idx = np.asarray([origin_to_row[int(o)] for o in final_training_origins])
    final_model.fit(samples.X[final_training_idx], samples.y[final_training_idx])
    holdout_pred = np.asarray(final_model.predict(samples.X[holdout_idx]))
    holdout_actual = samples.y[holdout_idx]
    holdout_metrics = _score(holdout_actual.ravel(), holdout_pred.ravel(), series.iloc[:int(holdout[0]) + 1].to_numpy(dtype=float))
    holdout_baselines_actual, holdout_baselines_pred = {}, {}
    for origin in holdout:
        row_idx = origin_to_row[int(origin)]
        origin_time = series.index[int(origin)]
        baseline = baseline_predictions(series.iloc[:int(origin) + 1], origin_time, horizon,
                                        str(config["data"].get("timezone", "UTC")))
        for name, values in baseline.items():
            holdout_baselines_actual.setdefault(name, []).append(samples.y[row_idx])
            holdout_baselines_pred.setdefault(name, []).append(values)
    holdout_baseline_metrics = {name: _score(np.asarray(holdout_baselines_actual[name]).ravel(),
                                             np.asarray(holdout_baselines_pred[name]).ravel(),
                                             series.iloc[:int(holdout[0]) + 1].to_numpy(dtype=float))
                                for name in holdout_baselines_actual}
    lead_metrics = pd.DataFrame(_lead_metrics(holdout_actual, holdout_pred, horizon))
    peak_threshold = float(np.quantile(holdout_actual, 0.90))
    peak_mask = holdout_actual >= peak_threshold
    holdout_metrics["peak_mae_mw"] = float(np.mean(np.abs(holdout_pred[peak_mask] - holdout_actual[peak_mask]))) if peak_mask.any() else float("nan")
    # Refit selected model using every supervised sample whose full label window is observed.
    production_model = models[winner]
    production_model.fit(samples.X, samples.y)
    artifact = ForecastArtifact(
        horizon=horizon, target=target, model_name=winner, estimator=production_model,
        feature_names=samples.feature_names, training_cutoff_utc=series.index[-1].isoformat(),
        config=config, metadata={"selection_metric": "mean rolling-origin validation MAE (MW)",
                                 "final_holdout_metrics": holdout_metrics,
                                 "sample_count": int(len(samples.origins)),
                                 "sample_stride_intervals": int(cfg["sample_stride"]),
                                 "validation_folds": int(len(folds)),
                                 "purge_rule": f"training origin + {horizon} < validation first origin"},
    )
    result = {"selection": selection, "fold_metrics": fold_metrics, "holdout_metrics": holdout_metrics,
              "holdout_baseline_metrics": holdout_baseline_metrics,
              "lead_metrics": lead_metrics, "holdout_predictions": pd.concat([
                  pd.DataFrame({
                      "forecast_origin_utc": series.index[int(origin)].isoformat(),
                      "interval_start_utc": samples.target_timestamps[origin_to_row[int(origin)]],
                      "horizon_step": np.arange(1, horizon + 1),
                      "actual_mw": holdout_actual[i],
                      "predicted_mw": holdout_pred[i],
                  }) for i, origin in enumerate(holdout)
              ], ignore_index=True)}
    if artifact_dir is not None:
        destination = Path(artifact_dir) / f"short_term_h{horizon}"
        destination.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, destination / "model.joblib")
        (destination / "model_metadata.json").write_text(json.dumps({
            "horizon": horizon, "target": target.__dict__, "model_name": winner,
            "feature_names": samples.feature_names, "training_cutoff_utc": artifact.training_cutoff_utc,
            "metadata": artifact.metadata, "config": config,
        }, indent=2, default=str), encoding="utf-8")
        selection.to_csv(destination / "model_selection.csv", index=False)
        fold_metrics.to_csv(destination / "rolling_validation_metrics.csv", index=False)
        lead_metrics.to_csv(destination / "final_holdout_lead_metrics.csv", index=False)
        result["holdout_predictions"].to_csv(destination / "final_holdout_predictions.csv", index=False)
        result["artifact_path"] = str(destination)
    return artifact, result


def load_model(path: str | Path) -> ForecastArtifact:
    model_path = Path(path)
    if model_path.is_dir():
        model_path = model_path / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    artifact = joblib.load(model_path)
    if not isinstance(artifact, ForecastArtifact):
        raise TypeError("Stored model artifact has an unexpected type")
    return artifact
