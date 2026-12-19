from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .features import build_supervised_samples
from .short_term import _candidate_models, _fold_origins, _score, baseline_predictions, _utc_series
from .types import ForecastArtifact


def rolling_origin_backtest(operational_frame: pd.DataFrame, artifact: ForecastArtifact,
                            config: dict, max_origins_per_fold: int | None = None) -> dict[str, Any]:
    """Leakage-safe rolling-origin backtest, retraining within each historical fold.

    This intentionally does not reuse the production estimator, which was fit
    after the entire supplied history and would leak future observations into
    earlier backtest folds.
    """
    series = _utc_series(operational_frame, artifact.target.field)
    horizon = artifact.horizon
    cfg = config["short_term"]
    stride = int(cfg["sample_stride"])
    samples = build_supervised_samples(
        series, horizon, stride=stride, max_samples=int(cfg["max_train_samples"]),
        minimum_history=max(672, int(cfg["minimum_history_steps"])),
        local_timezone=str(config["data"].get("timezone", "UTC")),
        fixed_holidays_mm_dd=config.get("calendar", {}).get("fixed_holidays_mm_dd", []),
    )
    folds, holdout = _fold_origins(samples.origins, horizon, int(cfg["validation_folds"]),
                                   float(cfg["final_holdout_fraction"]))
    origin_to_row = {int(origin): i for i, origin in enumerate(samples.origins)}
    candidates = _candidate_models(int(cfg["random_seed"]), int(cfg["random_forest_estimators"]),
                                   int(cfg["random_forest_min_samples_leaf"]),
                                   float(cfg.get("ridge_alpha", 10.0)),
                                   list(cfg.get("model_candidates", ["ridge_direct_multioutput", "random_forest_direct_multioutput"])))
    if max_origins_per_fold is not None and int(max_origins_per_fold) < 1:
        raise ValueError("max_origins_per_fold must be positive")
    if artifact.model_name not in candidates:
        raise ValueError(f"Unknown model in artifact: {artifact.model_name}")
    model_name = artifact.model_name
    rows: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    values = series.to_numpy(dtype=float)
    timezone = str(config["data"].get("timezone", "UTC"))

    def append_predictions(fold_label: str, origins: np.ndarray, estimator, fit_idx: np.ndarray | None) -> None:
        for origin in origins:
            row_idx = origin_to_row[int(origin)]
            target_values = samples.y[row_idx]
            predictions = {model_name: np.asarray(estimator.predict(samples.X[row_idx].reshape(1, -1))).reshape(-1)}
            origin_time = series.index[int(origin)]
            baseline = baseline_predictions(series.iloc[:int(origin) + 1], origin_time, horizon, timezone)
            predictions.update(baseline)
            target_times = series.index[int(origin) + 1:int(origin) + horizon + 1]
            for name, predicted in predictions.items():
                rows.append(pd.DataFrame({
                    "forecast_origin_utc": origin_time.isoformat(),
                    "interval_start_utc": target_times,
                    "horizon_step": np.arange(1, horizon + 1),
                    "horizon_steps": horizon,
                    "target_name": artifact.target.name,
                    "target_unit": artifact.target.unit,
                    "actual_mw": target_values,
                    "yhat_mw": predicted,
                    "model_name": name,
                    "fold_id": fold_label,
                    "training_cutoff_utc": (series.index[int(samples.origins[fit_idx].max() + horizon)].isoformat()
                                             if fit_idx is not None and len(fit_idx) else ""),
                    "feature_set_id": "calendar_plus_load_history_v1" if name == model_name else "baseline",
                }))

    for fold_id, (train_origins, valid_origins) in enumerate(folds, start=1):
        train_idx = np.asarray([origin_to_row[int(o)] for o in train_origins], dtype=int)
        estimator = candidates[model_name]
        estimator.fit(samples.X[train_idx], samples.y[train_idx])
        valid = valid_origins if max_origins_per_fold is None else valid_origins[-int(max_origins_per_fold):]
        append_predictions(str(fold_id), valid, estimator, train_idx)
    # The final chronological holdout is scored once after model selection, with a model
    # trained only on origins whose complete target window ends before the holdout starts.
    dev_train_origins = samples.origins[samples.origins + horizon < int(holdout[0])]
    dev_train_idx = np.asarray([origin_to_row[int(o)] for o in dev_train_origins], dtype=int)
    final_model = candidates[model_name]
    final_model.fit(samples.X[dev_train_idx], samples.y[dev_train_idx])
    final_holdout = holdout if max_origins_per_fold is None else holdout[-int(max_origins_per_fold):]
    append_predictions("final_holdout", final_holdout, final_model, dev_train_idx)

    predictions = pd.concat(rows, ignore_index=True)
    for (fold_id, name), group in predictions.groupby(["fold_id", "model_name"], sort=True):
        first_origin = pd.Timestamp(group.forecast_origin_utc.min())
        training_end = int(np.flatnonzero(series.index <= first_origin)[-1])
        metrics = _score(group.actual_mw.to_numpy(), group.yhat_mw.to_numpy(), values[:training_end + 1])
        err = group.yhat_mw.to_numpy() - group.actual_mw.to_numpy()
        lead = group.horizon_step.to_numpy()
        metric_rows.append({"fold_id": fold_id, "model": name, **metrics,
                            "mae_1_6h_mw": float(np.mean(np.abs(err[lead <= 12]))),
                            "mae_6_24h_mw": float(np.mean(np.abs(err[(lead > 12) & (lead <= 48)]))),
                            "mae_24_48h_mw": float(np.mean(np.abs(err[lead > 48]))) if np.any(lead > 48) else float("nan")})
    return {"predictions": predictions, "metrics": pd.DataFrame(metric_rows),
            "fold_count": len(folds), "final_holdout_origins": len(final_holdout),
            "purge_rule": f"training origin + {horizon} < validation first origin"}
