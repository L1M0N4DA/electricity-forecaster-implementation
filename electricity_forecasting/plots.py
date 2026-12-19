from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig: plt.Figure, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_holdout_forecast(predictions: pd.DataFrame, path: str | Path, title: str) -> None:
    frame = predictions.copy()
    if "yhat_mw" not in frame.columns and "predicted_mw" in frame.columns:
        frame = frame.rename(columns={"predicted_mw": "yhat_mw"})
    required = {"interval_start_utc", "actual_mw", "yhat_mw"}
    if required - set(frame.columns) or frame.empty:
        return
    frame["interval_start_utc"] = pd.to_datetime(frame.interval_start_utc, utc=True)
    frame = frame.sort_values("interval_start_utc")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(frame.interval_start_utc, frame.actual_mw, label="Actual", linewidth=1.0)
    ax.plot(frame.interval_start_utc, frame.yhat_mw, label="Forecast", linewidth=1.0)
    ax.set(title=title, xlabel="Interval start (UTC)", ylabel="Demand (MW)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    _save(fig, path)


def plot_lead_metrics(metrics: pd.DataFrame, path: str | Path, title: str) -> None:
    if metrics.empty or not {"lead_step", "mae_mw"}.issubset(metrics.columns):
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(metrics.lead_step, metrics.mae_mw, linewidth=1.2)
    ax.set(title=title, xlabel="Forecast lead (half-hour steps)", ylabel="MAE (MW)")
    ax.grid(True, alpha=0.25)
    _save(fig, path)


def plot_backtest_metrics(metrics: pd.DataFrame, path: str | Path, title: str) -> None:
    if metrics.empty or not {"model", "mae_mw"}.issubset(metrics.columns):
        return
    summary = metrics.groupby("model", as_index=False).mae_mw.mean().sort_values("mae_mw")
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(summary))))
    ax.barh(summary.model, summary.mae_mw)
    ax.set(title=title, xlabel="Mean absolute error (MW)", ylabel="Model / baseline")
    ax.grid(True, axis="x", alpha=0.25)
    _save(fig, path)


def plot_long_term_poe(summaries: pd.DataFrame, path: str | Path) -> None:
    required = {"scenario", "forecast_year", "metric", "poe_percent", "value", "unit"}
    if summaries.empty or required - set(summaries.columns):
        return
    metrics = [m for m in ("summer_max_mw", "winter_max_mw", "minimum_mw", "annual_energy")
               if m in set(summaries.metric)]
    for metric in metrics:
        subset = summaries[summaries.metric == metric]
        if subset.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for (scenario, poe), group in subset.groupby(["scenario", "poe_percent"]):
            ordered = group.sort_values("forecast_year")
            ax.plot(ordered.forecast_year, ordered.value, label=f"{scenario} / {poe}% POE")
        unit = str(subset.unit.iloc[0])
        ax.set(title=f"Long-term {metric.replace('_', ' ')} by structural scenario and POE",
               xlabel="Forecast year (calendar basis)", ylabel=f"{metric.replace('_', ' ').title()} ({unit})")
        ax.legend(ncol=3, fontsize=8)
        ax.grid(True, alpha=0.25)
        _save(fig, Path(path).with_name(f"{Path(path).stem}_{metric}.png"))


def plot_historical_profiles(operational: pd.DataFrame, output_dir: str | Path,
                            target_field: str, timezone: str = "UTC") -> None:
    """Write historical hourly/seasonal and load-duration diagnostics as separate figures."""
    if not {"interval_start_utc", target_field}.issubset(operational.columns) or operational.empty:
        return
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    frame = operational[["interval_start_utc", target_field]].copy()
    frame["interval_start_utc"] = pd.to_datetime(frame.interval_start_utc, utc=True)
    frame[target_field] = pd.to_numeric(frame[target_field], errors="coerce")
    frame = frame.dropna().sort_values("interval_start_utc")
    if frame.empty:
        return
    local = frame.interval_start_utc.dt.tz_convert(timezone)
    frame["local_hour"] = local.dt.hour + local.dt.minute / 60.0
    frame["month"] = local.dt.month
    frame["season"] = np.select(
        [frame.month.isin([12, 1, 2]), frame.month.isin([3, 4, 5]),
         frame.month.isin([6, 7, 8]), frame.month.isin([9, 10, 11])],
        ["Summer", "Autumn", "Winter", "Spring"], default="Unknown")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for season, group in frame.groupby("season"):
        hourly = group.groupby("local_hour")[target_field].mean()
        ax.plot(hourly.index, hourly.values, label=season)
    ax.set(title="Historical mean demand by season and local time", xlabel="Local clock hour", ylabel="Demand (MW)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    _save(fig, dest / "historical_seasonal_daily_profiles.png")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ordered = np.sort(frame[target_field].to_numpy(dtype=float))[::-1]
    ax.plot(np.arange(1, len(ordered) + 1), ordered, linewidth=1.0)
    ax.set(title="Historical load duration curve", xlabel="Ranked half-hour intervals", ylabel="Demand (MW)")
    ax.grid(True, alpha=0.25)
    _save(fig, dest / "historical_load_duration_curve.png")


def plot_temperature_response(operational: pd.DataFrame, weather: pd.DataFrame,
                              output_path: str | Path, target_field: str,
                              max_points: int = 100_000) -> None:
    if not {"interval_start_utc", target_field}.issubset(operational.columns):
        return
    if not {"interval_start_utc", "temperature_c"}.issubset(weather.columns):
        return
    left = operational[["interval_start_utc", target_field]].copy()
    right = weather[["interval_start_utc", "temperature_c"]].copy()
    left["interval_start_utc"] = pd.to_datetime(left.interval_start_utc, utc=True, errors="coerce")
    right["interval_start_utc"] = pd.to_datetime(right.interval_start_utc, utc=True, errors="coerce")
    if right.duplicated("interval_start_utc").any():
        right = right.groupby("interval_start_utc", as_index=False).temperature_c.mean()
    joined = left.merge(right, on="interval_start_utc", how="inner", validate="one_to_one")
    joined[target_field] = pd.to_numeric(joined[target_field], errors="coerce")
    joined.temperature_c = pd.to_numeric(joined.temperature_c, errors="coerce")
    joined = joined.replace([np.inf, -np.inf], np.nan).dropna()
    if joined.empty:
        return
    if len(joined) > max_points:
        joined = joined.iloc[np.linspace(0, len(joined) - 1, max_points, dtype=int)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(joined.temperature_c, joined[target_field], s=3, alpha=0.18)
    ax.set(title="Observed operational demand and regional temperature", xlabel="Temperature (°C)", ylabel="Demand (MW)")
    ax.grid(True, alpha=0.25)
    _save(fig, output_path)


def plot_residual_distribution(actual: np.ndarray, predicted: np.ndarray,
                               path: str | Path, title: str) -> None:
    residual = np.asarray(actual, dtype=float).ravel() - np.asarray(predicted, dtype=float).ravel()
    residual = residual[np.isfinite(residual)]
    if not len(residual):
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(residual, bins=60)
    ax.set(title=title, xlabel="Actual minus forecast (MW)", ylabel="Count")
    ax.grid(True, alpha=0.25)
    _save(fig, path)


def plot_history_plus_forecast(history: pd.Series, forecast: pd.DataFrame,
                                path: str | Path, title: str) -> None:
    if forecast.empty or "interval_start_utc" not in forecast or "yhat_mw" not in forecast:
        return
    hist = history.tail(7 * 48)
    future_index = pd.to_datetime(forecast.interval_start_utc, utc=True)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(hist.index, hist.to_numpy(dtype=float), label="Observed history", linewidth=1.0)
    ax.plot(future_index, forecast.yhat_mw.to_numpy(dtype=float), label="Forecast", linewidth=1.2)
    ax.axvline(hist.index[-1], linestyle="--", linewidth=0.8)
    ax.set(title=title, xlabel="Interval start (UTC)", ylabel="Demand (MW)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    _save(fig, path)


def plot_reconciliation_comparison(traces: pd.DataFrame, path: str | Path) -> None:
    required = {"interval_start_utc", "scenario", "forecast_year", "poe_level", "pass", "component", "value_mw"}
    if traces.empty or required - set(traces.columns):
        return
    selected = traces[(traces.component == "operational_demand_sent_out_proxy") &
                      (traces["pass"].isin(["PASS1", "PASS2_A7", "PASS2_OPTIMISED"]))]
    if selected.empty:
        return
    key = selected[["scenario", "forecast_year", "poe_level"]].drop_duplicates().iloc[0]
    selected = selected[(selected.scenario == key.scenario) &
                        (selected.forecast_year == key.forecast_year) &
                        (selected.poe_level == key.poe_level)]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for pass_name, group in selected.groupby("pass"):
        group = group.sort_values("interval_start_utc")
        ax.plot(pd.to_datetime(group.interval_start_utc, utc=True), group.value_mw,
                label=pass_name, linewidth=0.9)
    ax.set(title=f"Trace reconciliation: {key.scenario} {key.forecast_year}, {key.poe_level}% POE",
           xlabel="Interval start (UTC)", ylabel="Dataset sent-out proxy (MW)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    _save(fig, path)
