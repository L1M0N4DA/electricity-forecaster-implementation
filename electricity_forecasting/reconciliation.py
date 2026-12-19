from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .types import ReconciliationResult, ReconciliationTargets


GROUPS = ("summer_high_days", "winter_high_days", "low_intervals", "other")


def _masks(trace: pd.Series, n_high_days: int, p_low_intervals: int,
           summer_months: tuple[int, ...], winter_months: tuple[int, ...],
           calendar_timezone: str = "UTC") -> dict[str, np.ndarray]:
    if not isinstance(trace.index, pd.DatetimeIndex):
        raise TypeError("Trace index must be a DatetimeIndex")
    if trace.index.tz is None:
        raise ValueError("Trace index must be timezone-aware")
    local_index = trace.index.tz_convert(calendar_timezone)
    summer = local_index.month.isin(summer_months)
    winter = local_index.month.isin(winter_months)
    if not summer.any() or not winter.any():
        raise ValueError("Season masks must both contain intervals")
    local_date = local_index.strftime("%Y-%m-%d")
    daily = pd.DataFrame({"date": local_date, "value": trace.to_numpy(dtype=float), "summer": summer, "winter": winter})
    daily_max = daily.groupby("date", sort=False).agg(maximum=("value", "max"), summer=("summer", "max"), winter=("winter", "max"))
    summer_dates = daily_max[daily_max.summer].sort_values("maximum", ascending=False).head(n_high_days).index
    winter_dates = daily_max[daily_max.winter].sort_values("maximum", ascending=False).head(n_high_days).index
    summer_high = np.isin(local_date, summer_dates) & summer
    winter_high = np.isin(local_date, winter_dates) & winter
    if np.any(summer_high & winter_high):
        raise AssertionError("Summer and winter high-day masks must be disjoint")
    remainder = ~(summer_high | winter_high)
    candidate = np.flatnonzero(remainder)
    if len(candidate) <= p_low_intervals:
        raise ValueError(f"Not enough non-peak intervals ({len(candidate)}) for p={p_low_intervals} low intervals")
    lowest = candidate[np.argsort(trace.to_numpy(dtype=float)[candidate])[:p_low_intervals]]
    low = np.zeros(len(trace), dtype=bool)
    low[lowest] = True
    other = ~(summer_high | winter_high | low)
    masks = {"summer_high_days": summer_high, "winter_high_days": winter_high,
             "low_intervals": low, "other": other}
    membership = np.sum(np.column_stack(list(masks.values())), axis=1)
    if not np.all(membership == 1):
        raise AssertionError("A7 masks are not mutually exclusive and exhaustive")
    if not other.any():
        raise ValueError("A7 'other' category is empty; residual annual energy cannot be allocated")
    return masks


def _normalise_targets(targets: ReconciliationTargets | dict[str, float]) -> ReconciliationTargets:
    if isinstance(targets, ReconciliationTargets):
        return targets
    aliases = {
        "summer_max_mw": "summer_max_mw", "summer_max": "summer_max_mw",
        "winter_max_mw": "winter_max_mw", "winter_max": "winter_max_mw",
        "minimum_mw": "minimum_mw", "minimum": "minimum_mw",
        "energy_mwh": "energy_mwh", "annual_energy_mwh": "energy_mwh",
    }
    mapped = {aliases[k]: float(v) for k, v in targets.items() if k in aliases}
    missing = {"summer_max_mw", "winter_max_mw", "minimum_mw", "energy_mwh"} - set(mapped)
    if missing:
        raise ValueError(f"Reconciliation target(s) missing: {sorted(missing)}")
    return ReconciliationTargets(**mapped)


def _trace_metrics(values: np.ndarray, index: pd.DatetimeIndex,
                   summer_months: tuple[int, ...], winter_months: tuple[int, ...],
                   interval_hours: np.ndarray, calendar_timezone: str = "UTC") -> dict[str, float]:
    local_index = index.tz_convert(calendar_timezone)
    summer = local_index.month.isin(summer_months)
    winter = local_index.month.isin(winter_months)
    return {
        "summer_max_mw": float(np.max(values[summer])),
        "winter_max_mw": float(np.max(values[winter])),
        "minimum_mw": float(np.min(values)),
        "energy_mwh": float(np.sum(values * interval_hours)),
    }


def _residuals(metrics: dict[str, float], targets: ReconciliationTargets) -> dict[str, float]:
    return {
        "summer_max_mw": metrics["summer_max_mw"] - targets.summer_max_mw,
        "winter_max_mw": metrics["winter_max_mw"] - targets.winter_max_mw,
        "minimum_mw": metrics["minimum_mw"] - targets.minimum_mw,
        "energy_mwh": metrics["energy_mwh"] - targets.energy_mwh,
    }


def reconcile_trace_a7(trace: pd.Series, targets: ReconciliationTargets | dict[str, float],
                       interval_hours: float | pd.Series | np.ndarray = 0.5,
                       n_high_days: int = 7, p_low_intervals: int = 120,
                       summer_months: tuple[int, ...] = (11, 12, 1, 2, 3),
                       winter_months: tuple[int, ...] = (6, 7, 8),
                       tolerance_mw: float = 1e-3, tolerance_mwh: float = 1e-2,
                       max_iterations: int = 25, calendar_timezone: str = "UTC") -> ReconciliationResult:
    """Appendix A7 category scaling reference with explicit infeasibility reporting.

    This is an auditable implementation of the published worked-example logic,
    not a claim to recover AEMO's private implementation.
    """
    target = _normalise_targets(targets)
    x = trace.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Input trace must contain only finite values")
    hours = np.full(len(x), float(interval_hours)) if np.isscalar(interval_hours) else np.asarray(interval_hours, dtype=float)
    if hours.shape != x.shape or np.any(hours <= 0) or not np.isfinite(hours).all():
        raise ValueError("interval_hours must be positive, finite and aligned with trace")
    if min(target.summer_max_mw, target.winter_max_mw, target.minimum_mw, target.energy_mwh) < -1e-9:
        # Negative demand targets can be valid in markets; retain them and use the offset below.
        pass
    offset = max(0.0, -float(np.min(x))) + (1.0 if float(np.min(x)) <= 0 else 0.0)
    adjusted = x + offset
    adjusted_targets = ReconciliationTargets(
        summer_max_mw=target.summer_max_mw + offset,
        winter_max_mw=target.winter_max_mw + offset,
        minimum_mw=target.minimum_mw + offset,
        energy_mwh=target.energy_mwh + offset * float(hours.sum()),
    )
    if min(adjusted_targets.summer_max_mw, adjusted_targets.winter_max_mw,
           adjusted_targets.minimum_mw) < -1e-9:
        return ReconciliationResult(trace.copy(), "INFEASIBLE", "A7_REFERENCE", False,
                                    {"reason": "Target offset leaves a negative adjusted MW target", "offset_c_mw": offset})
    try:
        masks = _masks(trace, n_high_days, p_low_intervals, summer_months, winter_months, calendar_timezone)
    except ValueError as exc:
        return ReconciliationResult(trace.copy(), "INFEASIBLE", "A7_REFERENCE", False,
                                    {"reason": str(exc), "offset_c_mw": offset})
    factors = {name: 1.0 for name in GROUPS}
    converged = False
    residuals: dict[str, float] = {}
    metrics: dict[str, float] = {}
    iterations = 0
    for iteration in range(1, max_iterations + 1):
        iterations = iteration
        # Peak and trough multipliers are updated only within their exclusive masks.
        summer_max = float(np.max(adjusted[masks["summer_high_days"]] * factors["summer_high_days"]))
        winter_max = float(np.max(adjusted[masks["winter_high_days"]] * factors["winter_high_days"]))
        low_min = float(np.min(adjusted[masks["low_intervals"]] * factors["low_intervals"]))
        if summer_max <= 0 or winter_max <= 0 or low_min <= 0:
            return ReconciliationResult(trace.copy(), "INFEASIBLE", "A7_REFERENCE", False,
                                        {"reason": "Zero/negative prepared category extreme cannot be scaled multiplicatively",
                                         "offset_c_mw": offset, "iteration_count": iteration})
        factors["summer_high_days"] *= adjusted_targets.summer_max_mw / summer_max
        factors["winter_high_days"] *= adjusted_targets.winter_max_mw / winter_max
        factors["low_intervals"] *= adjusted_targets.minimum_mw / low_min
        fixed_energy = 0.0
        for name in ("summer_high_days", "winter_high_days", "low_intervals"):
            fixed_energy += float(np.sum(adjusted[masks[name]] * factors[name] * hours[masks[name]]))
        residual_other_energy = adjusted_targets.energy_mwh - fixed_energy
        other_base_energy = float(np.sum(adjusted[masks["other"]] * hours[masks["other"]]))
        if other_base_energy <= 0 or residual_other_energy < -tolerance_mwh:
            return ReconciliationResult(trace.copy(), "INFEASIBLE", "A7_REFERENCE", False,
                                        {"reason": "Residual energy is infeasible for the nonnegative 'other' category",
                                         "offset_c_mw": offset, "residual_other_energy_mwh": residual_other_energy,
                                         "other_base_energy_mwh": other_base_energy, "iteration_count": iteration})
        factors["other"] = max(0.0, residual_other_energy / other_base_energy)
        grown_adjusted = np.zeros_like(adjusted)
        for name in GROUPS:
            grown_adjusted[masks[name]] = adjusted[masks[name]] * factors[name]
        grown = grown_adjusted - offset
        metrics = _trace_metrics(grown, trace.index, summer_months, winter_months, hours, calendar_timezone)
        residuals = _residuals(metrics, target)
        if (abs(residuals["summer_max_mw"]) <= tolerance_mw and
            abs(residuals["winter_max_mw"]) <= tolerance_mw and
            abs(residuals["minimum_mw"]) <= tolerance_mw and
            abs(residuals["energy_mwh"]) <= tolerance_mwh):
            converged = True
            break
    final = pd.Series(grown, index=trace.index, name=trace.name)
    audit: dict[str, Any] = {
        "offset_c_mw": offset, "n_high_days": int(n_high_days), "p_low_intervals": int(p_low_intervals),
        "mask_counts": {name: int(mask.sum()) for name, mask in masks.items()},
        "scaling_factors": factors, "iteration_count": iterations, "metrics": metrics,
        "targets": target.__dict__, "residuals": residuals,
        "tolerance_mw": tolerance_mw, "tolerance_mwh": tolerance_mwh,
        "convergence_flag": converged, "calendar_timezone": calendar_timezone,
        "provenance": "[AEMO] A7 category-scaling worked example; [ADAPT] configurable iteration/tolerance in software.",
    }
    return ReconciliationResult(final, "CONVERGED" if converged else "NOT_CONVERGED", "A7_REFERENCE", converged, audit)


def reconcile_trace_optimised(trace: pd.Series, targets: ReconciliationTargets | dict[str, float],
                              interval_hours: float | pd.Series | np.ndarray = 0.5,
                              n_high_days: int = 7, p_low_intervals: int = 120,
                              summer_months: tuple[int, ...] = (11, 12, 1, 2, 3),
                              winter_months: tuple[int, ...] = (6, 7, 8),
                              lower_multiplier: float = 0.05, upper_multiplier: float = 5.0,
                              tolerance_mw: float = 1e-3, tolerance_mwh: float = 1e-2,
                              max_iterations: int = 500, calendar_timezone: str = "UTC") -> ReconciliationResult:
    """Constrained optimisation adaptation, distinct from AEMO's underspecified solver."""
    target = _normalise_targets(targets)
    x = trace.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Input trace must contain only finite values")
    hours = np.full(len(x), float(interval_hours)) if np.isscalar(interval_hours) else np.asarray(interval_hours, dtype=float)
    if hours.shape != x.shape or np.any(hours <= 0) or not np.isfinite(hours).all():
        raise ValueError("interval_hours must be positive, finite and aligned with trace")
    offset = max(0.0, -float(np.min(x))) + (1.0 if float(np.min(x)) <= 0 else 0.0)
    adjusted = x + offset
    adjusted_targets = ReconciliationTargets(target.summer_max_mw + offset, target.winter_max_mw + offset,
                                               target.minimum_mw + offset, target.energy_mwh + offset * float(hours.sum()))
    try:
        masks = _masks(trace, n_high_days, p_low_intervals, summer_months, winter_months, calendar_timezone)
    except ValueError as exc:
        return ReconciliationResult(trace.copy(), "INFEASIBLE", "CONSTRAINED_OPTIMISATION_ADAPTATION", False,
                                    {"reason": str(exc), "offset_c_mw": offset})
    names = list(GROUPS)
    membership = np.zeros(len(x), dtype=int)
    for i, name in enumerate(names):
        membership[masks[name]] = i
    local_index = trace.index.tz_convert(calendar_timezone)
    summer = local_index.month.isin(summer_months)
    winter = local_index.month.isin(winter_months)

    def expand(multipliers: np.ndarray) -> np.ndarray:
        return adjusted * multipliers[membership] - offset

    def metrics_for(multipliers: np.ndarray) -> np.ndarray:
        grown = expand(multipliers)
        return np.asarray([
            float(np.sum(grown * hours)),
            float(np.max(grown[summer])),
            float(np.max(grown[winter])),
            float(np.min(grown)),
        ])

    target_vector = np.asarray([target.energy_mwh, target.summer_max_mw, target.winter_max_mw, target.minimum_mw])
    scales = np.asarray([max(abs(target.energy_mwh), 1.0), max(abs(target.summer_max_mw), 1.0),
                         max(abs(target.winter_max_mw), 1.0), max(abs(target.minimum_mw), 1.0)])

    def objective(multipliers: np.ndarray) -> float:
        # Engineering adaptation: penalise movement from unity in log-multiplier space.
        return float(np.sum(np.log(np.maximum(multipliers, 1e-12)) ** 2))

    def equality(multipliers: np.ndarray) -> np.ndarray:
        return (metrics_for(multipliers) - target_vector) / scales

    result = minimize(objective, np.ones(4), method="SLSQP",
                      bounds=[(lower_multiplier, upper_multiplier)] * 4,
                      constraints=[{"type": "eq", "fun": equality}],
                      options={"maxiter": max_iterations, "ftol": 1e-12, "disp": False})
    multipliers = np.asarray(result.x, dtype=float)
    grown = expand(multipliers)
    metrics = _trace_metrics(grown, trace.index, summer_months, winter_months, hours, calendar_timezone)
    residuals = _residuals(metrics, target)
    feasible = (abs(residuals["summer_max_mw"]) <= tolerance_mw and
                abs(residuals["winter_max_mw"]) <= tolerance_mw and
                abs(residuals["minimum_mw"]) <= tolerance_mw and
                abs(residuals["energy_mwh"]) <= tolerance_mwh)
    audit = {
        "offset_c_mw": offset, "category_order": names,
        "mask_counts": {name: int(mask.sum()) for name, mask in masks.items()},
        "multipliers": dict(zip(names, multipliers.tolist())),
        "objective_value": float(result.fun), "solver_success": bool(result.success),
        "solver_message": str(result.message), "iteration_count": int(result.nit),
        "metrics": metrics, "targets": target.__dict__, "residuals": residuals,
        "tolerance_mw": tolerance_mw, "tolerance_mwh": tolerance_mwh,
        "calendar_timezone": calendar_timezone,
        "convergence_flag": bool(result.success and feasible),
        "provenance": "[ADAPT] Explicit SLSQP objective and equality constraints; AEMO Section 6.1 does not publish a complete solver formulation.",
    }
    status = "CONVERGED" if result.success and feasible else "INFEASIBLE" if not feasible else "SOLVER_FAILED"
    return ReconciliationResult(pd.Series(grown, index=trace.index, name=trace.name), status,
                               "CONSTRAINED_OPTIMISATION_ADAPTATION", bool(result.success and feasible), audit)
