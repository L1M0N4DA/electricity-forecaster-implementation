import numpy as np
import pandas as pd

from electricity_forecasting.reconciliation import reconcile_trace_a7, _masks
from electricity_forecasting.types import ReconciliationTargets


def _synthetic_year():
    index = pd.date_range("2025-01-01", "2026-01-01", freq="30min", inclusive="left", tz="UTC")
    hour = index.hour.to_numpy() + index.minute.to_numpy() / 60
    seasonal = 8 * np.cos(2 * np.pi * (index.dayofyear.to_numpy() - 200) / 365)
    daily = 5 * np.cos(2 * np.pi * (hour - 19) / 24)
    return pd.Series(90 + seasonal + daily, index=index, name="synthetic_fixture_only")


def test_a7_masks_are_mutually_exclusive_and_exhaustive():
    trace = _synthetic_year()
    masks = _masks(trace, 7, 120, (11, 12, 1, 2, 3), (6, 7, 8))
    count = sum(mask.astype(int) for mask in masks.values())
    assert np.all(count == 1)
    assert sum(mask.sum() for mask in masks.values()) == len(trace)


def test_a7_reconciliation_exact_targets_and_audit():
    trace = _synthetic_year()
    summer = trace.index.month.isin((11, 12, 1, 2, 3))
    winter = trace.index.month.isin((6, 7, 8))
    targets = ReconciliationTargets(
        summer_max_mw=float(trace[summer].max()),
        winter_max_mw=float(trace[winter].max()),
        minimum_mw=float(trace.min()), energy_mwh=float((trace * 0.5).sum()),
    )
    result = reconcile_trace_a7(trace, targets, n_high_days=7, p_low_intervals=120)
    assert result.converged
    assert result.status == "CONVERGED"
    assert result.audit["mask_counts"]["summer_high_days"] > 0
    assert max(abs(value) for value in result.audit["residuals"].values()) < 0.01


def test_a7_reports_unfeasible_non_peak_partition():
    trace = pd.Series([10.0] * 100, index=pd.date_range("2025-01-01", periods=100, freq="30min", tz="UTC"))
    targets = ReconciliationTargets(10.0, 10.0, 10.0, 500.0)
    result = reconcile_trace_a7(trace, targets, n_high_days=7, p_low_intervals=120)
    assert not result.converged
    assert result.status == "INFEASIBLE"
    assert "reason" in result.audit


def test_a7_negative_demand_offset_preserves_original_trace_when_targets_match():
    trace = _synthetic_year().copy()
    negative_stamp = pd.Timestamp("2025-04-15 13:00", tz="UTC")
    trace.loc[negative_stamp] = -2.0
    summer = trace.index.month.isin((11, 12, 1, 2, 3))
    winter = trace.index.month.isin((6, 7, 8))
    targets = ReconciliationTargets(
        summer_max_mw=float(trace[summer].max()),
        winter_max_mw=float(trace[winter].max()),
        minimum_mw=float(trace.min()),
        energy_mwh=float((trace * 0.5).sum()),
    )
    result = reconcile_trace_a7(trace, targets, n_high_days=7, p_low_intervals=120)
    assert result.converged
    assert result.audit["offset_c_mw"] == 3.0
    np.testing.assert_allclose(result.trace_mw.to_numpy(), trace.to_numpy(), atol=1e-8)
    assert max(abs(value) for value in result.audit["residuals"].values()) < 1e-7


def test_a7_reports_residual_energy_infeasibility():
    trace = _synthetic_year()
    targets = ReconciliationTargets(
        summer_max_mw=1_000.0,
        winter_max_mw=1_000.0,
        minimum_mw=1.0,
        energy_mwh=100.0,
    )
    result = reconcile_trace_a7(trace, targets, n_high_days=7, p_low_intervals=120)
    assert not result.converged
    assert result.status == "INFEASIBLE"
    assert "residual_other_energy_mwh" in result.audit or "reason" in result.audit


def test_optimised_reconciliation_succeeds_for_unchanged_feasible_trace():
    from electricity_forecasting.reconciliation import reconcile_trace_optimised

    trace = _synthetic_year()
    summer = trace.index.month.isin((11, 12, 1, 2, 3))
    winter = trace.index.month.isin((6, 7, 8))
    targets = ReconciliationTargets(
        summer_max_mw=float(trace[summer].max()),
        winter_max_mw=float(trace[winter].max()),
        minimum_mw=float(trace.min()),
        energy_mwh=float((trace * 0.5).sum()),
    )
    result = reconcile_trace_optimised(trace, targets, n_high_days=7, p_low_intervals=120)
    assert result.converged
    assert result.status == "CONVERGED"
    assert result.audit["solver_success"]
    assert max(abs(value) for value in result.audit["residuals"].values()) < 1e-3


def test_optimised_reconciliation_exposes_infeasible_target_set():
    from electricity_forecasting.reconciliation import reconcile_trace_optimised

    trace = _synthetic_year()
    summer = float(trace[trace.index.month.isin((11, 12, 1, 2, 3))].max())
    winter = float(trace[trace.index.month.isin((6, 7, 8))].max())
    targets = ReconciliationTargets(summer, winter, float(trace.min()), 1e12)
    result = reconcile_trace_optimised(trace, targets, n_high_days=7, p_low_intervals=120,
                                       upper_multiplier=2.0, max_iterations=50)
    assert not result.converged
    assert result.status in {"INFEASIBLE", "SOLVER_FAILED"}
    assert not result.audit["convergence_flag"]
