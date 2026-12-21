from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .accounting import audit_customer_accounting, audit_operational_accounting
from .config import config_hash, load_config
from .data import EXPECTED_TABLES, discover_dataset, load_dataset, validate_dataset, write_manifest
from .evaluation import rolling_origin_backtest
from .features import feature_availability_registry
from .long_term import run_long_term
from .plots import (plot_backtest_metrics, plot_history_plus_forecast, plot_holdout_forecast,
                    plot_lead_metrics, plot_long_term_poe, plot_historical_profiles,
                    plot_temperature_response, plot_residual_distribution,
                    plot_reconciliation_comparison)
from .short_term import forecast_short_term, load_model, train_short_term, _utc_series

LOGGER = logging.getLogger("electricity_forecasting")


def _escape_markdown_table_cell(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _paths(config: dict, output_dir: str | None = None) -> tuple[Path, Path]:
    reports = Path(output_dir or config["outputs"]["root"]).expanduser()
    artifacts = Path(config["outputs"]["artifacts"]).expanduser()
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    return reports, artifacts


def _discover(config: dict, data_root: str | None):
    root = data_root or config["data"]["root"]
    return discover_dataset(root, config)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _runtime_provenance(config: dict, manifest, used_tables: list[str] | None = None) -> dict[str, Any]:
    wanted = sorted(set(used_tables or manifest.tables))
    input_hashes = {name: manifest.tables[name].sha256 for name in wanted if name in manifest.tables}
    versions: dict[str, str] = {}
    for package in ("numpy", "pandas", "scikit-learn", "scipy", "PyYAML", "joblib", "matplotlib", "pyarrow"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    revision = None
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                                  capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {
        "config_sha256": config_hash(config),
        "input_file_sha256": input_hashes,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": versions,
        "code_revision": revision,
        "random_seed": int(config["short_term"].get("random_seed", 0)),
        "training_cutoff_utc": None,
    }


def _feature_importance(estimator, feature_names: list[str]) -> pd.DataFrame:
    model = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    if hasattr(model, "feature_importances_"):
        values = abs(pd.Series(model.feature_importances_, index=feature_names, dtype=float))
        kind = "random_forest_feature_importance"
    elif hasattr(model, "coef_"):
        coefficients = pd.Series(model.coef_)
        raw = model.coef_
        import numpy as np
        values_array = np.mean(np.abs(raw), axis=0) if getattr(raw, "ndim", 1) > 1 else np.abs(raw)
        values = pd.Series(values_array, index=feature_names, dtype=float)
        kind = "mean_absolute_coefficient_across_horizons"
    else:
        return pd.DataFrame(columns=["feature", "importance", "importance_type"])
    result = pd.DataFrame({"feature": values.index, "importance": values.to_numpy(), "importance_type": kind})
    return result.sort_values("importance", ascending=False).reset_index(drop=True)


def _write_provenance_files(destination: Path, provenance: dict[str, Any]) -> None:
    _write_json(destination / "run_provenance.json", provenance)


def command_inspect(args: argparse.Namespace, config: dict) -> int:
    reports, _ = _paths(config, args.output_dir)
    manifest = _discover(config, args.data_root)
    write_manifest(manifest, reports / "data_manifest.json")
    profile = []
    numeric_profile = []
    for name, info in manifest.tables.items():
        profile.append({"table": name, "path": info.path, "rows": info.row_count,
                        "columns": len(info.columns), "size_bytes": info.size_bytes,
                        "timestamp_min": info.timestamp_min, "timestamp_max": info.timestamp_max,
                        "read_error": info.read_error})
        for field, summary in info.numeric_summary.items():
            numeric_profile.append({"table": name, "field": field, **summary})
    pd.DataFrame(profile, columns=["table", "path", "rows", "columns", "size_bytes", "timestamp_min", "timestamp_max", "read_error"]
                 ).sort_values("table").to_csv(reports / "data_profile.csv", index=False)
    pd.DataFrame(numeric_profile, columns=["table", "field", "count", "min", "max", "mean", "std"]
                 ).sort_values(["table", "field"]).to_csv(reports / "numeric_profile.csv", index=False)
    _write_json(reports / "resolved_config.json", config)
    print(json.dumps({"data_root": manifest.root, "tables_found": len(manifest.tables),
                      "expected_tables": len(EXPECTED_TABLES), "missing_expected_tables": manifest.missing_expected_tables,
                      "extra_files": manifest.extra_files,
                      "manifest": str(reports / "data_manifest.json"),
                      "profile": str(reports / "data_profile.csv"),
                      "numeric_profile": str(reports / "numeric_profile.csv")}, indent=2))
    return 0


def command_validate(args: argparse.Namespace, config: dict) -> int:
    reports, _ = _paths(config, args.output_dir)
    manifest = _discover(config, args.data_root)
    write_manifest(manifest, reports / "data_manifest.json")
    # Validate all discovered logical tables. This is intentionally a complete
    # archive read: schema, keys, joins and interval grids must not be inferred
    # from a selected subset when a 34-table source package is supplied.
    bundle = load_dataset(manifest, config)
    report = validate_dataset(bundle, config)
    result = report.to_dict()
    result["status_labels"] = ["DATA_VALIDATED"] if report.overall_status == "PASS" else ["BLOCKED_BY_MISSING_DATA"] if not bundle.tables else ["DATA_VALIDATION_WARNINGS"]
    ledger = bundle.tables.get("demand_accounting_ledger_half_hourly")
    operational = bundle.tables.get("operational_demand_half_hourly")
    if ledger is not None and operational is not None:
        audit = audit_operational_accounting(ledger, operational)
        result["accounting_audit"] = audit
        for name, check in audit["checks"].items():
            result["checks"].append({"name": name, "status": "PASS" if check["passed"] else "FAIL",
                                      "detail": f"{audit['identity']}; {name}",
                                      "value": check.get("max_abs_residual_mwh", check.get("max_abs_residual_mw", check.get("unmatched_intervals")))})
    else:
        result.setdefault("unresolved_issues", []).append("Cannot verify operational accounting without both ledger and operational table")
    zone_segment = bundle.tables.get("consumption_zone_segment_half_hourly")
    if zone_segment is not None:
        customer_audit = audit_customer_accounting(zone_segment)
        result["customer_accounting_audit"] = customer_audit
        for name, check in customer_audit["checks"].items():
            result["checks"].append({"name": f"customer_accounting.{name}",
                                      "status": "PASS" if check["passed"] else "FAIL",
                                      "detail": f"Maximum absolute residual {check.get('max_abs_residual_mwh')}; tolerance {check.get('tolerance_mwh')} MWh",
                                      "value": check.get("max_abs_residual_mwh")})
        for item in customer_audit["unsupported_identities"]:
            result["checks"].append({"name": "customer_accounting.identity_availability", "status": "WARN", "detail": item, "value": None})
    feature_availability_registry(config["data"].get("target", "operational_demand_sent_out_mw")).to_csv(
        reports / "feature_registry.csv", index=False)
    result["checks_passed"] = sum(c["status"] == "PASS" for c in result["checks"])
    result["checks_failed"] = sum(c["status"] == "FAIL" for c in result["checks"])
    result["warnings"] = sum(c["status"] == "WARN" for c in result["checks"])
    if result["checks_failed"]:
        result["overall_status"] = "FAIL"
        result["status_labels"] = ["DATA_VALIDATION_FAILED"]
    elif manifest.missing_expected_tables:
        result["overall_status"] = "WARN"
        result["status_labels"] = ["BLOCKED_BY_MISSING_DATA"]
    elif result["warnings"] or result["unresolved_issues"]:
        result["overall_status"] = "WARN"
        result["status_labels"] = ["DATA_VALIDATION_WARNINGS"]
    else:
        result["overall_status"] = "PASS"
        result["status_labels"] = ["DATA_VALIDATED"]
    _write_json(reports / "validation_report.json", result)
    _write_json(reports / "resolved_config.json", config)
    _write_provenance_files(reports, _runtime_provenance(config, manifest, list(manifest.tables)))
    if operational is not None:
        plot_historical_profiles(operational, reports, config["data"].get("target", "operational_demand_sent_out_mw"),
                                 str(config["data"].get("timezone", "UTC")))
    weather = bundle.tables.get("weather_half_hourly")
    if operational is not None and weather is not None:
        plot_temperature_response(operational, weather, reports / "historical_temperature_demand_response.png",
                                  config["data"].get("target", "operational_demand_sent_out_mw"))
    lines = ["# Dataset validation report", "", f"**Overall:** {result['overall_status']}", "", "| Check | Status | Detail |", "|---|---|---|"]
    for check in result["checks"]:
        detail = _escape_markdown_table_cell(check["detail"])
        lines.append(f"| {check['name']} | {check['status']} | {detail} |")
    (reports / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"overall_status": result["overall_status"], "checks_passed": result["checks_passed"],
                      "checks_failed": result["checks_failed"], "warnings": result["warnings"],
                      "validation_report": str(reports / "validation_report.json")}, indent=2))
    return 0 if result["overall_status"] == "PASS" else 2


def _operational_table(config: dict, data_root: str | None) -> pd.DataFrame:
    manifest = _discover(config, data_root)
    if "operational_demand_half_hourly" not in manifest.tables:
        raise FileNotFoundError("operational_demand_half_hourly is not present in the selected dataset archive")
    return load_dataset(manifest, config, ["operational_demand_half_hourly"]).tables["operational_demand_half_hourly"]


def command_train(args: argparse.Namespace, config: dict) -> int:
    _, artifacts = _paths(config, args.output_dir)
    manifest = _discover(config, args.data_root)
    if "operational_demand_half_hourly" not in manifest.tables:
        raise FileNotFoundError("operational_demand_half_hourly is not present in the selected dataset archive")
    operational = load_dataset(manifest, config, ["operational_demand_half_hourly"]).tables["operational_demand_half_hourly"]
    artifact, result = train_short_term(operational, args.horizon, config, artifacts)
    dest = Path(result["artifact_path"])
    provenance = _runtime_provenance(config, manifest, ["operational_demand_half_hourly"])
    provenance["training_cutoff_utc"] = artifact.training_cutoff_utc
    artifact.metadata["provenance"] = provenance
    joblib.dump(artifact, dest / "model.joblib")
    model_metadata = {"horizon": artifact.horizon, "target": artifact.target.__dict__,
                      "model_name": artifact.model_name, "feature_names": artifact.feature_names,
                      "training_cutoff_utc": artifact.training_cutoff_utc,
                      "metadata": artifact.metadata, "config": config}
    _write_json(dest / "model_metadata.json", model_metadata)
    _write_provenance_files(dest, provenance)
    _write_json(dest / "training_report.json", {
        "status_labels": ["MODEL_TRAINED", "BACKTESTED"],
        "model": artifact.model_name, "horizon": artifact.horizon,
        "target": artifact.target.__dict__, "training_cutoff_utc": artifact.training_cutoff_utc,
        "selection": result["selection"].to_dict(orient="records"),
        "fold_metrics": result["fold_metrics"].to_dict(orient="records"),
        "final_holdout_metrics": result["holdout_metrics"],
        "final_holdout_baseline_metrics": result["holdout_baseline_metrics"],
        "purge_rule": artifact.metadata["purge_rule"],
        "provenance": provenance,
    })
    result["lead_metrics"].to_csv(dest / "final_holdout_lead_metrics.csv", index=False)
    result["holdout_predictions"].to_csv(dest / "final_holdout_predictions.csv", index=False)
    _feature_importance(artifact.estimator, artifact.feature_names).to_csv(dest / "feature_importance.csv", index=False)
    plot_holdout_forecast(result["holdout_predictions"], dest / "final_holdout_forecast.png",
                          f"Direct H={args.horizon} final holdout")
    plot_lead_metrics(result["lead_metrics"], dest / "final_holdout_error_by_lead.png", f"H={args.horizon} error by lead")
    plot_residual_distribution(result["holdout_predictions"].actual_mw,
                               result["holdout_predictions"].predicted_mw,
                               dest / "final_holdout_residual_distribution.png",
                               f"H={args.horizon} final holdout residual distribution")
    print(json.dumps({"status_labels": ["MODEL_TRAINED", "BACKTESTED"], "model": artifact.model_name,
                      "horizon": artifact.horizon, "artifact_path": str(dest),
                      "holdout_metrics": result["holdout_metrics"],
                      "provenance": str(dest / "run_provenance.json")}, indent=2, default=str))
    return 0


def command_backtest(args: argparse.Namespace, config: dict) -> int:
    reports, artifacts = _paths(config, args.output_dir)
    model_path = Path(args.model_path) if args.model_path else artifacts / f"short_term_h{args.horizon}"
    artifact = load_model(model_path)
    if artifact.horizon != args.horizon:
        raise ValueError("Requested horizon does not match model artifact")
    manifest = _discover(config, args.data_root)
    operational = load_dataset(manifest, config, ["operational_demand_half_hourly"]).tables["operational_demand_half_hourly"]
    result = rolling_origin_backtest(operational, artifact, config)
    dest = reports / f"short_term_h{args.horizon}_backtest"
    dest.mkdir(parents=True, exist_ok=True)
    result["predictions"].to_csv(dest / "rolling_backtest_predictions.csv.gz", index=False, compression="gzip")
    result["metrics"].to_csv(dest / "rolling_backtest_metrics.csv", index=False)
    plot_backtest_metrics(result["metrics"], dest / "rolling_backtest_model_comparison.png",
                          f"H={args.horizon} rolling-origin backtest")
    _write_json(dest / "backtest_report.json", {
        "status_labels": ["BACKTESTED"], "model": artifact.model_name, "horizon": args.horizon,
        "fold_count": result["fold_count"], "final_holdout_origins": result["final_holdout_origins"],
        "purge_rule": result["purge_rule"], "metrics": result["metrics"].to_dict(orient="records"),
    })
    print(json.dumps({"status_labels": ["BACKTESTED"], "output": str(dest),
                      "folds": result["fold_count"], "metrics_rows": len(result["metrics"])}, indent=2))
    return 0


def command_forecast(args: argparse.Namespace, config: dict) -> int:
    reports, artifacts = _paths(config, args.output_dir)
    model_path = Path(args.model_path) if args.model_path else artifacts / f"short_term_h{args.horizon}"
    model = load_model(model_path)
    operational = _operational_table(config, args.data_root)
    history = _utc_series(operational, model.target.field)
    origin = args.origin_utc or history.index[-1].isoformat()
    result = forecast_short_term(model, operational, origin, args.horizon)
    dest = reports / f"short_term_forecast_h{args.horizon}.csv"
    result.frame.to_csv(dest, index=False)
    plot_history_plus_forecast(history.loc[:pd.Timestamp(result.origin_utc)], result.frame,
                               reports / f"short_term_forecast_h{args.horizon}.png",
                               f"Operational demand forecast H={args.horizon}")
    print(json.dumps({"status_labels": ["FORECASTS_GENERATED"], "origin_utc": result.origin_utc,
                      "horizon": result.horizon, "first_interval_utc": result.frame.interval_start_utc.iloc[0].isoformat(),
                      "last_interval_utc": result.frame.interval_start_utc.iloc[-1].isoformat(),
                      "output": str(dest)}, indent=2))
    return 0


def command_long_term(args: argparse.Namespace, config: dict) -> int:
    reports, _ = _paths(config, args.output_dir)
    manifest = _discover(config, args.data_root)
    needed = ["consumption_zone_segment_half_hourly", "weather_half_hourly", "scenario_annual_projections",
              "industrial_site_interval_demand", "industrial_site_scenario_projections", "climate_projections_monthly",
              "pv_capacity_annual", "battery_assets_annual", "small_embedded_generation_half_hourly",
              "demand_accounting_ledger_half_hourly"]
    bundle = load_dataset(manifest, config, needed)
    result = run_long_term(bundle, config, args.scenario, reports / "long_term")
    plot_long_term_poe(result.summaries, reports / "long_term" / "long_term_poe.png")
    plot_reconciliation_comparison(result.traces, reports / "long_term" / "long_term_reconciliation_example.png")
    print(json.dumps({"status_labels": result.metadata.get("status_labels", ["FORECASTS_GENERATED"]),
                      "scenarios": sorted(result.summaries.scenario.unique().tolist()),
                      "years": sorted(result.summaries.forecast_year.unique().tolist()),
                      "trace_rows": len(result.traces), "summary_rows": len(result.summaries),
                      "base_year_simulation": result.metadata.get("base_year_simulation", {}),
                      "unsupported_components": result.unsupported_components,
                      "reconciliation_failures": result.metadata.get("reconciliation_failures", []),
                      "output": str(reports / "long_term")}, indent=2, default=str))
    if not len(result.traces):
        return 2
    if result.metadata.get("reconciliation_failures"):
        return 2
    return 0


def command_run_all(args: argparse.Namespace, config: dict) -> int:
    # Fail fast before generating any training artifacts if the data contract is absent.
    code = command_validate(args, config)
    if code != 0:
        return code
    for horizon in config["short_term"]["horizons"]:
        child = argparse.Namespace(**vars(args))
        child.horizon = int(horizon)
        child.model_path = None
        train_code = command_train(child, config)
        if train_code != 0:
            return train_code
        backtest_code = command_backtest(child, config)
        if backtest_code != 0:
            return backtest_code
    long_args = argparse.Namespace(**vars(args))
    long_args.scenario = "all"
    return command_long_term(long_args, config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="electricity-forecast", description="Two-track electricity-demand forecasting system")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML/JSON configuration file")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("inspect-data", "Inventory source files, fingerprints, schemas and temporal coverage"),
        ("validate-data", "Run schema, timestamp, key and accounting validation"),
        ("run-long-term", "Run AEMO-inspired scenario half-hourly traces and POE summaries"),
        ("run-all", "Run validation, H=48/96 training/backtests, and long-term traces"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--data-root", default=None)
        p.add_argument("--output-dir", default=None)
        if name == "run-long-term":
            p.add_argument("--scenario", default="all", choices=["LOW", "CENTRAL", "HIGH", "all"])
    for name, help_text in [
        ("train-short-term", "Train and validate one direct multi-output 48/96-step operational model"),
        ("backtest-short-term", "Run leakage-safe rolling-origin backtesting for a persisted model"),
        ("forecast-short-term", "Forecast the next 48/96 intervals from the latest or a selected origin"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--data-root", default=None)
        p.add_argument("--output-dir", default=None)
        p.add_argument("--horizon", type=int, required=True, choices=[48, 96])
        p.add_argument("--model-path", default=None)
        if name == "forecast-short-term":
            p.add_argument("--origin-utc", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        config = load_config(args.config)
        commands = {
            "inspect-data": command_inspect,
            "validate-data": command_validate,
            "train-short-term": command_train,
            "backtest-short-term": command_backtest,
            "forecast-short-term": command_forecast,
            "run-long-term": command_long_term,
            "run-all": command_run_all,
        }
        return commands[args.command](args, config)
    except Exception as exc:
        LOGGER.error("%s: %s", type(exc).__name__, exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
