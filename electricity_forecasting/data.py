from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .types import DatasetBundle, DatasetManifest, TableManifest, ValidationCheck, ValidationReport

EXPECTED_TABLES = {
    "geography_hierarchy", "feeders", "substations", "customer_master", "customer_classifications",
    "industrial_sites", "distribution_network_assets", "connections_monthly", "industrial_project_pipeline",
    "industrial_site_interval_demand", "industrial_site_annual_consumption", "industrial_site_scenario_projections",
    "weather_half_hourly", "weather_daily", "climate_projections_monthly", "consumption_zone_segment_half_hourly",
    "smart_meter_intervals", "residential_daily_per_connection", "business_mass_market_monthly",
    "consumption_annual_category", "operational_demand_half_hourly", "demand_accounting_ledger_half_hourly",
    "pv_capacity_annual", "pv_generation_half_hourly", "battery_assets_annual", "battery_operation_half_hourly",
    "ev_fleet_annual", "ev_charging_half_hourly", "small_embedded_generation_half_hourly", "network_outages",
    "network_quality_annual", "network_loss_factors", "historical_economic_indicators_annual",
    "scenario_annual_projections",
}

LARGE_TABLES = {
    "weather_half_hourly", "consumption_zone_segment_half_hourly", "smart_meter_intervals",
    "industrial_site_interval_demand", "pv_generation_half_hourly", "battery_operation_half_hourly",
    "ev_charging_half_hourly", "small_embedded_generation_half_hourly", "demand_accounting_ledger_half_hourly",
    "operational_demand_half_hourly",
}

KEYS = {
    "distribution_network_assets": ["asset_id"],
    "feeders": ["feeder_id"],
    "industrial_project_pipeline": ["project_id"],
    "substations": ["substation_id"],
    "customer_master": ["customer_id"],
    "customer_classifications": ["customer_id"],
    "industrial_sites": ["industrial_site_id"],
    "connections_monthly": ["month_key", "zone_id", "customer_segment"],
    "industrial_site_interval_demand": ["interval_start_utc", "industrial_site_id"],
    "industrial_site_annual_consumption": ["local_year", "industrial_site_id"],
    "industrial_site_scenario_projections": ["scenario", "forecast_year", "industrial_site_id"],
    "weather_half_hourly": ["interval_start_utc", "zone_id"],
    "weather_daily": ["local_date", "zone_id"],
    "climate_projections_monthly": ["scenario", "forecast_year", "month", "zone_id"],
    "consumption_zone_segment_half_hourly": ["interval_start_utc", "zone_id", "customer_segment"],
    "smart_meter_intervals": ["interval_start_utc", "customer_id"],
    "residential_daily_per_connection": ["local_date", "zone_id"],
    "business_mass_market_monthly": ["month_key", "zone_id"],
    "consumption_annual_category": ["local_year", "zone_id", "customer_segment"],
    "operational_demand_half_hourly": ["interval_start_utc"],
    "demand_accounting_ledger_half_hourly": ["interval_start_utc"],
    "pv_capacity_annual": ["local_year", "zone_id", "customer_segment"],
    "pv_generation_half_hourly": ["interval_start_utc", "zone_id", "customer_segment"],
    "battery_assets_annual": ["local_year", "zone_id", "customer_segment"],
    "battery_operation_half_hourly": ["interval_start_utc", "zone_id", "customer_segment"],
    "ev_fleet_annual": ["local_year", "zone_id", "ev_category"],
    "ev_charging_half_hourly": ["interval_start_utc", "zone_id", "ev_category"],
    "small_embedded_generation_half_hourly": ["interval_start_utc"],
    "network_outages": ["outage_id"],
    "network_loss_factors": ["zone_id", "effective_from", "effective_to_exclusive"],
    "network_quality_annual": ["local_year", "feeder_id"],
    "historical_economic_indicators_annual": ["local_year"],
    "scenario_annual_projections": ["scenario", "forecast_year"],
}


def _logical_name(path: Path) -> str:
    name = path.name
    for suffix in (".csv.gz", ".csv", ".parquet", ".pq"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_frame(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if path.name.lower().endswith(".parquet") or path.suffix.lower() == ".pq":
        frame = pd.read_parquet(path, columns=columns)
    else:
        frame = pd.read_csv(path, usecols=columns, low_memory=False)
    return frame


def _profile_table(name: str, path: Path, root: Path) -> TableManifest:
    digest = _hash_file(path)
    size = path.stat().st_size
    rows = 0
    null_counts: dict[str, int] = {}
    blank_counts: dict[str, int] = {}
    dtypes: dict[str, str] = {}
    distinct: dict[str, set[str]] = {}
    numeric_accumulator: dict[str, dict[str, float | int]] = {}
    ts_min = ts_max = None
    columns: list[str] = []
    read_error = None
    try:
        if path.name.lower().endswith((".parquet", ".pq")):
            frame = _read_frame(path)
            chunks = [frame]
        else:
            chunks = pd.read_csv(path, chunksize=200_000, low_memory=False)
        for chunk in chunks:
            if not columns:
                columns = list(chunk.columns)
                null_counts = {c: 0 for c in columns}
                blank_counts = {c: 0 for c in columns}
                dtypes = {c: str(chunk[c].dtype) for c in columns}
            rows += len(chunk)
            for col in columns:
                null_counts[col] += int(chunk[col].isna().sum())
                if pd.api.types.is_numeric_dtype(chunk[col]):
                    values = pd.to_numeric(chunk[col], errors="coerce").to_numpy(dtype=float)
                    values = values[np.isfinite(values)]
                    if len(values):
                        acc = numeric_accumulator.setdefault(col, {"count": 0, "sum": 0.0, "sum_sq": 0.0,
                                                                    "min": float("inf"), "max": float("-inf")})
                        acc["count"] = int(acc["count"]) + int(len(values))
                        acc["sum"] = float(acc["sum"]) + float(values.sum())
                        acc["sum_sq"] = float(acc["sum_sq"]) + float(np.square(values).sum())
                        acc["min"] = min(float(acc["min"]), float(values.min()))
                        acc["max"] = max(float(acc["max"]), float(values.max()))
                if pd.api.types.is_object_dtype(chunk[col]) or pd.api.types.is_string_dtype(chunk[col]):
                    blank_counts[col] += int(chunk[col].astype("string").str.strip().eq("").fillna(False).sum())
                    if col in {"scenario", "customer_segment", "site_type", "project_status", "zone_id"}:
                        values = chunk[col].dropna().astype(str).unique().tolist()
                        bucket = distinct.setdefault(col, set())
                        bucket.update(values[:100])
            if "interval_start_utc" in chunk.columns:
                stamp = pd.to_datetime(chunk["interval_start_utc"], utc=True, errors="coerce")
                if stamp.notna().any():
                    low, high = stamp.min(), stamp.max()
                    ts_min = min(ts_min, low.isoformat()) if ts_min else low.isoformat()
                    ts_max = max(ts_max, high.isoformat()) if ts_max else high.isoformat()
    except Exception as exc:  # record parse errors in the manifest; do not mask them
        read_error = f"{type(exc).__name__}: {exc}"
    numeric_summary: dict[str, dict[str, float | int]] = {}
    for col, acc in numeric_accumulator.items():
        count = int(acc["count"])
        mean = float(acc["sum"]) / count
        variance = max(0.0, float(acc["sum_sq"]) / count - mean * mean)
        numeric_summary[col] = {"count": count, "min": float(acc["min"]), "max": float(acc["max"]),
                                "mean": mean, "std": float(np.sqrt(variance))}
    return TableManifest(
        logical_name=name, path=str(path.relative_to(root)), sha256=digest, size_bytes=size,
        row_count=rows, columns=columns, dtypes=dtypes, null_counts=null_counts,
        blank_counts=blank_counts, timestamp_min=ts_min, timestamp_max=ts_max,
        distinct_values={k: sorted(v)[:100] for k, v in distinct.items()},
        numeric_summary=numeric_summary, read_error=read_error,
    )


def discover_dataset(root: str | Path, config: dict | None = None) -> DatasetManifest:
    root = Path(root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    candidate_files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".gz", ".parquet", ".pq"})
    tables: dict[str, TableManifest] = {}
    extra_files: list[str] = []
    for path in candidate_files:
        if path.parent == root and path.name == "data_dictionary.csv":
            continue
        name = _logical_name(path)
        if name in tables:
            extra_files.append(f"Duplicate logical table name {name}: {path.relative_to(root)}")
            continue
        tables[name] = _profile_table(name, path, root)
        if name not in EXPECTED_TABLES:
            extra_files.append(f"Unexpected logical table {name}: {path.relative_to(root)}")
    config_digest = None
    if config is not None:
        from .config import config_hash
        config_digest = config_hash(config)
    return DatasetManifest(
        root=str(root), created_utc=datetime.now(timezone.utc).isoformat(), tables=tables,
        missing_expected_tables=sorted(EXPECTED_TABLES - set(tables)), extra_files=extra_files,
        config_sha256=config_digest,
    )


def load_dataset(manifest: DatasetManifest, config: dict | None = None,
                 tables: Iterable[str] | None = None) -> DatasetBundle:
    root = Path(manifest.root)
    selected = set(tables) if tables is not None else set(manifest.tables)
    frames: dict[str, pd.DataFrame] = {}
    for name in sorted(selected):
        if name not in manifest.tables or manifest.tables[name].read_error:
            continue
        path = root / manifest.tables[name].path
        frame = _read_frame(path)
        if "interval_start_utc" in frame.columns:
            frame["interval_start_utc"] = pd.to_datetime(frame["interval_start_utc"], utc=True, errors="coerce")
        frames[name] = frame
    return DatasetBundle(manifest=manifest, tables=frames)


def _check_unique(frame: pd.DataFrame, keys: list[str], name: str) -> ValidationCheck:
    missing = [k for k in keys if k not in frame.columns]
    if missing:
        return ValidationCheck(f"{name}.key_columns", "FAIL", f"Missing key columns: {missing}")
    duplicated = int(frame.duplicated(keys).sum())
    if duplicated:
        return ValidationCheck(f"{name}.unique_key", "FAIL", f"{duplicated:,} duplicate keys for {keys}", duplicated)
    return ValidationCheck(f"{name}.unique_key", "PASS", f"Unique on {keys}", 0)


def _cadence_check(frame: pd.DataFrame, name: str, expected_minutes: int) -> ValidationCheck:
    if "interval_start_utc" not in frame.columns:
        return ValidationCheck(f"{name}.cadence", "WARN", "No interval_start_utc field")
    stamps = pd.DatetimeIndex(pd.to_datetime(frame.interval_start_utc, utc=True, errors="coerce").dropna().sort_values().unique())
    if len(stamps) < 2:
        return ValidationCheck(f"{name}.cadence", "WARN", "Fewer than two valid unique timestamps")
    diffs = np.diff(stamps.asi8) / 60_000_000_000
    wrong = int(np.sum(diffs != expected_minutes))
    if wrong:
        return ValidationCheck(f"{name}.cadence", "FAIL", f"{wrong:,} non-{expected_minutes}-minute gaps; do not silently repair", wrong)
    return ValidationCheck(f"{name}.cadence", "PASS", f"All {len(stamps):,} unique timestamps are {expected_minutes} minutes apart")


def validate_dataset(bundle: DatasetBundle, config: dict) -> ValidationReport:
    checks: list[ValidationCheck] = []
    unresolved: list[str] = []
    if bundle.manifest.missing_expected_tables:
        missing = bundle.manifest.missing_expected_tables
        checks.append(ValidationCheck("expected_table_inventory", "WARN", f"{len(missing)} expected tables missing: {', '.join(missing)}"))
        unresolved.append("Expected tables absent: " + ", ".join(missing))
    else:
        checks.append(ValidationCheck("expected_table_inventory", "PASS", "All 34 expected logical tables were discovered"))
    if bundle.manifest.extra_files:
        checks.append(ValidationCheck("extra_or_duplicate_files", "WARN", "; ".join(bundle.manifest.extra_files)))
    for name, info in bundle.manifest.tables.items():
        if info.read_error:
            checks.append(ValidationCheck(f"{name}.parse", "FAIL", info.read_error))
        else:
            checks.append(ValidationCheck(f"{name}.parse", "PASS", f"Parsed {info.row_count:,} rows and {len(info.columns)} columns"))
    for name, frame in bundle.tables.items():
        if name in KEYS:
            checks.append(_check_unique(frame, KEYS[name], name))
        if name in {"operational_demand_half_hourly", "weather_half_hourly", "consumption_zone_segment_half_hourly",
                    "industrial_site_interval_demand", "smart_meter_intervals"}:
            checks.append(_cadence_check(frame, name, int(config["data"]["expected_interval_minutes"])))
        if "interval_start_utc" in frame.columns:
            invalid = int(pd.to_datetime(frame.interval_start_utc, utc=True, errors="coerce").isna().sum())
            checks.append(ValidationCheck(f"{name}.timestamp_parse", "FAIL" if invalid else "PASS",
                                          f"{invalid:,} invalid UTC timestamps", invalid))
    # Validate complete interval-by-zone / interval-by-zone-segment grids, not
    # merely the union of timestamps (a missing zone could otherwise be hidden by
    # the remaining zones' observations).
    for table_name, dimensions in (
        ("weather_half_hourly", ["zone_id"]),
        ("consumption_zone_segment_half_hourly", ["zone_id", "customer_segment"]),
    ):
        frame = bundle.tables.get(table_name)
        required = {"interval_start_utc", *dimensions}
        if frame is None:
            continue
        if not required.issubset(frame.columns):
            checks.append(ValidationCheck(f"{table_name}.interval_grid", "FAIL",
                                          f"Missing interval-grid fields: {sorted(required - set(frame.columns))}"))
            continue
        keys = frame[dimensions].astype("string")
        expected_combinations = keys.drop_duplicates().shape[0]
        observed_per_interval = frame.groupby("interval_start_utc", dropna=False).size()
        bad_counts = int((observed_per_interval != expected_combinations).sum())
        checks.append(ValidationCheck(f"{table_name}.interval_grid", "PASS" if bad_counts == 0 else "FAIL",
                                      f"Expected {expected_combinations} distinct dimension combinations per UTC interval; {bad_counts} interval(s) violate the full grid",
                                      bad_counts))
        if bad_counts:
            unresolved.append(f"{table_name} does not contain a complete interval/dimension grid")

    op = bundle.tables.get("operational_demand_half_hourly")
    if op is not None:
        target_col = config["data"].get("target", "operational_demand_sent_out_mw")
        if target_col not in op.columns:
            checks.append(ValidationCheck("short_term_target_available", "FAIL", f"Missing operational target field: {target_col}"))
        else:
            numeric = pd.to_numeric(op[target_col], errors="coerce")
            finite = np.isfinite(numeric.to_numpy(dtype=float))
            non_null = int(numeric.notna().sum())
            invalid = int((~finite).sum())
            checks.append(ValidationCheck("short_term_target_available", "PASS" if non_null and invalid == 0 else "FAIL",
                                          f"{target_col}: {non_null:,} numeric observations; {invalid:,} non-finite / non-numeric", non_null))
    else:
        checks.append(ValidationCheck("short_term_target_available", "WARN", "Operational demand table not present"))
        unresolved.append("Short-term demand target cannot be checked because operational_demand_half_hourly is absent")

    # The generator also writes industrial load in the zone/segment table. Track A
    # intentionally excludes that aggregate and reconstructs LIL from the site table.
    zone = bundle.tables.get("consumption_zone_segment_half_hourly")
    industrial = bundle.tables.get("industrial_site_interval_demand")
    if zone is not None and industrial is not None and {
        "interval_start_utc", "customer_segment", "underlying_demand_mw"}.issubset(zone.columns) and {
        "interval_start_utc", "underlying_demand_mw"}.issubset(industrial.columns):
        z = zone[zone.customer_segment.astype(str).str.upper() == "INDUSTRIAL"].copy()
        z["interval_start_utc"] = pd.to_datetime(z.interval_start_utc, utc=True, errors="coerce")
        z_agg = z.groupby("interval_start_utc", as_index=False).underlying_demand_mw.sum()
        i = industrial.copy()
        i["interval_start_utc"] = pd.to_datetime(i.interval_start_utc, utc=True, errors="coerce")
        i_agg = i.groupby("interval_start_utc", as_index=False).underlying_demand_mw.sum()
        joined = z_agg.merge(i_agg, on="interval_start_utc", how="outer", suffixes=("_zone", "_site"), indicator=True)
        if len(joined):
            gaps = int((joined._merge != "both").sum())
            delta = (joined.underlying_demand_mw_zone - joined.underlying_demand_mw_site).abs()
            max_delta = float(delta.max()) if delta.notna().any() else float("inf")
        else:
            gaps, max_delta = 0, float("nan")
        passed = gaps == 0 and np.isfinite(max_delta) and max_delta <= 1e-4
        checks.append(ValidationCheck("industrial_site_zone_aggregate_identity", "PASS" if passed else "FAIL",
                                      "Zone INDUSTRIAL aggregate compared with the sum of site-level LIL; site-level is used once in Track A",
                                      max_delta))
        if not passed:
            unresolved.append("Industrial site-level load and zone INDUSTRIAL aggregate do not reconcile; Track A must not sum both")

    scenario = bundle.tables.get("scenario_annual_projections")
    if scenario is not None:
        fields = {"scenario", "forecast_year", "underlying_customer_energy_gwh_estimate", "industrial_annual_energy_gwh"}
        missing_fields = sorted(fields - set(scenario.columns))
        if missing_fields:
            checks.append(ValidationCheck("long_term_scenario_energy_fields", "FAIL",
                                          f"Missing required scenario forecast fields: {missing_fields}"))
        else:
            target_values = scenario[["underlying_customer_energy_gwh_estimate", "industrial_annual_energy_gwh"]].apply(
                pd.to_numeric, errors="coerce")
            bad_values = int((~np.isfinite(target_values.to_numpy(dtype=float))).sum())
            duplicate = int(scenario.duplicated(["scenario", "forecast_year"]).sum())
            checks.append(ValidationCheck("long_term_scenario_energy_fields", "PASS" if bad_values == 0 and duplicate == 0 else "FAIL",
                                          f"Scenario annual energy fields numeric; invalid values={bad_values}; duplicate scenario/year keys={duplicate}",
                                          bad_values + duplicate))
    # Verify the documented UTC history only when those expectations are configured.
    expected_start = config["data"].get("expected_history_start_utc")
    expected_end = config["data"].get("expected_history_end_utc_exclusive")
    expected_count = config["data"].get("expected_history_intervals")
    for table_name in ("operational_demand_half_hourly", "demand_accounting_ledger_half_hourly"):
        frame = bundle.tables.get(table_name)
        if frame is None:
            continue
        stamps = pd.DatetimeIndex(pd.to_datetime(frame.interval_start_utc, utc=True, errors="coerce").dropna().unique()).sort_values()
        if expected_start and expected_end and expected_count is not None:
            expected_index = pd.date_range(pd.Timestamp(expected_start), pd.Timestamp(expected_end),
                                           freq=f"{int(config['data']['expected_interval_minutes'])}min",
                                           inclusive="left")
            same = (len(stamps) == int(expected_count) == len(expected_index) and stamps.equals(expected_index))
            checks.append(ValidationCheck(f"{table_name}.documented_history_coverage", "PASS" if same else "FAIL",
                                          f"Observed {len(stamps):,} unique timestamps; expected {len(expected_index):,} from {expected_start} to {expected_end} exclusive"))
            if not same:
                unresolved.append(f"{table_name} does not match the configured default historical UTC coverage")

    zone = bundle.tables.get("consumption_zone_segment_half_hourly")
    if zone is not None and {"interval_start_utc", "zone_id", "customer_segment"}.issubset(zone.columns):
        expected_zones = int(config["data"].get("expected_zone_count", 0) or 0)
        expected_segments = set(map(str, config["data"].get("expected_customer_segments", [])))
        zone_values = set(zone.zone_id.dropna().astype(str).unique())
        segment_values = set(zone.customer_segment.dropna().astype(str).str.upper().unique())
        checks.append(ValidationCheck("zone_segment.domain", "PASS" if (not expected_zones or len(zone_values) == expected_zones) and (not expected_segments or segment_values == expected_segments) else "FAIL",
                                      f"Observed zones={len(zone_values)}; segments={sorted(segment_values)}; expected zone count={expected_zones}; expected segments={sorted(expected_segments)}"))
        if expected_segments and segment_values != expected_segments:
            unresolved.append("Zone/segment demand contains unexpected or missing customer segment categories")

    # The geography table has a mixed region/zone grain: one region root and
    # one child row per zone. Validate the parent relationship and population
    # shares separately rather than pretending region_id alone is a row key.
    geography = bundle.tables.get("geography_hierarchy")
    if geography is not None and {"region_id", "geography_level", "parent_id", "zone_id"}.issubset(geography.columns):
        levels = geography.geography_level.astype("string").str.upper()
        regions = geography.loc[levels == "REGION"]
        zones = geography.loc[levels == "ZONE"]
        issues: list[str] = []
        if len(regions) != 1:
            issues.append(f"expected one REGION root, observed {len(regions)}")
        if zones.zone_id.isna().any() or zones.zone_id.astype("string").str.strip().eq("").any():
            issues.append("ZONE rows contain blank zone_id values")
        if zones.zone_id.duplicated().any():
            issues.append("ZONE rows contain duplicate zone_id values")
        if len(regions) == 1:
            root_id = str(regions.iloc[0].region_id)
            if zones.region_id.astype(str).ne(root_id).any() or zones.parent_id.astype(str).ne(root_id).any():
                issues.append("ZONE rows do not consistently reference the REGION root")
        if "population_share" in zones.columns:
            shares = pd.to_numeric(zones.population_share, errors="coerce")
            if not np.isfinite(shares.to_numpy(dtype=float)).all() or (shares < 0).any() or not np.isclose(shares.sum(), 1.0, atol=1e-6):
                issues.append("zone population_share values must be finite, nonnegative and sum to 1")
        checks.append(ValidationCheck("geography_hierarchy.relationships", "FAIL" if issues else "PASS",
                                      "; ".join(issues) if issues else f"One region root and {len(zones)} unique child zones with valid parent references"))
        if issues:
            unresolved.append("Geography hierarchy validation failed: " + "; ".join(issues))

    # Check stable documented reference joins where both sides are present.
    join_specs = [
        ("customer_master", "customer_classifications", "customer_id", "customer_id"),
        ("feeders", "substations", "substation_id", "substation_id"),
        ("feeders", "geography_hierarchy", "zone_id", "zone_id"),
        ("customer_master", "feeders", "feeder_id", "feeder_id"),
        ("customer_master", "geography_hierarchy", "zone_id", "zone_id"),
        ("connections_monthly", "geography_hierarchy", "zone_id", "zone_id"),
        ("weather_half_hourly", "geography_hierarchy", "zone_id", "zone_id"),
        ("consumption_zone_segment_half_hourly", "geography_hierarchy", "zone_id", "zone_id"),
        ("industrial_sites", "feeders", "feeder_id", "feeder_id"),
        ("industrial_site_interval_demand", "industrial_sites", "industrial_site_id", "industrial_site_id"),
        ("network_outages", "feeders", "feeder_id", "feeder_id"),
        ("network_quality_annual", "feeders", "feeder_id", "feeder_id"),
        ("smart_meter_intervals", "customer_master", "customer_id", "customer_id"),
        ("pv_capacity_annual", "geography_hierarchy", "zone_id", "zone_id"),
        ("battery_assets_annual", "geography_hierarchy", "zone_id", "zone_id"),
        ("ev_fleet_annual", "geography_hierarchy", "zone_id", "zone_id"),
        ("network_loss_factors", "geography_hierarchy", "zone_id", "zone_id"),
        ("climate_projections_monthly", "geography_hierarchy", "zone_id", "zone_id"),
    ]
    for left_name, right_name, left_key, right_key in join_specs:
        left_frame, right_frame = bundle.tables.get(left_name), bundle.tables.get(right_name)
        if left_frame is None or right_frame is None or left_key not in left_frame or right_key not in right_frame:
            continue
        right_values = set(right_frame[right_key].dropna().astype(str))
        nonnull = left_frame[left_key].dropna().astype(str)
        missing_join = sorted(set(nonnull) - right_values)
        check_name = f"join.{left_name}.{right_name}.{left_key}"
        checks.append(ValidationCheck(check_name, "PASS" if not missing_join else "FAIL",
                                      f"{len(missing_join):,} non-null source keys do not match {right_name}.{right_key}", len(missing_join)))
        if missing_join:
            unresolved.append(f"Unmatched keys in {left_name}.{left_key} -> {right_name}.{right_key}")

    failed = any(c.status == "FAIL" for c in checks)
    overall = "FAIL" if failed else "WARN" if unresolved or any(c.status == "WARN" for c in checks) else "PASS"
    return ValidationReport(overall_status=overall, checks=checks, unresolved_issues=unresolved)


def write_manifest(manifest: DatasetManifest, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
