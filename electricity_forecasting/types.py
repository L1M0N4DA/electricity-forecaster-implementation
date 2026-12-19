from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class TableManifest:
    logical_name: str
    path: str
    sha256: str
    size_bytes: int
    row_count: int
    columns: list[str]
    dtypes: dict[str, str]
    null_counts: dict[str, int]
    blank_counts: dict[str, int]
    timestamp_min: str | None = None
    timestamp_max: str | None = None
    distinct_values: dict[str, list[str]] = field(default_factory=dict)
    numeric_summary: dict[str, dict[str, float | int]] = field(default_factory=dict)
    read_error: str | None = None


@dataclass
class DatasetManifest:
    root: str
    created_utc: str
    tables: dict[str, TableManifest]
    missing_expected_tables: list[str]
    extra_files: list[str]
    config_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "created_utc": self.created_utc,
            "tables": {name: asdict(info) for name, info in self.tables.items()},
            "missing_expected_tables": self.missing_expected_tables,
            "extra_files": self.extra_files,
            "config_sha256": self.config_sha256,
        }


@dataclass
class DatasetBundle:
    manifest: DatasetManifest
    tables: dict[str, pd.DataFrame]

    def require(self, *names: str) -> dict[str, pd.DataFrame]:
        missing = [name for name in names if name not in self.tables]
        if missing:
            raise KeyError(f"Required dataset tables are missing: {', '.join(missing)}")
        return {name: self.tables[name] for name in names}


@dataclass
class ValidationCheck:
    name: str
    status: str
    detail: str
    value: float | int | str | None = None


@dataclass
class ValidationReport:
    overall_status: str
    checks: list[ValidationCheck]
    unresolved_issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        checks = [asdict(c) for c in self.checks]
        return {
            "overall_status": self.overall_status,
            "checks_passed": sum(c["status"] == "PASS" for c in checks),
            "checks_failed": sum(c["status"] == "FAIL" for c in checks),
            "warnings": sum(c["status"] == "WARN" for c in checks),
            "checks": checks,
            "unresolved_issues": self.unresolved_issues,
        }


@dataclass(frozen=True)
class TargetDefinition:
    name: str
    table: str
    field: str
    unit: str
    boundary: str
    grain: str
    provenance: str
    note: str


@dataclass
class ForecastArtifact:
    horizon: int
    target: TargetDefinition
    model_name: str
    estimator: Any
    feature_names: list[str]
    training_cutoff_utc: str
    config: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForecastFrame:
    frame: pd.DataFrame
    origin_utc: str
    horizon: int
    target_name: str
    target_unit: str
    model_name: str


@dataclass(frozen=True)
class ReconciliationTargets:
    summer_max_mw: float
    winter_max_mw: float
    minimum_mw: float
    energy_mwh: float


@dataclass
class ReconciliationResult:
    trace_mw: pd.Series
    status: str
    method: str
    converged: bool
    audit: dict[str, Any]


@dataclass
class LongTermResult:
    traces: pd.DataFrame
    summaries: pd.DataFrame
    reconciliation_audit: pd.DataFrame
    unsupported_components: list[str]
    metadata: dict[str, Any]


def ensure_directory(path: str | Path) -> Path:
    result = Path(path)
    result.mkdir(parents=True, exist_ok=True)
    return result
