import gzip
import json
from pathlib import Path

import pandas as pd

from electricity_forecasting.config import load_config
from electricity_forecasting.data import discover_dataset, write_manifest


def test_dataset_reconnaissance_fingerprints_present_and_absent_tables(tmp_path: Path):
    root = tmp_path / "data"
    (root / "historical").mkdir(parents=True)
    payload = "interval_start_utc,value_mw\n2025-01-01T00:00:00Z,10\n2025-01-01T00:30:00Z,11\n"
    with gzip.open(root / "historical" / "operational_demand_half_hourly.csv.gz", "wt", encoding="utf-8") as f:
        f.write(payload)
    (root / "data_dictionary.csv").write_text("table,description\n", encoding="utf-8")
    (root / "unexpected.csv").write_text("value\n1\n", encoding="utf-8")
    manifest = discover_dataset(root, load_config(None))
    assert "operational_demand_half_hourly" in manifest.tables
    assert "data_dictionary" not in manifest.tables
    assert manifest.extra_files == ["Unexpected logical table unexpected: unexpected.csv"]
    table = manifest.tables["operational_demand_half_hourly"]
    assert table.row_count == 2
    assert len(table.sha256) == 64
    assert "weather_half_hourly" in manifest.missing_expected_tables
    output = tmp_path / "data_manifest.json"
    write_manifest(manifest, output)
    parsed = json.loads(output.read_text())
    assert parsed["tables"]["operational_demand_half_hourly"]["row_count"] == 2


def test_data_contract_keys_cover_remaining_reference_tables():
    from electricity_forecasting.data import KEYS

    assert KEYS["distribution_network_assets"] == ["asset_id"]
    assert KEYS["industrial_project_pipeline"] == ["project_id"]
    assert KEYS["network_outages"] == ["outage_id"]
    assert KEYS["network_loss_factors"] == ["zone_id", "effective_from", "effective_to_exclusive"]


def test_geography_hierarchy_checks_region_parent_and_population_shares():
    from electricity_forecasting.types import DatasetBundle, DatasetManifest
    from electricity_forecasting.data import validate_dataset

    geography = pd.DataFrame({
        "region_id": ["REGION_01"] * 3,
        "geography_level": ["REGION", "ZONE", "ZONE"],
        "parent_id": [None, "REGION_01", "REGION_01"],
        "zone_id": [None, "ZONE_01", "ZONE_02"],
        "population_share": [None, 0.4, 0.6],
    })
    manifest = DatasetManifest(root="fixture", created_utc="fixture", tables={},
                               missing_expected_tables=[], extra_files=[])
    config = load_config(None)
    config["data"]["expected_zone_count"] = 2
    bundle = DatasetBundle(manifest, {"geography_hierarchy": geography})
    report = validate_dataset(bundle, config)
    check = next(c for c in report.checks if c.name == "geography_hierarchy.relationships")
    assert check.status == "PASS"


def test_loader_skips_tables_with_profile_parse_errors(tmp_path: Path):
    from electricity_forecasting.types import DatasetManifest, TableManifest
    from electricity_forecasting.data import load_dataset

    info = TableManifest(
        logical_name="broken", path="broken.csv", sha256="0" * 64, size_bytes=1,
        row_count=0, columns=[], dtypes={}, null_counts={}, blank_counts={},
        read_error="ParserError: malformed csv",
    )
    manifest = DatasetManifest(root=str(tmp_path), created_utc="fixture", tables={"broken": info},
                               missing_expected_tables=[], extra_files=[])
    bundle = load_dataset(manifest, load_config(None))
    assert bundle.tables == {}


def test_markdown_table_detail_escapes_pipe_characters():
    from electricity_forecasting.cli import _escape_markdown_table_cell

    assert _escape_markdown_table_cell("left | right") == r"left \| right"
