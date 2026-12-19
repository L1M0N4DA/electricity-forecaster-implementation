# Synthetic Electricity Forecaster — forecasting implementation

This repository now contains two separate forecasting tracks beside the original synthetic distribution-system data generator.

1. **Track A — AEMO-inspired long-term planning adaptation.** A half-hourly non-large-industrial demand model, separate site-level large-industrial-load profiles, LOW/CENTRAL/HIGH structural scenarios, weather/residual simulation, POE extraction, an Appendix A7-style category scaling reference, and a separately implemented constrained-optimisation reconciliation adaptation.
2. **Track B — short-term operational forecast.** A direct multi-output model for exactly 48 or 96 consecutive half-hourly intervals from a specified issue time, with persistence, seasonal-naive and calendar-profile baselines, chronological rolling validation, and an untouched final holdout.

Track B is **not** represented as an AEMO model reproduction. Track A is explicitly an adaptation of the publicly described methodology, not a reconstruction of AEMO's unpublished model code, data, solver or dispatch model.

## Important data status

The repository contains the synthetic database generator and its schemas, but does not contain the generated row-level table archive. The forecasting implementation therefore does not report empirical model accuracy, claim a trained production model, or publish forecast values until a data archive is supplied. The deterministic unit-test fixtures are only software tests; they are not substituted for the missing archive.

The dataset specification describes 34 logical tables and a five-calendar-year historical interval archive. The generator's documented forecast tables contain 2026–2045 scenario paths. The actual field inventory, row counts, date coverage, joins, nulls and accounting must be established from the supplied data by `inspect-data` and `validate-data` before model training.

## Install

Python 3.11 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock.txt
python -m pip install --no-build-isolation -e .
```

The checked-in `requirements.lock.txt` pins the runtime, plotting, scientific-computing and test dependencies. To use the package's optional Parquet support, install `pyarrow` separately (`python -m pip install pyarrow`). CSV and gzip CSV are supported without it.

## Input data layout

The loader discovers logical table names recursively. Either of these layouts is accepted, provided filenames are the logical table name plus `.csv`, `.csv.gz`, `.parquet` or `.pq`:

```text
output/
  historical/
    operational_demand_half_hourly.csv.gz
    weather_half_hourly.csv.gz
    consumption_zone_segment_half_hourly.csv.gz
    ...
  forecast/
    scenario_annual_projections.csv
    climate_projections_monthly.csv
    industrial_site_scenario_projections.csv
```

The original generator can produce the table archive; its output remains synthetic and must continue to be labelled as such. This application does not silently generate an archive when none is present.

## Run

```bash
# Inventory, cryptographic file fingerprints, fields, row counts, nulls and time coverage.
electricity-forecast inspect-data --data-root output

# Schema, key uniqueness, timestamp cadence, target availability and accounting checks.
electricity-forecast validate-data --data-root output

# Independent short-term direct multi-output model, each horizon trained separately.
electricity-forecast train-short-term --data-root output --horizon 48
electricity-forecast train-short-term --data-root output --horizon 96

# Leakage-safe rolling-origin backtest, retrained inside each historical fold.
electricity-forecast backtest-short-term --data-root output --horizon 48
electricity-forecast backtest-short-term --data-root output --horizon 96

# Live-style forecast from the most recent complete observed interval (or provide --origin-utc).
electricity-forecast forecast-short-term --data-root output --horizon 48
electricity-forecast forecast-short-term --data-root output --horizon 96

# Planning scenarios crossed with POE levels; defaults use every complete historical weather year,
# seven day shifts and at least 25 residual traces per year/shift.
electricity-forecast run-long-term --data-root output --scenario all

# Test suite.
pytest -q
```

All commands accept `--config configs/default.yaml`. The dataset root, forecast timezone, target field, season definitions, model settings, random seeds, POE/reconciliation tolerances and output paths are configurable. Commands are restartable; each writes its own manifest, report or model artifact rather than keeping state only in memory.

## Target boundary and units

The default short-term target is `operational_demand_half_hourly.operational_demand_sent_out_mw`, with units MW. It is labelled **dataset sent-out proxy** because the synthetic generator's ledger formula includes auxiliary load in its sent-out field. AEMO's published definition excludes generator auxiliary load from sent-out and adds it to obtain as-generated. `operational_demand_as_generated_mw` is available as a separate model target; the two must not be mixed.

For Track A, non-LIL underlying demand is the sum of the RESIDENTIAL, COMMERCIAL and OTHER segment rows in `consumption_zone_segment_half_hourly`. Large industrial demand is built from site-level `industrial_site_interval_demand` and `industrial_site_scenario_projections`, then added once. The zone-level INDUSTRIAL segment is not added again. MW is power; MWh/GWh are interval/annual energy. At a 30-minute interval, average MW = interval MWh / 0.5 hours.

See [data contract](docs/data_contract.md), [methodology register](docs/methodology_register.md), [operations](docs/operations.md), and the [research references](docs/research_references.md).
