# Electricity Forecaster — two-track forecasting implementation

This repository contains the forecasting implementation for two independent electricity-demand tasks:

1. **Track A — AEMO-inspired long-term planning adaptation.** A half-hourly non-large-industrial demand model, separate site-level large-industrial-load profiles, LOW/CENTRAL/HIGH structural scenarios, weather/residual simulation, POE extraction, an Appendix A7-style category-scaling reference, and a separate constrained-optimisation adaptation.
2. **Track B — short-term operational forecasting.** Independent direct multi-output models for exactly 48 or 96 consecutive half-hourly intervals from a declared UTC issue time, with persistence, seasonal-naive and calendar-profile baselines, chronological rolling validation, and an untouched final holdout.

Track B is **not** represented as an AEMO model reproduction. Track A is an adaptation of the publicly described methodology, not a reconstruction of AEMO's unpublished model code, data, solver or dispatch model.

The synthetic row-level data generator is maintained in the companion repository: [L1M0N4DA/synthetic-electricity-forecaster](https://github.com/L1M0N4DA/synthetic-electricity-forecaster). It is deliberately separate from this forecasting package. This repository does not contain a second copy of the generator and does not silently create input data when a dataset directory is absent.

## Data status and provenance

The dataset specification describes 34 logical tables and a five-calendar-year historical interval archive. The companion generator can produce a deterministic, explicitly **synthetic** archive. Its output is a development/test dataset, not observed demand or a forecast for a real region.

No generated row-level archive is committed here. Until an archive is generated or supplied, this repository must not report data-trained model scores, empirical POE distributions or real-data forecasts. Deterministic unit-test fixtures are software tests only; they are not substituted for the archive.

The actual field inventory, row counts, date coverage, joins, nulls and accounting must be established by `inspect-data` and `validate-data` on the selected archive. Missing, extra or malformed tables are reported, not silently imputed.

## Install both companion repositories

Use one Python 3.11+ environment. From a workspace directory containing both repositories:

```bash
git clone https://github.com/L1M0N4DA/electricity-forecaster-implementation.git
git clone https://github.com/L1M0N4DA/synthetic-electricity-forecaster.git
cd electricity-forecaster-implementation

python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip

# Install the companion data generator first; then apply this repository's
# pinned forecasting/test dependency set to keep the environment reproducible.
python -m pip install -r ../synthetic-electricity-forecaster/requirements.txt
python -m pip install -e ../synthetic-electricity-forecaster

python -m pip install -r requirements.lock.txt
python -m pip install --no-build-isolation -e .
```

## Generate the synthetic input archive

This step is optional when using an already supplied archive. It creates synthetic development data using the generator's configured seed and writes the 34 logical tables under `output/`:

```bash
python -m synthetic_grid \
  --config ../synthetic-electricity-forecaster/config/default_config.json \
  --output output

# Inspect the actual files and their fingerprints.
electricity-forecast inspect-data --data-root output

# Validate schemas, UTC cadence, keys, joins and available accounting identities.
electricity-forecast validate-data --data-root output
```

The generated archive remains synthetic and must be described as such in downstream reports. Do not mix it up with measured market data.

## Run Track B — short-term forecasts

Train and backtest the 24-hour and 48-hour horizons independently:

```bash
electricity-forecast train-short-term --data-root output --horizon 48
electricity-forecast backtest-short-term --data-root output --horizon 48
electricity-forecast forecast-short-term --data-root output --horizon 48

electricity-forecast train-short-term --data-root output --horizon 96
electricity-forecast backtest-short-term --data-root output --horizon 96
electricity-forecast forecast-short-term --data-root output --horizon 96
```

Inference starts from the last fully observed half-hour (or an explicit `--origin-utc`) and emits exactly 48 or 96 ordered UTC interval starts. Future realized weather, outages, generation, DER operation and scenario projections are not short-term predictors.

## Run Track A — long-term scenario traces

```bash
# One scenario, or all configured LOW/CENTRAL/HIGH structural scenarios.
electricity-forecast run-long-term --data-root output --scenario CENTRAL
electricity-forecast run-long-term --data-root output --scenario all
```

The run uses supported complete reference weather years and records its actual simulation count. Five historical weather years support at most 5 × 7 × 25 = 875 weather-year/day-shift/residual combinations before exclusions; the 4,200-combination AEMO example is not claimed. POE levels are estimated from simulated extremes and remain distinct from LOW/CENTRAL/HIGH structural scenarios.

Unsupported inputs are not fabricated. In particular, separate residential/business electrification targets and gas profiles, hydrogen dispatch, a PVNSG/ONSG split, coordinated dispatch and external market dispatch are not inferred from unrelated fields. Pass 3 remains reported as unsupported until its required sector targets/profile evidence exists.

## Target boundary and units

The default short-term target is `operational_demand_half_hourly.operational_demand_sent_out_mw`, in MW. It is labelled **dataset sent-out proxy** because the generator's ledger formula includes auxiliary load in its sent-out field. AEMO's published definition excludes generator auxiliary load from sent-out and adds it to as-generated. `operational_demand_as_generated_mw` is available as a separate model target; the two boundaries must not be mixed.

For Track A, non-LIL underlying demand is the sum of the RESIDENTIAL, COMMERCIAL and OTHER segment rows in `consumption_zone_segment_half_hourly`. LIL is built from site-level `industrial_site_interval_demand` and added once; the zone-level INDUSTRIAL segment is not added again. MW is average power, MWh is interval energy, and at a 30-minute interval `MW = MWh / 0.5`.

## Tests and generated outputs

```bash
pytest -q
```

The GitHub Actions workflow also checks the companion generator, creates a clean synthetic archive, validates it, and performs 48/96 training, backtesting and forecast smoke runs. Runtime data, reports and fitted model artifacts are written outside source files and are not intended for commit.

See [data contract](docs/data_contract.md), [methodology register](docs/methodology_register.md), [operations](docs/operations.md), [model cards](docs/short_term_model_card.md) and [research references](docs/research_references.md).
