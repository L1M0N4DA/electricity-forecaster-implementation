# Operations, reproducibility and status

## Command reference

```bash
electricity-forecast inspect-data --data-root <ARCHIVE>
electricity-forecast validate-data --data-root <ARCHIVE>
electricity-forecast train-short-term --data-root <ARCHIVE> --horizon 48
electricity-forecast train-short-term --data-root <ARCHIVE> --horizon 96
electricity-forecast backtest-short-term --data-root <ARCHIVE> --horizon 48
electricity-forecast backtest-short-term --data-root <ARCHIVE> --horizon 96
electricity-forecast forecast-short-term --data-root <ARCHIVE> --horizon 48
electricity-forecast run-long-term --data-root <ARCHIVE> --scenario CENTRAL
pytest -q
```

Use `--config` to select a YAML/JSON configuration file, `--output-dir` to select the report root, and `--model-path` on prediction/backtest commands to load a particular model directory or file.

## Output inventory

`reports/` contains:

- `data_manifest.json`: discovered table paths, SHA-256 fingerprints, file sizes, row counts, columns, dtypes, null/blank counts and observed interval bounds.
- `data_profile.csv`: compact inventory.
- `validation_report.json` / `.md`: source-data checks and unresolved issues.
- `feature_registry.csv`: feature availability and point-in-time rules.
- `short_term_h48_forecast.csv` / `short_term_h96_forecast.csv`: exact H-step output.
- `short_term_h*_backtest/`: fold/holdout predictions and metrics.
- `long_term/`: base-year operational POE simulation metrics/summary; scenario trace components, future POE summaries, simulation metrics, reconciliation audit and metadata.

`artifacts/short_term_h*/` contains a `joblib` estimator, its JSON metadata, model selection table, rolling-validation metrics and holdout lead/error outputs. It records the training cutoff, selected model, target boundary, feature schema, random seed and purging rule.

## Reproducibility

- All stochastic processes use the configured fixed seed plus stable scenario/year/fold identifiers.
- Dataset fingerprints are SHA-256 over source file bytes; configuration is fingerprinted separately.
- Models and derived outputs are written to independent files. Re-running one horizon does not overwrite the other.
- All time keys are parsed as UTC. Missing intervals, non-unique keys, malformed timestamps and invalid units are reported; no silent interpolation, outlier clipping or resampling repairs are performed.
- Short-term preprocessing is fitted within each fold. Historical target feature windows end at or before the forecast origin. Training origins whose complete target window reaches the validation period are purged.
- `MODEL_TRAINED` means an estimator was fit on the inspected archive; `BACKTESTED` means rolling evaluation completed; `FORECASTS_GENERATED` means a point forecast file was written. These statuses are never inferred from code availability.

## Failure / blocker policy

The CLI exits non-zero on missing required source tables, invalid target fields, duplicate interval keys, incomplete interval/zone grids, bad timestamp cadence, insufficient training history, impossible reconciliation or a malformed model artifact. Full validation loads the discovered archive so its memory use depends on the total source-table size. A partial long-term run lists unsupported inputs and site profiles. It does not fabricate PVNSG/ONSG splits, market dispatch, hydrogen, gas profiles, separate electrification-energy targets, weather forecast vintages or a local market identity.

## Current source state

The source repository contains the generator and schema, but not the generated data archive. Until the archive is supplied and validated, expected runtime statuses are `CODE_COMPLETE` and `BLOCKED_BY_MISSING_DATA`. `DATA_VALIDATED`, `MODEL_TRAINED`, `BACKTESTED` and `FORECASTS_GENERATED` require the corresponding successful data-backed command.
